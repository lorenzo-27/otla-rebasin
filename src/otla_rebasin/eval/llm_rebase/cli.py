"""Qwen causal-LM rebase CLI using the repository's matching and Block Extension keys."""

from __future__ import annotations

import inspect
from copy import deepcopy
from dataclasses import asdict

import torch

from ...data.llm_calibration import resolve_calibration_texts, tokenization_stats
from ...io.ckpt import load_into_model
from ...rebase import get_method
from ...utils.helpers import load_json
from ..block_extension import BlockExtensionConfig, resolve_block_extension_config
from . import harness
from .common import (
    build_model,
    evaluate,
    harness_tasks,
    install_delta,
    load_tuned,
    reject_classification,
    save_merged,
    tuned_references,
)
from .merge import _summarize_merged_delta, report_merged_delta
from .pipeline import transport_tasks


def validate_method_params(method, params):
    allowed = set(inspect.signature(method.prepare).parameters) - {
        "self",
        "kwargs",
        "source_model",
        "target_model",
        "source_dataloader",
        "target_dataloader",
        "target_base",
        "delta",
        "device",
        "source_recipe",
        "target_recipe",
    }
    allowed.add("split_qkv")
    if method.name.startswith("bico"):
        allowed.add("transform_granularity")
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unsupported {method.name} method_params: {unknown}.")
    if "n_batches" in params and "num_batches" in params:
        raise ValueError("Set either n_batches or num_batches, using the local Theseus/BiCo API.")
    for key in ("n_batches", "num_batches", "batch_size"):
        if params.get(key) is not None and int(params[key]) <= 0:
            raise ValueError(f"method_params.{key} must be positive.")


def _calibration_budget(cfg, params, block_cfg, extend):
    batches = int(params.get("num_batches", params.get("n_batches", 10)))
    if extend:
        batches = max(batches, block_cfg.n_batches_act)
    return batches * int(cfg.get("calibration_batch_size", 32))


def search(cfg, llm, base, make_delta, params, samples=None, logger=None):
    from ...alpha_search import PerTaskAlphaTracker, alpha_grid

    delta, details = make_delta(params)
    candidates = alpha_grid(cfg)
    tracker = PerTaskAlphaTracker(["ifeval"], patience=int(cfg.get("alpha_patience", 10)))
    records = []
    best = None
    test_samples = cfg.get("harness_test_samples")
    fixed_test = not cfg.get("alpha_search") and test_samples
    if not fixed_test:
        for alpha in candidates:
            install_delta(llm.model, base, delta, alpha)
            results = evaluate(cfg, llm.model, llm.tokenizer, samples)
            score = harness.score_by_task(results, harness_tasks(cfg))
            record = {"alpha": alpha, "score": score, "harness_results": results}
            records.append(record)
            if best is None or score > best["score"]:
                best = record
            tracker.update(alpha=alpha, indices=[0], baseline_accs=[0.0], rebase_accs=[score])
            if logger is not None:
                logger.log_event("alpha_eval_end", metrics={"alpha/value": alpha, "validation/ifeval/mean": score})
            llm.model.to("cpu")
            if not tracker.active_indices():
                break
    best_alpha = candidates[0] if best is None else best["alpha"]
    save_merged(cfg, llm, base, delta, best_alpha)
    test_results = None
    if test_samples:
        install_delta(llm.model, base, delta, best_alpha)
        test_results = evaluate(cfg, llm.model, llm.tokenizer, test_samples)
        llm.model.to("cpu")
    return delta, details, {
        "best_alpha": best_alpha,
        "best_method_params": params,
        "best_score": None if best is None else best["score"],
        "harness_results": None if best is None else best["harness_results"],
        "harness_test_results": test_results,
        "harness_test_samples": test_samples,
        "search_results": records,
    }


def evaluate_baselines(cfg, source, source_cfg, source_base, target, tasks, refs, samples, logger=None):
    """Score original checkpoints zero-shot, before extension or transport."""
    if not harness_tasks(cfg):
        raise ValueError("eval_baselines requires harness_tasks.")
    zero_shot_cfg = {**cfg, "harness_num_fewshot": 0}

    def score(model, tokenizer, name):
        try:
            metrics = evaluate(zero_shot_cfg, model, tokenizer, samples)
            if logger is not None:
                logger.log_event(
                    "baseline_evaluation",
                    metrics={f"baseline/{name}/{key}": value for key, value in metrics.items()},
                    context={"baseline": name, "num_fewshot": 0},
                )
            return metrics
        finally:
            model.to("cpu")

    results = {
        "source_base": score(source.model, source.tokenizer, "source_base"),
        "target_base": score(target.model, target.tokenizer, "target_base"),
        "source_finetuned": {},
    }
    for task, ref in zip(tasks, refs, strict=True):
        tuned_model = deepcopy(source.model)
        try:
            tuned = load_tuned(ref, source_base, source_cfg, tuned_model)
            load_into_model(tuned_model, tuned, strict=True)
            del tuned
            results["source_finetuned"][task] = score(tuned_model, source.tokenizer, f"source_finetuned/{task}")
        finally:
            del tuned_model
    return results


def run(cfg, *, run_logger=None):
    reject_classification(cfg)
    method_name = str(cfg.get("method", "theseus"))
    if method_name not in {"theseus", "bico"}:
        raise ValueError("Language rebase supports Theseus and BiCo.")
    method = get_method(method_name)
    params = dict(cfg.get("method_params") or {})
    if params.get("layer_matching") == "block_extension":
        params.pop("layer_matching")
        cfg = {**cfg, "block_extension_enabled": True}
    validate_method_params(method, params)
    return _run_single({**cfg, "method": method_name, "method_params": params}, run_logger=run_logger)


def _run_single(cfg, *, run_logger=None):
    for key, default in (("calibration_batch_size", 4), ("calibration_max_length", 192)):
        if int(cfg.get(key, default)) <= 0:
            raise ValueError(f"{key} must be positive.")
    if cfg.get("calibration_n_sequences") is not None and int(cfg["calibration_n_sequences"]) <= 0:
        raise ValueError("calibration_n_sequences must be positive.")
    method_name = cfg["method"]
    method = get_method(method_name)
    params = dict(cfg.get("method_params") or {})
    raw_block = cfg.get("block_extension_params") or {}
    unknown = sorted(set(raw_block) - set(BlockExtensionConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"Unsupported block_extension_params: {unknown}. Use this repository's Block Extension keys.")
    enabled, block_cfg = resolve_block_extension_config(cfg)
    if block_cfg.extension_strategy not in {
        "interpolate",
        "duplicate",
        "interpolate_per_weight",
        "duplicate_per_weight",
        "per_weight",
    }:
        raise ValueError("Qwen Block Extension supports interpolate or duplicate per-weight initialization.")
    tasks, refs, weights = tuned_references(cfg)
    torch.manual_seed(int(cfg.get("seed", 0)))
    source, source_cfg, source_base = build_model(cfg, "source")
    target, _, target_base = build_model(cfg, "target")
    source_depth, target_depth = len(source.model.model.layers), len(target.model.model.layers)
    if enabled and source_depth > target_depth:
        raise ValueError("Materialized Block Extension is supported only in expansion.")
    extend = enabled and source_depth < target_depth
    if source_depth != target_depth and not extend and params.get("layer_matching") in (None, "identity"):
        raise ValueError(
            "Different decoder depths require a layer matching strategy."
        )
    prompts = cfg.get("calibration_prompts")
    if isinstance(prompts, str):
        prompts = load_json(prompts).get("prompts")
    calibration = resolve_calibration_texts(
        prompts=prompts,
        calibration_dataset=cfg.get("calibration_dataset", block_cfg.calibration_dataset or block_cfg.calibration_task),
        calibration_split=block_cfg.calibration_split,
        harness_tasks=harness_tasks(cfg),
        n_sequences=_calibration_budget(cfg, params, block_cfg, extend),
        seed=int(cfg.get("seed", 0)),
        include_target=bool(cfg.get("calibration_include_target", False)),
    )
    validation_count = cfg.get("harness_validation_count")
    if validation_count is not None and not cfg.get("harness_test_samples"):
        import random

        if not calibration.eval_samples:
            raise ValueError("An explicit IFEval split is required with external calibration data.")
        test = {}
        for task, indices in calibration.eval_samples.items():
            if not 0 < validation_count < len(indices):
                raise ValueError("IFEval validation size must leave at least one test document.")
            shuffled = list(indices)
            random.Random(int(cfg.get("seed", 0))).shuffle(shuffled)
            test[task] = sorted(shuffled[validation_count:])
        cfg = {**cfg, "harness_test_samples": test}
    samples = calibration.eval_samples or cfg.get("harness_samples")
    if calibration.eval_samples and cfg.get("harness_samples") not in (None, calibration.eval_samples):
        raise ValueError("harness_samples must agree with the calibration holdout.")
    if cfg.get("harness_test_samples") and calibration.eval_samples:
        for task, indices in cfg["harness_test_samples"].items():
            if not set(indices).issubset(calibration.eval_samples.get(task, [])):
                raise ValueError("harness_test_samples includes calibration documents.")
        samples = {
            task: [i for i in indices if i not in cfg["harness_test_samples"].get(task, [])]
            for task, indices in calibration.eval_samples.items()
        }
        if any(not indices for indices in samples.values()):
            raise ValueError("No search documents remain after selecting harness_test_samples.")
    elif cfg.get("harness_test_samples") and not samples:
        raise ValueError(
            "Independent final evaluation requires explicit disjoint harness_samples and harness_test_samples."
        )
    elif cfg.get("harness_test_samples") and samples:
        for task, indices in cfg["harness_test_samples"].items():
            if set(indices).intersection(samples.get(task, [])):
                raise ValueError("harness_samples and harness_test_samples must be disjoint.")
    harness._check_samples_conflict(cfg.get("harness_limit"), samples)
    baseline_results = {}
    baseline_samples = cfg.get("harness_test_samples") or samples
    if cfg.get("eval_baselines"):
        baseline_results = evaluate_baselines(
            cfg, source, source_cfg, source_base, target, tasks, refs, baseline_samples, run_logger
        )
    before = {}
    if cfg.get("eval_source_before_extension"):
        before["source_base_unextended"] = evaluate(cfg, source.model, source.tokenizer, samples)
        source.model.to("cpu")
    # Every stage must score the same held-out search slice.
    calibration.eval_samples = samples or {}

    def make_delta(candidate_params):
        validate_method_params(method, candidate_params)
        merged, details = transport_tasks(
            cfg=cfg,
            source=source,
            source_cfg=source_cfg,
            source_base=source_base,
            target=target,
            target_base=target_base,
            tasks=tasks,
            refs=refs,
            weights=weights,
            calibration=calibration,
            block_config=block_cfg,
            extend=extend,
            method_params=candidate_params,
            logger=run_logger,
            before_results=before,
        )
        if not cfg.get("eval_before_rebase_only") and not any(torch.count_nonzero(value) for value in merged.values()):
            raise RuntimeError(
                "Merged transported delta is identically zero; inspect the source checkpoint and transport statistics."
            )
        return merged, details


    summary = {
        "method": method_name,
        "method_sweep_name": cfg.get("method_sweep_name"),
        "method_sweep_params": cfg.get("method_sweep_params", {}),
        "backend": "lm_harness",
        "source_depth": source_depth,
        "target_depth": target_depth,
        "block_extension_enabled": extend,
        "block_extension_params": asdict(block_cfg),
        "calibration_provenance": calibration.provenance(),
        "source_model_revision": getattr(source.model.config, "_commit_hash", None),
        "target_model_revision": getattr(target.model.config, "_commit_hash", None),
        "harness_samples": samples,
        "harness_results_before_rebase": before,
        "harness_results_baselines": baseline_results,
        "source_tokenization": tokenization_stats(
            source.tokenizer, calibration.texts, int(cfg.get("calibration_max_length", 192))
        ),
        "target_tokenization": tokenization_stats(
            target.tokenizer, calibration.texts, int(cfg.get("calibration_max_length", 192))
        ),
    }
    if cfg.get("eval_baselines"):
        summary.update(harness_baseline_num_fewshot=0, harness_baseline_samples=baseline_samples)
        if run_logger is not None:
            run_logger.log_summary(summary)
    if cfg.get("eval_before_rebase_only"):
        _, details = make_delta(params)
        summary.update(stopped_after="before_rebase_eval", per_task=details)
    else:
        merged, details, search_summary = search(cfg, target, target_base, make_delta, params, samples, run_logger)
        delta_stats = _summarize_merged_delta(merged, target_base)
        report_merged_delta(delta_stats)
        summary.update(search_summary, delta_stats=delta_stats, per_task=details)
    if run_logger is not None:
        run_logger.log_summary(summary)
    return summary
