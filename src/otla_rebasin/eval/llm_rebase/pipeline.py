"""Per-task depth extension and shared Theseus/BiCo transport.

The source/FT pair lifecycle and corrected/uncorrected delta construction are
adapted from the language snapshot's llm_rebase/stages.py.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import torch

from ...data.llm_calibration import build_paired_text_calibration_loaders, build_text_calibration_loader
from ...io.ckpt import load_into_model
from ...models.grad_recipes import causal_lm_recipe
from ...models.qwen import transportable_keys
from ...rebase import get_method
from ...rebase.methods.layer_matching.resolver import is_otla_mode
from ...task_vectors import compose_weighted_deltas
from ..block_extension import run_block_extension_llm
from .common import evaluate, load_tuned, owned_state, task_delta
from .merge import norm_match_transported, resolve_delta_source, resolve_norm_match


@dataclass
class PreparedTaskDelta:
    delta: dict[str, torch.Tensor]
    source_base: dict[str, torch.Tensor]
    transport_keys: set[str]
    source_model: torch.nn.Module
    uncorrected_delta: dict[str, torch.Tensor]
    extension_layout: dict[str, Any]


def _prepare_resized_task_delta(
    *, source_base_model, source_ft_model, calibration_loader, target_layers_total, config, device
):
    uncorrected_delta = None
    if not config.skip_correction:
        reference_base, reference_ft = deepcopy(source_base_model), deepcopy(source_ft_model)
        run_block_extension_llm(
            source_base_model=reference_base,
            source_ft_model=reference_ft,
            calibration_loader=calibration_loader,
            target_layers_total=target_layers_total,
            config=replace(config, skip_correction=True),
            device=device,
        )
        uncorrected_delta = task_delta(owned_state(reference_base), owned_state(reference_ft))
        del reference_base, reference_ft
    layout = {}
    depth = run_block_extension_llm(
        source_base_model=source_base_model,
        source_ft_model=source_ft_model,
        calibration_loader=calibration_loader,
        target_layers_total=target_layers_total,
        config=config,
        device=device,
        layout_out=layout,
    )
    if depth != target_layers_total:
        raise RuntimeError(f"Block extension produced {depth} layers, expected {target_layers_total}.")
    base = owned_state(source_base_model)
    delta = task_delta(base, owned_state(source_ft_model))
    return PreparedTaskDelta(
        delta,
        base,
        transportable_keys(base),
        source_base_model,
        delta if uncorrected_delta is None else uncorrected_delta,
        layout,
    )


def transport_tasks(
    *,
    cfg,
    source,
    source_cfg,
    source_base,
    target,
    target_base,
    tasks,
    refs,
    weights,
    calibration,
    block_config,
    extend,
    method_params,
    logger=None,
    before_results=None,
):
    device = str(cfg.get("device", "cuda"))
    use_otla = is_otla_mode(str(method_params.get("layer_matching", "")))
    loader_options = dict(
        texts=calibration.texts,
        batch_size=int(cfg.get("calibration_batch_size", 4)),
        max_length=int(cfg.get("calibration_max_length", 192)),
    )
    if use_otla:
        source_loader, target_loader = build_paired_text_calibration_loaders(
            source_tokenizer=source.tokenizer,
            target_tokenizer=target.tokenizer,
            **loader_options,
        )
    else:
        source_loader = build_text_calibration_loader(tokenizer=source.tokenizer, **loader_options)
        target_loader = build_text_calibration_loader(tokenizer=target.tokenizer, **loader_options)
    deltas, records = [], {}
    method_name = cfg.get("method", "theseus")
    method = get_method(method_name)
    delta_source, norm_match = resolve_delta_source(cfg), resolve_norm_match(cfg)
    for task, ref in zip(tasks, refs, strict=True):
        prepared = None
        base_model = deepcopy(source.model)
        tuned_model = deepcopy(source.model)
        try:
            tuned = load_tuned(ref, source_base, source_cfg, tuned_model)
            load_into_model(tuned_model, tuned, strict=True)
            del tuned
            if extend:
                base_model.to(device)
                tuned_model.to(device)
                pre = _prepare_resized_task_delta(
                    source_base_model=base_model,
                    source_ft_model=tuned_model,
                    calibration_loader=source_loader,
                    target_layers_total=len(target.model.model.layers),
                    config=block_config,
                    device=device,
                )
                tuned_model.to("cpu")
            else:
                delta = task_delta(source_base, owned_state(tuned_model))
                pre = PreparedTaskDelta(delta, source_base, transportable_keys(source_base), base_model, delta, {})
            if cfg.get("eval_before_rebase") or cfg.get("eval_before_rebase_only"):
                if before_results is not None:
                    before_results[task] = evaluate(cfg, base_model, source.tokenizer, calibration.eval_samples)
            if cfg.get("eval_before_rebase_only"):
                records[task] = {"extension_layout": pre.extension_layout, "source_depth": len(base_model.model.layers)}
                continue
            selected = pre.uncorrected_delta if delta_source == "uncorrected" else pre.delta
            body = {key: value for key, value in selected.items() if key in pre.transport_keys}
            kwargs = dict(method_params)
            kwargs.setdefault("seq_align", "interpolate")
            kwargs.setdefault("seed", int(cfg.get("seed", 0)))
            if "n_batches" not in kwargs and "num_batches" not in kwargs:
                kwargs["num_batches"] = 2
            if method_name == "bico":
                kwargs.update(
                    source_recipe=causal_lm_recipe(device=device), target_recipe=causal_lm_recipe(device=device)
                )
            prepared = None
            if use_otla:
                prepared = method.prepare(
                    source_model=base_model,
                    target_model=target.model,
                    source_dataloader=source_loader,
                    target_dataloader=target_loader,
                    target_base=target_base,
                    delta=body,
                    device=device,
                    **kwargs,
                )
                missing_maps = [
                    f"{key}.weight"
                    for key in prepared["layer_matching"]
                    if f"{key}.weight" not in prepared["transforms_by_key"]
                ]
                if missing_maps:
                    raise ValueError(f"Qwen OTLA is missing projection transport maps: {missing_maps[:5]}")
            transported = method.transport(
                source_base=pre.source_base,
                target_base=target_base,
                delta=body,
                source_model=base_model,
                target_model=target.model,
                source_dataloader=source_loader,
                target_dataloader=target_loader,
                device=device,
                strict=False,
                prepared=prepared,
                **kwargs,
            )
            transported, norms = norm_match_transported(
                transported,
                corrected_delta=pre.delta,
                reference_delta=pre.uncorrected_delta,
                transport_keys=pre.transport_keys,
                norm_match=norm_match,
            )
            if use_otla:
                missing = [
                    f"{name}.weight" for name in prepared["layer_matching"] if f"{name}.weight" not in transported
                ]
                if missing:
                    raise ValueError(f"Qwen OTLA omitted target projections: {missing[:5]}")
            skipped = []
            for key, value in selected.items():
                if key in pre.transport_keys:
                    continue
                if key in target_base and target_base[key].shape == value.shape:
                    transported[key] = value
                else:
                    skipped.append(key)
            if not all(
                value.shape == target_base[key].shape and torch.isfinite(value).all()
                for key, value in transported.items()
            ):
                raise RuntimeError(f"Invalid transported delta for task {task}.")
            record = {
                "norms": norms,
                "transported_keys": len(transported),
                "skipped_passthrough": skipped,
                "extension_layout": pre.extension_layout,
                "source_depth": len(base_model.model.layers),
            }
            records[task] = record
            deltas.append(transported)
            if logger is not None:
                logger.log_event(
                    "task_transport", context={"task": task}, metrics={"transported_keys": len(transported)}
                )
        finally:
            base_model.to("cpu")
            tuned_model.to("cpu")
            target.model.to("cpu")
            # Free task-local models and all captures before creating the next pair.
            if "pre" in locals():
                del pre
            del prepared
            del base_model, tuned_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    merged = compose_weighted_deltas(deltas, weights) if deltas else {}
    return merged, records
