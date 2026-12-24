"""Runtime helpers for Qwen rebase, merge and evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from ...io.ckpt import load_ckpt, load_into_model
from ...io.text_checkpoints import load_aligned_tuned_from_ref
from ...task_vectors import apply_delta
from ...task_vectors import default_key_filter
from ...models.text_lm import TextBuildConfig, TextLM
from ...utils.helpers import parse_csv
from . import harness


def owned_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    # CPU/fp32 conversion alone aliases CPU model parameters.
    return {key: value.detach().float().cpu().clone() for key, value in model.state_dict().items()}


def build_config(cfg: dict[str, Any], role: str) -> TextBuildConfig:
    name = cfg.get(f"{role}_model_name_or_path", cfg.get("model_name_or_path"))
    if not name:
        raise ValueError(f"Missing {role}_model_name_or_path.")
    return TextBuildConfig(
        model_name_or_path=str(name),
        device="cpu",
        dtype=cfg.get("dtype"),
        model_arch=str(cfg.get("model_arch", "qwen")),
        model_kind=str(cfg.get("model_kind", "causal_lm")),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        use_fast_tokenizer=bool(cfg.get("use_fast_tokenizer", True)),
    )


def build_model(cfg: dict[str, Any], role: str) -> tuple[TextLM, TextBuildConfig, dict[str, torch.Tensor]]:
    build_cfg = build_config(cfg, role)
    llm = TextLM.build(build_cfg)
    override = cfg.get(f"{role}_base_ckpt", cfg.get("base_ckpt"))
    if override:
        load_into_model(llm.model, load_ckpt(str(override)), strict=True)
    return llm, build_cfg, owned_state(llm.model)


def tuned_references(cfg: dict[str, Any]) -> tuple[list[str], list[str], list[float]]:
    raw = cfg.get("tuned_bodies", cfg.get("tuned_ckpts"))
    if isinstance(raw, dict):
        pairs = [
            (str(task), str(ref))
            for task, refs in raw.items()
            for ref in (refs if isinstance(refs, (list, tuple)) else [refs])
        ]
    elif isinstance(raw, (list, tuple)):
        pairs = [(str(i), str(ref)) for i, ref in enumerate(raw)]
    else:
        raise ValueError("tuned_bodies must map task names to checkpoint refs, or be a list of refs.")
    if not pairs:
        raise ValueError("At least one tuned checkpoint is required.")
    tasks = [task if sum(t == task for t, _ in pairs) == 1 else f"{task}:{i}" for i, (task, _) in enumerate(pairs)]
    refs = [ref for _, ref in pairs]
    raw_weights = cfg.get("weights")
    weights = (
        [1.0] * len(refs)
        if raw_weights is None
        else [float(raw_weights)] * len(refs)
        if isinstance(raw_weights, (int, float))
        else [float(weight) for weight in raw_weights]
    )
    if len(weights) != len(refs) or not all(math.isfinite(weight) for weight in weights):
        raise ValueError("weights must contain one finite value per tuned checkpoint.")
    return tasks, refs, weights


def load_tuned(ref, base, build_cfg, model) -> dict[str, torch.Tensor]:
    aligned = load_aligned_tuned_from_ref(ckpt_ref=ref, base_sd=base, build_cfg=build_cfg, model=model)
    result = {key: value.clone() for key, value in base.items()}
    for key, value in aligned.items():
        if value.shape != base[key].shape:
            raise ValueError(
                f"Tuned checkpoint shape mismatch for {key}: {tuple(value.shape)} != {tuple(base[key].shape)}"
            )
        result[key] = value.detach().float().cpu().clone()
    return result


def task_delta(base, tuned):
    return {key: tuned[key] - value for key, value in base.items() if default_key_filter(key, value)}


def harness_tasks(cfg):
    tasks = cfg.get("harness_tasks", [])
    return parse_csv(tasks) if isinstance(tasks, str) else list(tasks)


def evaluate(cfg, model, tokenizer, samples=None):
    tasks = harness_tasks(cfg)
    if not tasks:
        return {}
    return harness.run(
        tasks=tasks,
        model=model,
        tokenizer=tokenizer,
        device=str(cfg.get("device", "cuda")),
        num_fewshot=cfg.get("harness_num_fewshot", 0),
        batch_size=cfg.get("harness_batch_size", "auto"),
        limit=cfg.get("harness_limit"),
        samples=samples or cfg.get("harness_samples"),
    )


def install_delta(model, base, delta, alpha):
    if not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite.")
    state = apply_delta(base, {key: value * float(alpha) for key, value in delta.items()})
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Merged model contains non-finite weights.")
    load_into_model(model, state, strict=True)


def save_merged(cfg, llm, base, delta, alpha):
    path = cfg.get("save_merged")
    if not path:
        return
    install_delta(llm.model, base, delta, alpha)
    destination = Path(str(path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix in {".pt", ".pth", ".bin"}:
        torch.save({"state_dict": owned_state(llm.model), "alpha": float(alpha)}, destination)
    else:
        llm.model.save_pretrained(destination)
        llm.tokenizer.save_pretrained(destination)


def reject_classification(cfg):
    retired = {
        "suite",
        "tasks",
        "task_heads",
        "num_labels",
        "head_key_pattern",
        "eval_mode",
        "task_mask_class",
        "depth_defaults",
        "depth_alignment",
        "ariadne_params",
    }
    present = sorted(retired.intersection(cfg))
    if present:
        raise ValueError(
            f"Unsupported language config fields: {present}. Use Qwen causal LM and the local block_extension/layer_matching settings."
        )
    if cfg.get("model_kind", "causal_lm") != "causal_lm" or cfg.get("model_arch", "qwen") not in {"qwen", "auto"}:
        raise ValueError("Language experiments support Qwen causal_lm only.")
