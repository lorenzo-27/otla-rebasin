"""Dense Qwen checkpoints and PEFT adapter loading shared by language experiments.

Adapted from the language snapshot's io/text_checkpoints.py. Materialized
snapshots own their storage so restoring a CPU base cannot erase the update.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..models.text_lm import TextBuildConfig
from .ckpt import align_to_base_keys, load_ckpt, load_into_model
from .peft_helpers import is_peft_adapter_dir_ckpt


class HeadCheckpointError(ValueError):
    """Raised when a head-only checkpoint is used in a body-loading context."""


def _reject_head_payload(obj: dict[str, Any], ref: str) -> None:
    if isinstance(obj, dict):
        fmt = obj.get("format", "")
        if str(fmt).strip().lower() == "head":
            raise HeadCheckpointError(
                f"Checkpoint '{ref}' has format='head' and contains only head parameters. "
                "Use a dense causal-LM checkpoint or a PEFT adapter."
            )
        if "head" in obj and isinstance(obj["head"], dict):
            raise HeadCheckpointError(
                f"Checkpoint '{ref}' contains an embedded head payload (format='head'). "
                "This is an eval-only artifact and cannot be used as a body checkpoint."
            )


def resolve_checkpoint_reference(ckpt_ref: str) -> str:
    resolved_ref = str(ckpt_ref)
    p = Path(resolved_ref)
    if p.exists() and p.is_file():
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
            _reject_head_payload(obj, resolved_ref)
            if is_peft_adapter_dir_ckpt(obj):
                adapter_dir = str(obj["peft_adapter_dir"])
                print(f"Resolved PEFT adapter checkpoint metadata {resolved_ref} -> {adapter_dir}")
                return adapter_dir
        except HeadCheckpointError:
            raise
        except Exception:
            return resolved_ref
    return resolved_ref


def is_adapter_reference(ref: str) -> bool:
    p = Path(ref)
    if p.exists():
        if p.is_file():
            return False
        if p.is_dir():
            return (p / "adapter_config.json").exists()
    if "/" in ref and not ref.endswith((".pt", ".bin", ".safetensors", ".ckpt", ".pth")):
        return True
    return False


def _build_hf_model_for_materialization(*, build_cfg: TextBuildConfig):
    from transformers import AutoConfig, AutoModelForCausalLM

    from ..models.qwen import validate_qwen

    validate_qwen(
        AutoConfig.from_pretrained(build_cfg.model_name_or_path, trust_remote_code=build_cfg.trust_remote_code)
    )
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        build_cfg.model_name_or_path,
        trust_remote_code=build_cfg.trust_remote_code,
        torch_dtype=dtype_map.get(build_cfg.dtype),
    )
    return model.to(build_cfg.device)


def materialize_adapter_state_dict(
    *,
    adapter_ref: str,
    build_cfg: TextBuildConfig,
    model: Any | None = None,
) -> dict[str, torch.Tensor]:
    try:
        from peft import PeftModel
    except Exception as e:
        raise ImportError("Adapter materialization from HF requires `peft`.") from e

    owns_model = model is None
    if model is None:
        model = _build_hf_model_for_materialization(build_cfg=build_cfg)
    peft_model = PeftModel.from_pretrained(
        model,
        adapter_ref,
        is_trainable=False,
    )
    if not hasattr(peft_model, "merge_and_unload"):
        raise RuntimeError(f"PEFT model from '{adapter_ref}' does not support merge_and_unload().")
    merged = peft_model.merge_and_unload()
    sd = {k: v.detach().cpu().clone() for k, v in merged.state_dict().items() if torch.is_tensor(v)}

    if owns_model:
        del merged
        del peft_model
        del model
    if torch.cuda.is_available() and str(build_cfg.device).lower() != "cpu":
        torch.cuda.empty_cache()
    return sd


def _is_hf_dense_ref(ref: str) -> bool:
    """Check if a reference is a dense HuggingFace model (not a PEFT adapter)."""
    if ref.endswith((".pt", ".bin", ".safetensors", ".ckpt", ".pth")):
        return False
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(ref, trust_remote_code=False)
        model_type = getattr(config, "model_type", None)
        return model_type is not None
    except Exception:
        return False


def _load_dense_hf_state_dict(hf_ref: str, build_cfg: TextBuildConfig) -> dict[str, torch.Tensor]:
    from dataclasses import replace

    model = _build_hf_model_for_materialization(
        build_cfg=replace(build_cfg, model_name_or_path=hf_ref, device="cpu", dtype="fp32")
    )
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_aligned_tuned_from_ref(
    *,
    ckpt_ref: str,
    base_sd: dict[str, torch.Tensor],
    build_cfg: TextBuildConfig,
    model: Any,
) -> Mapping[str, torch.Tensor]:
    resolved_ref = resolve_checkpoint_reference(str(ckpt_ref))
    used_adapter = False

    # A local directory that isn't a raw checkpoint *file* can never be loaded
    # via torch.load (that's an IsADirectoryError waiting to happen). If it's
    # not a PEFT adapter dir either (is_adapter_reference already covers that,
    # plus HF-hub-id-shaped strings), it's presumably a plain dense HF model
    # dir -- let _is_hf_dense_ref below confirm and route it accordingly
    # instead of falling through to the raw-checkpoint-file branch.
    resolved_path = Path(resolved_ref)
    is_dense_local_dir = resolved_path.is_dir() and not is_adapter_reference(resolved_ref)

    if is_adapter_reference(resolved_ref) or is_dense_local_dir:
        if _is_hf_dense_ref(resolved_ref):
            print(f"Loading dense HF model ref: {resolved_ref}")
            sd = _load_dense_hf_state_dict(resolved_ref, build_cfg)
        else:
            print(f"Materializing HF/PEFT adapter into full checkpoint: {resolved_ref}")
            sd = materialize_adapter_state_dict(
                adapter_ref=resolved_ref,
                build_cfg=build_cfg,
                model=model,
            )
            used_adapter = True
    else:
        sd = load_ckpt(resolved_ref)

    try:
        aligned: Mapping[str, torch.Tensor] = align_to_base_keys(sd, base_sd)
        if not aligned:
            raise ValueError(
                f"No tensors from tuned checkpoint aligned to base keys: {resolved_ref}. "
                "Check checkpoint key prefixes and model compatibility."
            )
        print(f"Aligned tuned checkpoint {resolved_ref}: {len(aligned)} tensors")
        return aligned
    finally:
        del sd
        if used_adapter:
            miss, unexp = load_into_model(model, base_sd, strict=False)
            print(f"Restored base model after adapter materialization. missing={miss}, unexpected={unexp}")
