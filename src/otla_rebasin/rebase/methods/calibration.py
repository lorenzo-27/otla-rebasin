from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F


def center_activations(
    method: str, matching: str | None, *, is_qwen: bool, experiment: str | None, direction: str | None,
) -> bool:
    if is_qwen:
        return method == "bico" and matching in {"random", "nearest_depth", "kernel"}
    if matching in {"otla", "block_extension"}:
        return True
    if experiment != "table01":
        return False
    if matching == "random":
        return direction == "b_to_l" or (method == "bico" and direction in {"b_to_h", "l_to_b"})
    return method == "bico" and matching == "kernel" and direction == "b_to_h"


def remove_hooks(hooks: Iterable[Any]) -> None:
    for hook in hooks:
        hook.remove()


def extract_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise ValueError("Unsupported hook output type while collecting OTLA activations.")


def batch_primary_tensor(batch: Any) -> torch.Tensor:
    if torch.is_tensor(batch):
        return batch
    if isinstance(batch, Mapping):
        for key in ("input_ids", "pixel_values", "images", "image", "inputs", "x"):
            value = batch.get(key, None)
            if torch.is_tensor(value):
                return value
    if isinstance(batch, (tuple, list)) and batch:
        first = batch[0]
        if torch.is_tensor(first):
            return first
    raise TypeError("Unsupported batch format for OTLA calibration.")


def forward_tensor(model: torch.nn.Module, tensor: torch.Tensor) -> Any:
    if hasattr(model, "encode_image") and callable(model.encode_image):
        return model.encode_image(tensor)
    if hasattr(model, "visual") and callable(model.visual):
        return model.visual(tensor)
    return model(tensor)


def forward_calibration_batch(model: torch.nn.Module, batch: Any, device: str) -> Any:
    if isinstance(batch, Mapping) and torch.is_tensor(batch.get("input_ids")):
        model_inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels" and not key.startswith("_otla_") and torch.is_tensor(value)
        }
        if getattr(getattr(model, "config", None), "model_type", None) in {"qwen2", "qwen3"}:
            return model.model(**model_inputs, use_cache=False)
        return model(**model_inputs)
    return forward_tensor(model, batch_primary_tensor(batch).to(device))


def batch_attention_mask(batch: Any) -> torch.Tensor | None:
    if isinstance(batch, Mapping):
        value = batch.get("attention_mask")
        if torch.is_tensor(value):
            return value.detach().cpu().bool()
    return None


def token_valid_mask(mask: torch.Tensor | None, tokens: torch.Tensor) -> torch.Tensor:
    if mask is None or tokens.shape[1] == 1:
        return torch.ones(tokens.shape[:2], dtype=torch.bool)
    if mask.shape[0] != tokens.shape[0]:
        raise ValueError("Attention-mask batch size does not match OTLA activations")
    resized = mask.float().unsqueeze(1)
    if mask.shape[1] != tokens.shape[1]:
        resized = F.interpolate(resized, size=tokens.shape[1], mode="nearest")
    return resized.squeeze(1).bool()


def tokens_batch_first(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.dim() == 2:
        if tensor.shape[0] == batch_size:
            return tensor.unsqueeze(1)
        if tensor.shape[0] % batch_size == 0:
            return tensor.reshape(batch_size, -1, tensor.shape[-1])
    if tensor.dim() == 3:
        if tensor.shape[0] == batch_size:
            return tensor
        if tensor.shape[1] == batch_size:
            return tensor.transpose(0, 1)
        raise ValueError(f"Could not infer batch axis for 3D activation {tuple(tensor.shape)} and batch={batch_size}.")
    if tensor.dim() == 4:
        if tensor.shape[0] != batch_size:
            raise ValueError(f"Expected batch-first 4D activation, got {tuple(tensor.shape)} for batch={batch_size}.")
        return tensor.permute(0, 2, 3, 1).reshape(batch_size, -1, tensor.shape[1])
    raise ValueError(f"Unsupported activation shape for OTLA tokenization: {tuple(tensor.shape)}")


def align_sequence_length(source_tokens: torch.Tensor, target_length: int, mode: str) -> torch.Tensor:
    if source_tokens.dim() != 3:
        raise ValueError(f"Expected [batch, tokens, dim] activation shape, got {tuple(source_tokens.shape)}")

    batch_size, source_length, feat_dim = source_tokens.shape
    if source_length == target_length:
        return source_tokens

    mode_normalized = str(mode).strip().lower()
    if mode_normalized == "interpolate":
        return F.interpolate(
            source_tokens.transpose(1, 2), size=target_length, mode="linear", align_corners=False
        ).transpose(1, 2)
    if mode_normalized != "interpolate2d":
        raise ValueError(f"Unsupported sequence alignment mode: {mode}. Expected interpolate or interpolate2d.")

    source_has_cls = source_length > 1 and int(math.sqrt(source_length - 1)) ** 2 == (source_length - 1)
    target_has_cls = target_length > 1 and int(math.sqrt(target_length - 1)) ** 2 == (target_length - 1)
    if not (source_has_cls and target_has_cls):
        token_first = source_tokens.transpose(1, 2)
        resized = F.interpolate(token_first, size=target_length, mode="linear", align_corners=False)
        return resized.transpose(1, 2)

    source_cls = source_tokens[:, :1, :]
    source_patch = source_tokens[:, 1:, :]
    source_side = int(math.sqrt(source_patch.shape[1]))
    target_side = int(math.sqrt(target_length - 1))

    source_patch = source_patch.view(batch_size, source_side, source_side, feat_dim).permute(0, 3, 1, 2)
    resized_patch = F.interpolate(source_patch, size=(target_side, target_side), mode="bilinear", align_corners=False)
    resized_patch = resized_patch.permute(0, 2, 3, 1).reshape(batch_size, target_side * target_side, feat_dim)
    return torch.cat([source_cls, resized_patch], dim=1)


def flatten_aligned_tokens(
    source_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    mode: str,
    source_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    aligned_source = align_sequence_length(source_tokens, target_tokens.shape[1], mode)
    source_flat = aligned_source.reshape(-1, aligned_source.shape[-1])
    target_flat = target_tokens.reshape(-1, target_tokens.shape[-1])
    source_valid = token_valid_mask(source_mask, aligned_source)
    target_valid = token_valid_mask(target_mask, target_tokens)
    valid = (source_valid & target_valid).reshape(-1)
    return source_flat[valid], target_flat[valid]


def masked_mean_examples(tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Pool token activations into one masked mean row per example."""
    valid = token_valid_mask(mask, tokens).to(dtype=tokens.dtype).unsqueeze(-1)
    denominator = valid.sum(dim=1).clamp_min(1.0)
    return (tokens * valid).sum(dim=1) / denominator


def pool_masked_mean_examples(
    source_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    source_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_tokens.shape[0] != target_tokens.shape[0]:
        raise ValueError("Source and target calibration batches must contain the same number of examples.")
    return (
        masked_mean_examples(source_tokens, source_mask),
        masked_mean_examples(target_tokens, target_mask),
    )


def flatten_masked_tokens(tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    flat = tokens.reshape(-1, tokens.shape[-1])
    return flat[token_valid_mask(mask, tokens).reshape(-1)]
