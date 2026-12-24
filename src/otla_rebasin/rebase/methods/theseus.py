from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import tee
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibration import batch_attention_mask, center_activations

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional dependency fallback
    tqdm = None

from ...models.patch_openclip_attention import merge_openclip_vit_attn, split_openclip_vit_attn
from ..base import TensorDict
from ..registry import register
from .depth_transport import depth_align_task_vector
from .layer_matching.baselines import build_linear_layer_matching
from .layer_matching.kernel import build_kernel_layer_matching
from .layer_matching.namespaces import matching_for_calibration
from .layer_matching.otla import build_otla_layer_matching
from .layer_matching.resolver import is_kernel_mode, is_otla_mode
from .layer_matching.types import LayerMatching
from .vision_otla import paired_support_loaders, partial_whitening_rotation, projection_rows

logger = logging.getLogger(__name__)

_VISUAL_PREFIX = "visual."
_ZERO_KEYS = {"class_embedding", "positional_embedding", "conv1.weight"}
_FUSED_IN_PROJ_WEIGHT = ".attn.in_proj_weight"
_FUSED_IN_PROJ_BIAS = ".attn.in_proj_bias"
_Q_PROJ_WEIGHT = ".attn.q_proj.weight"
_K_PROJ_WEIGHT = ".attn.k_proj.weight"
_V_PROJ_WEIGHT = ".attn.v_proj.weight"
_Q_PROJ_BIAS = ".attn.q_proj.bias"
_K_PROJ_BIAS = ".attn.k_proj.bias"
_V_PROJ_BIAS = ".attn.v_proj.bias"


def _resolve_device(device: str | torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _extract_model_inputs(batch: Any) -> torch.Tensor:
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
    raise TypeError("Unsupported batch format for Theseus calibration.")


def _extract_output_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if torch.is_tensor(first):
            return first
    raise TypeError("Unsupported module output while collecting Theseus activations.")


def _encode_image(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "encode_image") and callable(model.encode_image):
        return model.encode_image(images)
    if hasattr(model, "visual") and callable(model.visual):
        return model.visual(images)
    return model(images)


def _forward_calibration_batch(model: torch.nn.Module, batch: Any, device: torch.device) -> Any:
    if isinstance(batch, Mapping) and torch.is_tensor(batch.get("input_ids")):
        model_inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels" and not key.startswith("_otla_") and torch.is_tensor(value)
        }
        return model.model(**model_inputs, use_cache=False) if _is_qwen(model) else model(**model_inputs)
    return _encode_image(model, _extract_model_inputs(batch).to(device))


def _attention_mask(batch: Any) -> torch.Tensor | None:
    if isinstance(batch, Mapping):
        value = batch.get("attention_mask")
        if torch.is_tensor(value):
            return value.detach().cpu().bool()
    return None


def _visual_module(model: torch.nn.Module) -> torch.nn.Module:
    return model.visual if hasattr(model, "visual") else model


def _is_qwen(model: torch.nn.Module) -> bool:
    return getattr(getattr(model, "config", None), "model_type", None) in {"qwen2", "qwen3"}


def _calibration_modules(model: torch.nn.Module):
    if _is_qwen(model):
        from ...models.qwen import transportable_keys
        allowed = {key.rsplit(".", 1)[0] for key in transportable_keys(model.state_dict())}
        return [(name, module) for name, module in model.named_modules() if name in allowed]
    return model.named_modules()


def _validate_text_matching(source_model, target_model, layer_matching):
    if _is_qwen(source_model) or _is_qwen(target_model):
        if not (_is_qwen(source_model) and _is_qwen(target_model)):
            raise ValueError("Qwen transport requires a Qwen source and target.")


def _validate_qwen_otla_maps(
    source_model, matching_mode, matching, transforms, aligned_delta,
):
    if not _is_qwen(source_model) or not is_otla_mode(matching_mode):
        return
    missing = []
    for name in matching:
        key = f"{name}.weight"
        if key not in aligned_delta:
            continue
        transform = transforms.get(key)
        has_maps = transform is not None and (
            (transform.t_in is not None and transform.t_out is not None)
            or (transform.cross_in is not None and transform.cross_out is not None
                and transform.target_in_gram is not None and transform.target_out_gram is not None)
        )
        if not has_maps:
            missing.append(key)
    if missing:
        raise ValueError(f"Qwen OTLA is missing projection transport maps: {missing[:5]}")


def _has_fused_mha(visual: torch.nn.Module) -> bool:
    transformer = getattr(visual, "transformer", None)
    resblocks = getattr(transformer, "resblocks", None)
    if resblocks is None:
        return False
    for block in resblocks:
        if isinstance(getattr(block, "attn", None), nn.MultiheadAttention):
            return True
    return False


def _split_fused_qkv_if_needed(model: torch.nn.Module) -> int:
    visual = _visual_module(model)
    if not _has_fused_mha(visual):
        return 0

    ref_param = next(visual.parameters(), None)
    ref_device = ref_param.device if ref_param is not None else torch.device("cpu")
    ref_dtype = ref_param.dtype if ref_param is not None else None

    n_patched = int(
        split_openclip_vit_attn(
            visual,
            proj_dropout=0.0,
        )
    )

    if n_patched > 0:
        if ref_dtype is None:
            visual.to(device=ref_device)
        else:
            visual.to(device=ref_device, dtype=ref_dtype)

    return n_patched


def _visual_state_dict(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    visual = {key[len(_VISUAL_PREFIX) :]: value for key, value in sd.items() if key.startswith(_VISUAL_PREFIX)}
    return visual if visual else dict(sd)


def _visual_delta_keys(delta: Mapping[str, torch.Tensor]) -> dict[str, str]:
    visual = {key[len(_VISUAL_PREFIX) :]: key for key in delta if key.startswith(_VISUAL_PREFIX)}
    if visual:
        return visual
    return {key: key for key in delta}


def _split_fused_qkv_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith(_FUSED_IN_PROJ_WEIGHT) and value.ndim == 2 and value.shape[0] % 3 == 0:
            base = key[: -len(_FUSED_IN_PROJ_WEIGHT)]
            c = value.shape[0] // 3
            out[f"{base}{_Q_PROJ_WEIGHT}"] = value[:c, :]
            out[f"{base}{_K_PROJ_WEIGHT}"] = value[c : 2 * c, :]
            out[f"{base}{_V_PROJ_WEIGHT}"] = value[2 * c :, :]
            continue

        if key.endswith(_FUSED_IN_PROJ_BIAS) and value.ndim == 1 and value.shape[0] % 3 == 0:
            base = key[: -len(_FUSED_IN_PROJ_BIAS)]
            c = value.shape[0] // 3
            out[f"{base}{_Q_PROJ_BIAS}"] = value[:c]
            out[f"{base}{_K_PROJ_BIAS}"] = value[c : 2 * c]
            out[f"{base}{_V_PROJ_BIAS}"] = value[2 * c :]
            continue

        out[key] = value
    return out


def _merge_split_qkv_state(
    state: Mapping[str, torch.Tensor],
    *,
    reference: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = dict(state)

    def _merge_triplet(q_suffix: str, k_suffix: str, v_suffix: str, fused_suffix: str) -> None:
        prefixes: set[str] = set()
        for k in tuple(out.keys()):
            if k.endswith(q_suffix):
                prefixes.add(k[: -len(q_suffix)])
            elif k.endswith(k_suffix):
                prefixes.add(k[: -len(k_suffix)])
            elif k.endswith(v_suffix):
                prefixes.add(k[: -len(v_suffix)])

        for p in prefixes:
            qk = f"{p}{q_suffix}"
            kk = f"{p}{k_suffix}"
            vk = f"{p}{v_suffix}"
            fused = f"{p}{fused_suffix}"
            if qk not in out or kk not in out or vk not in out:
                continue
            if reference is not None and fused not in reference:
                continue

            merged = torch.cat([out[qk], out[kk], out[vk]], dim=0)
            out[fused] = merged
            del out[qk]
            del out[kk]
            del out[vk]

    _merge_triplet(_Q_PROJ_WEIGHT, _K_PROJ_WEIGHT, _V_PROJ_WEIGHT, _FUSED_IN_PROJ_WEIGHT)
    _merge_triplet(_Q_PROJ_BIAS, _K_PROJ_BIAS, _V_PROJ_BIAS, _FUSED_IN_PROJ_BIAS)
    return out


def _is_square(n: int) -> bool:
    if n <= 0:
        return False
    r = int(n**0.5)
    return r * r == n


def _standardize_tokens(x: torch.Tensor, *, batch_size: int) -> torch.Tensor:
    if x.ndim == 1:
        return x.view(1, 1, -1)
    if x.ndim == 2:
        if x.shape[0] != batch_size and x.shape[0] % batch_size == 0:
            return x.reshape(batch_size, -1, x.shape[-1])
        return x.unsqueeze(1)
    if x.ndim == 3:
        if x.shape[0] == batch_size:
            return x
        if x.shape[1] == batch_size:
            return x.transpose(0, 1)
        return x
    if x.ndim == 4:
        return x
    return x.reshape(batch_size, -1, x.shape[-1])


def _to_tokens(x: torch.Tensor, *, batch_size: int) -> torch.Tensor:
    x = _standardize_tokens(x, batch_size=batch_size)
    if x.ndim == 4:
        return x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])
    if x.ndim == 3:
        return x
    return x.reshape(batch_size, -1, x.shape[-1])


def _interp_linear_tokens(tokens: torch.Tensor, target_tokens: int) -> torch.Tensor:
    if tokens.shape[1] == target_tokens:
        return tokens
    tokens_t = tokens.transpose(1, 2)
    tokens_t = F.interpolate(tokens_t, size=target_tokens, mode="linear", align_corners=False)
    return tokens_t.transpose(1, 2)


def _interp_2d_tokens(tokens: torch.Tensor, target_tokens: int) -> torch.Tensor:
    if tokens.shape[1] == target_tokens:
        return tokens

    has_cls = _is_square(tokens.shape[1] - 1) and _is_square(target_tokens - 1)
    cls_token: torch.Tensor | None = None
    patch_tokens = tokens
    target_patch_tokens = target_tokens

    if has_cls:
        cls_token = tokens[:, :1, :]
        patch_tokens = tokens[:, 1:, :]
        target_patch_tokens = target_tokens - 1

    if not _is_square(patch_tokens.shape[1]) or not _is_square(target_patch_tokens):
        resized = _interp_linear_tokens(patch_tokens, target_patch_tokens)
        return torch.cat([cls_token, resized], dim=1) if cls_token is not None else resized

    src_side = int(patch_tokens.shape[1] ** 0.5)
    tgt_side = int(target_patch_tokens**0.5)
    x = patch_tokens.reshape(tokens.shape[0], src_side, src_side, patch_tokens.shape[-1]).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(tgt_side, tgt_side), mode="bilinear", align_corners=False)
    resized = x.permute(0, 2, 3, 1).reshape(tokens.shape[0], tgt_side * tgt_side, patch_tokens.shape[-1])
    return torch.cat([cls_token, resized], dim=1) if cls_token is not None else resized


def _align_features(
    source_feat: torch.Tensor,
    target_feat: torch.Tensor,
    *,
    mode: str,
    source_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    def activation_layout(feat: torch.Tensor, mask: torch.Tensor | None) -> tuple[int, bool]:
        if mask is None:
            return int(feat.shape[0]), False
        mask_batch_size = int(mask.shape[0])
        if feat.ndim == 2 and feat.shape[0] % mask_batch_size == 0:
            return mask_batch_size, True
        if feat.ndim >= 3 and (feat.shape[0] == mask_batch_size or feat.shape[1] == mask_batch_size):
            return mask_batch_size, True
        return int(feat.shape[0]), False

    source_batch_size, source_is_batched = activation_layout(source_feat, source_mask)
    target_batch_size, target_is_batched = activation_layout(target_feat, target_mask)
    if source_batch_size != target_batch_size:
        raise ValueError(
            f"Theseus calibration expects aligned batch sizes. Got {source_batch_size} and {target_batch_size}."
        )

    source_tokens = _to_tokens(source_feat, batch_size=source_batch_size)
    target_tokens = _to_tokens(target_feat, batch_size=target_batch_size)
    if not source_is_batched:
        source_mask = None
    if not target_is_batched:
        target_mask = None

    def token_mask(mask: torch.Tensor | None, tokens: torch.Tensor) -> torch.Tensor:
        if mask is None or tokens.shape[1] == 1:
            return torch.ones(tokens.shape[:2], dtype=torch.bool)
        if mask.shape[0] != tokens.shape[0]:
            raise ValueError("Attention-mask batch size does not match activations")
        resized = mask.float().unsqueeze(1)
        if mask.shape[1] != tokens.shape[1]:
            resized = F.interpolate(resized, size=tokens.shape[1], mode="nearest")
        return resized.squeeze(1).bool()

    source_valid = token_mask(source_mask, source_tokens)
    target_valid = token_mask(target_mask, target_tokens)

    if mode == "cls":
        source_indices = source_valid.long().argmax(dim=1)
        target_indices = target_valid.long().argmax(dim=1)
        source_tokens = source_tokens[torch.arange(source_batch_size), source_indices].unsqueeze(1)
        target_tokens = target_tokens[torch.arange(target_batch_size), target_indices].unsqueeze(1)
        source_valid = source_valid.any(dim=1, keepdim=True)
        target_valid = target_valid.any(dim=1, keepdim=True)
    elif mode == "mean":
        source_weights = source_valid.unsqueeze(-1).to(source_tokens.dtype)
        target_weights = target_valid.unsqueeze(-1).to(target_tokens.dtype)
        source_tokens = (source_tokens * source_weights).sum(dim=1, keepdim=True) / source_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        target_tokens = (target_tokens * target_weights).sum(dim=1, keepdim=True) / target_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        source_valid = source_valid.any(dim=1, keepdim=True)
        target_valid = target_valid.any(dim=1, keepdim=True)
    elif mode in {"interpolate2d", "interpolate_2d"}:
        source_tokens = _interp_2d_tokens(source_tokens, int(target_tokens.shape[1]))
        source_valid = token_mask(source_valid, source_tokens)
    elif mode == "interpolate":
        source_tokens = _interp_linear_tokens(source_tokens, int(target_tokens.shape[1]))
        source_valid = token_mask(source_valid, source_tokens)

    valid = (source_valid & target_valid).reshape(-1)
    if not valid.any():
        raise ValueError("Calibration batch has no aligned content rows after masking padding.")
    source_rows = source_tokens.reshape(-1, source_tokens.shape[-1])
    target_rows = target_tokens.reshape(-1, target_tokens.shape[-1])
    return source_rows[valid], target_rows[valid]


class ActivationStore:
    """Streaming activation statistics with optional Gram and raw storage."""

    def __init__(
        self, *, store_raw: bool = False, store_a_gram: bool = False,
        store_b_gram: bool = False, dtype: torch.dtype = torch.float64,
    ) -> None:
        self.dtype = dtype
        self.store_raw = bool(store_raw)
        self.store_a_gram = bool(store_a_gram)
        self.store_b_gram = bool(store_b_gram)

        self.at_b: torch.Tensor | None = None
        self.at_a: torch.Tensor | None = None
        self.bt_b: torch.Tensor | None = None
        self.sum_a: torch.Tensor | None = None
        self.sum_b: torch.Tensor | None = None
        self.n_samples = 0

        self.h_a_list: list[torch.Tensor] = []
        self.h_b_list: list[torch.Tensor] = []

    def update(self, batch_a: torch.Tensor, batch_b: torch.Tensor) -> None:
        a = batch_a.detach().cpu().to(self.dtype)
        b = batch_b.detach().cpu().to(self.dtype)

        if self.store_raw:
            self.h_a_list.append(a.float())
            self.h_b_list.append(b.float())

        if self.at_b is None:
            self.at_b = a.T @ b
            self.sum_a = a.sum(dim=0)
            self.sum_b = b.sum(dim=0)
            if self.store_a_gram:
                self.at_a = a.T @ a
            if self.store_b_gram:
                self.bt_b = b.T @ b
        else:
            self.at_b += a.T @ b
            self.sum_a += a.sum(dim=0)
            self.sum_b += b.sum(dim=0)
            if self.store_a_gram and self.at_a is not None:
                self.at_a += a.T @ a
            if self.store_b_gram and self.bt_b is not None:
                self.bt_b += b.T @ b

        self.n_samples += int(a.shape[0])

    def rows(self, *, center: bool = False) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.store_raw or not self.h_a_list:
            return None, None
        source = torch.cat(self.h_a_list, dim=0)
        target = torch.cat(self.h_b_list, dim=0)
        if center:
            source = source - source.mean(dim=0, keepdim=True)
            target = target - target.mean(dim=0, keepdim=True)
        return source, target

    def get_covariance(self, *, center: bool = False, epsilon: float = 0.0) -> torch.Tensor | None:
        if self.at_b is None:
            return None
        cov = self.at_b.clone()
        if center:
            assert self.sum_a is not None and self.sum_b is not None
            mu_a = self.sum_a / self.n_samples
            mu_b = self.sum_b / self.n_samples
            cov = cov - self.n_samples * torch.outer(mu_a, mu_b)
        if epsilon > 0 and cov.shape[0] == cov.shape[1]:
            cov = cov + epsilon * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
        return cov

    def get_a_gram(self, *, center: bool = False, epsilon: float = 0.0) -> torch.Tensor | None:
        if self.at_a is None:
            return None
        gram = self.at_a.clone()
        if center:
            assert self.sum_a is not None
            mu_a = self.sum_a / self.n_samples
            gram = gram - self.n_samples * torch.outer(mu_a, mu_a)
        if epsilon > 0 and gram.shape[0] == gram.shape[1]:
            gram = gram + epsilon * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        return gram

    def get_b_gram(self, *, center: bool = False, epsilon: float = 0.0) -> torch.Tensor | None:
        if self.bt_b is None:
            return None
        gram = self.bt_b.clone()
        if center:
            assert self.sum_b is not None
            mu_b = self.sum_b / self.n_samples
            gram = gram - self.n_samples * torch.outer(mu_b, mu_b)
        if epsilon > 0 and gram.shape[0] == gram.shape[1]:
            gram = gram + epsilon * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        return gram


class _ActivationHook:
    def __init__(self, model: torch.nn.Module):
        self.model = _visual_module(model)
        self.inputs: dict[str, torch.Tensor] = {}
        self.outputs: dict[str, torch.Tensor] = {}
        self.handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        if not _is_qwen(self.model):
            self.handles.append(self.model.register_forward_hook(self._make_hook("")))
        for name, module in _calibration_modules(self.model):
            if name == "":
                continue
            if list(module.parameters(recurse=False)):
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook_fn(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            inp = inputs[0] if isinstance(inputs, (tuple, list)) and inputs else inputs
            # Inputs to embeddings are integer token IDs, not activation vectors.
            # Treating a [batch, sequence] ID tensor as a 2-D activation makes the
            # sequence length look like the feature width, which can vary between
            # text batches and corrupt the streaming covariance shape.
            if torch.is_tensor(inp) and torch.is_floating_point(inp):
                self.inputs[name] = inp.detach().cpu()
            try:
                out = _extract_output_tensor(output)
            except TypeError:
                out = None
            if out is not None and torch.is_tensor(out) and torch.is_floating_point(out):
                self.outputs[name] = out.detach().cpu()

        return hook_fn

    def clear(self) -> None:
        self.inputs.clear()
        self.outputs.clear()

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def _matched_activation_tensors(
    source_tensors: Mapping[str, torch.Tensor],
    target_tensors: Mapping[str, torch.Tensor],
    layer_matching: LayerMatching | None,
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    """Yield source/target activations in the target layer namespace."""
    for target_name, target_tensor in target_tensors.items():
        source_entries = None if layer_matching is None else layer_matching.get(target_name)
        if source_entries:
            weighted_sources: list[tuple[torch.Tensor, float]] = []
            for source_name, weight in source_entries:
                source_tensor = source_tensors.get(source_name)
                if source_tensor is None:
                    weighted_sources = []
                    break
                weighted_sources.append((source_tensor, float(weight)))
            if weighted_sources:
                source_tensor = torch.zeros_like(weighted_sources[0][0], dtype=torch.float32)
                for part, weight in weighted_sources:
                    if part.shape != weighted_sources[0][0].shape:
                        raise ValueError(
                            "Theseus layer matching requires matched source activations with equal shapes. "
                            f"Target layer: {target_name}."
                        )
                    source_tensor.add_(part.float(), alpha=weight)
                yield target_name, source_tensor, target_tensor
            continue

        source_tensor = source_tensors.get(target_name)
        if source_tensor is not None:
            yield target_name, source_tensor, target_tensor


@torch.no_grad()
def collect_activations(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_dataloader: Iterable[Any],
    target_dataloader: Iterable[Any],
    *,
    device: str | torch.device,
    seq_align: str,
    n_batches: int | None,
    seed: int = 0,
    batch_size: int | None = None,
    store_raw: bool = False,
    store_a_gram: bool = False,
    store_b_gram: bool = False,
    layer_matching: LayerMatching | None = None,
    partial_whitening: bool = False,
) -> dict[str, ActivationStore]:
    registry: dict[str, ActivationStore] = {}
    dev = _resolve_device(device)
    # OTLA releases calibration models back to CPU after building its layer
    # assignment. Theseus owns the following statistics pass, so restore both
    # models to the requested device before moving batches there.
    source_model.to(dev)
    target_model.to(dev)
    source_hook = _ActivationHook(source_model)
    target_hook = _ActivationHook(target_model)

    try:
        iterator = None if partial_whitening else _iter_random_dataset_batches(
            source_dataloader,
            target_dataloader,
            n_batches=n_batches,
            seed=seed,
            batch_size=batch_size,
        )
        if iterator is None:
            iterator = zip(source_dataloader, target_dataloader, strict=True)

        for idx, (source_batch, target_batch) in enumerate(iterator):
            if n_batches is not None and idx >= n_batches:
                break

            source_imgs = _extract_model_inputs(source_batch).to(dev)
            target_imgs = _extract_model_inputs(target_batch).to(dev)
            if source_imgs.shape[0] != target_imgs.shape[0]:
                raise ValueError(
                    "Theseus calibration expects aligned batch sizes. "
                    f"Got {source_imgs.shape[0]} and {target_imgs.shape[0]}."
                )

            source_mask = batch_attention_mask(source_batch)
            target_mask = batch_attention_mask(target_batch)
            _forward_calibration_batch(source_model, source_batch, dev)
            _forward_calibration_batch(target_model, target_batch, dev)

            for side, source, target in (
                ("in", source_hook.inputs, target_hook.inputs),
                ("out", source_hook.outputs, target_hook.outputs),
            ):
                if partial_whitening:
                    for key, x, y in projection_rows(layer_matching, source, target, source_imgs.shape[0], seq_align):
                        registry.setdefault(
                            f"{key}.{side}",
                            ActivationStore(store_a_gram=True, store_b_gram=True, dtype=torch.float32),
                        ).update(x, y)
                    continue

                for key, x, y in _matched_activation_tensors(source, target, layer_matching):
                    rows = _align_features(x, y, mode=seq_align, source_mask=source_mask, target_mask=target_mask)
                    registry.setdefault(
                        f"{key}.{side}",
                        ActivationStore(store_raw=store_raw, store_a_gram=store_a_gram, store_b_gram=store_b_gram),
                    ).update(*rows)

            source_hook.clear()
            target_hook.clear()
    finally:
        source_hook.remove()
        target_hook.remove()

    return registry


def _compute_procrustes_map(source_rows: torch.Tensor, target_rows: torch.Tensor, *, center: bool) -> torch.Tensor:
    if center:
        source_rows = source_rows - source_rows.mean(dim=0, keepdim=True)
        target_rows = target_rows - target_rows.mean(dim=0, keepdim=True)
    cov = source_rows.double().T @ target_rows.double()
    u, _, v_h = torch.linalg.svd(cov, full_matrices=False)
    return (u @ v_h).float()


def _compute_procrustes_map_from_cov(cov: torch.Tensor) -> torch.Tensor:
    u, _, v_h = torch.linalg.svd(cov.double(), full_matrices=False)
    return (u @ v_h).float()


def _transport_weight(delta_weight: torch.Tensor, t_in: torch.Tensor, t_out: torch.Tensor, *, key: str) -> torch.Tensor:
    if key == "proj":
        return (t_out.T @ delta_weight.T @ t_in).T
    return t_out.T @ delta_weight @ t_in


def _transport_bias(delta_vec: torch.Tensor, t_out: torch.Tensor) -> torch.Tensor:
    return delta_vec @ t_out


def _closed_form_transport_weight(
    delta_weight: torch.Tensor,
    cross_in: torch.Tensor,
    cross_out: torch.Tensor,
    target_in_gram: torch.Tensor,
    target_out_gram: torch.Tensor,
    *,
    key: str,
) -> torch.Tensor:
    source_weight = delta_weight.T if key == "proj" else delta_weight
    rhs = cross_in.float().T @ source_weight.float().T @ cross_out.float()
    left_solution = torch.linalg.lstsq(target_in_gram.float(), rhs).solution
    transported_t = torch.linalg.lstsq(target_out_gram.float().T, left_solution.T).solution.T
    transported = transported_t.T
    return transported.T if key == "proj" else transported


def _closed_form_transport_bias(
    delta_vec: torch.Tensor,
    cross_out: torch.Tensor,
    target_out_gram: torch.Tensor,
) -> torch.Tensor:
    rhs = delta_vec.float() @ cross_out.float()
    return torch.linalg.lstsq(target_out_gram.float().T, rhs.unsqueeze(1)).solution.squeeze(1)


def _param_to_module(visual_model: torch.nn.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for module_name, module in visual_model.named_modules():
        for param_name, _ in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            out[full_name] = module_name
    return out


def _iter_with_progress(iterable: Any, *, total: int, desc: str, enabled: bool) -> Any:
    if not enabled or tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, leave=False)


def _iter_random_dataset_batches(
    source_dataloader: Iterable[Any],
    target_dataloader: Iterable[Any],
    *,
    n_batches: int | None,
    seed: int,
    batch_size: int | None,
) -> Iterable[tuple[Any, Any]] | None:
    source_dataset = getattr(source_dataloader, "dataset", None)
    target_dataset = getattr(target_dataloader, "dataset", None)
    if source_dataset is None or target_dataset is None:
        return None

    try:
        n_source = int(len(source_dataset))
        n_target = int(len(target_dataset))
    except Exception:
        return None

    n_samples = min(n_source, n_target)
    if n_samples <= 0:
        return iter(())

    if batch_size is None:
        source_bs = getattr(source_dataloader, "batch_size", None)
        target_bs = getattr(target_dataloader, "batch_size", None)
        if source_bs is None or target_bs is None:
            return None
        batch_size = min(int(source_bs), int(target_bs))
    else:
        batch_size = int(batch_size)

    if batch_size <= 0:
        return None

    source_collate = getattr(source_dataloader, "collate_fn", None)
    target_collate = getattr(target_dataloader, "collate_fn", None)
    if not callable(source_collate) or not callable(target_collate):
        return None

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    perm = torch.randperm(n_samples, generator=generator)

    if n_batches is not None:
        max_items = min(n_samples, int(n_batches) * batch_size)
        perm = perm[:max_items]

    def _iterator() -> Iterable[tuple[Any, Any]]:
        for start in range(0, int(perm.numel()), batch_size):
            indices = perm[start : start + batch_size].tolist()
            source_items = [source_dataset[i] for i in indices]
            target_items = [target_dataset[i] for i in indices]
            yield source_collate(source_items), target_collate(target_items)

    return _iterator()


@dataclass(frozen=True)
class _LayerTransform:
    kind: str
    t_in: torch.Tensor | None = None
    t_out: torch.Tensor | None = None
    cross_in: torch.Tensor | None = None
    cross_out: torch.Tensor | None = None
    target_in_gram: torch.Tensor | None = None
    target_out_gram: torch.Tensor | None = None


def _paired_matching_loaders(source_dataloader, target_dataloader, *, n_batches, seed, batch_size):
    pairs = _iter_random_dataset_batches(
        source_dataloader, target_dataloader, n_batches=n_batches, seed=seed, batch_size=batch_size,
    )
    if pairs is None:
        return source_dataloader, target_dataloader
    sources, targets = tee(pairs)
    return (source for source, _ in sources), (target for _, target in targets)

def _precompute_transforms(
    *,
    target_model: torch.nn.Module,
    target_visual_base: Mapping[str, torch.Tensor],
    visual_delta: Mapping[str, torch.Tensor],
    activation_registry: dict[str, ActivationStore],
    center_acts: bool,
    transport_update_method: str,
    show_progress: bool,
    method_name: str,
    projection_in_key: str = "ln_post.out",
    release_activation_stats: bool = False,
) -> dict[str, _LayerTransform]:
    """Fit maps, optionally consuming statistics after their last parameter use."""
    transforms_by_key: dict[str, _LayerTransform] = {}
    t_out_cache: dict[str, torch.Tensor] = {}
    closed_form_out_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    visual_model = _visual_module(target_model)
    param_to_module = _param_to_module(visual_model)

    def activation_keys(key):
        if key == "proj":
            return projection_in_key, ".out"
        module_name = param_to_module.get(key, key.rsplit(".", 1)[0] if "." in key else "")
        return f"{module_name}.in", f"{module_name}.out"

    def required_stats(key, delta_source):
        if key not in target_visual_base or key in _ZERO_KEYS:
            return ()
        in_key, out_key = activation_keys(key)
        if delta_source.ndim == 2:
            return in_key, out_key
        if delta_source.ndim == 1:
            return (out_key,)
        return ()

    items = _iter_with_progress(
        visual_delta.items(),
        total=len(visual_delta),
        desc=f"{method_name}.prepare: compute transforms",
        enabled=show_progress,
    )

    def consuming_items():
        if not release_activation_stats:
            yield from items
            return
        remaining = Counter(
            name for key, value in visual_delta.items() for name in required_stats(key, value)
        )
        for name in list(activation_registry):
            if not remaining[name]:
                del activation_registry[name]
        for key, value in items:
            yield key, value
            # Weight/bias maps and the final projection can share a signal.
            # Release it only after every dependent parameter has been solved.
            for name in required_stats(key, value):
                remaining[name] -= 1
                if not remaining[name]:
                    activation_registry.pop(name, None)

    for key, delta_source in consuming_items():
        if key not in target_visual_base:
            print(f"Theseus align: skipping task vector key:{key} as it is not in target visual base.")
            continue

        if key in _ZERO_KEYS:
            transforms_by_key[key] = _LayerTransform(kind="zero")
            continue

        in_key, out_key = activation_keys(key)

        if delta_source.ndim == 2:
            in_store = activation_registry.get(in_key)
            out_store = activation_registry.get(out_key)
            if in_store is not None and out_store is not None:
                if transport_update_method == "closed_form":
                    cross_in = in_store.get_covariance(center=False)
                    cross_out = out_store.get_covariance(center=False)
                    target_in_gram = in_store.get_b_gram(center=False)
                    target_out_gram = out_store.get_b_gram(center=False)
                    if (
                        cross_in is not None
                        and cross_out is not None
                        and target_in_gram is not None
                        and target_out_gram is not None
                    ):
                        transforms_by_key[key] = _LayerTransform(
                            kind="weight",
                            cross_in=cross_in,
                            cross_out=cross_out,
                            target_in_gram=target_in_gram,
                            target_out_gram=target_out_gram,
                        )
                        continue
                else:
                    cov_in = in_store.get_covariance(center=center_acts)
                    cov_out = out_store.get_covariance(center=center_acts)
                    if cov_in is not None and cov_out is not None:
                        transforms_by_key[key] = _LayerTransform(
                            kind="weight",
                            t_in=_compute_procrustes_map_from_cov(cov_in),
                            t_out=_compute_procrustes_map_from_cov(cov_out),
                        )
                        continue
            transforms_by_key[key] = _LayerTransform(kind="weight")
            continue

        if delta_source.ndim == 1:
            if key.endswith(".bias"):
                weight_key = f"{key[: -len('.bias')]}.weight"
                weight_transform = transforms_by_key.get(weight_key)
                if weight_transform is not None:
                    if transport_update_method == "closed_form":
                        if weight_transform.cross_out is not None and weight_transform.target_out_gram is not None:
                            transforms_by_key[key] = _LayerTransform(
                                kind="bias",
                                cross_out=weight_transform.cross_out,
                                target_out_gram=weight_transform.target_out_gram,
                            )
                            continue
                    elif weight_transform.t_out is not None:
                        transforms_by_key[key] = _LayerTransform(kind="bias", t_out=weight_transform.t_out)
                        continue

            if transport_update_method == "closed_form":
                cached_stats = closed_form_out_cache.get(out_key)
                if cached_stats is not None:
                    transforms_by_key[key] = _LayerTransform(
                        kind="bias",
                        cross_out=cached_stats[0],
                        target_out_gram=cached_stats[1],
                    )
                    continue
                out_store = activation_registry.get(out_key)
                if out_store is not None:
                    cross_out = out_store.get_covariance(center=False)
                    target_out_gram = out_store.get_b_gram(center=False)
                    if cross_out is not None and target_out_gram is not None:
                        closed_form_out_cache[out_key] = (cross_out, target_out_gram)
                        transforms_by_key[key] = _LayerTransform(
                            kind="bias",
                            cross_out=cross_out,
                            target_out_gram=target_out_gram,
                        )
                        continue
            else:
                cached_t_out = t_out_cache.get(out_key)
                if cached_t_out is not None:
                    transforms_by_key[key] = _LayerTransform(kind="bias", t_out=cached_t_out)
                    continue
                out_store = activation_registry.get(out_key)
                if out_store is not None:
                    cov_out = out_store.get_covariance(center=center_acts)
                    if cov_out is not None:
                        t_out = _compute_procrustes_map_from_cov(cov_out)
                        t_out_cache[out_key] = t_out
                        transforms_by_key[key] = _LayerTransform(kind="bias", t_out=t_out)
                        continue
            transforms_by_key[key] = _LayerTransform(kind="bias")
            continue

        transforms_by_key[key] = _LayerTransform(kind="unsupported")

    return transforms_by_key


def _apply_transforms_to_visual_delta(
    *,
    target_visual_base: Mapping[str, torch.Tensor],
    visual_delta: Mapping[str, torch.Tensor],
    transforms_by_key: Mapping[str, _LayerTransform],
    show_progress: bool,
    method_name: str,
) -> TensorDict:
    aligned: TensorDict = {}

    items = _iter_with_progress(
        visual_delta.items(),
        total=len(visual_delta),
        desc=f"{method_name}.apply: transport params",
        enabled=show_progress,
    )
    for key, delta_source in items:
        if key not in target_visual_base:
            print(f"Theseus align: skipping task vector key:{key} as it is not in target visual base.")
            continue

        target_ref = target_visual_base[key]
        transported = torch.zeros_like(target_ref, dtype=torch.float32, device="cpu")

        transform = transforms_by_key.get(key)
        if transform is not None:
            if transform.kind == "weight" and delta_source.ndim == 2:
                try:
                    if (
                        transform.cross_in is not None
                        and transform.cross_out is not None
                        and transform.target_in_gram is not None
                        and transform.target_out_gram is not None
                    ):
                        transported = _closed_form_transport_weight(
                            delta_source.float().cpu(),
                            transform.cross_in,
                            transform.cross_out,
                            transform.target_in_gram,
                            transform.target_out_gram,
                            key=key,
                        )
                    elif transform.t_in is not None and transform.t_out is not None:
                        transported = _transport_weight(
                            delta_source.float().cpu(), transform.t_in, transform.t_out, key=key
                        )
                except RuntimeError as exc:
                    logger.warning("Theseus transport failed for %s: %s", key, exc)
            elif transform.kind == "bias" and delta_source.ndim == 1:
                try:
                    if transform.cross_out is not None and transform.target_out_gram is not None:
                        transported = _closed_form_transport_bias(
                            delta_source.float().cpu(),
                            transform.cross_out,
                            transform.target_out_gram,
                        )
                    elif transform.t_out is not None:
                        transported = _transport_bias(delta_source.float().cpu(), transform.t_out)
                except (RuntimeError, ValueError) as exc:
                    logger.warning("Theseus vector transport failed for %s: %s", key, exc)

        if transported.shape != target_ref.shape:
            logger.warning(
                "Theseus produced wrong shape for %s: got %s expected %s. Zeroing.",
                key,
                tuple(transported.shape),
                tuple(target_ref.shape),
            )
            transported = torch.zeros_like(target_ref, dtype=torch.float32, device="cpu")

        aligned[key] = (
            transported.to(dtype=target_ref.dtype, device=target_ref.device)
        )

    return aligned


@dataclass(frozen=True)
class TheseusRebase:
    name: str = "theseus"

    def prepare(
        self,
        *,
        source_model: torch.nn.Module,
        target_model: torch.nn.Module,
        source_dataloader: Iterable[Any],
        target_dataloader: Iterable[Any],
        target_base: Mapping[str, torch.Tensor] | None = None,
        delta: Mapping[str, torch.Tensor] | None = None,
        device: str = "cuda",
        seq_align: str = "interpolate2d",
        experiment: str | None = None,
        direction: str | None = None,
        n_batches: int | None = None,
        num_batches: int | None = None,
        seed: int = 0,
        batch_size: int | None = None,
        transport_update: str = "procrustes",
        transport_bias: bool | None = None,
        layer_matching: str | LayerMatching | None = None,
        kernel_size: int = 4,
        source_recipe=None,
        target_recipe=None,
        otla_grouping: str = "independent",
        otla_reg: float = 0.005,
        otla_top_p: float = 0.99,
        otla_max_rows: int | None = 16384,
        otla_cka_device: str | None = None,
        otla_tokens_per_example: int | None = None,
        activation_dtype: torch.dtype | str = torch.float32,
        activation_pooling: str = "tokens",
        topology_adapter: Any = None,
        patch_qkv: bool = True,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> dict[str, Any]:
        _validate_text_matching(source_model, target_model, layer_matching)
        center_acts = center_activations(
            self.name, layer_matching if isinstance(layer_matching, str) else None,
            is_qwen=_is_qwen(source_model), experiment=experiment, direction=direction,
        )
        split_qkv = kwargs.pop("split_qkv", None)
        if split_qkv is not None:
            patch_qkv = bool(split_qkv)
        del kwargs
        resolved_transport_update = str(transport_update).strip().lower()
        if resolved_transport_update not in {"closed_form", "procrustes"}:
            raise ValueError(
                f"Unsupported update transport method: {transport_update}. Expected one of: closed_form, procrustes."
            )
        # Config fallbacks num_batches -> n_batches
        if n_batches is None:
            n_batches = num_batches
        log_prefix = f"[{self.name}]"

        if verbose:
            print(
                f"{log_prefix} prepare: start "
                f"(seq_align={seq_align}, center_acts={center_acts}, n_batches={n_batches}, seed={int(seed)})"
            )

        patched_source = 0
        patched_target = 0
        if patch_qkv:
            if verbose:
                print(f"{log_prefix} prepare: patching fused qkv blocks if needed")
            patched_source = _split_fused_qkv_if_needed(source_model)
            patched_target = _split_fused_qkv_if_needed(target_model)
            if patched_source > 0 or patched_target > 0:
                logger.info(
                    "%s prepare: split fused qkv attention blocks (source=%d, target=%d)",
                    self.name,
                    patched_source,
                    patched_target,
                )
        elif verbose:
            print(f"{log_prefix} prepare: patch_qkv disabled")

        activation_registry: dict[str, ActivationStore] = {}
        transforms_by_key: dict[str, _LayerTransform] = {}
        matching: LayerMatching | None = None
        layer_matching_mode = "identity"
        partial_whitening = False
        split_fused_qkv = bool(patch_qkv and (patched_source > 0 or patched_target > 0))
        unpatched_source = 0
        unpatched_target = 0
        try:
            if isinstance(layer_matching, Mapping):
                matching = {
                    str(target_layer): [(str(source_layer), float(weight)) for source_layer, weight in source_layers]
                    for target_layer, source_layers in layer_matching.items()
                }
                layer_matching_mode = "provided"
            elif layer_matching is not None and layer_matching != "block_extension":
                layer_matching_mode = str(layer_matching)
                if is_otla_mode(layer_matching_mode):
                    if n_batches is None:
                        try:
                            n_batches = int(len(source_dataloader))  # type: ignore[arg-type]
                        except Exception as exc:
                            raise ValueError(
                                "Theseus OTLA requires num_batches/n_batches for loaders without a length."
                            ) from exc
                    if not isinstance(activation_dtype, torch.dtype):
                        dtype_name = str(activation_dtype).strip().lower().replace("torch.", "")
                        dtype_aliases = {
                            "float32": torch.float32,
                            "fp32": torch.float32,
                            "float16": torch.float16,
                            "fp16": torch.float16,
                            "bfloat16": torch.bfloat16,
                            "bf16": torch.bfloat16,
                        }
                        if dtype_name not in dtype_aliases:
                            raise ValueError(f"Unsupported Theseus OTLA activation dtype: {activation_dtype}.")
                        activation_dtype = dtype_aliases[dtype_name]

                    partial_whitening = (
                        experiment == "table01" and not _is_qwen(source_model)
                        and resolved_transport_update == "procrustes"
                    )
                    if partial_whitening:
                        source_dataloader, target_dataloader = paired_support_loaders(
                            source_dataloader, target_dataloader, n_batches=n_batches, seed=seed, batch_size=batch_size,
                            num_workers=2 if _resolve_device(device).type == "cuda" else 0,
                        )
                    matching = build_otla_layer_matching(
                        source_model=source_model,
                        target_model=target_model,
                        source_dataloader=source_dataloader,
                        target_dataloader=target_dataloader,
                        device=str(_resolve_device(device)),
                        max_batches=int(n_batches),
                        sequence_alignment=str(seq_align),
                        activation_dtype=activation_dtype,
                        source_recipe=source_recipe,
                        target_recipe=target_recipe,
                        grouping=otla_grouping,
                        reg=float(otla_reg),
                        top_p=float(otla_top_p),
                        max_rows=otla_max_rows,
                        cka_device=otla_cka_device,
                        tokens_per_example=otla_tokens_per_example,
                        seed=int(seed),
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError("Theseus OTLA did not produce any source-to-target layer matches.")
                elif is_kernel_mode(layer_matching_mode):
                    matching = build_kernel_layer_matching(
                        source_model=_visual_module(source_model),
                        target_model=_visual_module(target_model),
                        kernel_size=kernel_size,
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError("Theseus kernel did not produce any source-to-target layer matches.")
                else:
                    matching = build_linear_layer_matching(
                        _visual_module(source_model),
                        _visual_module(target_model),
                        mode=layer_matching_mode,
                        seed=int(seed),
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError(
                            f"Theseus {layer_matching_mode!r} did not produce any source-to-target layer matches."
                        )

            matching = matching_for_calibration(matching, source_model, target_model)

            if verbose:
                print(f"{log_prefix} prepare: collecting activations")

            # Fit the matched projections in FP32 on the same support as CKA.
            with torch.inference_mode(mode=not partial_whitening):
                activation_registry = collect_activations(
                    source_model,
                    target_model,
                    source_dataloader,
                    target_dataloader,
                    device=device,
                    seq_align=seq_align,
                    n_batches=n_batches,
                    seed=int(seed),
                    batch_size=batch_size,
                    store_b_gram=resolved_transport_update == "closed_form",
                    partial_whitening=partial_whitening,
                    layer_matching=matching,
                )
            if verbose:
                print(f"{log_prefix} prepare: collected activation entries = {len(activation_registry)}")

            if partial_whitening:
                source_model.to("cpu")
                target_model.to("cpu")
                for name in matching:
                    if f"{name}.in" not in activation_registry or f"{name}.out" not in activation_registry:
                        continue
                    t_in = partial_whitening_rotation(activation_registry.pop(f"{name}.in"))
                    t_out = partial_whitening_rotation(activation_registry.pop(f"{name}.out"))
                    transforms_by_key[f"{name}.weight"] = _LayerTransform("weight", t_in, t_out)
                    if transport_bias is not False:
                        transforms_by_key[f"{name}.bias"] = _LayerTransform("bias", t_out=t_out)
            elif target_base is not None and delta is not None:
                if verbose:
                    print(f"{log_prefix} prepare: precomputing per-layer transforms")
                visual_key_map = _visual_delta_keys(delta)
                target_visual_base = _visual_state_dict(target_base)
                visual_delta = {
                    stripped_key: delta[original_key]
                    for stripped_key, original_key in visual_key_map.items()
                }

                if split_fused_qkv:
                    target_visual_base = _split_fused_qkv_state(target_visual_base)
                    visual_delta = _split_fused_qkv_state(visual_delta)

                if matching is not None:
                    visual_delta = depth_align_task_vector(visual_delta, target_visual_base, matching)
                else:
                    visual_delta = {key: value for key, value in visual_delta.items() if key in target_visual_base}

                transforms_by_key = _precompute_transforms(
                    target_model=target_model,
                    target_visual_base=target_visual_base,
                    visual_delta=visual_delta,
                    activation_registry=activation_registry,
                    center_acts=center_acts,
                    transport_update_method=resolved_transport_update,
                    show_progress=bool(show_progress),
                    method_name=self.name,
                    release_activation_stats=True,
                )
                _validate_qwen_otla_maps(
                    source_model, layer_matching_mode, matching, transforms_by_key, visual_delta,
                )
                if verbose:
                    print(f"{log_prefix} prepare: computed transforms = {len(transforms_by_key)}")
            elif verbose:
                print(f"{log_prefix} prepare: target_base/delta missing, skipping transform precompute")
        finally:
            if patch_qkv and (patched_source > 0 or patched_target > 0):
                try:
                    unpatched_source = int(merge_openclip_vit_attn(_visual_module(source_model)))
                    unpatched_target = int(merge_openclip_vit_attn(_visual_module(target_model)))
                    if verbose:
                        print(
                            f"{log_prefix} prepare: recomposed fused qkv blocks "
                            f"(source={unpatched_source}, target={unpatched_target})"
                        )
                except Exception as exc:
                    logger.warning("%s prepare: failed to recompose patched attention blocks: %s", self.name, exc)

        if verbose:
            print(f"{log_prefix} prepare: done")


        return {
            "activation_registry": activation_registry,
            "transforms_by_key": transforms_by_key,
            "layer_matching": matching,
            "layer_matching_mode": layer_matching_mode,
            "activation_pooling": str(activation_pooling),
            "transport_update": resolved_transport_update,
            "split_fused_qkv": split_fused_qkv,
            "n_batches": n_batches,
            "patched_source_blocks": patched_source,
            "patched_target_blocks": patched_target,
            "unpatched_source_blocks": unpatched_source,
            "unpatched_target_blocks": unpatched_target,
            "center_acts": center_acts,
        }

    def apply(
        self,
        prepared: Mapping[str, Any],
        *,
        target_base: Mapping[str, torch.Tensor],
        delta: Mapping[str, torch.Tensor],
        strict: bool = False,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> TensorDict:
        del kwargs
        log_prefix = f"[{self.name}]"

        if verbose:
            print(f"{log_prefix} apply: start")

        transforms_by_key = prepared.get("transforms_by_key", None)
        if transforms_by_key is None:
            raise ValueError("Theseus prepared payload is missing 'transforms_by_key'.")

        visual_key_map = _visual_delta_keys(delta)
        target_visual_base = _visual_state_dict(target_base)

        visual_delta = {
            stripped_key: delta[original_key]
            for stripped_key, original_key in visual_key_map.items()
        }

        split_fused_qkv = bool(prepared.get("split_fused_qkv", False))
        if split_fused_qkv:
            target_visual_base_work = _split_fused_qkv_state(target_visual_base)
            visual_delta_work = _split_fused_qkv_state(visual_delta)
        else:
            target_visual_base_work = target_visual_base
            visual_delta_work = visual_delta

        matching = prepared.get("layer_matching")
        if matching is not None:
            visual_delta_work = depth_align_task_vector(visual_delta_work, target_visual_base_work, matching)
        else:
            visual_delta_work = {
                key: value for key, value in visual_delta_work.items() if key in target_visual_base_work
            }

        if strict and not visual_delta_work:
            raise ValueError("Theseus did not find any visual delta keys to transport.")

        aligned_visual = _apply_transforms_to_visual_delta(
            target_visual_base=target_visual_base_work,
            visual_delta=visual_delta_work,
            transforms_by_key=transforms_by_key,
            show_progress=bool(show_progress),
            method_name=self.name,
        )


        if split_fused_qkv:
            aligned_visual = _merge_split_qkv_state(aligned_visual, reference=target_visual_base)


        out: TensorDict = {}
        processed: set[str] = set()

        if matching is not None:
            target_key_map = {
                stripped_key: original_key
                for stripped_key, original_key in _visual_delta_keys(target_base).items()
                if stripped_key in target_visual_base
            }
        else:
            target_key_map = visual_key_map

        for stripped_key, original_key in target_key_map.items():
            if original_key not in target_base:
                continue
            if stripped_key in aligned_visual:
                out[original_key] = aligned_visual[stripped_key].to(
                    dtype=target_base[original_key].dtype,
                    device=target_base[original_key].device,
                )
            elif original_key in delta:
                out[original_key] = torch.zeros_like(target_base[original_key], device=target_base[original_key].device)
            else:
                continue
            processed.add(original_key)

        for key in delta:
            if key in processed or key not in target_base:
                continue
            out[key] = torch.zeros_like(target_base[key], device=target_base[key].device)

        if strict and matching is None:
            missing = sorted(set(delta.keys()) - set(out.keys()))
            if missing:
                raise KeyError(f"Theseus did not transport all delta keys. Example: {missing[:10]}")

        if verbose:
            print(f"{log_prefix} apply: done (transported_keys={len(out)})")

        return out

    def transport(
        self,
        *,
        source_base: Mapping[str, torch.Tensor],
        target_base: Mapping[str, torch.Tensor],
        delta: Mapping[str, torch.Tensor],
        strict: bool = False,
        source_model: torch.nn.Module | None = None,
        target_model: torch.nn.Module | None = None,
        source_dataloader: Iterable[Any] | None = None,
        target_dataloader: Iterable[Any] | None = None,
        device: str = "cuda",
        seq_align: str = "interpolate2d",
        prepared: Mapping[str, Any] | None = None,
        n_batches: int | None = None,
        num_batches: int | None = None,
        seed: int = 0,
        batch_size: int | None = None,
        transport_update: str = "procrustes",
        patch_qkv: bool = True,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> TensorDict:
        del source_base
        log_prefix = f"[{self.name}]"

        if n_batches is None:
            n_batches = num_batches

        prepared_payload: Mapping[str, Any]
        if prepared is None:
            if source_model is None or target_model is None:
                raise ValueError("Theseus transport requires both source_model and target_model.")
            if source_dataloader is None or target_dataloader is None:
                raise ValueError("Theseus transport requires both source_dataloader and target_dataloader.")

            prepared_payload = self.prepare(
                source_model=source_model,
                target_model=target_model,
                source_dataloader=source_dataloader,
                target_dataloader=target_dataloader,
                target_base=target_base,
                delta=delta,
                device=device,
                seq_align=seq_align,
                n_batches=n_batches,
                seed=int(seed),
                batch_size=batch_size,
                transport_update=transport_update,
                patch_qkv=patch_qkv,
                verbose=bool(verbose),
                show_progress=bool(show_progress),
                **kwargs,
            )
        else:
            prepared_payload = prepared
            if verbose:
                print(f"{log_prefix} transport: using provided prepared payload")

        return self.apply(
            prepared_payload,
            target_base=target_base,
            delta=delta,
            strict=bool(strict),
            verbose=bool(verbose),
            show_progress=bool(show_progress),
        )


register(TheseusRebase())
