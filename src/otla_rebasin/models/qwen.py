"""Dense Qwen decoder layout and transport keys."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from ..task_vectors import default_key_filter

_DECODER_TRANSPORTABLE_SUFFIXES = frozenset(
    {
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.q_proj.bias",
        "self_attn.k_proj.weight",
        "self_attn.k_proj.bias",
        "self_attn.v_proj.weight",
        "self_attn.v_proj.bias",
        "self_attn.o_proj.weight",
        "self_attn.o_proj.bias",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.gate_proj.bias",
        "mlp.up_proj.weight",
        "mlp.up_proj.bias",
        "mlp.down_proj.weight",
        "mlp.down_proj.bias",
    }
)


BLOCK_COMPONENT_PATHS: dict[str, str] = {
    "input_layernorm": "input_layernorm",
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "post_attention_layernorm": "post_attention_layernorm",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


def _resolve_path(root: nn.Module, path: str) -> nn.Module:
    obj: Any = root
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def decoder_set_layers(scope: nn.Module, model: nn.Module, blocks: Any) -> None:
    """Install ``blocks`` on ``scope`` and reindex depth / ``layer_idx`` / ``layer_types``."""
    scope.layers = nn.ModuleList(blocks)
    _set_depth(model, scope, len(scope.layers))
    _reindex_layers(model, scope.layers)


def _set_depth(model: nn.Module, scope: nn.Module, depth: int) -> None:
    # HF decoders iterate `self.layers[: self.config.num_hidden_layers]`, so
    # a longer ModuleList alone does nothing: the appended blocks never run.
    # Everything downstream still sees them (state_dict reports them, deltas
    # are computed over them), which makes the truncation invisible -- the
    # model simply behaves as if it were never extended.
    for holder in (model, scope):
        config = getattr(holder, "config", None)
        if config is None:
            continue
        if getattr(config, "num_hidden_layers", None) == depth:
            continue
        config.num_hidden_layers = depth


def _resolve_layer_types(model: nn.Module, layers: nn.ModuleList) -> list[str] | None:
    """Resize `config.layer_types` (grow or truncate) to the new depth, keeping it authoritative.

    Models with alternating attention patterns key off this list, and the
    reindex below reads it positionally. Left short, every layer past the
    original depth keeps whichever `attention_type` it was duplicated with
    while the config claims a shorter model.
    """
    config = getattr(model, "config", None)
    layer_types = getattr(config, "layer_types", None)
    if layer_types is None:
        return None
    resolved = list(layer_types)
    if len(resolved) >= len(layers):
        # Shrink: the config must follow the new depth too (correctness, unconditional).
        resolved = resolved[: len(layers)]
        config.layer_types = resolved
        return resolved
    for idx in range(len(resolved), len(layers)):
        own = getattr(layers[idx], "attention_type", None)
        resolved.append(own if own is not None else resolved[-1])
    config.layer_types = resolved
    return resolved


def _reindex_layers(model: nn.Module, layers: nn.ModuleList) -> None:
    # Each decoder layer's attention module caches its own `layer_idx`
    # (set at construction) to key into the shared KV cache during a
    # forward pass. Duplicating/reordering layers without updating it
    # leaves two layers pointing at the same cache slot: the second one
    # to run has its `update()` call concatenate onto the first's
    # leftover keys/values, silently doubling the sequence length the
    # rest of that layer's attention sees (crashes as a seq-length
    # mismatch against the attention mask, or worse, doesn't crash).
    layer_types = _resolve_layer_types(model, layers)
    for new_idx, layer in enumerate(layers):
        for holder in (layer, getattr(layer, "self_attn", None)):
            if holder is not None and hasattr(holder, "layer_idx"):
                holder.layer_idx = new_idx
        if layer_types is not None and hasattr(layer, "attention_type") and new_idx < len(layer_types):
            layer.attention_type = layer_types[new_idx]


def validate_qwen(model_or_config):
    cfg = getattr(model_or_config, "config", model_or_config)
    if getattr(cfg, "model_type", None) not in {"qwen2", "qwen3"}:
        raise ValueError("Language experiments require dense Qwen2/Qwen2.5 or Qwen3 causal-LM models.")
    return cfg


def transportable_keys(state: Mapping[str, torch.Tensor]) -> set[str]:
    keys = set()
    for key, value in state.items():
        if not default_key_filter(key, value):
            continue
        match = re.match(r"^model\.layers\.\d+\.(.+)$", key)
        if (match and match.group(1) in _DECODER_TRANSPORTABLE_SUFFIXES) or key == "model.norm.weight":
            keys.add(key)
    return keys


def block_components(block):
    return {name: _resolve_path(block, path) for name, path in BLOCK_COMPONENT_PATHS.items()}


def content_mask(batch):
    mask = batch.get("attention_mask")
    return torch.ones_like(batch["input_ids"], dtype=torch.bool) if mask is None else mask.bool()
