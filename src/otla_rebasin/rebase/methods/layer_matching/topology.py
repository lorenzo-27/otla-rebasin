from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import torch

from .types import GroupKey, LayerEntries, LinearLayerTopology

_RESBLOCK_LAYER_RE = re.compile(r"^(.*\.resblocks\.)(\d+)(\..+)$")


class LinearTopologyAdapter(Protocol):
    """Architecture-specific discovery used by every matching strategy."""

    def discover(self, model: torch.nn.Module) -> LinearLayerTopology: ...


def parse_resblock_layer_name(layer_name: str) -> tuple[str, int, str] | None:
    match = _RESBLOCK_LAYER_RE.match(layer_name)
    if match is None:
        return None
    prefix, block_idx, suffix = match.groups()
    return prefix, int(block_idx), suffix


def group_resblock_linear_layers(layer_names: Iterable[str]) -> dict[GroupKey, LayerEntries]:
    groups: dict[GroupKey, LayerEntries] = {}
    for layer_name in layer_names:
        parsed = parse_resblock_layer_name(layer_name)
        if parsed is None:
            continue
        prefix, block_idx, suffix = parsed
        groups.setdefault((prefix, suffix), []).append((block_idx, layer_name))
    for key in groups:
        groups[key] = sorted(groups[key], key=lambda item: item[0])
    return groups


@dataclass(frozen=True)
class ResblockLinearTopologyAdapter:
    """Discover the residual-block topology used by the paper’s vision models.

    Discovery is separate from the layer-matching algorithms.
    """

    def discover(self, model: torch.nn.Module) -> LinearLayerTopology:
        linear_layers = {name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
        groups = group_resblock_linear_layers(linear_layers)
        passthrough = frozenset(name for name in linear_layers if parse_resblock_layer_name(name) is None)
        return LinearLayerTopology(groups=groups, passthrough_layers=passthrough)


@dataclass(frozen=True)
class QwenLinearTopology:
    """Discover Qwen projections for the existing local matching strategies."""
    def discover(self, model: torch.nn.Module) -> LinearLayerTopology:
        groups: dict[GroupKey, LayerEntries] = {}
        passthrough = set()
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            match = re.match(r"^(.*layers\.)(\d+)(\..+)$", name)
            if match:
                prefix, position, suffix = match.groups()
                groups.setdefault((prefix, suffix), []).append((int(position), name))
            else:
                passthrough.add(name)
        for key in groups:
            groups[key].sort()
        return LinearLayerTopology(groups=groups, passthrough_layers=frozenset(passthrough))


def topology_adapter_for(model: torch.nn.Module) -> LinearTopologyAdapter:
    if getattr(getattr(model, "config", None), "model_type", None) in {"qwen2", "qwen3"}:
        return QwenLinearTopology()
    return ResblockLinearTopologyAdapter()


def matching_topologies(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    *,
    topology_adapter: LinearTopologyAdapter | None = None,
) -> tuple[LinearLayerTopology, LinearLayerTopology]:
    if topology_adapter is not None:
        return topology_adapter.discover(source_model), topology_adapter.discover(target_model)
    return topology_adapter_for(source_model).discover(source_model), topology_adapter_for(target_model).discover(
        target_model
    )
