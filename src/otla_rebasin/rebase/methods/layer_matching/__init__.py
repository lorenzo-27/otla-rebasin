from __future__ import annotations

from .baselines import build_linear_layer_matching
from .kernel import GAUSSIAN_SIGMA, build_kernel_layer_matching, kernel_pairs
from .otla import build_otla_layer_matching
from .otla_solver import OtlaTransportResult, solve_otla_transport
from .resolver import is_kernel_mode, is_otla_mode, normalize_layer_matching_mode
from .topology import (
    LinearTopologyAdapter,
    ResblockLinearTopologyAdapter,
    group_resblock_linear_layers,
    parse_resblock_layer_name,
    topology_adapter_for,
)
from .types import GroupKey, LayerEntries, LayerMatching, LinearLayerTopology

__all__ = [
    "GroupKey",
    "LayerEntries",
    "LayerMatching",
    "LinearLayerTopology",
    "LinearTopologyAdapter",
    "OtlaTransportResult",
    "ResblockLinearTopologyAdapter",
    "build_linear_layer_matching",
    "build_kernel_layer_matching",
    "build_otla_layer_matching",
    "GAUSSIAN_SIGMA",
    "group_resblock_linear_layers",
    "is_kernel_mode",
    "is_otla_mode",
    "kernel_pairs",
    "normalize_layer_matching_mode",
    "parse_resblock_layer_name",
    "topology_adapter_for",
    "solve_otla_transport",
]
