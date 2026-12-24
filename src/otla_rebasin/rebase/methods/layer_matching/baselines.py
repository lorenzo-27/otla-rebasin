from __future__ import annotations

import math

import torch

from .resolver import BASELINE_MODES, normalize_layer_matching_mode
from .topology import LinearTopologyAdapter, matching_topologies
from .types import LayerEntries, LayerMatching


def random_pairs(
    source_entries: LayerEntries,
    target_entries: LayerEntries,
    *,
    generator: torch.Generator,
) -> LayerMatching:
    """Draw one source uniformly with replacement for every target, ignoring depth."""
    if not source_entries or not target_entries:
        return {}
    indices = torch.randint(len(source_entries), (len(target_entries),), generator=generator).tolist()
    return {
        target_name: [(source_entries[source_idx][1], 1.0)]
        for (_, target_name), source_idx in zip(target_entries, indices, strict=True)
    }


def nearest_depth_pairs(source_entries: LayerEntries, target_entries: LayerEntries) -> LayerMatching:
    """Nearest relative depth, rounding ties upward; singleton depths select source zero."""
    if not source_entries or not target_entries:
        return {}

    source_count = len(source_entries)
    target_count = len(target_entries)
    matching: LayerMatching = {}
    for target_rank, (_, target_layer_name) in enumerate(target_entries):
        if source_count == 1 or target_count == 1:
            source_rank = 0
        else:
            source_position = target_rank * (source_count - 1) / (target_count - 1)
            source_rank = min(int(math.floor(source_position + 0.5)), source_count - 1)
        matching[target_layer_name] = [(source_entries[source_rank][1], 1.0)]
    return matching


def build_linear_layer_matching(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    mode: str,
    seed: int = 0,
    *,
    topology_adapter: LinearTopologyAdapter | None = None,
) -> LayerMatching:
    mode_normalized = normalize_layer_matching_mode(mode)
    if mode_normalized not in BASELINE_MODES:
        raise ValueError(f"Unsupported baseline matching: {mode}. Use nearest_depth or random.")

    source_topology, target_topology = matching_topologies(
        source_model, target_model, topology_adapter=topology_adapter
    )
    matching: LayerMatching = {}
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    for group_key in sorted(set(source_topology.groups).intersection(target_topology.groups)):
        source_entries = source_topology.groups[group_key]
        target_entries = target_topology.groups[group_key]
        if mode_normalized == "nearest_depth":
            group_matching = nearest_depth_pairs(source_entries, target_entries)
        else:
            group_matching = random_pairs(source_entries, target_entries, generator=generator)
        matching.update(group_matching)

    common_passthrough = source_topology.passthrough_layers.intersection(target_topology.passthrough_layers)
    for layer_name in sorted(common_passthrough):
        matching[layer_name] = [(layer_name, 1.0)]
    return matching
