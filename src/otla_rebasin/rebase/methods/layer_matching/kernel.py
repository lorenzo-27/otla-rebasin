from __future__ import annotations

import math

import torch

from .topology import LinearTopologyAdapter, matching_topologies
from .types import LayerEntries, LayerMatching

GAUSSIAN_SIGMA = 1.0


def kernel_pairs(
    source_entries: LayerEntries,
    target_entries: LayerEntries,
    *,
    kernel_size: int,
) -> LayerMatching:
    if not source_entries or not target_entries:
        return {}
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError(f"kernel_size must be a positive integer, got {kernel_size!r}.")

    source_count = len(source_entries)
    target_count = len(target_entries)
    if kernel_size > source_count:
        raise ValueError(
            "kernel_size cannot exceed the number of source layers in a matching group: "
            f"kernel_size={kernel_size}, source_layers={source_count}."
        )

    matching: LayerMatching = {}
    for target_rank, (_, target_layer_name) in enumerate(target_entries):
        if source_count == 1 or target_count == 1:
            source_position = 0.0
        else:
            source_position = target_rank * (source_count - 1) / (target_count - 1)

        selected_ranks = sorted(
            sorted(range(source_count), key=lambda rank: (abs(rank - source_position), rank))[:kernel_size]
        )
        raw_weights = [
            math.exp(-((source_rank - source_position) ** 2) / (2.0 * GAUSSIAN_SIGMA**2))
            for source_rank in selected_ranks
        ]
        weight_sum = sum(raw_weights)
        weights = [weight / weight_sum for weight in raw_weights]

        matching[target_layer_name] = [
            (source_entries[source_rank][1], float(weight))
            for source_rank, weight in zip(selected_ranks, weights, strict=True)
        ]
    return matching


def build_kernel_layer_matching(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    *,
    kernel_size: int = 4,
    topology_adapter: LinearTopologyAdapter | None = None,
) -> LayerMatching:
    source_topology, target_topology = matching_topologies(
        source_model, target_model, topology_adapter=topology_adapter
    )
    matching: LayerMatching = {}
    for group_key in sorted(set(source_topology.groups).intersection(target_topology.groups)):
        matching.update(
            kernel_pairs(
                source_topology.groups[group_key],
                target_topology.groups[group_key],
                kernel_size=kernel_size,
            )
        )

    common_passthrough = source_topology.passthrough_layers.intersection(target_topology.passthrough_layers)
    for layer_name in sorted(common_passthrough):
        matching[layer_name] = [(layer_name, 1.0)]
    return matching
