from __future__ import annotations

from collections.abc import Mapping

import torch

from .layer_matching.types import LayerMatching


def _split_parameter_key(parameter_key: str) -> tuple[str | None, str | None]:
    if parameter_key.endswith(".weight"):
        return parameter_key[:-7], ".weight"
    if parameter_key.endswith(".bias"):
        return parameter_key[:-5], ".bias"
    return None, None


def _weighted_sum_tensors(weighted_tensors: list[tuple[torch.Tensor, float]]) -> torch.Tensor:
    if not weighted_tensors:
        raise ValueError("weighted_tensors must not be empty.")
    reference = weighted_tensors[0][0]
    accum = torch.zeros_like(reference, dtype=torch.float32)
    for tensor, weight in weighted_tensors:
        if tensor.shape != reference.shape:
            raise ValueError(
                "Layer matching produced tensors with incompatible shapes: "
                f"expected={tuple(reference.shape)} got={tuple(tensor.shape)}"
            )
        accum += float(weight) * tensor.float()
    return accum.to(dtype=reference.dtype)


def depth_align_task_vector(
    source_vector: Mapping[str, torch.Tensor],
    target_state_dict: Mapping[str, torch.Tensor],
    layer_matching: LayerMatching,
) -> dict[str, torch.Tensor]:
    aligned: dict[str, torch.Tensor] = {}
    for target_key, target_value in target_state_dict.items():
        if not torch.is_tensor(target_value) or not target_value.is_floating_point():
            continue

        target_module_name, parameter_suffix = _split_parameter_key(target_key)
        if target_module_name is not None and target_module_name in layer_matching:
            weighted_sources: list[tuple[torch.Tensor, float]] = []
            missing_source_key = False
            for source_module_name, weight in layer_matching[target_module_name]:
                source_key = f"{source_module_name}{parameter_suffix}"
                if source_key not in source_vector:
                    missing_source_key = True
                    break
                weighted_sources.append((source_vector[source_key], float(weight)))
            if not missing_source_key and weighted_sources:
                aligned[target_key] = _weighted_sum_tensors(weighted_sources)
                continue

        if target_key in source_vector:
            aligned[target_key] = source_vector[target_key]
    return aligned
