from __future__ import annotations

import math

import torch

from .types import LayerMatching


def matching_for_calibration(
    matching: LayerMatching | None,
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
) -> LayerMatching | None:
    """Convert full-model OTLA names to the namespace used by Theseus/BiCo.

    Their hooks and task vectors are relative to model.visual for CLIP. Text
    tower names must be filtered before stripping the visual prefix.
    """
    if matching is None:
        return None
    source_visual = getattr(source_model, "visual", source_model)
    target_visual = getattr(target_model, "visual", target_model)
    source_names = dict(source_visual.named_modules())
    target_names = dict(target_visual.named_modules())
    full_visual = target_visual is not target_model and any(name.startswith("visual.") for name in matching)
    result: LayerMatching = {}
    for target, entries in matching.items():
        if full_visual and not target.startswith("visual."):
            continue
        target_name = target.removeprefix("visual.") if full_visual else target
        if target_name not in target_names:
            raise ValueError(f"Layer matching target is absent from calibration model: {target!r}")
        converted = []
        for source, weight in entries:
            if full_visual and not source.startswith("visual."):
                raise ValueError(f"Visual matching references a non-visual source: {source!r}")
            source_name = source.removeprefix("visual.") if full_visual else source
            if source_name not in source_names:
                raise ValueError(f"Layer matching source is absent from calibration model: {source!r}")
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Layer matching weights must be finite and nonnegative.")
            converted.append((source_name, float(weight)))
        total = sum(w for _, w in converted)
        if not converted or not 0 < total <= 1.0 + 1e-5:
            raise ValueError(f"Layer matching weights must have total mass in (0, 1] for {target!r}.")
        result[target_name] = converted
    if matching and not result:
        raise ValueError("Layer matching has no entries in the calibration namespace.")
    return result
