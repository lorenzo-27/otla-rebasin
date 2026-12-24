from __future__ import annotations

BASELINE_MODES = frozenset({"nearest_depth", "random"})
LAYER_MATCHING_MODES = BASELINE_MODES | {"kernel", "otla", "block_extension"}


def normalize_layer_matching_mode(mode: str) -> str:
    return str(mode).strip().lower()


def is_otla_mode(mode: str) -> bool:
    return normalize_layer_matching_mode(mode) == "otla"


def is_kernel_mode(mode: str) -> bool:
    return normalize_layer_matching_mode(mode) == "kernel"
