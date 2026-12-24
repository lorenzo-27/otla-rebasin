from __future__ import annotations

from dataclasses import dataclass

GroupKey = tuple[str, str]
LayerEntries = list[tuple[int, str]]
LayerMatching = dict[str, list[tuple[str, float]]]


@dataclass(frozen=True)
class LinearLayerTopology:
    """Architecture description consumed by layer-matching strategies.

    Discovery stays independent of the matching algorithms.
    """

    groups: dict[GroupKey, LayerEntries]
    passthrough_layers: frozenset[str]

    @property
    def grouped_layer_names(self) -> list[str]:
        return [name for key in sorted(self.groups) for _, name in self.groups[key]]
