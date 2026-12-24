"""Pure schedule and layout functions for BRACE block extension and reduction.

No model access: these map depths, insertion orders and ancestry chains to anchor
schedules and layout dicts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def spread_anchor_schedule(n_anchors: int, n_positions: int, insertion_order: str) -> list[int]:
    """Anchor blocks for ``extension_density="spread"``, spaced evenly over the depth.

    ``spread`` used to take the first ``n_anchors`` entries of an ordered
    priority list, which only spreads once at least one anchor per block is
    needed. Below that it piled every change onto one end of the model: growing
    28 -> 36 layers duplicated blocks 0-7 and left 8-27 untouched, measurably
    worse than spacing them out (Qwen2.5-1.5B, interpolate, no correction:
    wikitext-2 ppl 145 that way vs 26 spaced evenly). It now splits
    ``range(n_positions)`` into ``n_anchors`` equal runs and anchors at the
    start of each. ``spread_mod`` still reproduces the old bottom-top schedule
    for comparing against earlier results.

    Splitting into runs (rather than taking even fractions of the closed range
    ``[0, n_positions - 1]``) also keeps the last anchor one run short of the
    top, which matters: see the caller's note on why the final block must not
    become an anchor.

    ``insertion_order`` picks which end the anchors are laid out from;
    ``random`` keeps its meaning of an arbitrary (deliberately unspread) choice.
    """
    if n_anchors <= 0 or n_positions <= 0:
        return []

    if insertion_order == "random":
        anchors: list[int] = []
        while len(anchors) < n_anchors:
            cycle = list(range(n_positions))
            np.random.shuffle(cycle)
            anchors.extend(cycle[: n_anchors - len(anchors)])
        return anchors

    if insertion_order not in {"bottom-top", "top-bottom"}:
        raise ValueError(
            f"Unsupported insertion_order. Expected one of: bottom-top, top-bottom, random. Got: {insertion_order}"
        )

    anchors = [(i * n_positions) // n_anchors for i in range(n_anchors)]
    if insertion_order == "top-bottom":
        anchors = [n_positions - 1 - a for a in anchors]
    return anchors


def plan_inserted_positions(curr_layers: int, schedule: Sequence[int]) -> list[int]:
    """Final chain positions of each inserted block, in schedule order.

    The correction loop knows only ``insert_pos``, the position in the chain as
    it stands at that step, which later insertions below can still shift. A
    target-side reference has to be addressed by the block's *final* position,
    so replay the insertion bookkeeping on plain indices first. This mirrors
    ``_extend_per_weight`` exactly, including that a descendant shares its
    source's ``orig_idx`` and so is itself a valid insertion anchor.
    """
    chain: list[dict[str, Any]] = [{"orig_idx": i, "inserted": False, "step": None} for i in range(int(curr_layers))]
    for step, src_idx in enumerate(schedule):
        insert_pos = -1
        for i, item in enumerate(chain):
            if item["orig_idx"] == int(src_idx):
                insert_pos = i
        insert_pos += 1
        chain.insert(insert_pos, {"orig_idx": int(src_idx), "inserted": True, "step": step})

    positions = [0] * len(schedule)
    for position, item in enumerate(chain):
        if item["inserted"]:
            positions[int(item["step"])] = position
    return positions


def build_extension_layout(chain: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Describe the realized block chain of an extended model.

    Positions index the extended ``resblocks`` list. Each inserted entry also
    records where the two original blocks that initialized it ended up, which
    is what the interpolated-activation baseline needs in order to address the
    pair of activation banks that bracket an inserted position.
    """
    original_positions: dict[int, int] = {}
    for position, item in enumerate(chain):
        if not bool(item.get("inserted", False)):
            original_positions[int(item["orig_idx"])] = position

    inserted_blocks: list[dict[str, int]] = []
    final_blocks: list[dict[str, Any]] = []
    for position, item in enumerate(chain):
        source_orig_idx = int(item["orig_idx"])
        if bool(item.get("inserted", False)):
            final_blocks.append({"position": position, "source_orig_idx": source_orig_idx, "block_kind": "inserted"})
        else:
            final_blocks.append({"position": position, "source_orig_idx": source_orig_idx, "block_kind": "original"})
        if not bool(item.get("inserted", False)):
            continue
        neighbour_orig_idx = int(item["neighbour_orig_idx"])
        inserted_blocks.append(
            {
                "position": position,
                "source_orig_idx": source_orig_idx,
                "neighbour_orig_idx": neighbour_orig_idx,
                "source_position": original_positions[source_orig_idx],
                "neighbour_position": original_positions[neighbour_orig_idx],
            }
        )

    return {
        # Labelled explicitly so a consumer never has to infer the direction
        # from "are there inserted blocks?". The reduction layout carries the
        # same two keys with different values (see build_reduction_layout).
        "direction": "extend",
        "p1_source_ancestry": "inserted_position",
        "final_depth": len(chain),
        "original_positions": {idx: original_positions[idx] for idx in sorted(original_positions)},
        "inserted_blocks": tuple(inserted_blocks),
        "final_blocks": tuple(final_blocks),
    }
