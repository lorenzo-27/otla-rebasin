from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ..calibration import (
    align_sequence_length as _align_sequence_length,
)
from ..calibration import batch_attention_mask
from ..calibration import (
    batch_primary_tensor as _batch_images,
)
from ..calibration import (
    extract_tensor as _extract_tensor,
)
from ..calibration import (
    flatten_masked_tokens as _flatten_masked_tokens,
)
from ..calibration import (
    forward_calibration_batch as _forward_calibration_batch,
)
from ..calibration import (
    masked_mean_examples as _masked_mean_examples,
)
from ..calibration import (
    remove_hooks as _remove_hooks,
)
from ..calibration import (
    token_valid_mask as _token_valid_mask,
)
from ..calibration import (
    tokens_batch_first as _tokens_batch_first,
)
from .baselines import build_linear_layer_matching, nearest_depth_pairs
from .otla_solver import solve_otla_transport
from .similarity import (
    _linear_cka_from_stats,
    _linear_cka_stats,
    linear_cka,
)
from .topology import (
    LinearTopologyAdapter,
    matching_topologies,
)
from .topology import (
    parse_resblock_layer_name as _parse_resblock_layer_name,
)
from .types import LayerMatching


def _match_row_count(
    source_rows: torch.Tensor,
    target_rows: torch.Tensor,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_rows.shape[0] == target_rows.shape[0]:
        return source_rows, target_rows
    n_rows = min(int(source_rows.shape[0]), int(target_rows.shape[0]))
    if source_rows.shape[0] != n_rows:
        perm = torch.randperm(int(source_rows.shape[0]), generator=generator)[:n_rows]
        source_rows = source_rows[perm]
    if target_rows.shape[0] != n_rows:
        perm = torch.randperm(int(target_rows.shape[0]), generator=generator)[:n_rows]
        target_rows = target_rows[perm]
    return source_rows, target_rows


def _align_tokens_to_length(tokens: torch.Tensor, target_length: int, mode: str) -> torch.Tensor:
    if tokens.shape[1] == target_length:
        return tokens
    return _align_sequence_length(tokens, target_length, mode)


@dataclass
class _RowReservoir:
    max_rows: int | None
    generator: torch.Generator
    rows: torch.Tensor | None = None

    def update(self, new_rows: torch.Tensor, *, selection: _PairedRowSelection | None = None) -> None:
        if new_rows.numel() == 0:
            return
        if selection is not None:
            old_rows = self.rows
            old_count = 0 if old_rows is None else int(old_rows.shape[0])
            if old_count != int(selection.old_count):
                raise ValueError(
                    "Paired OTLA row reservoirs became desynchronized: "
                    f"expected {selection.old_count} retained rows, found {old_count}."
                )
            new_count = int(new_rows.shape[0])
            if old_count + new_count != int(selection.total_count):
                raise ValueError(
                    "Paired OTLA row selection does not match the activation update: "
                    f"old={old_count}, new={new_count}, total={selection.total_count}."
                )

            if selection.identity:
                # Before the row cap, selection retains [old; new] in order.
                # Avoid two advanced-indexing copies of every retained prefix
                # for every layer on every batch. This copies the same values.
                self.rows = new_rows.clone() if old_rows is None else torch.cat([old_rows, new_rows], dim=0)
                return

            indices = selection.indices
            sampled = torch.empty(
                (int(indices.numel()), *new_rows.shape[1:]),
                dtype=new_rows.dtype,
                device=new_rows.device,
            )
            from_old = indices < old_count
            if bool(from_old.any()):
                if old_rows is None:
                    raise RuntimeError("Paired OTLA row selection referenced missing retained rows.")
                sampled[from_old] = old_rows[indices[from_old]]
            from_new = ~from_old
            if bool(from_new.any()):
                sampled[from_new] = new_rows[indices[from_new] - old_count]
            self.rows = sampled
            return

        if self.rows is None:
            rows = new_rows
            if self.max_rows is not None and int(rows.shape[0]) > int(self.max_rows):
                perm = torch.randperm(int(rows.shape[0]), generator=self.generator)[: int(self.max_rows)]
                rows = rows[perm]
            self.rows = rows
            return

        old_rows = self.rows
        total_rows = int(old_rows.shape[0]) + int(new_rows.shape[0])
        if self.max_rows is None or total_rows <= int(self.max_rows):
            self.rows = torch.cat([old_rows, new_rows], dim=0)
            return

        # Preserve the sampling sequence without materializing the
        # much larger [old_rows; new_rows] concatenation once the cap is hit.
        keep = int(self.max_rows)
        perm = torch.randperm(total_rows, generator=self.generator)[:keep]
        old_count = int(old_rows.shape[0])
        sampled = torch.empty(
            (keep, *old_rows.shape[1:]),
            dtype=old_rows.dtype,
            device=old_rows.device,
        )
        from_old = perm < old_count
        if bool(from_old.any()):
            sampled[from_old] = old_rows[perm[from_old]]
        from_new = ~from_old
        if bool(from_new.any()):
            sampled[from_new] = new_rows[perm[from_new] - old_count]
        self.rows = sampled


@dataclass(frozen=True)
class _PairedRowSelection:
    indices: torch.Tensor
    old_count: int
    total_count: int
    identity: bool = False


@dataclass
class _PairedRowSampler:
    """Select one bounded, uniform row sample shared by all paired activations."""

    max_rows: int | None
    generator: torch.Generator
    priorities: torch.Tensor | None = None
    total_seen: int = 0

    def select(self, new_count: int) -> _PairedRowSelection:
        if int(new_count) <= 0:
            raise ValueError("Paired OTLA row sampling requires at least one new row.")
        old_count = 0 if self.priorities is None else int(self.priorities.numel())
        self.total_seen += int(new_count)
        new_priorities = torch.rand(int(new_count), generator=self.generator, dtype=torch.float64)
        priorities = new_priorities if self.priorities is None else torch.cat([self.priorities, new_priorities], dim=0)
        total_count = int(priorities.numel())
        identity = self.max_rows is None or total_count <= int(self.max_rows)
        if identity:
            indices = torch.arange(total_count)
        else:
            indices = torch.topk(priorities, k=int(self.max_rows), largest=False, sorted=False).indices
        self.priorities = priorities[indices]
        return _PairedRowSelection(indices=indices, old_count=old_count, total_count=total_count, identity=identity)


@dataclass
class _LayerRows:
    in_rows: _RowReservoir
    out_rows: _RowReservoir

    def update(
        self,
        in_rows: torch.Tensor | None,
        out_rows: torch.Tensor | None,
        *,
        selection: _PairedRowSelection | None = None,
    ) -> None:
        if in_rows is not None:
            self.in_rows.update(in_rows, selection=selection)
        if out_rows is not None:
            self.out_rows.update(out_rows, selection=selection)


def _flatten_otla_activation_updates(
    *,
    cache: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]],
    names: list[str],
    batch_size: int,
    mask: torch.Tensor | None,
    canonical_length: int,
    sequence_alignment: str,
    activation_pooling: str,
) -> dict[str, tuple[torch.Tensor | None, torch.Tensor | None]]:
    updates: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for layer_name in names:
        in_tensor, out_tensor = cache[layer_name]
        flattened: list[torch.Tensor | None] = []
        for tensor in (in_tensor, out_tensor):
            if tensor is None:
                flattened.append(None)
                continue
            tokens = _tokens_batch_first(tensor, batch_size)
            tokens = _align_tokens_to_length(tokens, canonical_length, sequence_alignment)
            if activation_pooling == "masked_mean":
                flattened.append(_masked_mean_examples(tokens, mask))
            else:
                flattened.append(_flatten_masked_tokens(tokens, mask))
        updates[layer_name] = (flattened[0], flattened[1])
    return updates


def _sample_token_mask(valid: torch.Tensor, cap: int, generator: torch.Generator) -> torch.Tensor:
    """Draw valid tokens without replacement, once per example for both models."""
    selected = torch.zeros_like(valid, dtype=torch.bool)
    for index, row in enumerate(valid):
        positions = row.nonzero(as_tuple=True)[0]
        if positions.numel() > cap:
            positions = positions[torch.randperm(positions.numel(), generator=generator)[:cap]]
        selected[index, positions] = True
    return selected


def _validate_paired_text_batch(source_batch, target_batch):
    if not all(isinstance(batch, Mapping) and torch.is_tensor(batch.get("input_ids")) for batch in (source_batch, target_batch)):
        raise ValueError("Qwen OTLA requires paired batches with input_ids.")
    source_ids, target_ids = (batch["input_ids"].detach().cpu() for batch in (source_batch, target_batch))
    if source_ids.ndim != 2 or source_ids.shape != target_ids.shape:
        raise ValueError("Qwen OTLA requires corresponding token positions and equal sequence shapes.")
    masks = [batch_attention_mask(batch) for batch in (source_batch, target_batch)]
    masks = [torch.ones_like(ids, dtype=torch.bool) if mask is None else mask for ids, mask in zip((source_ids, target_ids), masks, strict=True)]
    if any(mask.shape != source_ids.shape for mask in masks) or not torch.equal(*masks):
        raise ValueError("Qwen OTLA requires equal source and target valid-token masks.")
    if not masks[0].any(dim=1).all():
        raise ValueError("Qwen OTLA requires non-empty content in every sequence.")
    canonical = [batch.get("_otla_token_ids") for batch in (source_batch, target_batch)]
    if (canonical[0] is None) != (canonical[1] is None):
        raise ValueError("Qwen OTLA token correspondence metadata must be supplied for both models.")
    if canonical[0] is None:
        canonical = [source_ids, target_ids]
    else:
        canonical = [ids.detach().cpu() for ids in canonical]
    if any(ids.shape != source_ids.shape for ids in canonical) or not torch.equal(canonical[0][masks[0]], canonical[1][masks[1]]):
        raise ValueError("Qwen OTLA requires corresponding source/target content tokens; incompatible tokenization.")
    labels = [batch.get("labels") for batch in (source_batch, target_batch)]
    if all(torch.is_tensor(value) for value in labels):
        if any(value.shape != source_ids.shape for value in labels):
            raise ValueError("Qwen OTLA labels must have the same shape as content token IDs.")
        supervised = [(value.detach().cpu() != -100) & mask for value, mask in zip(labels, masks, strict=True)]
        if not torch.equal(*supervised):
            raise ValueError("Qwen OTLA requires corresponding supervised token positions.")
        if source_batch.get("_otla_token_ids") is None:
            same_labels = torch.equal(labels[0].detach().cpu()[supervised[0]], labels[1].detach().cpu()[supervised[1]])
        else:
            same_labels = all(torch.equal(value.detach().cpu()[valid], ids[valid])
                              for value, valid, ids in zip(labels, supervised, (source_ids, target_ids), strict=True))
        if not same_labels:
            raise ValueError("Qwen OTLA requires corresponding source and target causal-LM labels.")

def _collect_otla_activation_rows(
    *,
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_dataloader: Iterable[Any],
    target_dataloader: Iterable[Any],
    source_layer_names: list[str],
    target_layer_names: list[str],
    device: str,
    max_batches: int,
    sequence_alignment: str,
    activation_dtype: torch.dtype,
    signal: str,
    max_rows: int | None,
    seed: int,
    source_layer_domains: Mapping[str, str] | None = None,
    target_layer_domains: Mapping[str, str] | None = None,
    tokens_per_example: int | None = None,
    gradient_output: bool = False,
    source_recipe=None,
    target_recipe=None,
) -> tuple[dict[str, _LayerRows], dict[str, _LayerRows]]:
    if gradient_output and (source_recipe is None or target_recipe is None):
        raise ValueError("Gradient OTLA requires source_recipe and target_recipe.")
    is_qwen = getattr(getattr(source_model, "config", None), "model_type", None) in {"qwen2", "qwen3"}
    if is_qwen:
        try:
            lengths = [len(loader) for loader in (source_dataloader, target_dataloader)]
        except TypeError:
            lengths = None
        if lengths is not None and (lengths[0] != lengths[1] or min(lengths) < int(max_batches)):
            raise ValueError("Qwen OTLA requires equal loader lengths and enough calibration batches for num_batches.")
        identities = [getattr(getattr(loader, "dataset", None), "sample_ids", None) for loader in (source_dataloader, target_dataloader)]
        if any(value is not None for value in identities) and identities[0] != identities[1]:
            raise ValueError("Qwen OTLA loaders must contain the same examples in the same order.")
    source_module_map = dict(source_model.named_modules())
    target_module_map = dict(target_model.named_modules())
    capture_input = signal in {"input", "input_and_output"}
    capture_output = signal in {"output", "input_and_output"}

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    token_generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if tokens_per_example is not None and (type(tokens_per_example) is not int or tokens_per_example <= 0):
        raise ValueError("otla_tokens_per_example must be a positive integer or null.")

    max_rows_value = int(max_rows) if max_rows is not None and int(max_rows) > 0 else None
    source_domains: dict[str, list[str]] = {}
    target_domains: dict[str, list[str]] = {}
    for name in source_layer_names:
        parsed = _parse_resblock_layer_name(name)
        fallback_domain = parsed[0] if parsed is not None else name
        domain = (source_layer_domains or {}).get(name, fallback_domain)
        source_domains.setdefault(domain, []).append(name)
    for name in target_layer_names:
        parsed = _parse_resblock_layer_name(name)
        fallback_domain = parsed[0] if parsed is not None else name
        domain = (target_layer_domains or {}).get(name, fallback_domain)
        target_domains.setdefault(domain, []).append(name)
    paired_samplers = {
        domain: _PairedRowSampler(max_rows=max_rows_value, generator=generator)
        for domain in sorted(set(source_domains).intersection(target_domains))
    }
    source_rows = {
        name: _LayerRows(
            in_rows=_RowReservoir(max_rows=max_rows_value, generator=generator),
            out_rows=_RowReservoir(max_rows=max_rows_value, generator=generator),
        )
        for name in source_layer_names
    }
    target_rows = {
        name: _LayerRows(
            in_rows=_RowReservoir(max_rows=max_rows_value, generator=generator),
            out_rows=_RowReservoir(max_rows=max_rows_value, generator=generator),
        )
        for name in target_layer_names
    }

    source_batch_cache: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    target_batch_cache: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    source_hooks = []
    target_hooks = []

    def _capture(
        inputs: Any,
        output: Any,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
        in_tensor = inputs[0] if capture_input and inputs else None
        out_tensor = _extract_tensor(output) if capture_output and not gradient_output else None
        captured_input = (
            in_tensor.detach().to(device="cpu", dtype=activation_dtype)
            if torch.is_tensor(in_tensor) and torch.is_floating_point(in_tensor) and in_tensor.dim() in {2, 3, 4}
            else None
        )
        captured_output = (
            out_tensor.detach().to(device="cpu", dtype=activation_dtype)
            if out_tensor is not None and torch.is_floating_point(out_tensor) and out_tensor.dim() in {2, 3, 4}
            else None
        )
        if captured_input is None and captured_output is None:
            return None
        return captured_input, captured_output

    def _capture_gradient(output, cache, layer_name):
        tensor = _extract_tensor(output)
        if tensor is None or not tensor.requires_grad:
            raise ValueError(f"Gradient OTLA requires differentiable output at {layer_name}.")
        def save_gradient(grad):
            in_rows, _ = cache.get(layer_name, (None, None))
            cache[layer_name] = (in_rows, grad.detach().to(device="cpu", dtype=activation_dtype))
        tensor.register_hook(save_gradient)

    def _run_recipe(model, recipe, batch, cache):
        model.to(device)
        model.zero_grad(set_to_none=True)
        try:
            # Gradient matching needs a full backward graph, unlike activation
            # matching. Keep saved tensors on CPU without changing the loss or
            # splitting the calibration batch (which can change gradients).
            with torch.autograd.graph.save_on_cpu():
                loss, _ = recipe(model, batch)
                if not bool(torch.isfinite(loss).all()):
                    raise ValueError("Gradient OTLA requires a finite calibration loss.")
                loss.sum().backward()
            missing = [name for name, (_, grad) in cache.items() if grad is None]
            if missing:
                raise ValueError(f"Gradient OTLA loss is disconnected from layers: {missing}")
        finally:
            model.zero_grad(set_to_none=True)
            model.to("cpu")

    for name in source_layer_names:
        if name not in source_module_map:
            continue

        def _source_hook(module, inputs, output, layer_name=name):
            del module
            captured = _capture(inputs, output)
            if captured is not None:
                source_batch_cache[layer_name] = captured
            if gradient_output:
                source_batch_cache.setdefault(layer_name, (None, None))
                _capture_gradient(output, source_batch_cache, layer_name)

        source_hooks.append(source_module_map[name].register_forward_hook(_source_hook))

    for name in target_layer_names:
        if name not in target_module_map:
            continue

        def _target_hook(module, inputs, output, layer_name=name):
            del module
            captured = _capture(inputs, output)
            if captured is not None:
                target_batch_cache[layer_name] = captured
            if gradient_output:
                target_batch_cache.setdefault(layer_name, (None, None))
                _capture_gradient(output, target_batch_cache, layer_name)

        target_hooks.append(target_module_map[name].register_forward_hook(_target_hook))

    # Gradient collection runs source and target sequentially; only the active
    # model needs to occupy GPU memory.
    training_states = [(module, module.training) for model in (source_model, target_model) for module in model.modules()]
    processed_batches = 0

    try:
        source_model.to("cpu" if gradient_output or is_qwen else device)
        target_model.to("cpu" if gradient_output or is_qwen else device)
        source_model.eval()
        target_model.eval()
        with torch.set_grad_enabled(gradient_output):
            for batch_idx, (source_batch, target_batch) in enumerate(
                zip(source_dataloader, target_dataloader, strict=is_qwen)
            ):
                if batch_idx >= int(max_batches):
                    break
                source_batch_cache.clear()
                target_batch_cache.clear()
                if is_qwen:
                    _validate_paired_text_batch(source_batch, target_batch)

                source_images = _batch_images(source_batch).to(device)
                target_images = _batch_images(target_batch).to(device)
                source_batch_size = int(source_images.shape[0])
                target_batch_size = int(target_images.shape[0])
                if source_batch_size != target_batch_size:
                    raise ValueError(
                        "Paired OTLA calibration requires equal source and target batch sizes. "
                        f"Got source={source_batch_size}, target={target_batch_size}."
                    )
                if gradient_output:
                    _run_recipe(source_model, source_recipe, source_batch, source_batch_cache)
                    _run_recipe(target_model, target_recipe, target_batch, target_batch_cache)
                else:
                    for model, batch in ((source_model, source_batch), (target_model, target_batch)):
                        if is_qwen:
                            model.to(device)
                        try:
                            _forward_calibration_batch(model, batch, device)
                        finally:
                            if is_qwen:
                                model.to("cpu")
                processed_batches += 1

                source_mask = batch_attention_mask(source_batch)
                target_mask = batch_attention_mask(target_batch)

                for domain, sampler in paired_samplers.items():
                    active_source_names = [name for name in source_domains[domain] if name in source_batch_cache]
                    active_target_names = [name for name in target_domains[domain] if name in target_batch_cache]
                    if not active_source_names and not active_target_names:
                        continue
                    if not active_source_names or not active_target_names:
                        raise ValueError(
                            f"Paired OTLA domain {domain!r} executed in only one model; "
                            "source and target activation rows cannot be paired."
                        )

                    canonical_tensor = next(
                        tensor
                        for name in active_target_names
                        for tensor in target_batch_cache[name]
                        if tensor is not None
                    )
                    canonical_tokens = _tokens_batch_first(canonical_tensor, target_batch_size)
                    canonical_length = int(canonical_tokens.shape[1])
                    validity_template = torch.empty((source_batch_size, canonical_length, 1))
                    source_valid = _token_valid_mask(source_mask, validity_template)
                    target_valid = _token_valid_mask(target_mask, validity_template)
                    if not torch.equal(source_valid, target_valid):
                        raise ValueError(
                            f"Paired OTLA domain {domain!r} has different source and target valid-token masks."
                        )
                    selection_mask = source_valid
                    if tokens_per_example is not None:
                        selection_mask = _sample_token_mask(source_valid, tokens_per_example, token_generator)

                    source_updates = _flatten_otla_activation_updates(
                        cache=source_batch_cache,
                        names=active_source_names,
                        batch_size=source_batch_size,
                        mask=selection_mask,
                        canonical_length=canonical_length,
                        sequence_alignment=sequence_alignment,
                        activation_pooling="tokens",
                    )
                    target_updates = _flatten_otla_activation_updates(
                        cache=target_batch_cache,
                        names=active_target_names,
                        batch_size=target_batch_size,
                        mask=selection_mask,
                        canonical_length=canonical_length,
                        sequence_alignment=sequence_alignment,
                        activation_pooling="tokens",
                    )
                    row_counts = {
                        int(rows.shape[0])
                        for updates in (source_updates, target_updates)
                        for in_rows, out_rows in updates.values()
                        for rows in (in_rows, out_rows)
                        if rows is not None
                    }
                    if len(row_counts) != 1:
                        raise ValueError(
                            f"Paired OTLA domain {domain!r} produced inconsistent activation row counts: "
                            f"{sorted(row_counts)}."
                        )
                    row_count = next(iter(row_counts))
                    if row_count == 0:
                        continue
                    selection = sampler.select(row_count)
                    for layer_name, (in_rows, out_rows) in source_updates.items():
                        source_rows[layer_name].update(in_rows, out_rows, selection=selection)
                    for layer_name, (in_rows, out_rows) in target_updates.items():
                        target_rows[layer_name].update(in_rows, out_rows, selection=selection)
    finally:
        _remove_hooks(source_hooks)
        _remove_hooks(target_hooks)
        if is_qwen:
            source_model.zero_grad(set_to_none=True)
            target_model.zero_grad(set_to_none=True)
            source_model.to("cpu")
            target_model.to("cpu")
            for module, training in training_states:
                module.training = training

    if processed_batches == 0:
        raise ValueError("No support batches were processed while collecting OTLA activations.")
    if is_qwen and processed_batches < int(max_batches):
        raise ValueError("Qwen OTLA calibration supplied fewer batches than requested.")
    if is_qwen and any(sampler.total_seen < 2 for sampler in paired_samplers.values()):
        raise ValueError("Qwen OTLA CKA requires at least two paired calibration rows.")

    source_model.to("cpu")
    target_model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return source_rows, target_rows


def _select_otla_source_indices(weights: torch.Tensor, *, top_p: float) -> list[int]:
    if not 0.0 < top_p <= 1.0:
        raise ValueError("OTLA top_p must be in the interval (0, 1].")
    order = torch.argsort(weights, descending=True)
    cumulative_mass = torch.cumsum(weights[order], dim=0)
    cutoff = int(torch.searchsorted(cumulative_mass, cumulative_mass.new_tensor(top_p)).item())
    return sorted(order[:cutoff + 1].tolist())


def _otla_matching_from_similarity(
    similarity: torch.Tensor,
    *,
    source_entries: list[tuple[int, str]],
    target_entries: list[tuple[int, str]],
    reg: float = 0.005,
    top_p: float = 0.99,
    is_qwen: bool = False,
) -> LayerMatching:
    n_src, n_tgt = similarity.shape
    cost = 1.0 - torch.nan_to_num(similarity, nan=-1.0).clamp(min=-1.0, max=1.0)
    if n_src > 1 and n_tgt > 1:
        src_pos = torch.linspace(0.0, 1.0, n_src)
        tgt_pos = torch.linspace(0.0, 1.0, n_tgt)
        cost = cost + (src_pos[:, None] - tgt_pos[None, :]).abs()

    result = solve_otla_transport(
        cost, reg=reg, a=torch.ones(n_src) / n_src, b=torch.ones(n_tgt) / n_tgt,
        is_qwen=is_qwen,
    )
    column_mass = result.plan.sum(dim=0, keepdim=True)
    # Apply the mass floor before top-p. Tiny columns may retain every
    # source, so normalize the selected weights after filtering.
    weights = result.plan / column_mass.clamp_min(1e-12)
    matching: LayerMatching = {}
    for j, (_, target_layer) in enumerate(target_entries):
        column = weights[:, j]
        indices = _select_otla_source_indices(column, top_p=top_p)
        retained = column[indices]
        total = float(retained.sum().item())
        if total <= 0:
            indices = [int(column.argmax().item())]
            retained = column.new_ones(1)
        else:
            retained = retained / total
        matching[target_layer] = [(source_entries[i][1], float(w)) for i, w in zip(indices, retained.tolist(), strict=True)]

    return matching

def build_otla_layer_matching(
    *,
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_dataloader: Iterable[Any],
    target_dataloader: Iterable[Any],
    device: str,
    max_batches: int,
    sequence_alignment: str,
    activation_dtype: torch.dtype = torch.float32,
    source_recipe=None,
    target_recipe=None,
    gradient_output: bool = False,
    reg: float = 0.005,
    top_p: float = 0.99,
    max_rows: int | None = 16384,
    cka_device: str | None = None,
    tokens_per_example: int | None = None,
    seed: int = 0,
    topology_adapter: LinearTopologyAdapter | None = None,
    grouping: str = "independent",
) -> LayerMatching:
    if gradient_output and (source_recipe is None or target_recipe is None):
        raise ValueError("Gradient OTLA requires source_recipe and target_recipe.")
    source_topology, target_topology = matching_topologies(source_model, target_model, topology_adapter=topology_adapter)
    source_groups, target_groups = source_topology.groups, target_topology.groups
    is_qwen = getattr(getattr(source_model, "config", None), "model_type", None) in {"qwen2", "qwen3"}
    if is_qwen and (not source_groups or set(source_groups) != set(target_groups)):
        raise ValueError("Qwen OTLA requires all target projection roles in the source topology.")
    group_keys = sorted(set(source_groups).intersection(target_groups))
    if grouping not in {"independent", "qkv"} or (grouping == "qkv" and not is_qwen):
        raise ValueError("OTLA grouping must be independent, or qkv for Qwen.")
    qkv_groups = []
    if grouping == "qkv":
        suffixes = (".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj")
        for prefix in sorted({key[0] for key in group_keys if key[1] in suffixes}):
            roles = sorted((prefix, suffix) for suffix in suffixes)
            for groups in (source_groups, target_groups):
                if any(role not in groups for role in roles):
                    raise ValueError("QKV grouping requires all three attention projections.")
                grids = [[rank for rank, _ in groups[role]] for role in roles]
                if any(grid != grids[0] for grid in grids):
                    raise ValueError("QKV grouping requires identical depth grids.")
            qkv_groups.append(roles)
        if not qkv_groups:
            raise ValueError("QKV grouping requires split attention projections.")
    if not group_keys:
        return build_linear_layer_matching(source_model, target_model, "nearest_depth", topology_adapter=topology_adapter)

    model_device = torch.device(device)
    if cka_device not in (None, "cuda", "cpu"):
        raise ValueError("OTLA CKA device must be cuda or cpu.")
    if cka_device is None or cka_device == model_device.type:
        cka_compute_device = model_device
    else:
        cka_compute_device = torch.device(cka_device)
    if cka_compute_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable for OTLA CKA. Set protocol.otla_cka_device=cpu.")

    source_domains = {name: key[0] for key in group_keys for _, name in source_groups[key]}
    target_domains = {name: key[0] for key in group_keys for _, name in target_groups[key]}
    source_rows, target_rows = _collect_otla_activation_rows(
        source_model=source_model, target_model=target_model,
        source_dataloader=source_dataloader, target_dataloader=target_dataloader,
        source_layer_names=list(source_domains), target_layer_names=list(target_domains),
        device=device, max_batches=max_batches, sequence_alignment=sequence_alignment,
        activation_dtype=activation_dtype, signal="output", max_rows=max_rows, seed=seed,
        source_layer_domains=source_domains, target_layer_domains=target_domains,
        tokens_per_example=tokens_per_example,
        gradient_output=gradient_output, source_recipe=source_recipe, target_recipe=target_recipe,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def cka_stats(rows_by_layer, entries):
        stats = {}
        for _, name in entries:
            reservoir = rows_by_layer[name].out_rows
            if reservoir.rows is not None:
                if is_qwen and reservoir.rows.shape[0] < 2:
                    raise ValueError(f"Qwen OTLA CKA requires at least two paired rows at {name}.")
                # CKA statistics are computed on the configured device, then
                # staged on CPU. Holding all normalized layers on CUDA scales
                # memory with depth, even though each score needs only two.
                stats[name] = _linear_cka_stats(reservoir.rows.to(cka_compute_device)).to("cpu")
                reservoir.rows = None
        return stats

    similarities = {}
    for group in group_keys:
        source_entries, target_entries = source_groups[group], target_groups[group]
        shape = len(source_entries), len(target_entries)
        scores, valid = torch.zeros(shape, dtype=torch.float32), torch.zeros(shape, dtype=torch.bool)
        source_stats = cka_stats(source_rows, source_entries)
        target_stats = cka_stats(target_rows, target_entries)
        for i, (_, src) in enumerate(source_entries):
            if src not in source_stats:
                continue
            source_stat = source_stats[src].to(cka_compute_device)
            for j, (_, dst) in enumerate(target_entries):
                if dst not in target_stats:
                    continue
                target_stat = target_stats[dst].to(cka_compute_device)
                if source_stat.centered.shape[0] == target_stat.centered.shape[0]:
                    score = _linear_cka_from_stats(source_stat, target_stat)
                else:
                    x, y = _match_row_count(source_stat.centered, target_stat.centered, generator=generator)
                    score = linear_cka(x, y)
                    del x, y
                scores[i, j] = float(score)
                valid[i, j] = True
                del target_stat
            del source_stat
        del source_stats, target_stats
        similarities[group] = scores, valid
    del source_rows, target_rows

    for roles in qkv_groups:
        valid = torch.stack([similarities[role][1] for role in roles]).all(0)
        shared = torch.stack([similarities[role][0] for role in roles]).mean(0)
        shared = torch.where(valid, shared, torch.zeros_like(shared))
        for role in roles:
            similarities[role] = shared, valid

    matching: LayerMatching = {}
    for group, (scores, valid) in similarities.items():
        source_entries, target_entries = source_groups[group], target_groups[group]
        if not (bool(valid.any(dim=0).all()) and bool(valid.any(dim=1).all())):
            if is_qwen or len(source_entries) != len(target_entries):
                raise ValueError(f"OTLA has missing calibration signals for projection role {group}.")
            # Equal-depth roles outside the calibrated tower preserve same-rank pairs.
            matching.update(nearest_depth_pairs(source_entries, target_entries))
            continue
        matching.update(_otla_matching_from_similarity(
            scores, source_entries=source_entries, target_entries=target_entries, reg=reg, top_p=top_p,
            is_qwen=is_qwen,
        ))

    if not is_qwen:
        for layer in sorted(source_topology.passthrough_layers & target_topology.passthrough_layers):
            matching[layer] = [(layer, 1.0)]
    return matching
