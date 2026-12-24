from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ...models.patch_openclip_attention import merge_openclip_vit_attn
from ..base import TensorDict
from ..registry import register
from . import theseus as _t
from .calibration import batch_attention_mask, center_activations
from .depth_transport import depth_align_task_vector
from .layer_matching.baselines import build_linear_layer_matching
from .layer_matching.kernel import build_kernel_layer_matching
from .layer_matching.namespaces import matching_for_calibration
from .layer_matching.otla import build_otla_layer_matching
from .layer_matching.resolver import is_kernel_mode, is_otla_mode
from .layer_matching.types import LayerMatching

logger = logging.getLogger(__name__)

_VISUAL_PREFIX = "visual."
_ZERO_KEYS = {"class_embedding", "positional_embedding", "conv1.weight"}


class _BiCoHook:
    """Register forward hooks for input activations and backward hooks for output gradients."""

    def __init__(self, model: torch.nn.Module, *, capture_input_gradients: bool = True):
        self.capture_input_gradients = capture_input_gradients
        self.model = _t._visual_module(model)
        self.inputs: dict[str, torch.Tensor] = {}
        self.projection_input: torch.Tensor | None = None
        self.in_grads: dict[str, torch.Tensor] = {}
        self.out_grads: dict[str, torch.Tensor] = {}
        self._forward_handles: list[Any] = []
        self._backward_handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        if not _t._is_qwen(self.model):
            self._forward_handles.append(self.model.register_forward_hook(self._make_forward_hook("")))
            self._backward_handles.append(self.model.register_full_backward_hook(self._make_backward_hook("")))
        for name, module in _t._calibration_modules(self.model):
            if name == "":
                continue
            if list(module.parameters(recurse=False)):
                self._forward_handles.append(module.register_forward_hook(self._make_forward_hook(name)))
                self._backward_handles.append(module.register_full_backward_hook(self._make_backward_hook(name)))

    def _make_forward_hook(self, name: str):
        def hook_fn(module, inputs, output):
            inp = inputs[0] if isinstance(inputs, (tuple, list)) and inputs else inputs
            if torch.is_tensor(inp) and torch.is_floating_point(inp):
                self.inputs[name] = inp.detach().cpu()
            if name == "ln_post" and torch.is_tensor(output):
                projected_input = output.detach()
                if projected_input.ndim == 3 and hasattr(self.model, "_global_pool"):
                    if getattr(self.model, "attn_pool_contrastive", None) is not None:
                        raise ValueError("BiCo projection calibration does not support contrastive attention pooling.")
                    projected_input, _ = self.model._global_pool(projected_input)
                self.projection_input = projected_input.cpu()

        return hook_fn

    def _make_backward_hook(self, name: str):
        def hook_fn(module, grad_input, grad_output):
            if grad_output is not None and grad_output[0] is not None:
                self.out_grads[name] = grad_output[0].detach().cpu()
            if self.capture_input_gradients and grad_input is not None and grad_input[0] is not None:
                self.in_grads[name] = grad_input[0].detach().cpu()

        return hook_fn

    def clear(self) -> None:
        self.projection_input = None
        self.inputs.clear()
        self.in_grads.clear()
        self.out_grads.clear()

    def remove(self) -> None:
        for handle in self._forward_handles:
            handle.remove()
        for handle in self._backward_handles:
            handle.remove()
        self.clear()


def _collect_batch(
    model: torch.nn.Module,
    recipe,
    batch: Any,
    hook: _BiCoHook,
    *,
    device: torch.device,
    mark_inputs_grad: bool = False,
) -> None:
    """Run forward + backward on one model/batch and populate hook."""
    model.to(device)
    model.zero_grad(set_to_none=True)
    try:
        # Hooks already store statistics on CPU, but autograd otherwise retains
        # the entire visual backbone's saved tensors on GPU until backward.
        with torch.set_grad_enabled(True), torch.autograd.graph.save_on_cpu():
            if mark_inputs_grad:
                imgs = _t._extract_model_inputs(batch)
                if torch.is_tensor(imgs) and torch.is_floating_point(imgs):
                    imgs.requires_grad_(True)
            loss, _ = recipe(model, batch)
            if loss.dim() > 0:
                loss = loss.sum()
            loss.backward()
    finally:
        model.zero_grad(set_to_none=True)


def _matched_tensors(
    source_tensors: Mapping[str, torch.Tensor],
    target_tensors: Mapping[str, torch.Tensor],
    layer_matching: LayerMatching | None,
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    """Yield source/target tensors using the selected weighted layer assignments."""
    for target_name, target_tensor in target_tensors.items():
        source_entries = None if layer_matching is None else layer_matching.get(target_name)
        if source_entries:
            source_parts: list[tuple[torch.Tensor, float]] = []
            for source_name, weight in source_entries:
                source_tensor = source_tensors.get(source_name)
                if source_tensor is None:
                    source_parts = []
                    break
                source_parts.append((source_tensor, float(weight)))
            if source_parts:
                source_tensor = torch.zeros_like(source_parts[0][0], dtype=torch.float32)
                for part, weight in source_parts:
                    if part.shape != source_tensor.shape:
                        raise ValueError(
                            "BiCo layer matching requires matched source activations with equal shapes. "
                            f"Target layer: {target_name}."
                        )
                    source_tensor.add_(part.float(), alpha=weight)
                yield target_name, source_tensor, target_tensor
            continue

        source_tensor = source_tensors.get(target_name)
        if source_tensor is not None:
            yield target_name, source_tensor, target_tensor


def collect_bilinear_statistics(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_dataloader: Iterable[Any],
    target_dataloader: Iterable[Any],
    source_recipe,
    target_recipe,
    *,
    device: str | torch.device,
    seq_align: str,
    n_batches: int | None,
    seed: int = 0,
    batch_size: int | None = None,
    layer_matching: LayerMatching | None = None,
) -> dict[str, _t.ActivationStore]:
    """
    Collect input activation statistics and output-gradient statistics.

    Source and target are processed sequentially on GPU to minimise peak memory.
    Only one model is on GPU at a time.

    Returns a dict with keys:
      {module_name}.in  -> ActivationStore (input activations)
      {module_name}.out -> ActivationStore (output gradients)
    """
    registry: dict[str, _t.ActivationStore] = {}
    # Standard BiCo uses forward inputs and output gradients only.
    source_hook = _BiCoHook(source_model, capture_input_gradients=False)
    target_hook = _BiCoHook(target_model, capture_input_gradients=False)
    dev = _t._resolve_device(device)

    cpu_device = torch.device("cpu")

    # Move both models off GPU initially
    source_model.to(cpu_device)
    target_model.to(cpu_device)

    try:
        iterator = _t._iter_random_dataset_batches(
            source_dataloader,
            target_dataloader,
            n_batches=n_batches,
            seed=seed,
            batch_size=batch_size,
        )
        if iterator is None:
            iterator = zip(source_dataloader, target_dataloader, strict=True)

        for idx, (source_batch, target_batch) in enumerate(iterator):
            if n_batches is not None and idx >= n_batches:
                break

            source_imgs = _t._extract_model_inputs(source_batch).to(dev)
            target_imgs = _t._extract_model_inputs(target_batch).to(dev)
            if source_imgs.shape[0] != target_imgs.shape[0]:
                raise ValueError(
                    "BiCo calibration expects aligned batch sizes. "
                    f"Got {source_imgs.shape[0]} and {target_imgs.shape[0]}."
                )
            del source_imgs, target_imgs

            # Release both previous batches before the large source forward.
            target_hook.clear()
            # Source: forward + backward on GPU
            source_hook.clear()
            _collect_batch(source_model, source_recipe, source_batch, source_hook, device=dev)
            source_model.to(cpu_device)
            torch.cuda.empty_cache()

            # Target: forward + backward on GPU
            target_hook.clear()
            _collect_batch(target_model, target_recipe, target_batch, target_hook, device=dev)
            target_model.to(cpu_device)
            torch.cuda.empty_cache()

            if source_hook.projection_input is not None and target_hook.projection_input is not None:
                src_rows, tgt_rows = _t._align_features(
                    source_hook.projection_input, target_hook.projection_input, mode=seq_align
                )
                registry.setdefault("__projection__.in", _t.ActivationStore()).update(src_rows, tgt_rows)

            for key, source_input, target_input in _matched_tensors(source_hook.inputs, target_hook.inputs, layer_matching):
                src_rows, tgt_rows = _t._align_features(source_input, target_input, mode=seq_align,
                    source_mask=batch_attention_mask(source_batch),
                    target_mask=batch_attention_mask(target_batch),
                )
                reg_key = f"{key}.in"
                store = registry.setdefault(
                    reg_key,
                    _t.ActivationStore(),
                )
                store.update(src_rows, tgt_rows)

            for key, source_grad, target_grad in _matched_tensors(source_hook.out_grads, target_hook.out_grads, layer_matching):
                src_rows, tgt_rows = _t._align_features(source_grad, target_grad, mode=seq_align,
                    source_mask=batch_attention_mask(source_batch),
                    target_mask=batch_attention_mask(target_batch),
                )
                reg_key = f"{key}.out"
                store = registry.setdefault(
                    reg_key,
                    _t.ActivationStore(),
                )
                store.update(src_rows, tgt_rows)

    finally:
        source_hook.remove()
        target_hook.remove()
        source_model.to(cpu_device)
        target_model.to(cpu_device)

    return registry


@dataclass(frozen=True)
class BiCoRebase:
    """
    BiCo (Bilinear Coordinate Alignment) rebase method.

    Transport:  delta_B = R_out^T @ delta_A @ R_in
      R_in  = Procrustes map from source→target input activations
      R_out = Procrustes map from source→target output (dL/dy) gradients

    Uses output gradients for the output-side map.
    """

    name: str = "bico"

    def prepare(
        self,
        *,
        source_model: torch.nn.Module,
        target_model: torch.nn.Module,
        source_dataloader: Iterable[Any],
        target_dataloader: Iterable[Any],
        source_recipe,
        target_recipe,
        target_base: Mapping[str, torch.Tensor] | None = None,
        delta: Mapping[str, torch.Tensor] | None = None,
        device: str = "cuda",
        seq_align: str = "interpolate2d",
        experiment: str | None = None,
        direction: str | None = None,
        transport_bias: bool | None = None,
        n_batches: int | None = None,
        num_batches: int | None = None,
        seed: int = 0,
        batch_size: int | None = None,
        layer_matching: str | LayerMatching | None = None,
        kernel_size: int = 4,
        activation_pooling: str = "tokens",
        otla_grouping: str = "independent",
        otla_reg: float = 0.005,
        otla_top_p: float = 0.99,
        otla_max_rows: int | None = 16384,
        otla_cka_device: str | None = None,
        otla_tokens_per_example: int | None = None,
        activation_dtype: torch.dtype = torch.float32,
        topology_adapter: Any = None,
        patch_qkv: bool = True,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> dict[str, Any]:
        _t._validate_text_matching(source_model, target_model, layer_matching)
        center_acts = center_activations(
            self.name, layer_matching if isinstance(layer_matching, str) else None,
            is_qwen=_t._is_qwen(source_model), experiment=experiment, direction=direction,
        )
        split_qkv = kwargs.pop("split_qkv", None)
        if split_qkv is not None:
            patch_qkv = bool(split_qkv)
        transform_granularity = str(kwargs.pop("transform_granularity", "param")).strip().lower()
        if transform_granularity != "param":
            raise ValueError("BiCo transform_granularity support currently requires 'param'.")
        del kwargs

        if n_batches is None:
            n_batches = num_batches
        log_prefix = f"[{self.name}]"

        if verbose:
            print(
                f"{log_prefix} prepare: start "
                f"(seq_align={seq_align}, center_acts={center_acts}, "
                f"n_batches={n_batches}, seed={int(seed)})"
            )

        patched_source = 0
        patched_target = 0
        if patch_qkv:
            if verbose:
                print(f"{log_prefix} prepare: patching fused qkv blocks if needed")
            patched_source = _t._split_fused_qkv_if_needed(source_model)
            patched_target = _t._split_fused_qkv_if_needed(target_model)
            if patched_source > 0 or patched_target > 0:
                logger.info(
                    "%s prepare: split fused qkv attention blocks (source=%d, target=%d)",
                    self.name,
                    patched_source,
                    patched_target,
                )
        elif verbose:
            print(f"{log_prefix} prepare: patch_qkv disabled")

        activation_registry: dict[str, _t.ActivationStore] = {}
        transforms_by_key: dict[str, _t._LayerTransform] = {}
        matching: LayerMatching | None = None
        layer_matching_mode = "identity"
        split_fused_qkv = bool(patch_qkv and (patched_source > 0 or patched_target > 0))
        unpatched_source = 0
        unpatched_target = 0

        try:
            if isinstance(layer_matching, Mapping):
                matching = {
                    str(target_layer): [(str(source_layer), float(weight)) for source_layer, weight in source_layers]
                    for target_layer, source_layers in layer_matching.items()
                }
                layer_matching_mode = "provided"
            elif layer_matching is not None and layer_matching != "block_extension":
                layer_matching_mode = str(layer_matching)
                if is_otla_mode(layer_matching_mode):
                    if n_batches is None:
                        try:
                            n_batches = int(len(source_dataloader))  # type: ignore[arg-type]
                        except Exception as exc:
                            raise ValueError(
                                "BiCo OTLA requires num_batches/n_batches for loaders without a length."
                            ) from exc
                    if not isinstance(activation_dtype, torch.dtype):
                        dtype_name = str(activation_dtype).strip().lower().replace("torch.", "")
                        dtype_aliases = {
                            "float32": torch.float32,
                            "fp32": torch.float32,
                            "float16": torch.float16,
                            "fp16": torch.float16,
                            "bfloat16": torch.bfloat16,
                            "bf16": torch.bfloat16,
                        }
                        if dtype_name not in dtype_aliases:
                            raise ValueError(f"Unsupported BiCo OTLA activation dtype: {activation_dtype}.")
                        activation_dtype = dtype_aliases[dtype_name]
                    matching_loaders = _t._paired_matching_loaders(
                        source_dataloader, target_dataloader, n_batches=n_batches, seed=seed, batch_size=batch_size,
                    )

                    matching = build_otla_layer_matching(
                        source_model=source_model,
                        target_model=target_model,
                        source_dataloader=matching_loaders[0],
                        target_dataloader=matching_loaders[1],
                        device=str(_t._resolve_device(device)),
                        max_batches=int(n_batches),
                        sequence_alignment=str(seq_align),
                        activation_dtype=activation_dtype,
                        source_recipe=source_recipe,
                        target_recipe=target_recipe,
                        grouping=otla_grouping,
                        reg=float(otla_reg),
                        top_p=float(otla_top_p),
                        gradient_output=True,
                        max_rows=otla_max_rows,
                        cka_device=otla_cka_device,
                        tokens_per_example=otla_tokens_per_example,
                        seed=int(seed),
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError("BiCo OTLA did not produce any source-to-target layer matches.")

                elif is_kernel_mode(layer_matching_mode):
                    matching = build_kernel_layer_matching(
                        source_model=_t._visual_module(source_model),
                        target_model=_t._visual_module(target_model),
                        kernel_size=kernel_size,
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError("BiCo kernel did not produce any source-to-target layer matches.")
                else:
                    matching = build_linear_layer_matching(
                        source_model=_t._visual_module(source_model),
                        target_model=_t._visual_module(target_model),
                        mode=layer_matching_mode,
                        seed=int(seed),
                        topology_adapter=topology_adapter,
                    )
                    if not matching:
                        raise ValueError(
                            f"BiCo {layer_matching_mode!r} did not produce any source-to-target layer matches."
                        )

            matching = matching_for_calibration(matching, source_model, target_model)

            if verbose:
                print(f"{log_prefix} prepare: collecting bilinear statistics (input activations + output gradients)")

            activation_registry = collect_bilinear_statistics(
                source_model,
                target_model,
                source_dataloader,
                target_dataloader,
                source_recipe,
                target_recipe,
                device=device,
                seq_align=seq_align,
                n_batches=n_batches,
                seed=int(seed),
                batch_size=batch_size,
                layer_matching=matching,
            )
            if verbose:
                print(f"{log_prefix} prepare: collected activation+gradient entries = {len(activation_registry)}")

            if target_base is not None and delta is not None:
                if verbose:
                    print(f"{log_prefix} prepare: precomputing per-layer transforms")

                visual_key_map = _t._visual_delta_keys(delta)
                target_visual_base = _t._visual_state_dict(target_base)
                visual_delta = {
                    stripped_key: delta[original_key] for stripped_key, original_key in visual_key_map.items()
                }

                if split_fused_qkv:
                    target_visual_base = _t._split_fused_qkv_state(target_visual_base)
                    visual_delta = _t._split_fused_qkv_state(visual_delta)

                source_visual_delta = visual_delta
                if matching is not None:
                    missing_stats = [
                        name for name, entries in matching.items()
                        if name + ".weight" in target_visual_base
                        and any(src + ".weight" in source_visual_delta for src, _ in entries)
                        and (name + ".in" not in activation_registry or name + ".out" not in activation_registry)
                    ]
                    if missing_stats:
                        raise ValueError(f"BiCo matching was not applied to calibration layers: {missing_stats}")
                if matching is not None:
                    visual_delta = depth_align_task_vector(visual_delta, target_visual_base, matching)
                else:
                    visual_delta = {key: value for key, value in visual_delta.items() if key in target_visual_base}

                transforms_by_key = _t._precompute_transforms(
                    target_model=target_model,
                    target_visual_base=target_visual_base,
                    visual_delta=visual_delta,
                    activation_registry=activation_registry,
                    center_acts=center_acts,
                    transport_update_method="procrustes",
                    show_progress=bool(show_progress),
                    method_name=self.name,
                    projection_in_key="__projection__.in",
                )
                _t._validate_qwen_otla_maps(
                    source_model, layer_matching_mode, matching, transforms_by_key, visual_delta,
                )
                if verbose:
                    print(f"{log_prefix} prepare: computed transforms = {len(transforms_by_key)}")
            elif verbose:
                print(f"{log_prefix} prepare: target_base/delta missing, skipping transform precompute")

        finally:
            if patch_qkv and (patched_source > 0 or patched_target > 0):
                try:
                    unpatched_source = int(merge_openclip_vit_attn(_t._visual_module(source_model)))
                    unpatched_target = int(merge_openclip_vit_attn(_t._visual_module(target_model)))
                    if verbose:
                        print(
                            f"{log_prefix} prepare: recomposed fused qkv blocks "
                            f"(source={unpatched_source}, target={unpatched_target})"
                        )
                except Exception as exc:
                    logger.warning("%s prepare: failed to recompose patched attention blocks: %s", self.name, exc)

        if verbose:
            print(f"{log_prefix} prepare: done")


        return {
            "activation_registry": activation_registry,
            "transforms_by_key": transforms_by_key,
            "layer_matching": matching,
            "layer_matching_mode": layer_matching_mode,
            "split_fused_qkv": split_fused_qkv,
            "n_batches": n_batches,
            "patched_source_blocks": patched_source,
            "patched_target_blocks": patched_target,
            "unpatched_source_blocks": unpatched_source,
            "unpatched_target_blocks": unpatched_target,
        }

    def apply(
        self,
        prepared: Mapping[str, Any],
        *,
        target_base: Mapping[str, torch.Tensor],
        delta: Mapping[str, torch.Tensor],
        strict: bool = False,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> TensorDict:
        del kwargs
        log_prefix = f"[{self.name}]"

        if verbose:
            print(f"{log_prefix} apply: start")

        transforms_by_key = prepared.get("transforms_by_key", None)
        if transforms_by_key is None:
            raise ValueError("BiCo prepared payload is missing 'transforms_by_key'.")

        visual_key_map = _t._visual_delta_keys(delta)
        target_visual_base = _t._visual_state_dict(target_base)

        visual_delta = {stripped_key: delta[original_key] for stripped_key, original_key in visual_key_map.items()}

        split_fused_qkv = bool(prepared.get("split_fused_qkv", False))
        if split_fused_qkv:
            target_visual_base_work = _t._split_fused_qkv_state(target_visual_base)
            visual_delta_work = _t._split_fused_qkv_state(visual_delta)
        else:
            target_visual_base_work = target_visual_base
            visual_delta_work = visual_delta

        matching = prepared.get("layer_matching")
        if matching is not None:
            visual_delta_work = depth_align_task_vector(visual_delta_work, target_visual_base_work, matching)
        else:
            visual_delta_work = {
                key: value for key, value in visual_delta_work.items() if key in target_visual_base_work
            }

        if strict and not visual_delta_work:
            raise ValueError("BiCo did not find any visual delta keys to transport.")

        aligned_visual = _t._apply_transforms_to_visual_delta(
            target_visual_base=target_visual_base_work,
            visual_delta=visual_delta_work,
            transforms_by_key=transforms_by_key,
            show_progress=bool(show_progress),
            method_name=self.name,
        )


        if split_fused_qkv:
            aligned_visual = _t._merge_split_qkv_state(aligned_visual, reference=target_visual_base)

        out: TensorDict = {}
        processed: set[str] = set()

        if matching is not None:
            target_key_map = {
                stripped_key: original_key
                for stripped_key, original_key in _t._visual_delta_keys(target_base).items()
                if stripped_key in target_visual_base
            }
        else:
            target_key_map = visual_key_map

        for stripped_key, original_key in target_key_map.items():
            if original_key not in target_base:
                continue
            if stripped_key in aligned_visual:
                out[original_key] = aligned_visual[stripped_key].to(
                    dtype=target_base[original_key].dtype,
                    device=target_base[original_key].device,
                )
            elif original_key in delta:
                out[original_key] = torch.zeros_like(target_base[original_key], device=target_base[original_key].device)
            else:
                continue
            processed.add(original_key)

        for key in delta:
            if key in processed or key not in target_base:
                continue
            out[key] = torch.zeros_like(target_base[key], device=target_base[key].device)

        if strict:
            missing = sorted(set(delta.keys()) - set(out.keys()))
            if missing:
                raise KeyError(f"BiCo did not transport all delta keys. Example: {missing[:10]}")

        if verbose:
            print(f"{log_prefix} apply: done (transported_keys={len(out)})")

        return out

    def transport(
        self,
        *,
        source_base: Mapping[str, torch.Tensor],
        target_base: Mapping[str, torch.Tensor],
        delta: Mapping[str, torch.Tensor],
        strict: bool = False,
        source_model: torch.nn.Module | None = None,
        target_model: torch.nn.Module | None = None,
        source_dataloader: Iterable[Any] | None = None,
        target_dataloader: Iterable[Any] | None = None,
        source_recipe=None,
        target_recipe=None,
        device: str = "cuda",
        seq_align: str = "interpolate2d",
        prepared: Mapping[str, Any] | None = None,
        n_batches: int | None = None,
        num_batches: int | None = None,
        seed: int = 0,
        batch_size: int | None = None,
        patch_qkv: bool = True,
        verbose: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> TensorDict:
        del source_base
        log_prefix = f"[{self.name}]"

        if n_batches is None:
            n_batches = num_batches

        prepared_payload: Mapping[str, Any]
        if prepared is None:
            if source_model is None or target_model is None:
                raise ValueError("BiCo transport requires both source_model and target_model.")
            if source_dataloader is None or target_dataloader is None:
                raise ValueError("BiCo transport requires both source_dataloader and target_dataloader.")
            if source_recipe is None or target_recipe is None:
                raise ValueError("BiCo transport requires both source_recipe and target_recipe.")

            prepared_payload = self.prepare(
                source_model=source_model,
                target_model=target_model,
                source_dataloader=source_dataloader,
                target_dataloader=target_dataloader,
                source_recipe=source_recipe,
                target_recipe=target_recipe,
                target_base=target_base,
                delta=delta,
                device=device,
                seq_align=seq_align,
                n_batches=n_batches,
                seed=int(seed),
                batch_size=batch_size,
                patch_qkv=patch_qkv,
                verbose=bool(verbose),
                show_progress=bool(show_progress),
                **kwargs,
            )
        else:
            prepared_payload = prepared
            if verbose:
                print(f"{log_prefix} transport: using provided prepared payload")

        return self.apply(
            prepared_payload,
            target_base=target_base,
            delta=delta,
            strict=bool(strict),
            verbose=bool(verbose),
            show_progress=bool(show_progress),
        )


register(BiCoRebase())
