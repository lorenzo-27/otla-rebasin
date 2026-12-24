"""Concrete Qwen components for per-weight Block Extension."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
from torch import nn

from ...models.qwen import block_components, content_mask, decoder_set_layers
@dataclass(frozen=True)
class ComponentSpec:
    name: str
    ref_key: str
    kind: Literal["norm_diag", "linear", "fused_slice"]
    slice_index: int | None = None
    residual_aware: bool = False
    blendable_target: bool = False
    # Module name the extender's ``_capture_component_output`` hooks when it differs from ``name``.
    capture_name: str | None = None
    # Position in the residual stream: ``attn_out`` / ``mlp_out`` components can be fitted against a
    # residual-stream target (inputs and already-corrected attention output subtracted).
    stream_role: Literal["attn_out", "mlp_out"] | None = None
    # Which end of a collapsed span the component's reference is read from (``start``: the first block of the
    # span, ``end``: the last one).
    span_anchor: Literal["start", "end"] = "end"


@dataclass(frozen=True)
class AdapterCapabilities:
    residual_target: bool
    target_informed: bool
    correction_scope: bool
    lazy_reference_capture: bool
    zero_projection_baselines: bool


class ComponentAdapter(Protocol):
    family: str
    components: Sequence[ComponentSpec]
    capabilities: AdapterCapabilities

    def layers(self, model: nn.Module) -> nn.ModuleList: ...

    def set_layers(self, model: nn.Module, new_layers: list[nn.Module]) -> None: ...

    def inner_block(self, block: nn.Module) -> nn.Module: ...

    def capture_component_output(
        self,
        model: nn.Module,
        block_idx: int,
        component: str,
        loader: Iterable[Any],
        n_batches: int,
        device: str | torch.device,
    ) -> torch.Tensor: ...

    def capture_component(
        self,
        model: nn.Module,
        block_idx: int,
        spec: ComponentSpec,
        loader: Iterable[Any],
        n_batches: int,
        device: str | torch.device,
    ) -> torch.Tensor: ...

    def capture_block_input(
        self,
        model: nn.Module,
        target: int | str,
        loader: Iterable[Any],
        n_batches: int,
        device: str | torch.device,
    ) -> torch.Tensor: ...

    def apply_correction(self, block: nn.Module, spec: ComponentSpec, W: torch.Tensor, b: torch.Tensor) -> None: ...

    def interpolate_block_weights(self, target_block: nn.Module, source_block: nn.Module, alpha: float) -> None: ...

    def dampen_block_output(self, block: nn.Module, factor: float) -> None: ...

    def zero_output_projections(self, block: nn.Module) -> None: ...




def _run_decoder_forward(model: nn.Module, batch: Mapping[str, Any], device: str | torch.device) -> None:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)


def _content_rows(buffers: list[torch.Tensor], masks: list[torch.Tensor], *, what: str) -> torch.Tensor:
    """Concatenate per-batch ``[B, T, D]`` captures into content-token rows ``[N, D]``.

    Padding rows (``attention_mask == 0``) never enter a reference or a fit: the row mask is the
    models' own attention mask, not ``input_ids == pad_id`` (a pad-id token can be content).
    """
    if not buffers:
        return torch.empty(0)
    rows = torch.cat(buffers, dim=0).flatten(0, 1)
    mask = torch.cat([m.detach().cpu().bool() for m in masks], dim=0).flatten()
    if int(mask.numel()) != int(rows.shape[0]):
        raise ValueError(
            f"Cannot pair {what} rows with the attention mask: {int(rows.shape[0])} rows vs {int(mask.numel())} "
            "mask positions."
        )
    return rows[mask]


DECODER_COMPONENTS: tuple[ComponentSpec, ...] = (
    ComponentSpec("input_layernorm", "input_layernorm_output", "norm_diag", span_anchor="start"),
    ComponentSpec("q_proj", "q_proj_output", "linear", span_anchor="start"),
    ComponentSpec("k_proj", "k_proj_output", "linear", span_anchor="start"),
    ComponentSpec("v_proj", "v_proj_output", "linear", span_anchor="start"),
    ComponentSpec("o_proj", "attn_output", "linear", stream_role="attn_out"),
    ComponentSpec("post_attention_layernorm", "post_attn_ln_output", "norm_diag"),
    ComponentSpec("gate_proj", "gate_proj_output", "linear"),
    ComponentSpec("up_proj", "up_proj_output", "linear"),
    ComponentSpec("down_proj", "down_proj_output", "linear", stream_role="mlp_out"),
)


def _get_layers(model):
    return model.model.layers


def _get_final_norm(model):
    return model.model.norm


class DecoderComponents:
    family = "hf_decoder"
    components = DECODER_COMPONENTS
    capabilities = AdapterCapabilities(
        residual_target=False,
        target_informed=False,
        correction_scope=False,
        lazy_reference_capture=False,
        zero_projection_baselines=False,
    )

    def layers(self, model):
        return _get_layers(model)

    def final_norm(self, model):
        return _get_final_norm(model)

    def set_layers(self, model, new_layers):
        decoder_set_layers(model.model, model, new_layers)

    def inner_block(self, block: nn.Module) -> nn.Module:
        return block

    def _forward(self, model: nn.Module, batch: Any, device: str | torch.device) -> None:
        _run_decoder_forward(model, batch, device)

    @torch.no_grad()
    def capture_block_input(self, model, target, loader, n_batches, device):
        model.eval()
        buffers: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []

        def hook(_module: nn.Module, inputs: tuple[Any, ...], _output: Any):
            if inputs and inputs[0] is not None:
                buffers.append(inputs[0].detach().cpu())

        if target == "final":
            handle = self.final_norm(model).register_forward_hook(hook)
        else:
            handle = self.layers(model)[target].register_forward_hook(hook)

        it = iter(loader)
        for _ in range(n_batches):
            try:
                batch = next(it)
            except StopIteration:
                break
            self._forward(model, batch, device)
            masks.append(content_mask(batch))

        handle.remove()
        return _content_rows(buffers, masks, what="block input")

    def capture_component(self, model, block_idx, spec, loader, n_batches, device):
        return self.capture_component_output(model, block_idx, spec.name, loader, n_batches, device)

    @torch.no_grad()
    def capture_component_output(self, model, block_idx, component, loader, n_batches, device):
        model.eval()
        buffers: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        block = self.layers(model)[block_idx]

        comps = block_components(block)
        if component == "attn":
            proj = block.self_attn
        elif component in comps:
            proj = comps[component]
        else:
            raise ValueError(
                f"Unsupported component '{component}'. Expected one of: {', '.join(s.name for s in self.components)}"
            )

        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any):
            out = output[0] if isinstance(output, tuple) else output
            if out is not None:
                buffers.append(out.detach().cpu())

        handle = proj.register_forward_hook(hook)
        it = iter(loader)
        for _ in range(n_batches):
            try:
                batch = next(it)
            except StopIteration:
                break
            self._forward(model, batch, device)
            masks.append(content_mask(batch))

        handle.remove()
        return _content_rows(buffers, masks, what=f"component '{component}' output")

    @torch.no_grad()
    def apply_correction(self, block, spec, W, b):
        name = spec.name
        if spec.kind == "norm_diag":
            ln = getattr(block, name)
            d = torch.diag(W).to(ln.weight.device, dtype=ln.weight.dtype)
            ln.weight.mul_(d)
            if hasattr(ln, "bias") and ln.bias is not None:
                b = b.to(ln.bias.device, dtype=ln.bias.dtype)
                ln.bias.copy_(d * ln.bias + b)
        else:
            linear = block_components(block)[name]
            W = W.to(linear.weight.device, dtype=linear.weight.dtype)
            linear.weight.copy_(W @ linear.weight)
            if linear.bias is not None:
                b = b.to(linear.bias.device, dtype=linear.bias.dtype)
                linear.bias.copy_(W @ linear.bias + b)

    @torch.no_grad()
    def interpolate_block_weights(self, target_block, source_block, alpha=0.5):
        source_params = dict(source_block.named_parameters())
        for name_t, p_t in target_block.named_parameters():
            if name_t.startswith("aligner."):
                continue
            p_s = source_params.get(name_t)
            if p_s is not None and p_t.shape == p_s.shape:
                p_t.copy_((1.0 - alpha) * p_t + alpha * p_s)

    @torch.no_grad()
    def dampen_block_output(self, block, factor):
        # Weights AND biases: unlike the vision extender, the decoder also scales the biases.
        for proj in (block.self_attn.o_proj, block.mlp.down_proj):
            proj.weight.mul_(factor)
            if proj.bias is not None:
                proj.bias.mul_(factor)

    def zero_output_projections(self, block):
        raise NotImplementedError("The decoder extender has no residual-identity (zero-projection) baseline.")
