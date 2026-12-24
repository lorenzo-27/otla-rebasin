"""Expose Q/K/V projections for role-wise alignment without changing softmax attention."""

from __future__ import annotations

import torch
import torch.nn as nn


def _module_device_dtype(module: nn.Module) -> tuple[torch.device | None, torch.dtype | None]:
    tensor = next(module.parameters(), None)
    if tensor is None:
        tensor = next(module.buffers(), None)
    if tensor is None:
        return None, None
    return tensor.device, tensor.dtype


class SplitMultiheadAttention(nn.Module):
    """
    Replacement for torch.nn.MultiheadAttention that exposes q/k/v/out as nn.Linear.
    Supports both batch_first=True ([N,L,C]) and False ([L,N,C]).
    Self-attention only (q=k=v=x).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        batch_first: bool,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.batch_first = bool(batch_first)
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.attn_dropout = float(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout) if proj_dropout > 0 else nn.Identity()

    @staticmethod
    def from_torch_mha(mha: nn.MultiheadAttention, proj_dropout: float = 0.0) -> SplitMultiheadAttention:
        m = SplitMultiheadAttention(
            embed_dim=mha.embed_dim,
            num_heads=mha.num_heads,
            batch_first=getattr(mha, "batch_first", False),
            attn_dropout=getattr(mha, "dropout", 0.0),
            proj_dropout=proj_dropout,
            bias=mha.in_proj_bias is not None,
        )

        W = mha.in_proj_weight.detach()
        C = mha.embed_dim
        m.q_proj.weight.data.copy_(W[0:C, :])
        m.k_proj.weight.data.copy_(W[C : 2 * C, :])
        m.v_proj.weight.data.copy_(W[2 * C : 3 * C, :])

        if mha.in_proj_bias is not None:
            b = mha.in_proj_bias.detach()
            m.q_proj.bias.data.copy_(b[0:C])
            m.k_proj.bias.data.copy_(b[C : 2 * C])
            m.v_proj.bias.data.copy_(b[2 * C : 3 * C])

        m.out_proj.weight.data.copy_(mha.out_proj.weight.detach())
        if mha.out_proj.bias is not None and m.out_proj.bias is not None:
            m.out_proj.bias.data.copy_(mha.out_proj.bias.detach())

        return m

    def _to_batch_first(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        # Normalize layout to batch-first [N, L, C]
        if self.batch_first:
            q_b = query
            k_b = key
            v_b = value
            n_batch, lq, c = q_b.shape
            _, lk, _ = k_b.shape
            return q_b, k_b, v_b, n_batch, lq, lk

        # [L, N, C] -> [N, L, C]
        lq, n_batch, c = query.shape
        lk, _, _ = key.shape
        return query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1), n_batch, lq, lk

    def _from_batch_first(self, x: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            return x
        return x.transpose(0, 1)

    def _build_sdpa_mask(
        self,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        attn_mask_sdpa = None

        if key_padding_mask is not None:
            # key_padding_mask: [N, Lk], True = masked
            kpm = key_padding_mask[:, None, None, :].to(torch.bool)  # [N,1,1,Lk]
            attn_mask_sdpa = kpm

        if attn_mask is not None:
            am = attn_mask.to(torch.bool)
            # Accept [Lq, Lk] or broadcastable variants
            if am.dim() == 2:
                am = am[None, None, :, :]  # [1,1,Lq,Lk]
            elif am.dim() == 3:
                am = am[:, None, :, :]  # [N,1,Lq,Lk] if provided that way
            attn_mask_sdpa = am if attn_mask_sdpa is None else (attn_mask_sdpa | am)
        return attn_mask_sdpa

    def _project_qkv(self, q_b: torch.Tensor, k_b: torch.Tensor, v_b: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q = self.q_proj(q_b)
        k = self.k_proj(k_b)
        v = self.v_proj(v_b)
        return q, k, v

    def _reshape_heads(self, x: torch.Tensor, n_batch: int, seq: int) -> torch.Tensor:
        return x.reshape(n_batch, seq, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        q_b, k_b, v_b, n_batch, lq, lk = self._to_batch_first(query, key, value)
        q, k, v = self._project_qkv(q_b, k_b, v_b)
        q = self._reshape_heads(q, n_batch, lq)
        k = self._reshape_heads(k, n_batch, lk)
        v = self._reshape_heads(v, n_batch, lk)
        attn_mask_sdpa = self._build_sdpa_mask(key_padding_mask=key_padding_mask, attn_mask=attn_mask)

        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask_sdpa,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=is_causal,
        )  # [N, heads, Lq, D]

        # Back to [N, Lq, C]
        y = y.transpose(1, 2).reshape(n_batch, lq, self.embed_dim)
        y = self.out_proj(y)
        y = self.proj_dropout(y)

        y = self._from_batch_first(y)

        # OpenCLIP uses [0] only, weights not needed
        return y, None

    def to_torch_mha(self) -> nn.MultiheadAttention:
        """
        Convert this module back to a fused nn.MultiheadAttention.
        """
        fused = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=self.attn_dropout,
            bias=self.q_proj.bias is not None,
            batch_first=self.batch_first,
        )

        ref_w = self.q_proj.weight
        fused = fused.to(device=ref_w.device, dtype=ref_w.dtype)

        with torch.no_grad():
            fused.in_proj_weight.copy_(
                torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0)
            )

            if fused.in_proj_bias is not None:
                q_bias = self.q_proj.bias if self.q_proj.bias is not None else torch.zeros_like(self.q_proj.weight[:, 0])
                k_bias = self.k_proj.bias if self.k_proj.bias is not None else torch.zeros_like(self.k_proj.weight[:, 0])
                v_bias = self.v_proj.bias if self.v_proj.bias is not None else torch.zeros_like(self.v_proj.weight[:, 0])
                fused.in_proj_bias.copy_(torch.cat([q_bias, k_bias, v_bias], dim=0))

            fused.out_proj.weight.copy_(self.out_proj.weight)
            if fused.out_proj.bias is not None and self.out_proj.bias is not None:
                fused.out_proj.bias.copy_(self.out_proj.bias)

        fused.train(self.training)
        return fused


def split_openclip_vit_attn(visual: nn.Module, proj_dropout: float = 0.0) -> int:
    count = 0
    for block in visual.transformer.resblocks:
        attention = getattr(block, "attn", None)
        if isinstance(attention, nn.MultiheadAttention):
            replacement = SplitMultiheadAttention.from_torch_mha(attention, proj_dropout=proj_dropout)
            device, dtype = _module_device_dtype(attention)
            replacement.to(device=device, dtype=dtype).train(attention.training)
            block.attn = replacement
            count += 1
        elif attention is not None and not isinstance(attention, SplitMultiheadAttention):
            raise TypeError(f"Unsupported OpenCLIP attention module {type(attention)}.")
    return count


def merge_openclip_vit_attn(visual: nn.Module) -> int:
    count = 0
    for block in visual.transformer.resblocks:
        attention = getattr(block, "attn", None)
        if isinstance(attention, SplitMultiheadAttention):
            block.attn = attention.to_torch_mha()
            count += 1
        elif attention is not None and not isinstance(attention, nn.MultiheadAttention):
            raise TypeError(f"Unsupported OpenCLIP attention module {type(attention)}.")
    return count
