from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _LinearCkaStats:
    centered: torch.Tensor
    self_hsic: torch.Tensor
    row_gram: torch.Tensor | None

    def to(self, device: torch.device | str) -> _LinearCkaStats:
        return _LinearCkaStats(
            centered=self.centered.to(device),
            self_hsic=self.self_hsic.to(device),
            row_gram=None if self.row_gram is None else self.row_gram.to(device),
        )


def _linear_cka_stats(rows: torch.Tensor) -> _LinearCkaStats:
    """Cache centered, unit-Frobenius activations without modifying input storage.

    Global rescaling leaves CKA unchanged. Scale before centering to protect
    means, then normalize before FP32 Gram products to protect those products.
    Keep FP64 input precision until normalization; BF16/FP16 compute in FP32.
    """
    if rows.ndim != 2 or not rows.numel():
        raise ValueError("Linear CKA requires non-empty two-dimensional activations.")
    if not bool(torch.isfinite(rows).all()):
        raise ValueError("Linear CKA activations must be finite.")
    with torch.autocast(device_type=rows.device.type, enabled=False):
        work = rows.double() if rows.dtype == torch.float64 else rows.float()
        scale = work.abs().amax()
        work = work / scale if float(scale) > 0 else work.clone()
        # work owns its storage after scaling/cloning; reuse it for centering.
        centered = work.sub_(work.mean(dim=0, keepdim=True))
        norm = torch.linalg.vector_norm(centered, dtype=torch.float64)
        if float(norm) > 0:
            centered.div_(norm)
        centered = centered.float()
        row_gram = centered @ centered.T if centered.shape[0] <= centered.shape[1] else None
        gram = row_gram if row_gram is not None else centered.T @ centered
        self_hsic = torch.linalg.vector_norm(gram, dtype=torch.float64).square()
    return _LinearCkaStats(centered=centered, self_hsic=self_hsic, row_gram=row_gram)


def _linear_cka_from_stats(source: _LinearCkaStats, target: _LinearCkaStats) -> float:
    if source.centered.shape[0] != target.centered.shape[0]:
        raise ValueError("Linear CKA requires paired activations with equal row counts.")
    with torch.autocast(device_type=source.centered.device.type, enabled=False):
        # Separate square roots avoid overflow in the product of self-HSICs.
        denom = source.self_hsic.sqrt() * target.self_hsic.sqrt()
        if float(denom) == 0:
            return 0.0  # Preserve the zero convention for constant representations.
        if source.row_gram is not None and target.row_gram is not None:
            hsic_xy = (source.row_gram * target.row_gram).sum(dtype=torch.float64)
        else:
            cross = target.centered.T @ source.centered
            hsic_xy = torch.linalg.vector_norm(cross, dtype=torch.float64).square()
        score = hsic_xy / denom
    if not bool(torch.isfinite(score)) or not -1e-5 <= float(score) <= 1.0 + 1e-5:
        raise ValueError(f"Linear CKA produced an invalid similarity: {float(score)}.")
    # Only roundoff-sized excursions are clipped; invalid computations fail above.
    return float(score.clamp(0.0, 1.0))


def linear_cka(source: torch.Tensor, target: torch.Tensor) -> float:
    return _linear_cka_from_stats(_linear_cka_stats(source), _linear_cka_stats(target))
