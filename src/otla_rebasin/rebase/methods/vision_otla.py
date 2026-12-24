"""The zero-power partial whitening fit used for Vision Theseus + OTLA."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader, Subset

from .calibration import flatten_aligned_tokens, tokens_batch_first
from .layer_matching.types import LayerMatching

if TYPE_CHECKING:
    from .theseus import ActivationStore


def paired_support_loaders(
    source: DataLoader, target: DataLoader, *, n_batches: int, batch_size: int | None, seed: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Draw the support once and replay it in the same order for CKA and alignment."""
    size = len(target.dataset)
    if len(source.dataset) != size:
        raise ValueError("Paired calibration requires source and target datasets of equal length.")
    if batch_size is None:
        batch_size = target.batch_size
    if not batch_size or batch_size < 1 or n_batches < 1 or n_batches * batch_size > size:
        raise ValueError(f"Cannot draw {n_batches} full batches of size {batch_size} from {size} examples.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(size, generator=generator)[: n_batches * batch_size].tolist()

    def support(loader: DataLoader) -> DataLoader:
        return DataLoader(
            Subset(loader.dataset, indices), batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=loader.pin_memory,
            collate_fn=loader.collate_fn, drop_last=False,
        )

    return support(source), support(target)


def _zero_power_factor(gram: torch.Tensor, feature_sum: torch.Tensor, count: int) -> torch.Tensor:
    covariance = gram - torch.outer(feature_sum, feature_sum) / count
    covariance = covariance / max(count - 1, 1)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, vectors = torch.linalg.eigh(0.5 * (covariance + covariance.T))
    trace = eigenvalues.clamp_min(0).sum()
    if not torch.isfinite(trace) or trace <= 0:
        return torch.eye(gram.shape[0], dtype=gram.dtype)
    # At power zero the spectrum is all ones. Both FP32 products matter
    # for the subsequent SVD of rank-deficient cross-covariances.
    return vectors @ torch.diag(torch.ones_like(eigenvalues)) @ vectors.T


def partial_whitening_rotation(stats: ActivationStore) -> torch.Tensor:
    count = stats.n_samples
    if not count or stats.at_a is None or stats.bt_b is None:
        raise ValueError("Partial whitening requires paired samples and both Gram matrices.")
    source = _zero_power_factor(stats.at_a, stats.sum_a, count)
    target = _zero_power_factor(stats.bt_b, stats.sum_b, count)
    centered = stats.at_b - torch.outer(stats.sum_a, stats.sum_b) / count
    centered = centered / max(count - 1, 1)
    u, _, vh = torch.linalg.svd(source @ centered @ target, full_matrices=False)
    return source @ (u @ vh) @ target


def projection_rows(
    matching: LayerMatching,
    source: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    batch_size: int,
    mode: str,
) -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
    for name, entries in matching.items():
        if name not in target or any(src not in source for src, _ in entries):
            continue
        # Multiply and add separately before interpolating tokens.
        weighted = None
        for src, weight in entries:
            part = weight * tokens_batch_first(source[src], batch_size).float()
            if weighted is None:
                weighted = part
            else:
                weighted += part
        x, y = flatten_aligned_tokens(weighted, tokens_batch_first(target[name], batch_size).float(), mode)
        yield name, x, y
