from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

MAX_ITERATIONS = 10_000
TOLERANCE = 1e-4


@dataclass(frozen=True)
class OtlaTransportResult:
    plan: torch.Tensor
    iterations: int
    converged: bool


def solve_otla_transport(
    cost: torch.Tensor,
    *,
    reg: float,
    a: torch.Tensor,
    b: torch.Tensor,
    is_qwen: bool = False,
    max_iters: int = MAX_ITERATIONS,
    tol: float = TOLERANCE,
) -> OtlaTransportResult:
    if cost.ndim != 2 or a.ndim != 1 or b.ndim != 1 or cost.shape != (a.numel(), b.numel()):
        raise ValueError("OTLA cost shape must match the vector marginals.")
    if not cost.numel() or not bool(torch.isfinite(cost).all()):
        raise ValueError("OTLA requires nonempty finite costs.")

    cost64, a64, b64 = cost.double(), a.double(), b.double()

    if not math.isfinite(reg) or reg <= 0 or max_iters < 1:
        raise ValueError("Sinkhorn requires positive regularization and iteration count.")
    # Qwen enforces the target marginal. Vision relaxes both marginals.
    rho_source = 0.5
    rho_target = 1.0 if is_qwen else 0.5
    log_k = -cost64 / reg
    log_a, log_b = a64.log(), b64.log()
    u, v = torch.zeros_like(a64), torch.zeros_like(b64)
    converged = False
    error = float("inf")
    for iteration in range(1, max_iters + 1):
        u = rho_source * (log_a - torch.logsumexp(log_k + v[None, :], dim=1))
        v = rho_target * (log_b - torch.logsumexp(log_k.T + u[None, :], dim=1))
        if tol <= 0 or (iteration % 10 and iteration != max_iters):
            continue
        next_u = rho_source * (log_a - torch.logsumexp(log_k + v[None, :], dim=1))
        error = float((next_u - u).abs().max().item())
        if is_qwen:
            log_plan = u[:, None] + log_k + v[None, :]
            target_mass = torch.exp(torch.logsumexp(log_plan, dim=0))
            error = max(error, float((target_mass - b64).abs().max().item()))
        if error <= tol:
            converged = True
            break

    if tol > 0 and not converged:
        warnings.warn(f"OTLA relaxed Sinkhorn reached max_iters={max_iters} with error={error:.6g}.",
                      RuntimeWarning, stacklevel=2)
    plan = torch.exp(u[:, None] + log_k + v[None, :])
    return OtlaTransportResult(plan, iteration, converged)
