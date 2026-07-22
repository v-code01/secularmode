"""The RWKV-7 transition has an exact, asymmetric stability: retention is safe by the
decay, instability enters only through the bottom eigenvalue, and adding decay makes that
instability easier, not harder.

From secular.py the eigenvalues interlace the decay poles, so the top eigenvalue is pinned
`lambda_d <= max(w) < 1`. The only eigenvalue that can leave the unit disk is the single
one below the smallest pole, `lambda_1 < w_1`, and it leaves at `lambda_1 = -1`. Because
`f(-1) = 1 - sum_i a_i kappa_i^2 / (w_i + 1)` is an identity, `-1` is an eigenvalue exactly
when the over-removal boundary

    sum_i a_i kappa_i^2 / (w_i + 1) = 1

is crossed. Below it the spectral radius is `max(w) < 1` and the memory is stable; above
it a sign-flipping anti-retention mode appears, an oscillatory `(-1)^t` channel driven by
the removal key rather than decay.

The decay direction is counterintuitive. Smaller `w_i` shrinks `w_i + 1`, so each term
`a_i kappa_i^2 / (w_i + 1)` grows: adding RWKV-6-style diagonal decay lowers the removal
budget needed to destabilize. Retention on the positive modes and stability against the
negative mode pull in opposite directions.

A second, stricter hazard: the asymptotic bound `rho <= 1` is not the same as the
single-step non-expansiveness `sigma_max <= 1`. For a non-symmetric `A` the two differ, and
the gap is opened exactly by a non-constant `a`. There are transitions that are
asymptotically retentive (`rho <= 1`) yet expand the state in a single step
(`sigma_max > 1`); for constant `a` the transition is symmetric and the gap vanishes.
"""
from __future__ import annotations

import torch

from secular import eigenvalues, transition


def removal_budget(w, kappa, a):
    """The over-removal quantity sum_i a_i kappa_i^2 / (w_i + 1); = 1 at the boundary."""
    return (a * kappa ** 2 / (w + 1)).sum().item()


def spectral_radius(w, kappa, a):
    return torch.linalg.eigvals(transition(w, kappa, a)).abs().max().item()


def top_eigenvalue(w, kappa, a):
    ev, _ = eigenvalues(w, kappa, a)
    return ev[-1].item()


def step_gain(w, kappa, a):
    """Single-step spectral norm sigma_max(A) (F-norm non-expansiveness threshold)."""
    return torch.linalg.svdvals(transition(w, kappa, a)).max().item()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    d = 8
    kappa = torch.randn(d); kappa = kappa / kappa.norm()
    a = torch.rand(d) * 1.0

    print("retention is safe: the top eigenvalue stays <= max(w) for any removal strength:")
    w = torch.rand(d) * 0.3 + 0.6
    for s in [0.5, 2.0, 5.0, 10.0]:
        print(f"  removal x{s}: top eig {top_eigenvalue(w, kappa, s*a):.4f}  <= max(w) {w.max():.4f}")

    print("\nover-removal boundary sum a kappa^2 / (w + 1) = 1 gives min eig exactly -1:")
    denom = (a * kappa ** 2 / (w + 1)).sum().item()
    s_star = 1.0 / denom
    for s in [s_star * 0.99, s_star, s_star * 1.01]:
        ev, _ = eigenvalues(w, kappa, s * a)
        print(f"  budget {removal_budget(w, kappa, s*a):.4f}: min eig {ev[0].item():+.6f}")

    print("\ndecay makes over-removal EASIER (lower w raises the budget used):")
    for wval in [1.0, 0.7, 0.5, 0.3]:
        wc = torch.full((d,), wval)
        ev, _ = eigenvalues(wc, kappa, a)
        print(f"  w={wval}: min eig {ev[0].item():+.4f}, budget {removal_budget(wc, kappa, a):.4f}")

    print("\nrho <= 1 does not imply sigma_max <= 1; a non-constant a opens the gap:")
    torch.manual_seed(3)
    for label, av in [("constant a", torch.full((d,), 0.9)), ("non-constant a", torch.rand(d) * 1.2 + 0.3)]:
        wc = torch.rand(d) * 0.3 + 0.6; k = torch.randn(d); k = k / k.norm()
        print(f"  {label}: rho {spectral_radius(wc, k, av):.5f}  sigma_max {step_gain(wc, k, av):.5f}")
