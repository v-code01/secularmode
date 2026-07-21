"""RWKV-7's diagonal-plus-rank-1 state transition has a real spectrum that interlaces its
decay values, given exactly by a secular equation.

RWKV-7 (Peng et al. 2025) updates its recurrent state with a generalized delta rule whose
transition is a diagonal decay minus a rank-1 removal,

    A = diag(w) - kappa (a (.) kappa)^T = diag(w) - u v^T ,   u = kappa ,  v = a (.) kappa ,

with per-channel decay `w in (0, 1)^d`, a unit removal key `kappa`, and a channel-wise
in-context learning rate `a`. The matrix is not symmetric. But only the products
`r_i = u_i v_i = a_i kappa_i^2` enter the characteristic polynomial, because

    det(A - lambda I) = prod_i (w_i - lambda) * ( 1 - sum_i r_i / (w_i - lambda) ) ,

so the eigenvalues are the roots of the real secular equation

    f(lambda) = 1 - sum_i r_i / (w_i - lambda) = 0 .

When `a >= 0` the weights `r_i` are nonnegative, so despite the asymmetry the spectrum is
real and Cauchy-interlaces the decay poles:

    lambda_1 <= w_1 <= lambda_2 <= w_2 <= ... <= lambda_d <= w_d .

The largest eigenvalue is pinned below the largest decay, `lambda_d <= max(w) < 1`, so the
retentive modes can never expand: the rank-1 removal is a downdate and only lowers
eigenvalues. In the limit `w = 1` the transition is DeltaNet's symmetric `I - beta kappa
kappa^T` and the secular equation reduces to its single moved eigenvalue `1 - beta`.
"""
from __future__ import annotations

import torch


def transition(w, kappa, a):
    """RWKV-7 state transition A = diag(w) - kappa (a (.) kappa)^T."""
    return torch.diag(w) - torch.outer(kappa, a * kappa)


def secular(lmbda, w, kappa, a):
    """f(lambda) = 1 - sum_i a_i kappa_i^2 / (w_i - lambda); its roots are the eigenvalues."""
    r = a * kappa ** 2
    return 1.0 - (r / (w - lmbda)).sum()


def eigenvalues(w, kappa, a):
    """Eigenvalues of the transition (real when a >= 0), sorted ascending."""
    ev = torch.linalg.eigvals(transition(w, kappa, a))
    return torch.sort(ev.real).values, ev.imag.abs().max().item()


def interlaces(w, kappa, a):
    """True if the sorted eigenvalues interlace the sorted decay values below them."""
    ev, _ = eigenvalues(w, kappa, a)
    ws = torch.sort(w).values
    return bool((ev <= ws + 1e-9).all())


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    d = 8
    w = torch.rand(d) * 0.3 + 0.6
    kappa = torch.randn(d); kappa = kappa / kappa.norm()
    a = torch.rand(d) * 1.5

    ev, max_imag = eigenvalues(w, kappa, a)
    print(f"transition is non-symmetric (||A - A^T|| = "
          f"{(transition(w,kappa,a) - transition(w,kappa,a).t()).norm().item():.3f}) "
          f"but the spectrum is real (max |imag| = {max_imag:.1e}):")
    print(f"  eigenvalues: {[round(x.item(), 4) for x in ev]}")
    print(f"  secular residual at each eigenvalue: "
          f"{max(abs(secular(x, w, kappa, a).item()) for x in ev):.1e}\n")

    print("Cauchy interlacing below the decay poles (top eig <= max decay < 1):")
    print(f"  sorted w  : {[round(x.item(), 4) for x in torch.sort(w).values]}")
    print(f"  sorted eig: {[round(x.item(), 4) for x in ev]}")
    print(f"  interlaces: {interlaces(w, kappa, a)}\n")

    print("DeltaNet limit w = 1: the moved eigenvalue is 1 - beta, beta = a ||kappa||^2:")
    w1 = torch.ones(d)
    beta = 2.0
    ev1, _ = eigenvalues(w1, kappa, torch.full((d,), beta))
    print(f"  w=1, a=beta=2: min eigenvalue {ev1[0].item():.5f}  (= 1 - beta = -1)")
