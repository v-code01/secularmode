"""Tests for the RWKV-7 diagonal-plus-rank-1 secular spectrum and stability."""
import torch

from secular import eigenvalues, interlaces, secular, transition
from stability import (removal_budget, spectral_radius, step_gain,
                       top_eigenvalue)

torch.set_default_dtype(torch.float64)


def _setup(seed=0, d=8):
    torch.manual_seed(seed)
    w = torch.rand(d) * 0.3 + 0.6
    kappa = torch.randn(d); kappa = kappa / kappa.norm()
    a = torch.rand(d) * 1.5
    return w, kappa, a


def test_spectrum_is_real_and_each_eig_makes_A_singular():
    for seed in range(20):
        w, kappa, a = _setup(seed)
        ev, max_imag = eigenvalues(w, kappa, a)
        assert max_imag < 1e-9  # real spectrum despite non-symmetric A
        A = transition(w, kappa, a)
        I = torch.eye(w.shape[0])
        # each eigenvalue makes (A - lambda I) singular (well-conditioned root check;
        # the secular function itself is ill-conditioned right at a decay pole)
        for x in ev:
            assert torch.linalg.svdvals(A - x.item() * I).min().item() < 1e-9


def test_secular_equation_holds_away_from_poles():
    # where an eigenvalue is well separated from every decay pole, f(lambda) ~ 0
    w, kappa, a = _setup(0)
    ev, _ = eigenvalues(w, kappa, a)
    for x in ev:
        if (w - x.item()).abs().min().item() > 1e-2:
            assert abs(secular(x, w, kappa, a).item()) < 1e-6


def test_interlacing_and_top_below_max_decay():
    for seed in range(20):
        w, kappa, a = _setup(seed)
        assert interlaces(w, kappa, a)
        assert top_eigenvalue(w, kappa, a) <= w.max().item() + 1e-9


def test_retention_safe_for_any_removal_strength():
    w, kappa, a = _setup()
    for s in [0.5, 2.0, 10.0, 100.0]:
        assert top_eigenvalue(w, kappa, s * a) <= w.max().item() + 1e-9


def test_over_removal_boundary_gives_min_eig_minus_one():
    w, kappa, a = _setup()
    denom = (a * kappa ** 2 / (w + 1)).sum().item()
    s_star = 1.0 / denom
    ev_at, _ = eigenvalues(w, kappa, s_star * a)
    assert abs(ev_at[0].item() + 1.0) < 1e-6            # boundary: min eig = -1
    assert abs(removal_budget(w, kappa, s_star * a) - 1.0) < 1e-9
    ev_below, _ = eigenvalues(w, kappa, 0.99 * s_star * a)
    ev_above, _ = eigenvalues(w, kappa, 1.01 * s_star * a)
    assert ev_below[0].item() > -1.0 and ev_above[0].item() < -1.0


def test_deltanet_limit_recovers_beta_two():
    _, kappa, _ = _setup()
    d = kappa.shape[0]
    ev, _ = eigenvalues(torch.ones(d), kappa, torch.full((d,), 2.0))
    assert abs(ev[0].item() + 1.0) < 1e-9              # w=1, beta=2 -> min eig -1
    assert removal_budget(torch.ones(d), kappa, torch.full((d,), 2.0)) == 1.0


def test_decay_worsens_over_removal():
    _, kappa, a = _setup()
    d = kappa.shape[0]
    budgets = [removal_budget(torch.full((d,), wv), kappa, a) for wv in [1.0, 0.7, 0.5, 0.3]]
    assert budgets[0] < budgets[1] < budgets[2] < budgets[3]  # lower w -> higher budget


def test_rho_sigma_gap_opened_by_nonconstant_a():
    torch.manual_seed(3)
    d = 8
    # constant a: symmetric, rho == sigma
    wc = torch.rand(d) * 0.3 + 0.6; k = torch.randn(d); k = k / k.norm()
    ac = torch.full((d,), 0.9)
    assert abs(spectral_radius(wc, k, ac) - step_gain(wc, k, ac)) < 1e-9
    # a witness with rho <= 1 < sigma exists for non-constant a
    found = False
    for _ in range(5000):
        w = torch.rand(d) * 0.35 + 0.55; kk = torch.randn(d); kk = kk / kk.norm()
        av = torch.rand(d) * 1.5 + 0.2
        if spectral_radius(w, kk, av) <= 1.0 < step_gain(w, kk, av):
            found = True
            break
    assert found  # retention-stable yet single-step expansive


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
