"""sp.gmm items from the 2026-12-08 Sheppard and QuantEcon problem reports."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "fixtures" / "book_dec08b_gmm"


# ---------------------------------------------------------------------------
# sheppard-python-econometrics:E1 -- converged=False at the minimum
# ---------------------------------------------------------------------------


def _slow_gauss_newton(a=0.1, c=-0.45, n=200):
    # moments [x - t, y - t^2] with means a, c that no t fits: Gauss-Newton
    # converges linearly here, at rate |2(c - t^2)| / (1 + 4 t^2) ~ 0.9
    rng = np.random.default_rng(1)
    x = rng.normal(size=n)
    x = x - x.mean() + a
    y = rng.normal(size=n)
    y = y - y.mean() + c
    return lambda th, data=None: np.column_stack([x - th[0], y - th[0] ** 2])


def test_gmm_converged_when_the_objective_stops_improving():
    with warnings.catch_warnings():
        warnings.simplefilter("error", sp.ConvergenceWarning)
        r = sp.gmm(_slow_gauss_newton(), [0.3], method="onestep", small=False)
    assert r.diagnostics["converged"] is True
    # the minimiser of (a - t)^2 + (c - t^2)^2 solves 2 t^3 + (1 - 2c) t - a = 0
    roots = np.roots([2.0, 0.0, 1.0 - 2 * (-0.45), -0.1])
    t_star = float(roots[np.abs(roots.imag) < 1e-12].real[0])
    # linear convergence at rate 0.9 leaves ~1e-9 relative
    assert r.params.iloc[0] == pytest.approx(t_star, rel=1e-8)


def test_gmm_warns_when_it_does_not_converge(monkeypatch):
    import importlib

    gg = importlib.import_module("statspai.gmm.general_gmm")

    def stuck(D, W_mat, gb):
        # a step that always overshoots, so backtracking never succeeds
        return np.full(D.shape[1], 1e6)

    monkeypatch.setattr(gg, "_gn_step", stuck)
    with pytest.warns(sp.ConvergenceWarning, match="did not converge"):
        r = sp.gmm(_slow_gauss_newton(), [0.3], method="onestep", small=False)
    assert r.diagnostics["converged"] is False


# ---------------------------------------------------------------------------
# quantecon-lectures:D3 -- J with S re-estimated at the final estimate
# ---------------------------------------------------------------------------


def _linear_iv():
    d = pd.read_csv(_FIX / "gmm_jtest.csv")
    n = len(d)
    Z = np.column_stack([np.ones(n), d[["z1", "z2", "z3"]].to_numpy()])
    X = np.column_stack([np.ones(n), d["x"].to_numpy()])
    y = d["y"].to_numpy()
    return Z, X, y, n


def test_gmm_j_matches_r_spectest():
    Z, X, y, n = _linear_iv()
    r = sp.gmm(
        lambda th, data=None: Z * (y - X @ th)[:, None],
        [0.0, 0.0],
        method="twostep",
        center=True,
        vcov="mds",
        small=False,
        W=np.linalg.inv(Z.T @ Z / n),
    )
    # R 4.5.2 gmm 1.9.1 (fixtures/book_dec08b_gmm/gmm_jtest.R):
    # gmm(y ~ x, ~ z1 + z2 + z3, type = "twoStep", vcov = "MDS")
    assert r.params.to_numpy() == pytest.approx(
        [1.074627064782444, 0.881484277847612], rel=1e-9
    )
    # specTest uses the estimation weight, as Stata's estat overid
    assert r.diagnostics["J_stat"] == pytest.approx(2.64229250805665, rel=1e-9)
    assert r.diagnostics["J_p"] == pytest.approx(0.266829272477139, rel=1e-9)
    # the re-estimated version: n gbar' S(theta_hat)^-1 gbar, centred S
    g = Z * (y - X @ r.params.to_numpy())[:, None]
    gbar = g.mean(axis=0)
    gc = g - gbar
    S = gc.T @ gc / n
    J_re = float(n * gbar @ np.linalg.solve(S, gbar))
    assert r.diagnostics["J_stat_reestimated"] == pytest.approx(J_re, rel=1e-10)


def test_gmm_j_reestimated_absent_after_onestep():
    Z, X, y, n = _linear_iv()
    r = sp.gmm(
        lambda th, data=None: Z * (y - X @ th)[:, None],
        [0.0, 0.0],
        method="onestep",
        small=False,
    )
    assert r.diagnostics["J_stat"] is None
    assert r.diagnostics["J_stat_reestimated"] is None
