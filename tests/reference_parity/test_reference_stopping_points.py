"""How far short of its own optimum a reference program stopped.

Each test starts at the numbers the reference reports, takes Newton steps on
the objective both programs share (its value at those numbers is compared with
the reference's here or in the test named in the docstring), and lands on ours. The
gap in the older test is therefore the reference's stopping rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.risk import _ghyp, _gld, fit_distribution

from ._exact_derivs import maximise, scores
from .test_book_dec08_risk_nonparam_parity import (
    NP_REG,
    _reg_xy,
    lp_kernel,
    lpoly_cv_objective,
)
from .test_midas_parity import REF as MIDAS
from .test_midas_parity import _data as _midas_data
from .test_spatial_gini_pointpattern_parity import _pattern

FIX = Path(__file__).parent / "_fixtures"
LAWS = json.loads((FIX / "ghyp_gld_parity.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["ghyp", "hyp", "nig", "vg"])
def test_hyperbolic_fits_from_ghyps_estimates(name):
    """``test_hyperbolic_law_is_ghyp`` has the densities equal to 1e-12."""
    x = np.array(LAWS["x"])
    lam, alpha, delta, beta, mu = LAWS[name]["est"]
    fit = fit_distribution(LAWS["x"], name)
    order = list(fit.params.index)
    ref = dict(mu=mu, alpha=alpha, delta=delta, beta=beta)
    ref["lambda"] = lam
    start = np.array([ref[k] for k in order])

    def loglik(t):
        return np.sum(_ghyp.logpdf(name, x, t))

    assert loglik(start).real == pytest.approx(LAWS[name]["loglik"], abs=1e-8)
    top = maximise(loglik, start)
    np.testing.assert_allclose(fit.params, top, rtol=1e-9)


def test_lambda_fit_from_glds_estimates():
    """``test_lambda_law_is_gld`` has the densities equal."""
    x, start = np.array(LAWS["x"]), np.array(LAWS["gld_ml"])
    fit = fit_distribution(LAWS["x"], "gld")
    top = maximise(lambda t: np.sum(_gld.logpdf("gld", x, t)), start)
    np.testing.assert_allclose(fit.params, top, rtol=1e-9)


LEGENDRE = [[1], [-1, 2], [1, -6, 6], [-1, 12, -30, 20]]  # shifted, in u


def _lmoments(law, theta):
    """First four L-moments and their ratios: integrals of the quantile
    function ``l1 + (g(u, l3) - g(1 - u, l4)) / l2`` against the shifted
    Legendre polynomials, with ``g(u, a) = u^a`` (``gld_rs``) or
    ``(u^a - 1) / a`` and ``int u^(a + k) du = 1 / (a + k + 1)``."""
    l1, l2, l3, l4 = theta

    def part(a, r):
        v = sum(c / (a + k + 1) for k, c in enumerate(LEGENDRE[r]))
        return v if law == "gld_rs" else (v - (r == 0)) / a

    m = [(part(l3, r) - (-1) ** r * part(l4, r)) / l2 for r in range(4)]
    return np.array([l1 + m[0], m[1], m[2] / m[1], m[3] / m[1]])


@pytest.mark.parametrize(
    "law, key", [("gld", "gldex_lm_fmkl"), ("gld_rs", "gldex_lm_rs")]
)
def test_lmoment_fit_solves_the_equations_gldex_minimises(law, key):
    """Four equations in four unknowns: ours solve them, GLDEX's search on
    their squared distance stops 2e-7 away, and one Newton step from its
    values gives ours."""
    x = np.sort(LAWS["x"])
    n = x.size
    i = np.arange(n)
    b = [
        np.mean(x),
        np.sum(x * i) / (n * (n - 1)),
        np.sum(x * i * (i - 1.0)) / (n * (n - 1.0) * (n - 2)),
        np.sum(x * i * (i - 1.0) * (i - 2)) / (n * (n - 1.0) * (n - 2) * (n - 3)),
    ]
    l2 = 2 * b[1] - b[0]
    want = np.array(
        [
            b[0],
            l2,
            (6 * b[2] - 6 * b[1] + b[0]) / l2,
            (20 * b[3] - 30 * b[2] + 12 * b[1] - b[0]) / l2,
        ]
    )
    ours = fit_distribution(LAWS["x"], law, method="lmom").params.to_numpy()
    theirs = np.array(LAWS[key])
    np.testing.assert_allclose(_lmoments(law, ours), want, rtol=1e-9)
    miss = want - _lmoments(law, theirs)
    J = np.empty((4, 4))
    for j in range(4):
        d = np.zeros(4)
        d[j] = 1e-4
        J[:, j] = (_lmoments(law, theirs + d) - _lmoments(law, theirs - d)) / 2e-4
    step = np.linalg.solve(J, miss)
    np.testing.assert_allclose(theirs + step, ours, atol=1e-10)


def test_euclidean_median_from_pointpats_point():
    """The sum of distances to the points: exact gradient and Hessian."""
    xy = _pattern()
    z = np.array([538.0704713453382, 465.7666303986371])
    moves = []
    for _ in range(4):
        d = z - xy
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        H = np.sum((np.eye(2) - u[:, :, None] * u[:, None, :]) / r[:, None, None], 0)
        moves.append(np.linalg.solve(H, u.sum(axis=0)))
        z = z - moves[-1]
    assert 1e-4 < np.abs(moves[0]).max() < 2e-3 and np.abs(moves[-1]).max() < 1e-10
    np.testing.assert_allclose(sp.centrography(xy).euclidean_median, z, rtol=1e-9)


@pytest.mark.parametrize("kernel,degree,method,np_bw,np_crit", NP_REG[:3])
def test_lpoly_cv_bandwidth_from_nps_value(kernel, degree, method, np_bw, np_crit):
    """The criterion equals np's (``test_lpoly_cv_bandwidth_matches_np``);
    Newton steps on extrapolated differences of it."""
    x, y = _reg_xy()

    def crit(h):
        return lpoly_cv_objective(x, y, h, degree, kernel, method, lp_kernel)

    def slopes(h, e):
        up, mid, down = crit(h + e), crit(h), crit(h - e)
        return np.array([(up - down) / (2 * e), (up - 2 * mid + down) / e**2])

    h = np_bw
    for _ in range(3):
        g, k = (4 * slopes(h, 5e-4) - slopes(h, 1e-3)) / 3
        h -= g / k
    res = sp.lpoly(
        pd.DataFrame({"x": x, "y": y}),
        y="y",
        x="x",
        degree=degree,
        kernel=kernel,
        bandwidth=method,
    )
    assert res.bandwidth == pytest.approx(h, rel=1e-7)


@pytest.mark.parametrize("n_theta", [2, 1])
def test_midas_from_midasrs_estimates(n_theta):
    """Sum of squares of ``a + b sum_i w_i(theta) x_i``, exponential Almon
    weights over i = 1..12: Newton steps from midasr's estimates give ours, and
    its standard errors are ``s^2 (J'J)^-1`` at its own estimates."""
    d = _midas_data()
    cols = [c for c in d.columns if c.startswith("x_")]
    d = d.dropna()
    X, y, lag = d[cols].to_numpy(), d["y"].to_numpy(), np.arange(1.0, 13.0)
    ref, se = MIDAS[n_theta]

    def resid(t):
        w = np.exp(sum(t[2 + j] * lag ** (j + 1) for j in range(n_theta)))
        return y - t[0] - t[1] * (X @ (w / w.sum()))

    top = maximise(lambda t: -np.sum(resid(t) ** 2), np.array(ref))
    fit = sp.midas(d, "y", cols, n_theta=n_theta)
    np.testing.assert_allclose(fit.params, top, rtol=1e-7)

    def stderr(t):
        J = scores(resid, t)
        s2 = np.sum(resid(t) ** 2) / (len(y) - len(t))
        return np.sqrt(np.diag(s2 * np.linalg.inv(J.T @ J)))

    np.testing.assert_allclose(stderr(np.array(ref)), se, rtol=1e-6)
    np.testing.assert_allclose(stderr(top), fit.std_errors, rtol=1e-8)
