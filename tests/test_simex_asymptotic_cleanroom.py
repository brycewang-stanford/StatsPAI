"""``sp.simex(variance='asymptotic')``: the estimating-equation variance.

Reference numbers come from R ``simex`` 1.8 run as a black box (script in
the comments). The other tests check ``_simex_asymptotic`` against the
statements its derivation rests on.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp
from statspai.measurement_error._simex_asymptotic import (
    asymptotic_covariance,
    score_parts,
)

GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0])


def _normal(i: np.ndarray, k: int) -> np.ndarray:
    """Deterministic normal scores, ``qnorm(frac(i * sqrt(k)))`` in R."""
    v = i * np.sqrt(k)
    return stats.norm.ppf(v - np.floor(v))


def _small_design() -> pd.DataFrame:
    i = np.arange(1, 25)
    x, z = _normal(i, 2), _normal(i, 5)
    u = i * np.sqrt(11) - np.floor(i * np.sqrt(11))
    return pd.DataFrame(
        {
            "w": x + 0.5 * _normal(i, 3),
            "z": z,
            "y": 1 + 2 * x - z + 0.8 * _normal(i, 7),
            "d": (u < 1 / (1 + np.exp(-(0.2 + x)))).astype(float),
            "cnt": i % 4,
        }
    )


# R 4.5.2, simex 1.8. The columns are those of _small_design(). rnorm in the
# imports environment of simex is replaced so that call b = 1, 2, ... returns
# qnorm(frac((1:24 + 24 * b) * sqrt(13))); glm.control(epsilon = 1e-16).
#   s <- simex(lm(y ~ w + z, df, x = TRUE, y = TRUE), SIMEXvariable = "w",
#              measurement.error = 0.5, lambda = c(0.5, 1, 2), B = 3,
#              fitting.method = "quadratic", asymptotic = TRUE)
#   coef(s)["w"]; sqrt(diag(s$variance.asymptotic)); s$variance.asymptotic[2, 3]
# and the same with glm(d ~ w + z, binomial) and glm(cnt ~ w + z, poisson).
R_SIMEX = {
    ("gaussian", "quadratic"): (
        1.58705162824629,
        [0.302756911519245, 0.287680854171141, 0.406384782121815],
        -0.0274560988211782,
    ),
    ("gaussian", "linear"): (
        1.86668570990911,
        [0.209873734106424, 0.246197558313624, 0.259789674216829],
        -0.0414846647898639,
    ),
    ("logit", "quadratic"): (
        1.73902539559022,
        [0.602938440410848, 0.973506088613305, 0.827379644766626],
        -0.457027796549796,
    ),
    ("logit", "linear"): (
        1.27344322141019,
        [0.532939751913042, 0.737344601684912, 0.721750871931174],
        -0.327963872281617,
    ),
    ("poisson", "quadratic"): (
        -0.0555802455820266,
        [0.165398226836402, 0.229014031523289, 0.20462967724502],
        -0.0306089118969862,
    ),
    ("poisson", "linear"): (
        -0.109646529612499,
        [0.164867358613395, 0.211789534055956, 0.181226155259084],
        -0.0215976568187619,
    ),
}


@pytest.mark.parametrize("family, extrapolant", sorted(R_SIMEX))
def test_matches_r_on_the_same_pseudo_errors(monkeypatch, family, extrapolant):
    calls = {"b": 0}

    def errors(rng, n, p):
        calls["b"] += 1
        return _normal(np.arange(1, 25) + 24 * calls["b"], 13).reshape(n, p)

    module = importlib.import_module("statspai.measurement_error.simex")
    monkeypatch.setattr(module, "_pseudo_errors", errors)
    outcome = {"gaussian": "y", "logit": "d", "poisson": "cnt"}[family]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the jackknife variance at B = 3
        fit = sp.simex(
            f"{outcome} ~ w + z",
            _small_design(),
            error_sd={"w": 0.5},
            family=family,
            lambdas=(0.5, 1.0, 2.0),
            B=3,
            extrapolant=extrapolant,
            variance="asymptotic",
        )
    assert calls["b"] == 9
    coef, se, cov_wz = R_SIMEX[family, extrapolant]
    # Closed-form or converged fits on both sides: rounding only.
    assert fit.params["w"] == pytest.approx(coef, rel=1e-10)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=1e-10)
    assert fit.data_info["var_cov"][1, 2] == pytest.approx(cov_wz, rel=1e-10)


def _pieces(family="gaussian", n=60, seed=3):
    """Scores and mean Jacobian of one weighted fit at its own estimate."""
    from statspai.measurement_error.simex import _fit

    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    eta = X @ np.array([0.2, 0.7, -0.4])
    y = {
        "gaussian": eta + rng.normal(size=n),
        "logit": (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float),
        "probit": (eta + rng.normal(size=n) > 0).astype(float),
        "poisson": rng.poisson(np.exp(eta)).astype(float),
    }[family]
    w = rng.uniform(0.5, 2.0, size=n)
    beta, hc0 = _fit(X, y, w, family, "robust")
    psi, jac = score_parts(X, y, w, family, beta)
    return psi, jac / n, hc0


@pytest.mark.parametrize("family", ["gaussian", "logit", "probit", "poisson"])
@pytest.mark.parametrize(
    "curve",
    [("linear", ()), ("quadratic", ()), ("nonlinear", (1.0, 2.0, 3.0))],
)
def test_without_measurement_error_it_is_the_naive_sandwich(family, curve):
    """Equal fits at every lambda: each curve is flat, its weights add up to
    one, and the variance is the HC0 sandwich times ``n / (n - 1)``."""
    psi, jac, hc0 = _pieces(family)
    n = len(psi)
    cov = asymptotic_covariance([psi] * 5, [jac] * 5, GRID, [curve] * 3)
    np.testing.assert_allclose(cov, hc0 * n / (n - 1), rtol=1e-8, atol=1e-14)


CURVES = {
    "linear": ((1.0, -0.5), lambda c, lam: c[0] + c[1] * lam),
    "quadratic": (
        (1.0, -0.5, 0.1),
        lambda c, lam: c[0] + c[1] * lam + c[2] * lam**2,
    ),
    "nonlinear": ((0.3, 2.0, 1.8), lambda c, lam: c[0] + c[1] / (c[2] + lam)),
    "loglinear": ((0.4, -0.3), lambda c, lam: np.exp(c[0] + c[1] * lam)),
}


@pytest.mark.parametrize("kind", sorted(CURVES))
def test_the_curve_step_is_the_derivative_of_the_refitted_curve(kind):
    """One score vector switched on at a single grid point isolates that
    point's weight. It must equal the change of the refitted curve at -1
    when that point of the path moves (central differences)."""
    theta, curve = CURVES[kind]
    path = curve(theta, GRID)

    def at_minus_one(values):
        fit = optimize.least_squares(
            lambda c: curve(c, GRID) - values,
            theta,
            x_scale="jac",
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        return curve(fit.x, -1.0)

    params = theta + (0.0,) if kind == "loglinear" else theta
    psi = np.array([[1.0], [-1.0]])  # sample variance of the mean: 1
    for m in range(GRID.size):
        step = 1e-4 * (np.arange(GRID.size) == m)
        slope = (at_minus_one(path + step) - at_minus_one(path - step)) / 2e-4
        blocks = [psi if g == m else 0 * psi for g in range(GRID.size)]
        var = asymptotic_covariance(
            blocks, [-np.eye(1)] * GRID.size, GRID, [(kind, params)]
        )
        assert np.sqrt(var[0, 0]) == pytest.approx(abs(slope), rel=1e-4)


@pytest.mark.parametrize("c", [1e4, 1e6, 1e8, 1e12])
def test_a_nearly_straight_rational_curve_keeps_a_variance(c):
    """``a + b / (c + lambda)`` tends to the quadratic extrapolant's weights
    as ``c`` grows, at rate ``1 / c``. The derivatives in ``(a, b, c)`` are
    then collinear to rounding, and inverting their cross product gives
    negative variances or fails."""
    rng = np.random.default_rng(8)
    psi = [rng.normal(size=(40, 1)) for _ in GRID]
    jac = [-np.eye(1)] * GRID.size
    quad = asymptotic_covariance(psi, jac, GRID, [("quadratic", ())])
    rational = asymptotic_covariance(psi, jac, GRID, [("nonlinear", (5.0, 3.0, c))])
    np.testing.assert_allclose(rational, quad, rtol=50 / c + 1e-10)
