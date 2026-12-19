"""``sp.bayes_frontier``: the density it samples from, against Stata 18.

No R package and no Stata command fits a Bayesian stochastic frontier
(``bayes: frontier`` returns r(198), recorded in the fixture), so the
posterior has no cross-language reference and the function is not graded as
parity. What can be pinned exactly is the deterministic core: the
log-likelihood with the inefficiencies integrated out. It is evaluated here
at Stata's maximum-likelihood estimates and compared with Stata's ``e(ll)``.

Reference: ``_fixtures/bayes_frontier_Stata.json`` from
``_generate_bayes_frontier_Stata.do`` (official ``frontier`` and
``xtfrontier, ti``, ``set type double``), on ``bayes_frontier_cs.csv`` and
``bayes_frontier_panel.csv`` (``_generate_bayes_frontier_data.py``).

Parameter maps (Stata to ``(b, sigma_v, sigma_u[, mu])``):

* ``frontier``, exponential / half-normal: ``sigma = exp(lnsig2 / 2)``; with
  the exponential distribution ``sigma_u`` is the mean of ``u``.
* truncated normal (``frontier`` and ``xtfrontier, ti``):
  ``sigma_S^2 = exp(lnsigma2)``, ``gamma = invlogit(lgtgamma)``,
  ``sigma_u^2 = gamma sigma_S^2``, ``sigma_v^2 = (1 - gamma) sigma_S^2``.
* ``cost``: Stata's composed error is ``v + u``; ``cost=True`` here.

Tolerance 1e-11 relative: one closed-form sum over 400 rows evaluated at the
same point by both programs (observed 8e-15).

The last test is a screen (S), not parity: with the default diffuse priors
and 400 firms the posterior means of the slopes sit next to the ML
estimates. The bound, half a Stata standard error, was fixed before the
run (observed 0.06 at most); it covers the Monte Carlo error of 600
draws and the O(1/n) gap between a posterior mean and a mode.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
ST = json.loads((_FIX / "bayes_frontier_Stata.json").read_text(encoding="utf-8"))

CASES = {
    "cs_exponential": ("cs", "y", "exponential", {}),
    "cs_hnormal": ("cs", "y", "half-normal", {}),
    "cs_tnormal": ("cs", "y", "truncated-normal", {}),
    "cs_cost_exponential": ("cs", "c", "exponential", {"cost": True}),
    "cs_cost_hnormal": ("cs", "c", "half-normal", {"cost": True}),
    "panel_ti_tnormal": ("panel", "y", "truncated-normal", {"id": "id"}),
}


@pytest.fixture(scope="module")
def frames():
    return {
        "cs": pd.read_csv(_FIX / "bayes_frontier_cs.csv"),
        "panel": pd.read_csv(_FIX / "bayes_frontier_panel.csv"),
    }


def _theta(ref) -> np.ndarray:
    """Stata's e(b) in the order (Intercept, x1, x2, sigma_v, sigma_u[, mu])."""
    b = {}
    for name, value in zip(ref["names"], ref["b"]):
        eq, var = name.split(":")
        b[var if eq in ("y", "c") else eq] = value
    out = [b["_cons"], b["x1"], b["x2"]]
    if "lnsig2v" in b:
        out += [np.exp(b["lnsig2v"] / 2.0), np.exp(b["lnsig2u"] / 2.0)]
    else:
        s2 = np.exp(b["lnsigma2"])
        gamma = 1.0 / (1.0 + np.exp(-b["lgtgamma"]))
        out += [np.sqrt(s2 * (1.0 - gamma)), np.sqrt(s2 * gamma), b["mu"]]
    return np.array(out)


_FITS: dict = {}


def _fit(frames, key):
    """One short chain per case (a fit costs about two seconds whatever its
    length); the half-normal case runs long enough for the screen below."""
    if key not in _FITS:
        which, y, dist, extra = CASES[key]
        n = (600, 300) if key == "cs_hnormal" else (20, 20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # short chains: convergence notes
            _FITS[key] = sp.bayes_frontier(
                frames[which],
                y,
                ["x1", "x2"],
                dist=dist,
                draws=n[0],
                burnin=n[1],
                seed=1,
                **extra,
            )
    return _FITS[key]


def test_stata_has_no_bayesian_frontier():
    assert ST["bayes_prefix_frontier_rc"] == 198


@pytest.mark.parametrize("key", list(CASES))
def test_marginal_likelihood_is_statas_frontier_likelihood(frames, key):
    fit = _fit(frames, key)
    model = fit._model
    expected = ["Intercept", "x1", "x2", "sigma_v", "sigma_u"]
    if "tnormal" in key:
        expected.append("mu")
    assert model.names == expected
    theta = _theta(ST[key])
    assert model.log_likelihood(theta) == pytest.approx(ST[key]["ll"], rel=1e-11)


@pytest.mark.parametrize("key", ["cs_exponential", "panel_ti_tnormal"])
def test_statas_estimate_maximises_the_same_function(frames, key):
    """The likelihood is not only equal at one point: Stata's optimum is a
    stationary point of ours (central differences, step 1e-5; the bound is
    the truncation error of the difference, about 1e-10 h^2-terms times n)."""
    model = _fit(frames, key)._model
    theta = _theta(ST[key])
    best = model.log_likelihood(theta)
    for j in range(theta.size):
        step = np.zeros_like(theta)
        step[j] = 1e-5
        up, down = model.log_likelihood(theta + step), model.log_likelihood(
            theta - step
        )
        assert abs(up - down) / 2e-5 < 1e-4  # zero score
        assert up <= best + 1e-9 and down <= best + 1e-9


def test_posterior_slopes_sit_next_to_the_ml_estimates(frames):
    """Screen (S): pre-stated bound of half a Stata standard error."""
    ref = ST["cs_hnormal"]
    fit = _fit(frames, "cs_hnormal")
    mle, se = _theta(ref), dict(zip(ref["names"], ref["se"]))
    for j, name in ((1, "x1"), (2, "x2")):
        assert abs(float(fit.params[name]) - mle[j]) < 0.5 * se[f"y:{name}"]
