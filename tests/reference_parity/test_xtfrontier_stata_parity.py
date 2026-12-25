"""``sp.xtfrontier`` against Stata 18 on the Track A panel (50 units, 6 years).

Fixture: ``_fixtures/_generate_xtfrontier_Stata.do`` (``xtfrontier, ti`` and
``, tvd``, with and without ``[mu]_cons = 0``; ``frontier`` with unit dummies
for the true-fixed-effects model; ``sfpanel, model(bc95)`` from SSC), run with
the convergence tolerances at rounding level.

Everything agrees to 1e-6 except the last model, where ``sfpanel`` stops 2e-5
standard errors from the maximum: its log-likelihood is lower than ours, exact
derivatives vanish at our estimates and not at its own.

R's ``frontier::sfa`` is compared through the exact Hessian of its likelihood.
For the true-random-effects model Stata's ``sfpanel`` maximises a simulated
likelihood: it is reproduced from its Halton draws, and our quadrature is
checked against a dense grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm

import statspai as sp

from . import _exact_derivs as ed

HERE = Path(__file__).parent
STATA = pd.read_csv(HERE / "_fixtures" / "xtfrontier_Stata.csv").set_index(
    ["fit", "term"]
)
X = ["lnk", "lnl"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    d = pd.read_csv(HERE.parent / "r_parity" / "data" / "29_panel_sfa.csv")
    d["z"] = d["lnk"] * d["lnl"]
    d["firm"] = d["unit"] // 5
    d["t"] = d.groupby("firm").cumcount()
    d["y2"] = d["lny"] - 1.5 * np.abs(np.sin(1.7 * np.arange(1, 301))) ** 3
    return d


def _close(got, ref, rtol=1e-6):
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=0)


@pytest.mark.parametrize("dist", ["truncated-normal", "half-normal"])
@pytest.mark.parametrize("model", ["ti", "tvd"])
def test_time_invariant_and_decay_models(panel, model, dist):
    fit = sp.xtfrontier(panel, "lny", X, id="unit", time="year", model=model, dist=dist)
    ref = STATA.loc[f"{model}_{'tn' if dist[0] == 't' else 'hn'}"]
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        ref.loc["ll", "b"], rel=1e-12
    )
    names = {"lnk": "lny:lnk", "lnl": "lny:lnl", "Intercept": "lny:_cons"}
    if dist == "truncated-normal":
        names["mu"] = "mu:_cons"
    if model == "tvd":
        names["eta"] = "eta:_cons"
    for ours, theirs in names.items():
        _close(fit.params[ours], ref.loc[theirs, "b"])
        _close(fit.std_errors[ours], ref.loc[theirs, "se"])
    s2 = np.exp(ref.loc["lnsigma2:_cons", "b"])
    gamma = 1 / (1 + np.exp(-ref.loc["lgtgamma:_cons", "b"]))
    _close(fit.model_info["sigma_u"], np.sqrt(gamma * s2))
    _close(fit.model_info["sigma_v"], np.sqrt((1 - gamma) * s2))


def test_true_fixed_effects_is_the_frontier_with_unit_dummies(panel):
    fit = sp.xtfrontier(panel, "y2", X, id="firm", time="t", model="tfe")
    ref = STATA.loc["tfe"]
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        ref.loc["ll", "b"], rel=1e-11
    )
    for ours, theirs, k in (
        ("lnk", "y2:lnk", 1),
        ("lnl", "y2:lnl", 1),
        ("Intercept", "y2:_cons", 1),
        ("ln_sigma_v", "lnsig2v:_cons", 2),
        ("ln_sigma_u", "lnsig2u:_cons", 2),
    ):
        _close(fit.params[ours], ref.loc[theirs, "b"] / k)
        # these were clustered by unit until 2026-12, whatever vce= said
        _close(fit.std_errors[ours], ref.loc[theirs, "se"] / k)
    clustered = sp.xtfrontier(
        panel, "y2", X, id="firm", time="t", model="tfe", vce="cluster"
    )
    robust = sp.xtfrontier(
        panel, "y2", X, id="firm", time="t", model="tfe", vce="robust", cluster="firm"
    )
    _close(clustered.std_errors, robust.std_errors, rtol=1e-12)
    # frontier y2 lnk lnl i.firm, vce(cluster firm)
    by_firm = pd.read_csv(HERE / "_fixtures" / "option_values_frontier_Stata.csv")
    by_firm = by_firm[by_firm["key"] == "tfe_cluster"].set_index("coef")["se"]
    _close(clustered.std_errors["lnk"], by_firm["y2:lnk"])
    _close(clustered.std_errors["lnl"], by_firm["y2:lnl"])


def _bc95(panel):
    y, one = panel["lny"].to_numpy(), np.ones(len(panel))
    frontier = np.column_stack([one, panel[X]])
    mean = np.column_stack([one, panel["z"]])

    def loglik(t):
        su, sv = np.exp(t[3]), np.exp(t[4])
        m, e, s2 = mean @ t[5:], y - frontier @ t[:3], su**2 + sv**2
        a = (sv**2 * m - su**2 * e) / (su * sv * np.sqrt(s2))
        terms = -np.log(2 * np.pi * s2) / 2 - (e + m) ** 2 / (2 * s2)
        return np.sum(terms + log_ndtr(a + 0j) - log_ndtr(m / su + 0j))

    return loglik


def test_inefficiency_effects_gap_is_where_sfpanel_stopped(panel):
    fit = sp.xtfrontier(
        panel, "lny", X, id="unit", time="year", model="bc95", emean=["z"]
    )
    ref = STATA.loc["bc95"]
    order = ["Frontier:_cons", "Frontier:lnk", "Frontier:lnl", "Usigma:_cons"]
    order += ["Vsigma:_cons", "Mu:_cons", "Mu:z"]
    half = np.array([1, 1, 1, 0.5, 0.5, 1, 1])
    theirs = ref.loc[order, "b"].to_numpy() * half
    ours = fit.params.to_numpy()
    loglik = _bc95(panel)
    # one likelihood, and sfpanel's maximum is the lower one
    assert loglik(theirs).real == pytest.approx(ref.loc["ll", "b"], rel=1e-12)
    assert fit.diagnostics["log_likelihood"] > ref.loc["ll", "b"]
    se = fit.std_errors.to_numpy()
    H = ed.hessian(loglik, ours, scale=se / 3)
    V = np.linalg.inv(-H)
    exact = np.sqrt(np.diag(V))
    _close(se, exact)
    away = [np.max(np.abs(V @ ed.gradient(loglik, t)) / exact) for t in (ours, theirs)]
    # (ours: 1e-9 to 1.5e-8, by the platform's rounding)
    assert away[0] < 1e-7 and 1e-5 < away[1] < 3e-5
    # a Newton step from sfpanel's numbers (up to 8e-5 away) leads to ours
    moved = theirs - np.linalg.solve(
        ed.hessian(loglik, theirs, scale=se / 3), ed.gradient(loglik, theirs)
    )
    assert np.max(np.abs(moved - ours) / exact) < 1e-7


def _pitt_lee(panel):
    """Half-normal, time-invariant: (beta, sigma2, gamma), FRONTIER's names."""
    y = panel["lny"].to_numpy()
    frontier = np.column_stack([np.ones(len(panel)), panel[X]])
    units = pd.get_dummies(panel["unit"]).to_numpy(float)
    periods = units.sum(axis=0)

    def loglik(t):
        su2, sv2 = t[4] * t[3], (1 - t[4]) * t[3]
        e = y - frontier @ t[:3]
        total, squares = e @ units, e**2 @ units
        spread = su2 * sv2 / (sv2 + periods * su2)
        mean = -su2 * total / (sv2 + periods * su2)
        terms = np.log(2) - periods / 2 * np.log(2 * np.pi * sv2) - np.log(su2) / 2
        terms = terms + np.log(spread) / 2 - squares / (2 * sv2)
        terms = terms + mean**2 / (2 * spread)
        return np.sum(terms + log_ndtr(mean / np.sqrt(spread) + 0j))

    return loglik


def test_frontier_sfa_covariance_is_not_the_inverse_hessian(panel):
    """R ``frontier::sfa`` (FRONTIER 4.1) against the exact Hessian of its own
    likelihood. At R's estimates that Hessian gives our standard errors to
    1e-5, the distance at which R stopped, and R's are 0.1% to 2% off it.
    R's also move by that much when only its starting values change, with the
    estimates the same: the matrix is built up along the search path."""
    ref = json.loads((HERE / "_fixtures" / "xtfrontier_R.json").read_text("utf-8"))
    fit = sp.xtfrontier(
        panel, "lny", X, id="unit", time="year", model="ti", dist="half-normal"
    )
    loglik = _pitt_lee(panel)
    su2, sv2 = (fit.model_info[k] ** 2 for k in ("sigma_u", "sigma_v"))
    beta = fit.params[["Intercept", *X]]
    ours = np.r_[beta, su2 + sv2, su2 / (su2 + sv2)]
    assert loglik(ours).real == pytest.approx(
        fit.diagnostics["log_likelihood"], rel=1e-12
    )
    exact = np.sqrt(np.diag(np.linalg.inv(-ed.hessian(loglik, ours))))
    _close(fit.std_errors[["Intercept", *X]], exact[:3], rtol=1e-8)
    for run in ("default", "restarted"):
        theirs = np.array(ref[run]["coef"])
        _close(theirs, ours, rtol=5e-6)
        _close(ed.maximise(loglik, theirs), ours, rtol=1e-9)
        there = np.sqrt(np.diag(np.linalg.inv(-ed.hessian(loglik, theirs))))
        _close(there, exact, rtol=2e-5)
        off = np.abs(np.array(ref[run]["se"]) / there - 1)
        assert 5e-3 < off.max() < 0.03
    a, b = (np.array(ref[k]["se"]) for k in ("default", "restarted"))
    assert np.abs(a / b - 1).max() > 0.01


# -- true random effects ---------------------------------------------------------


def _halton(n, base):
    out, i, f = np.zeros(n), np.arange(1, n + 1), 1.0
    while i.any():
        f /= base
        out += f * (i % base)
        i //= base
    return out


def _tre_loglik(d, beta, sv, su, sa, nodes, log_weights):
    """The unit effect summed over ``nodes`` (standard normal scale)."""
    e = d["yt"].to_numpy() - beta[0] - d[X].to_numpy() @ np.asarray(beta[1:])
    s = np.hypot(su, sv)
    e = e[:, None] - sa * nodes
    row = np.log(2 / s) - np.log(2 * np.pi) / 2 - e**2 / (2 * s**2)
    row = row + log_ndtr(-e * su / (sv * s))
    unit = pd.DataFrame(row).groupby(d["unit"].to_numpy()).sum().to_numpy()
    return logsumexp(unit + log_weights, axis=1).sum()


def test_true_random_effects_likelihood_against_sfpanel_and_a_dense_grid():
    """``sfpanel, model(tre)`` maximises a simulated likelihood. At its own
    estimates the integrand written here, summed over the first ``nsim`` terms
    of the Halton sequence of base 7 (the same for every unit), is its
    e(ll). The same integrand on a grid of 4,001 points is the integral
    itself: our quadrature approaches it as nodes are added, and the
    simulated maximum approaches our estimates as draws are added."""
    d = pd.read_csv(HERE / "_fixtures" / "xtfrontier_tre.csv")
    ref = pd.read_csv(HERE / "_fixtures" / "xtfrontier_tre_Stata.csv")
    ref = ref.pivot(index="nsim", columns="name", values="value")

    def fit(**kw):
        return sp.xtfrontier(
            d, "yt", X, id="unit", time="year", model="tre", dist="half-normal", **kw
        )

    fine = fit(n_quad=96)
    p = fine.params
    grid = np.linspace(-10, 10, 4001)
    dense = grid, norm.logpdf(grid) + np.log(grid[1] - grid[0])

    def at(p, *rule):
        beta = p[["Intercept", *X]].to_numpy()
        sv, su, sa = np.exp(p[["ln_sigma_v", "ln_sigma_u", "ln_sigma_alpha"]])
        return _tre_loglik(d, beta, sv, su, sa, *rule)

    off = []
    for nsim, row in ref.iterrows():
        draws = norm.ppf(_halton(nsim, 7))
        beta = row[["Frontier:_cons", "Frontier:lnk", "Frontier:lnl"]].to_numpy()
        sv, su = np.exp(row[["Vsigma:_cons", "Usigma:_cons"]].to_numpy() / 2)
        value = _tre_loglik(d, beta, sv, su, row["Theta:_cons"], draws, -np.log(nsim))
        assert value == pytest.approx(row["ll"], rel=1e-12)
        theirs = np.r_[beta, np.log([sv, su, row["Theta:_cons"]])]
        off.append(np.max(np.abs(theirs - p.to_numpy()) / fine.std_errors.to_numpy()))
    # in standard errors: 50, 500 and 5000 draws
    assert off[0] > off[1] > off[2] and off[2] < 0.05

    for q, tol in ((24, 2e-3), (96, 1e-5)):
        res = fine if q == 96 else fit()
        z, w = np.polynomial.hermite.hermgauss(q)
        rule = z * np.sqrt(2), np.log(w / np.sqrt(np.pi))
        reported = res.diagnostics["log_likelihood"]
        assert at(res.params, *rule) == pytest.approx(reported, rel=1e-12)
        assert at(res.params, *dense) == pytest.approx(reported, abs=tol)
    # the default 24 nodes: estimates within 2% of a standard error
    gap = (fit().params - p).abs() / fine.std_errors
    assert gap.max() < 0.02
