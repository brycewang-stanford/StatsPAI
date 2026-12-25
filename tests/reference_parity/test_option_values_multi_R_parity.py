"""Options of the multivariate, portfolio and copula functions.

References: ``_fixtures/option_values_multi_R.json`` (rrcov, softImpute, sn,
quadprog, FRAPO, copula, PerformanceAnalytics;
``_generate_option_values_multi_R.R``) and
``_fixtures/option_values_multi_Stata.csv`` (``discrim knn``;
``_generate_option_values_multi_Stata.do``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.copulas import copula, copula_fit
from statspai.multivariate import robust_cov, skew_t_fit
from statspai.portfolio import (
    performance_measures,
    portfolio_frontier,
    portfolio_optimize,
    portfolio_risk,
)

FX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


R = _json("option_values_multi_R.json")


# -------------------------------------------------------------- robust_cov
@pytest.mark.parametrize(
    "key, method, kw, rtol",
    [
        ("s25", "s", dict(breakdown=0.25), 1e-8),
        ("s10", "s", dict(breakdown=0.10), 1e-8),
        ("mm_80_shape", "mm", dict(efficiency=0.80), 1e-7),
        (
            "mm_80_location",
            "mm",
            dict(efficiency=0.80, efficiency_of="location"),
            1e-7,
        ),
        ("mm_95_shape", "mm", dict(efficiency_of="shape"), 1e-7),
        ("mm_95_location", "mm", dict(efficiency_of="location"), 1e-7),
        ("mm_bdp25", "mm", dict(breakdown=0.25), 1e-7),
        # below the attainable range: hard rejection on both sides
        ("m30", "m", dict(breakdown=0.30), 1e-12),
        # CovMve scales by the share of rows kept; 300,000 random subsets
        # there, all 17,296 of them here
        ("mve", "mve", dict(consistency="kept"), 1e-12),
        ("mve75", "mve", dict(coverage=0.75, consistency="kept"), 1e-12),
    ],
)
def test_robust_cov(key, method, kw, rtol):
    fit = robust_cov(_json("robust_cov_parity.json")["x"], method, **kw)
    np.testing.assert_allclose(fit.center, R[key]["center"], rtol=rtol)
    np.testing.assert_allclose(np.ravel(fit["cov"]), R[key]["cov"], rtol=rtol)


def test_constrained_m_estimator_out_of_the_attainable_range():
    """From six variables on, 5% rejection does not go with a breakdown point
    of 0.45, the default: the weights are then 0 / 1 as in rrcov, not a pure
    biweight."""
    x = np.random.default_rng(1).normal(size=(200, 8))
    w = np.asarray(robust_cov(x, "m").weights)
    assert set(np.unique(w)) == {0.0, 1.0}
    assert 0.02 < 1 - w.mean() < 0.12


# -------------------------------------------------------------- skew_t_fit
@pytest.mark.parametrize(
    "key, kw",
    [
        ("t_free", dict(family="t")),
        ("t_nu5", dict(family="t", dof=5)),
        ("st_nu5", dict(dof=5)),
    ],
)
def test_skew_t_fit_families_and_fixed_dof(key, kw):
    y = np.array(_json("skew_t_parity.json")["y"])
    fit = skew_t_fit(y, **kw)
    ref = R[key]
    assert fit.loglik == pytest.approx(ref["loglik"], abs=1e-8)
    assert fit.loglik >= ref["loglik"] - 1e-10
    dp = ref["dp"]
    want = dp[:4] + dp[5:]  # Omega is printed with both off-diagonal cells
    # nlminb leaves mst.mple 3e-11 to 1e-9 below our maximum, so a few 1e-6
    # away from it: the score of the t density must be smaller at ours
    np.testing.assert_allclose(fit.coef["estimate"], want, rtol=6e-6)


# -------------------------------------------------------------- pca_impute
@pytest.mark.parametrize(
    "key, kw",
    [
        ("pca_raw", dict(n_components=2, center=False, scale=False)),
        (
            "pca_raw_soft",
            dict(n_components=3, penalty=1.5, center=False, scale=False),
        ),
        ("pca_center", dict(n_components=2, scale=False)),
        ("pca_scale", dict(n_components=2, center=False)),
    ],
)
def test_pca_impute_scaling(key, kw):
    data = pd.read_csv(FX / "pca_impute_R_data.csv")
    fit = sp.pca_impute(data, tol=1e-13, **kw)
    assert fit.converged
    np.testing.assert_allclose(fit.completed, R[key], rtol=1e-8)
    # why the R table is iterated on: softImpute alone stops early
    assert max(R["softimpute_last_step"]) > 1e-5


# ----------------------------------------------------------------- discrim
@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("ties", ["missing", "first", "nearest"])
def test_knn_ties(k, ties):
    d = pd.read_csv(FX / "option_values_multi_Stata.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.discrim(
            d, "g", ["u", "v"], method="knn", k=k, priors="equal", ties=ties
        )
        loo = fit.loo()
    got = fit.predicted.to_numpy(dtype=float)
    np.testing.assert_array_equal(got, d[f"c{k}_{ties}"])
    if ties == "missing":
        assert np.isnan(got).any()
    got = loo["class"].to_numpy(dtype=float)
    np.testing.assert_array_equal(got, d[f"l{k}_{ties}"])


def test_knn_posteriors_with_given_priors():
    """Leave-one-out: the own group counts one member fewer, the priors stay."""
    d = pd.read_csv(FX / "option_values_multi_Stata.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.discrim(d, "g", ["u", "v"], method="knn", k=4, priors=[0.5, 0.3, 0.2])
        loo = fit.loo()
    np.testing.assert_allclose(fit.posterior, d[["pr1", "pr2", "pr3"]], atol=1e-12)
    np.testing.assert_allclose(loo[[1, 2, 3]], d[["loo1", "loo2", "loo3"]], atol=1e-12)


# -------------------------------------------------------------- portfolios
@pytest.fixture(scope="module")
def returns():
    return pd.read_csv(FX / "portfolio_returns.csv")


ASSETS = list("ABCDE")


@pytest.mark.parametrize(
    "key, kw",
    [
        ("gmv_budget", dict(budget=0.7)),
        (
            "gmv_linear",
            dict(
                A_ub=[[1, 1, 0, 0, 0]], b_ub=[0.3], A_eq=[[0, 0, 1, -2, 0]], b_eq=[0.0]
            ),
        ),
        ("mtd20", dict(objective="min_tail_dependence", tail_k=20)),
    ],
)
def test_portfolio_constraints(returns, key, kw):
    w = portfolio_optimize(returns[ASSETS], **kw).weights
    np.testing.assert_allclose(w, R[key], atol=1e-9)


def test_portfolio_frontier_with_linear_constraints(returns):
    X = returns[ASSETS]
    f = portfolio_frontier(
        X, targets=R["targets"], A_ub=[[1, 1, 0, 0, 0]], b_ub=[0.6], rf=1e-4
    )
    W = np.array(R["frontier"])
    np.testing.assert_allclose(f.weights, W, atol=1e-9)
    sd = np.sqrt(np.einsum("ij,jk,ik->i", W, X.cov().to_numpy(), W))
    np.testing.assert_allclose(f.table["volatility"], sd, rtol=1e-9)
    np.testing.assert_allclose(
        f.table["sharpe_ratio"], (np.array(R["targets"]) - 1e-4) / sd, rtol=1e-9
    )


def test_risk_parity_budgets(returns):
    """The budgets are the shares of the variance: the defining equations."""
    b = np.array([0.4, 0.25, 0.15, 0.1, 0.1])
    S = returns[ASSETS].cov().to_numpy()
    for scale in (1, 7):  # rescaled to one
        fit = portfolio_optimize(
            returns[ASSETS], "risk_parity", risk_budgets=(scale * b).tolist()
        )
        w = np.asarray(fit.weights)
        np.testing.assert_allclose(w * (S @ w) / (w @ S @ w), b, rtol=1e-8)
        assert w.sum() == pytest.approx(1, abs=1e-12) and (w > 0).all()


def test_max_utility_under_mean_uncertainty(returns):
    """First-order conditions of ``mean'w - g/2 w'Sw - k sd(w)``, sum one."""
    X = returns[ASSETS]
    g, k = 5.0, 0.08
    fit = portfolio_optimize(
        X, "max_utility", risk_aversion=g, mean_uncertainty=k, shorts=True
    )
    w, S = np.asarray(fit.weights), X.cov().to_numpy()
    grad = X.mean().to_numpy() - g * S @ w - k * S @ w / np.sqrt(w @ S @ w)
    np.testing.assert_allclose(grad - grad.mean(), 0, atol=1e-9)
    assert w.sum() == pytest.approx(1, abs=1e-10)


def test_additive_drawdown_limit(returns):
    """``wealth="additive"``: the limit binds on the running sum of returns."""
    X = returns[ASSETS]
    fit = portfolio_optimize(X, "max_return", max_drawdown=0.08, wealth="additive")
    path = np.concatenate([[0.0], np.cumsum(X.to_numpy() @ np.asarray(fit.weights))])
    dd = (np.maximum.accumulate(path) - path).max()
    assert dd == pytest.approx(0.08, abs=1e-9)
    assert fit.final_return == pytest.approx(path[-1], rel=1e-10)
    # a linear programme: no feasible direction towards a vertex improves it
    for j in range(5):
        v = 0.999 * np.asarray(fit.weights) + 0.001 * np.eye(5)[j]
        q = np.concatenate([[0.0], np.cumsum(X.to_numpy() @ v)])
        worse = q[-1] <= path[-1] + 1e-12
        assert worse or (np.maximum.accumulate(q) - q).max() > 0.08


def test_performance_options(returns):
    r = performance_measures(returns["B"], geometric=False)
    for name, want in R["perf_arith"].items():
        assert r[name] == pytest.approx(want, rel=1e-11), name
    # PerformanceAnalytics::AverageDrawdown ignores geometric = FALSE
    a, b = R["average_drawdown_R"]
    assert a == b != R["perf_arith"]["average_drawdown"]
    r = performance_measures(returns["B"], mar=5e-4)
    for name, want in R["perf_mar"].items():
        assert r[name] == pytest.approx(want, rel=1e-11), name


def test_portfolio_risk_given_moments_and_bandwidth(returns):
    X = returns[ASSETS]
    w = np.array([0.3, 0.1, 0.25, 0.2, 0.15])
    a = portfolio_risk(w, X, measure="var", ddof=1)
    b = portfolio_risk(w, mean=X.mean(), cov=X.cov(), measure="var")
    np.testing.assert_allclose(a.table["component"], b.table["component"], rtol=1e-12)
    # kernel-weighted mean loss near the VaR, rescaled to add up to it
    h = 0.004
    k = portfolio_risk(w, X, measure="var", method="historical", bandwidth=h)
    p = X.to_numpy() @ w
    u = (-p - k.risk) / h
    kern = np.where(np.abs(u) < 1, 1 - u**2, 0.0)
    part = -(kern @ (X.to_numpy() * w)) / kern.sum()
    np.testing.assert_allclose(k.table["component"], part * k.risk / part.sum())


# ----------------------------------------------------------------- copulas
@pytest.mark.parametrize("survival", [False, True])
@pytest.mark.parametrize("family", ["clayton", "gumbel", "frank", "gaussian", "t"])
def test_copula_from_tau_and_survival(family, survival):
    kw = {"dof": 4} if family == "t" else {}
    c = copula(family, tau=0.4, survival=survival, **kw)
    ref = R[f"cop_{family}"]
    pts = np.array(R["points"])
    # copula inverts tau of the Frank family on a spline: 4e-9
    rtol = 1e-8 if family == "frank" else 1e-11
    np.testing.assert_allclose(
        c.pdf(pts), ref["spdf" if survival else "pdf"], rtol=rtol
    )
    if family != "t":  # pCopula has no t distribution with a survival rotation
        np.testing.assert_allclose(
            c.cdf(pts), ref["scdf" if survival else "cdf"], rtol=rtol
        )


def test_t_copula_with_fixed_dof(returns):
    fit = copula_fit(returns[["A", "B"]], "t", dof=6)
    rho, ll = R["tfixed"]
    # the t quantiles of SciPy 1.15 are right to 4e-12, those of 1.17 to 1e-15
    assert fit.loglik == pytest.approx(ll, rel=1e-11)
    # R differentiates numerically: the likelihood is flat to 1e-12 here
    assert fit.coef["estimate"].iloc[0] == pytest.approx(rho, rel=1e-6)
