"""Efficient frontier, Black-Litterman, entropy pooling and copula opinion
pooling against R.

``_fixtures/_generate_portfolio_views_R.R`` runs fPortfolio (quadprog, Rglpk),
BLCOP 0.3.3 and PortfolioAnalytics on ``portfolio_returns.csv`` (260 periods,
five assets) and freezes the numbers in ``portfolio_views_R.json``. Nothing
here calls R.

Conventions the numbers depend on (each is pinned below):

* fPortfolio places its first long-only frontier target a hair below the
  smallest asset mean (its weights then sum to 1 - 1.5e-9), a target no
  fully invested long-only portfolio reaches; that point is left out.
* BLCOP's ``confidences`` are reciprocal view variances, and ``kappa > 0``
  replaces them with ``kappa * P S P'`` (the full matrix). Its
  ``posteriorCovar`` is the predictive covariance, ``cov`` here.
* ``PortfolioAnalytics::black.litterman`` is Meucci's form: ``tau = 1``, view
  covariance ``P S P'``, and its ``BLSigma`` is ``mean_cov`` here.
* ``EntropyProg`` solves the same dual with nloptr and stops at its
  tolerance: its probabilities sum to one up to 1e-9.
* ``BLCOP::COPPosterior`` draws the pooled marginal of a view at random, where
  ``sp.copula_opinion_pooling`` takes its exact quantiles. The directions
  orthogonal to the views and the ranks are deterministic in both.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import null_space

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "portfolio_views_R.json").read_text(encoding="utf-8"))
X = pd.read_csv(FIX / "portfolio_returns.csv")[list("ABCDE")]  # 8 decimals
S = X.cov().to_numpy()
MU = X.mean().to_numpy()

# -- sp.portfolio_frontier ----------------------------------------------------

FRONTIERS = {
    "long_only": (dict(), 1),
    "shorts": (dict(shorts=True), 0),
    "box": (dict(lower=0.05, upper=0.6), 0),
    "cvar": (dict(risk="cvar", alpha=0.05), 1),
}


@pytest.mark.parametrize("name", list(FRONTIERS))
def test_frontier_matches_fportfolio(name):
    kw, first = FRONTIERS[name]
    ref = R["frontier"][name]
    targets = np.asarray(ref["target"])[first:]
    assert targets.size >= 7
    res = sp.portfolio_frontier(X, targets=targets, **kw)
    # one quadratic (or linear) programme per point with a unique solution:
    # weights of order 1 agree to solver rounding (observed 2e-14)
    np.testing.assert_allclose(
        res.weights.to_numpy(), np.asarray(ref["weights"])[first:], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(res.table["target_return"], targets, rtol=1e-12)
    np.testing.assert_allclose(
        res.table["volatility"], np.asarray(ref["sigma"])[first:], rtol=1e-10
    )
    if name == "cvar":
        np.testing.assert_allclose(
            res.table["cvar"], np.asarray(ref["cvar"])[first:], rtol=1e-10
        )


def test_frontier_default_grid_starts_at_fportfolio_minimum_variance():
    ref = R["frontier"]["gmv"]
    res = sp.portfolio_frontier(X, n_points=5)
    np.testing.assert_allclose(res.weights.iloc[0], ref["weights"], rtol=0, atol=1e-10)
    grid = np.linspace(ref["target"], MU.max(), 5)
    np.testing.assert_allclose(res.table["target_return"], grid, rtol=1e-10)
    # the last point is the asset with the highest mean
    np.testing.assert_allclose(res.weights.iloc[-1], np.eye(5)[MU.argmax()], atol=1e-9)


# -- sp.black_litterman -------------------------------------------------------

P = np.asarray(R["bl"]["P"], float)
Q = np.asarray(R["bl"]["q"], float)
CONF = np.asarray(R["bl"]["confidences"], float)


@pytest.mark.parametrize(
    "ref", R["bl"]["blcop"], ids=lambda r: f"tau{r['tau']}-kappa{r['kappa']}"
)
def test_black_litterman_matches_blcop(ref):
    view_cov = 1.0 / CONF if ref["kappa"] == 0 else ref["kappa"] * P @ S @ P.T
    res = sp.black_litterman(S, P, Q, mean=MU, tau=ref["tau"], view_cov=view_cov)
    # closed form, 5 x 5 linear algebra: rounding only (observed 8e-15)
    np.testing.assert_allclose(res.mean, ref["mean"], rtol=1e-11)
    np.testing.assert_allclose(res["cov"].to_numpy(), ref["cov"], rtol=1e-11)


def test_black_litterman_one_view_matches_blcop():
    ref = R["bl"]["one_view"]
    res = sp.black_litterman(
        S, P[:1], Q[:1], mean=MU, tau=ref["tau"], view_cov=1.0 / CONF[:1]
    )
    np.testing.assert_allclose(res.mean, ref["mean"], rtol=1e-11)
    np.testing.assert_allclose(res["cov"].to_numpy(), ref["cov"], rtol=1e-11)


def test_black_litterman_matches_portfolio_analytics():
    ref = R["bl"]["meucci"]
    res = sp.black_litterman(S, P, Q, mean=MU, tau=1.0, view_cov=P @ S @ P.T)
    np.testing.assert_allclose(res.mean, ref["mean"], rtol=1e-11)
    np.testing.assert_allclose(res["mean_cov"].to_numpy(), ref["cov"], rtol=1e-11)
    # predictive covariance = return covariance + covariance of the mean
    np.testing.assert_allclose(
        res["cov"].to_numpy(), S + res["mean_cov"].to_numpy(), rtol=1e-13
    )


def test_black_litterman_default_view_covariance_is_he_litterman():
    # default: diag(tau P S P'), i.e. BLCOP confidences 1 / diag(tau P S P')
    tau = 0.05
    res = sp.black_litterman(S, P, Q, mean=MU, tau=tau)
    same = sp.black_litterman(
        S, P, Q, mean=MU, tau=tau, view_cov=np.diag(tau * P @ S @ P.T)
    )
    np.testing.assert_allclose(res.mean, same.mean, rtol=1e-13)
    # a view as uncertain as the prior moves the view portfolio half way
    one = sp.black_litterman(S, P[:1], Q[:1], mean=MU, tau=tau)
    np.testing.assert_allclose(
        one.views["posterior"], 0.5 * (P[:1] @ MU + Q[:1]), rtol=1e-12
    )


# -- sp.entropy_pooling -------------------------------------------------------

VIEWS = {
    "mean_view": ["A == 0.002"],
    "two_means": ["A == 0.002", "D == 0.0004"],
    "ranking": ["E <= D"],
    "mean_and_variance": ["B == 0.0005", "(B - 0.0005)**2 <= 1.5e-4"],
    "slack": ["B - A <= 0.01", "C == 0.001"],
}


@pytest.mark.parametrize("name", list(VIEWS))
def test_entropy_pooling_matches_entropyprog(name):
    ref = R["entropy"][name]
    assert ref["converged"]
    res = sp.entropy_pooling(X, VIEWS[name])
    p = res.probabilities.to_numpy()
    # EntropyProg stops at nloptr's tolerance (its probabilities sum to one
    # up to 1.4e-9); observed gaps 7e-12 to 2e-7 on probabilities near 1/260
    np.testing.assert_allclose(p, ref["p"], rtol=1e-6)
    # the solution itself: a probability vector that meets the views and is
    # an exponential tilting of the prior in the view functions
    assert abs(p.sum() - 1.0) < 1e-13
    gaps = res.views.set_index("view")
    for view in VIEWS[name]:
        gap = gaps.loc[view, "posterior_gap"]
        if "==" in view:
            assert abs(gap) < 1e-12
        else:
            assert gap < 1e-12
            # complementary slackness
            assert abs(gap * gaps.loc[view, "multiplier"]) < 1e-12
    np.testing.assert_allclose(
        res.relative_entropy, np.sum(p * np.log(p * p.size)), rtol=1e-10, atol=1e-15
    )


def test_entropy_pooling_with_a_prior_matches_entropyprog():
    ref = R["entropy"]["prior"]
    res = sp.entropy_pooling(X, ["A == 0.002"], prior=ref["prior"])
    np.testing.assert_allclose(res.probabilities, ref["p"], rtol=1e-6)
    tilt = np.log(res.probabilities.to_numpy() / np.asarray(ref["prior"]))
    slope, intercept = np.polyfit(X["A"].to_numpy(), tilt, 1)
    np.testing.assert_allclose(tilt, intercept + slope * X["A"], atol=1e-10)


# -- sp.copula_opinion_pooling ------------------------------------------------

COP = R["cop"]
MARKET = np.asarray(COP["market"], float)
PICK = np.asarray(COP["pick"], float)
VIEW = stats.norm(COP["view_mean"], COP["view_sd"])


@pytest.mark.parametrize("key, conf", [("post_full", 1.0), ("post_half", 0.5)])
def test_copula_pooling_keeps_what_blcop_keeps(key, conf):
    theirs = np.asarray(COP[key], float)
    ours = sp.copula_opinion_pooling(
        MARKET, [PICK], [VIEW], confidence=conf
    ).scenarios.to_numpy()
    # directions orthogonal to the view are the market's in both (scenarios
    # of order 1e-2 stored to 12 digits)
    rest = null_space(PICK[None, :])
    np.testing.assert_allclose(ours @ rest, theirs @ rest, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours @ rest, MARKET @ rest, rtol=0, atol=1e-12)
    # same copula: the view portfolio keeps the market's ranks in both
    rank = stats.rankdata(MARKET @ PICK)
    np.testing.assert_array_equal(stats.rankdata(ours @ PICK), rank)
    np.testing.assert_array_equal(stats.rankdata(theirs @ PICK), rank)


def test_copula_pooling_full_confidence_is_the_view_distribution():
    res = sp.copula_opinion_pooling(MARKET, [PICK], [VIEW])
    z = np.sort(res.scenarios.to_numpy() @ PICK)
    t = z.size
    np.testing.assert_allclose(z, VIEW.ppf((np.arange(t) + 0.5) / t), rtol=1e-9)
    # screen against BLCOP, which samples that marginal: over 200 seeds its
    # mean and sd of the view portfolio centre on ours within 4 Monte Carlo
    # standard errors (observed 0.1 and 1.6)
    mc = COP["mc"]
    root = np.sqrt(mc["reps"])
    assert abs(z.mean() - mc["mean_of_mean"]) < 4 * mc["sd_of_mean"] / root
    assert abs(z.std(ddof=1) - mc["mean_of_sd"]) < 4 * mc["sd_of_sd"] / root


def test_copula_pooling_zero_confidence_returns_the_market():
    res = sp.copula_opinion_pooling(MARKET, [PICK], [VIEW], confidence=0.0)
    np.testing.assert_allclose(res.scenarios.to_numpy(), MARKET, rtol=0, atol=1e-15)
