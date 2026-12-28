"""Time-series options once more on a second data set, against R
(``_fixtures/_generate_opt27_ts_review.R``: leaps, KFAS, urca, tsDyn, glarma,
cccp and CausalImpact run as black boxes): gaps in a state-space series, exogenous
columns beside a restricted constant or trend, a threshold with ties. Then the
options that a function used to accept and leave out of the model without a word.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_impact import _bsts

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_review.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_review_data.csv")


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def test_criteria_of_the_subset_models_are_those_of_leaps():
    tab = sp.arma_subsets(D["a"], 2, 2, criterion="bic", ar_order=5).table
    best = tab.sort_values("rss").groupby("size").first()
    for ours, theirs in (("bic",) * 2, ("cp",) * 2, ("rss",) * 2, ("adj_r2", "adjr2")):
        close(best[ours], R["leaps"][theirs])


def test_stationary_start_with_missing_dates_matches_kfas():
    ref = R["gaps"]
    out = sp.kalman_filter(
        D["bm"],
        F=[[0.5, 0.3], [1, 0]],
        G=[[1, -0.4]],
        Q=[[1.2, 0], [0, 0]],
        R=0.3,
        init="stationary",
        smooth=True,
    )
    close(out.loglik, ref["loglik"])
    close(np.asarray(out.filtered_state)[ref["at"]], ref["filtered"], atol=1e-12)
    close(np.asarray(out.smoothed_state)[ref["at"]], ref["smoothed"], atol=1e-12)


@pytest.mark.parametrize("trend", ["rc", "rt"])
def test_johansen_exogenous_columns_beside_a_restricted_term(trend):
    ref, names = R["johansen"][trend], ["l1", "l2", "l3"]
    kw = dict(lags=1, trend=trend, exog=["x1", "x2"])
    close(sp.johansen(D, names, **kw).test_stats, ref["trace"])
    a = sp.johansen_lrtest(D, names, loading=np.eye(3)[:, :2], rank=1, **kw)
    b = sp.johansen_lrtest(D, names, beta=np.array(ref["H"]), rank=1, **kw)
    close([a.statistic, a.pvalue], ref["alpha"], 1e-8)
    close([b.statistic, b.pvalue], ref["beta"], 1e-8)


def test_tar_on_another_series_with_two_lags_in_both_regimes():
    ref = R["setar"]
    fit = sp.tar(
        "b", data=D, threshold_var="z", p1=2, p2=2, delay=1, trim=0.15, method="cls"
    )
    assert fit.threshold == ref["th"]
    close(fit.params, ref["b"])
    close(sum(fit.rss.values()), ref["ssr"])


def test_glarma_offset_with_score_residuals():
    """The covariance of ``method = "NR"`` is not the inverse Hessian of its own
    likelihood for these residuals (docstring of sp.glarma): not compared."""
    ref = R["glarma"]
    fit = sp.glarma("cnt", ["x1"], data=D, offset="off", ma=1, residuals="score")
    close(fit.params, ref["delta"])
    close(fit.log_likelihood, ref["loglik"], 1e-12)


def test_prior_of_the_level_is_the_one_causal_impact_builds():
    """``model.args = list(prior.level.sd = )``: guess, degrees of freedom and
    upper limit of the prior in the fitted ``bsts`` object."""
    y = D["a"].iloc[:120].to_numpy()
    y = (y - y.mean()) / y.std(ddof=1)
    for sd, ref in zip(R["level"]["sd"], R["level"]["prior"]):
        p = _bsts.priors(y, None, sd)
        close([p["level_sigma_guess"], p["level_df"], p["level_upper"]], ref)


def test_risk_budgets_match_cccp():
    """``cccp::rp``, an interior-point solver of the same convex problem."""
    ref = R["budgets"]
    cov = D[["a", "b", "c", "x1", "x2"]].cov()
    fit = sp.portfolio_optimize(cov=cov, objective="risk_parity", risk_budgets=ref["b"])
    close(fit.weights, ref["w"], 1e-10)


CHAIN = dict(draws=20, burnin=5, seed=1)
PAIR = D[["a", "b"]]
LEVELS = D[["l1", "l2", "l3"]]
TEN = D["a"].iloc[:60]


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda: sp.bvar(PAIR, lags=1, ssvs_scales=(0.05, 20)), "ssvs_scales"),
        (lambda: sp.bvar(PAIR, lags=1, ssvs_prob=0.2), "ssvs_prob"),
        (lambda: sp.bayes_garch(D["a"], nu_prior=0.3, **CHAIN), "nu_prior"),
        (lambda: sp.bayes_ucm(TEN, phi_prior=(0.0, 1.0), **CHAIN), "phi_prior"),
        (lambda: sp.bayes_ucm(TEN, drift_prior=(0.0, 1.0), **CHAIN), "drift_prior"),
        (lambda: sp.bayes_ucm(TEN, cycle_initial="zero", **CHAIN), "cycle_initial"),
        (
            lambda: sp.bayes_vecm(LEVELS, prior="linear", space_tau=0.2, **CHAIN),
            "space_tau",
        ),
        (lambda: sp.bayes_vecm(LEVELS, prior="linear", shrink=3, **CHAIN), "shrink"),
        (lambda: sp.tvp_var(PAIR, lags=1, sigma0=np.eye(2)), "sigma0"),
        (lambda: sp.mgarch(PAIR, y=["a", "b"], model="cholesky", p=2), "p="),
        (lambda: sp.mgarch(PAIR, y=["a", "b"], model="ewma", q=2), "q="),
        (lambda: sp.arima("a", data=D, order=(1, 0, 0), max_d=0), "max_d"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_an_option_that_the_model_has_no_place_for_is_refused(call, name):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match=name) as err:
        call()
    assert err.value.recovery_hint
