"""Kernel-weighted least-squares RD functions against R and Stata.

References: ``_fixtures/rd_closure_wls_R.json`` (R 4.5.2: ``stats::lm`` with
kernel weights, rdrobust 4.1.3 at a fixed bandwidth, sandwich 3.1.1, glmnet
4.1.10; written by ``_generate_rd_closure_wls_R.R``) and
``_fixtures/rdit_closure_Stata.json`` (Stata 18 ``newey`` and ``regress,
vce(cluster)``; written by ``_generate_rdit_closure_Stata.do``). Data:
``rd_closure.csv`` and ``rd_closure_time.csv``, the same bytes on every side.
The standard errors of the kernel-weighted fits are in
``_fixtures/rd_closure_hc1_R.json`` (``sandwich::vcovHC(type = "HC1")``,
``_generate_rd_closure_hc1_R.R``) and ``_fixtures/rd_closure_hc1_Stata.json``
(``regress [aw], vce(robust)``, ``_generate_rd_closure_hc1_Stata.do``).

What is pinned
--------------
* ``sp.rdit``: estimate, Newey-West and cluster-robust standard errors, on
  both R and Stata.
* ``sp.rd_lasso``: scikit-learn's cross-validated penalty rule replayed with
  glmnet paths, the selected set, then ``lm`` + HC1.
* ``sp.kink_unified`` (jump and kink), ``sp.rd_multi_score`` /
  ``sp.multi_score_rd``, ``sp.rd_interference``: point estimates against
  ``lm`` (and rdrobust's conventional estimate where the design is the
  one-score one); standard errors against the HC1 sandwich in R and Stata.
* ``sp.rd_extrapolate(method="ols")``: the regression-adjustment estimate
  and the score tests against ``lm`` / ``anova``. Its standard error is a
  bootstrap and has no reference.

The standard error
------------------
The HC1 sandwich of the kernel-weighted fit: (X'WX)^-1 X'W diag(e^2) W X
(X'WX)^-1 times n / (n - k), n the number of rows with positive weight.
Up to 1.60.0 these functions reported s^2 (X'WX)^-1 with
s^2 = sum(w e^2) / (sum(w) - k), which is not a variance of the estimator
(14% to 78% above the sampling standard deviation in simulation).

Tolerances: 1e-10 on everything deterministic (observed 1e-13 or better);
1e-8 on the lasso stage (coordinate descent stopped at 1e-14 in glmnet and
at scikit-learn's default duality gap; observed 3e-13).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "rd_closure_wls_R.json").read_text(encoding="utf-8"))
HC1 = json.loads((FX / "rd_closure_hc1_R.json").read_text(encoding="utf-8"))
HC1_STATA = json.loads((FX / "rd_closure_hc1_Stata.json").read_text(encoding="utf-8"))
STATA = json.loads((FX / "rdit_closure_Stata.json").read_text(encoding="utf-8"))
DF = pd.read_csv(FX / "rd_closure.csv", float_precision="round_trip")
TS = pd.read_csv(FX / "rd_closure_time.csv", float_precision="round_trip")
TS["week"] = ((TS["t"] - 1) // 7).astype(int)

RTOL = 1e-10


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- sp.rdit

_RDIT = sorted(R["rdit"])


def _rdit(key, **extra):
    q = R["rdit"][key]
    return _quiet(
        sp.rdit,
        TS,
        y="y",
        time="t",
        cutoff=200.5,
        h=q["h"],
        p=q["p"],
        kernel=q["kernel"],
        donut=q["donut"],
        **extra,
    )


@pytest.mark.parametrize("key", _RDIT)
def test_rdit_matches_lm_and_newey_west(key):
    """lm with kernel weights + sandwich::NeweyWest(prewhite, adjust = FALSE)."""
    q = R["rdit"][key]
    res = _rdit(key)
    assert res.n_obs == q["n"]
    assert res.model_info["max_lag_hac"] == q["lag"]
    assert res.model_info["vce"] == "hac"
    assert res.estimate == pytest.approx(q["tau"], rel=RTOL)
    assert res.se == pytest.approx(q["se"], rel=RTOL)


@pytest.mark.parametrize("key", _RDIT)
def test_rdit_cluster_matches_vcovcl(key):
    """``cluster=`` gives CR1 errors (sandwich::vcovCL(type = "HC1"))."""
    q = R["rdit"][key]
    res = _rdit(key, cluster="week")
    assert res.model_info["vce"] == "cluster"
    assert res.model_info["n_clusters"] == q["n_clusters"]
    assert res.estimate == pytest.approx(q["tau"], rel=RTOL)
    assert res.se == pytest.approx(q["se_cluster"], rel=RTOL)


@pytest.mark.parametrize("key", _RDIT)
def test_rdit_matches_stata(key):
    """Stata ``newey [aw = w], lag(L)`` and ``regress [aw = w], vce(cluster)``.

    ``newey`` multiplies the variance by n / (n - k); StatsPAI does not, so
    the factor is divided out. With a donut ``newey`` counts lags in calendar
    time across the hole while StatsPAI (and R's sandwich) count them in rows,
    a different estimator (0.8% apart here), so that cell compares the
    estimate and the cluster errors only.
    """
    s = STATA[key]
    res, clu = _rdit(key), _rdit(key, cluster="week")
    assert res.n_obs == s["n"]
    assert res.estimate == pytest.approx(s["tau"], rel=RTOL)
    assert clu.se == pytest.approx(s["se_cluster"], rel=RTOL)
    if s["donut"] == 0:
        unadjusted = s["se_newey"] * np.sqrt((s["n"] - s["k"]) / s["n"])
        assert res.se == pytest.approx(unadjusted, rel=RTOL)


def test_rdit_numeric_time_is_not_read_as_dates():
    """An integer or float time column keeps its own units.

    Until 2026-12 a numeric column went through ``pd.to_datetime``, which
    reads numbers as nanoseconds, and every bandwidth then contained the
    whole sample: h = 120 gave 399 effective observations instead of 240.
    The fit must not depend on the dtype of the time column.
    """
    q = R["rdit"]["tri_p1"]
    for dtype in (float, "int64", str):
        data = TS.assign(t2=(2 * TS["t"]).astype(dtype))
        res = _quiet(sp.rdit, data, y="y", time="t2", cutoff=401, h=2 * q["h"])
        assert res.n_obs == q["n"]
        assert res.estimate == pytest.approx(q["tau"], rel=RTOL)


# ------------------------------------------------------------ sp.rd_lasso

ZCOLS = [f"z{i}" for i in range(1, 9)]


@pytest.mark.parametrize("key", sorted(R["lasso"]))
def test_rd_lasso_selection_and_post_selection_fit(key):
    q = R["lasso"][key]
    res = _quiet(sp.rd_lasso, DF, y="y", x="x", covs=ZCOLS, h=q["h"])
    info = res.model_info
    assert res.n_obs == q["n"]
    assert info["lasso_alpha_y"] == pytest.approx(q["alpha_y"], rel=1e-8)
    assert info["lasso_alpha_d"] == pytest.approx(q["alpha_d"], rel=1e-8)
    assert info["selected_from_outcome"] == q["selected_y"]
    assert info["selected_from_treatment"] == q["selected_d"]
    assert info["selected_covariates"] == q["selected"]
    assert res.estimate == pytest.approx(q["tau"], rel=1e-8)
    assert res.se == pytest.approx(q["se_hc1"], rel=1e-8)


# -------------------------------------------------------- sp.kink_unified


@pytest.mark.parametrize("key, kwargs", [("default", {}), ("h04", dict(bandwidth=0.4))])
def test_kink_unified_jump_and_kink(key, kwargs):
    """Jump and kink of E[y | x]: lm, and rdrobust's conventional estimate.

    The bunching elasticity the function also returns is its own construction
    and has no reference; it is not compared.
    """
    q = R["kink"][key]
    res = sp.kink_unified(DF, y="y", running="x", **kwargs)
    assert res.bandwidth == pytest.approx(q["h"], rel=1e-12)
    assert res.rdd_effect == pytest.approx(q["jump"], rel=RTOL)
    assert res.rkd_effect == pytest.approx(q["kink"], rel=RTOL)
    assert res.rdd_effect == pytest.approx(q["rdrobust_jump"], rel=RTOL)
    assert res.rkd_effect == pytest.approx(q["rdrobust_kink"], rel=RTOL)
    hc = HC1["kink"][key]
    assert hc["jump"] == pytest.approx(q["jump"], rel=1e-12)
    assert res.rdd_se == pytest.approx(hc["se_jump"], rel=RTOL)
    assert res.rkd_se == pytest.approx(hc["se_kink"], rel=RTOL)


def test_kink_unified_matches_stata_robust():
    """regress y x t tx [aw = triangular], vce(robust) at h = 0.4."""
    q = HC1_STATA["kink_h04"]
    res = sp.kink_unified(DF, y="y", running="x", bandwidth=0.4)
    assert res.rdd_effect == pytest.approx(q["jump"], rel=RTOL)
    assert res.rkd_effect == pytest.approx(q["kink"], rel=RTOL)
    assert res.rdd_se == pytest.approx(q["se_jump"], rel=RTOL)
    assert res.rkd_se == pytest.approx(q["se_kink"], rel=RTOL)


def test_rdmc_shared_score_is_the_same_local_linear_fit():
    """One cutoff and one bandwidth: the jump regression above, in R and Stata.

    Up to 1.60.0 the standard error used the kernel weights as precision
    weights, about 20% below the sampling standard deviation.
    """
    res = sp.rdmc(DF, y="y", x="x", cutoffs=[0.0], bandwidth=0.4)
    (row,) = res.cutoff_results
    for q in (HC1["kink"]["h04"], HC1_STATA["kink_h04"]):
        assert row["n"] == q["n"]
        assert row["estimate"] == pytest.approx(q["jump"], rel=RTOL)
        assert row["se"] == pytest.approx(q["se_jump"], rel=RTOL)


# ------------------------------------- sp.rd_multi_score / sp.multi_score_rd


@pytest.mark.parametrize("key, kwargs", [("default", {}), ("h05", dict(bandwidth=0.5))])
def test_rd_multi_score_local_linear(key, kwargs):
    """Treated when both scores cross; kernel in the binding score.

    lm(y ~ x + x2 + t + t:x + t:x2, weights = K(min(x, x2) / h)).
    """
    q = R["multi_score"][key]
    res = sp.rd_multi_score(
        DF, y="y2", running_vars=["x", "x2"], cutoffs=[0.0, 0.0], **kwargs
    )
    assert res.bandwidth == pytest.approx(q["h"], rel=1e-12)
    assert res.boundary_effect == pytest.approx(q["effect"], rel=RTOL)
    assert res.se == pytest.approx(HC1["multi_score"][key]["se"], rel=RTOL)
    assert res.boundary_share == pytest.approx(q["share"], rel=1e-12)


def test_rd_multi_score_matches_stata_robust():
    """regress y2 x x2 t tx tx2 [aw = K(min score / 0.5)], vce(robust)."""
    q = HC1_STATA["multi_score_h05"]
    res = sp.rd_multi_score(
        DF, y="y2", running_vars=["x", "x2"], cutoffs=[0.0, 0.0], bandwidth=0.5
    )
    assert res.boundary_effect == pytest.approx(q["effect"], rel=RTOL)
    assert res.se == pytest.approx(q["se"], rel=RTOL)


def test_multi_score_rd_alias():
    q = R["multi_score"]["h05"]
    res = sp.multi_score_rd(
        DF, y="y2", running_vars=["x", "x2"], cutoffs=[0.0, 0.0], bandwidth=0.5
    )
    assert res.boundary_effect == pytest.approx(q["effect"], rel=RTOL)
    assert res.se == pytest.approx(HC1["multi_score"]["h05"]["se"], rel=RTOL)
    assert res.se == pytest.approx(HC1_STATA["multi_score_h05"]["se"], rel=RTOL)


# ------------------------------------------------------ sp.rd_interference


def test_rd_interference_two_local_linear_fits():
    """Own-score and neighbour-score discontinuities, each one lm fit.

    This is not the estimator of the R package ``rddinterf`` (effective
    treatment boundaries from a network); see the ledger. The test ties the
    arithmetic to lm, and the direct effect to rdrobust.
    """
    q = R["interference"]
    res = sp.rd_interference(
        DF, y="y", running="x", neighbour_running="xn", bandwidth=q["h"]
    )
    d, s = q["direct"], q["spillover"]
    assert res.direct_effect == pytest.approx(d["effect"], rel=RTOL)
    assert res.direct_effect == pytest.approx(q["rdrobust_direct"], rel=RTOL)
    assert res.spillover_effect == pytest.approx(s["effect"], rel=RTOL)
    hc = HC1["interference"]
    assert res.direct_se == pytest.approx(hc["direct"]["se"], rel=RTOL)
    assert res.spillover_se == pytest.approx(hc["spillover"]["se"], rel=RTOL)
    for got, got_se, key in (
        (res.direct_effect, res.direct_se, "interference_direct"),
        (res.spillover_effect, res.spillover_se, "interference_spillover"),
    ):
        assert got == pytest.approx(HC1_STATA[key]["effect"], rel=RTOL)
        assert got_se == pytest.approx(HC1_STATA[key]["se"], rel=RTOL)


# ------------------------------------------------------- sp.rd_extrapolate


def test_rd_extrapolate_ols_core():
    """Regression adjustment at the pooled covariate mean, and the score tests.

    ``effect_at_covariate_means`` is predict(lm treated) - predict(lm control)
    at mean(Z); the conditional-independence tests are the F tests of the
    score given the covariates on each side. The effects by evaluation point
    are in ``test_rd_extrapolate_parity.py``.
    """
    q = R["extrapolate"]
    res = _quiet(sp.rd_extrapolate, DF, y="y", x="x", covs=["z1", "z2"])
    at_means = res.model_info["effect_at_covariate_means"]["estimate"]
    assert at_means == pytest.approx(q["ate"], rel=RTOL)
    assert res.model_info["n_control"] == q["n_control"]
    assert res.model_info["n_treated"] == q["n_treated"]
    test = res.model_info["conditional_independence_test"]
    assert test["control_side"]["f_stat"] == pytest.approx(q["control"]["f"], rel=RTOL)
    assert test["treated_side"]["f_stat"] == pytest.approx(q["treated"]["f"], rel=RTOL)
    assert test["control_side"]["p_value"] == pytest.approx(q["control"]["p"], rel=1e-8)
    assert test["treated_side"]["p_value"] == pytest.approx(q["treated"]["p"], rel=1e-8)
