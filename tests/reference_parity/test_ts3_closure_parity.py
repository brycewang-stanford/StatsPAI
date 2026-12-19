"""Time-series tools against R and Stata on the same bytes (frozen fixtures).

Inputs are the ``ts3_closure_*`` files written once by
``_fixtures/_generate_ts3_closure_data.py``; the reference numbers are in
``_fixtures/ts3_closure_R.json`` (``_generate_ts3_closure_R.R``, R 4.5.2) and
``_fixtures/ts3_closure_Stata.csv`` (``_generate_ts3_closure_Stata.do``,
Stata 18 MP). No R or Stata is needed to run the tests.

==========================  ==============================================
``sp.phillips_ouliaris``    urca ``ca.po``, tseries ``po.test``; Stata
                            ``pperron`` on the cointegrating residuals
``sp.tvar``                 tsDyn ``TVAR`` / ``TVAR.LRtest``
``sp.hierarchy``            hts ``hts`` / ``gts`` (``aggts``, ``smatrix``)
``sp.seasonal_dummies``     forecast ``seasonaldummy`` and ``tslm``
``sp.tar_simulate``         TSA ``tar.sim`` fed the same shocks
``sp.dare``                 controlcompR ``ctrl_dare``
``sp.kalman_steady_state``  controlcompR ``ctrl_kalman``; the limit of the
                            KFAS filter covariances
``sp.runtest``              Stata ``runtest``
``sp.unitroot``             Stata ``dfuller`` / ``dfgls`` / ``pperron`` /
                            ``kpss``; urca ``ur.df`` / ``ur.ers`` /
                            ``ur.kpss``; tseries ``kpss.test`` / ``pp.test``
``sp.ucm``                  Stata ``ucm``
``sp.ljungbox``             Stata ``wntestq``
``sp.svar``                 Stata ``svar`` (fixture of the syllabus tests)
``sp.boxcox_lambda``        forecast's Guerrero criterion, minimised tightly
==========================  ==============================================

Tolerances, and why each is what it is:

* ``EXACT = 1e-9`` relative: closed forms and least squares on the same
  numbers (observed 1e-12 or better; the margin is for another BLAS).
* ``1e-6`` for the ``ucm`` estimates and standard errors: two optimisers at
  the maximum of one likelihood, and two numerical Hessians (observed 2e-8
  and 9e-8). The likelihood itself is compared at Stata's estimates to
  ``1e-9``.

Conventions the numbers depend on are stated at each test.
"""

from __future__ import annotations

import functools
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "ts3_closure_R.json").read_text(encoding="utf-8"))
_ST = pd.read_csv(FIX / "ts3_closure_Stata.csv", float_precision="round_trip")
G = dict(zip(_ST["key"], _ST["value"].astype(float)))
EXACT = 1e-9


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"ts3_closure_{name}.csv", float_precision="round_trip")


TS = _csv("ts")
COINT = _csv("coint")


def close(a, b, rtol: float = EXACT, atol: float = 0.0) -> None:
    np.testing.assert_allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol
    )


def test_fixture_records_the_reference_versions():
    assert R["versions"]["R"].startswith("R version 4.5")
    for pkg in ("urca", "tseries", "tsDyn", "hts", "forecast", "TSA", "KFAS"):
        assert R["versions"][pkg]
    assert R["versions"]["controlcompR"] == "0.1.0"
    assert G["version.stata"] == 18.0


# ----------------------------------------------------------------------
# Phillips-Ouliaris
# ----------------------------------------------------------------------
_TREND = {"none": "n", "constant": "c", "trend": "ct"}
_CVAL = (0.10, 0.05, 0.01)


@pytest.mark.parametrize("demean", ["none", "constant", "trend"])
@pytest.mark.parametrize("lag", ["short", "long"])
def test_phillips_ouliaris_pu_matches_urca(demean, lag):
    ref = R["phillips_ouliaris"]["urca"][f"{demean}.{lag}.Pu"]
    res = sp.phillips_ouliaris(COINT, trend=_TREND[demean], lags=lag, test="Pu")
    close(res.statistic, ref["statistic"])
    assert [res.critical_values[a] for a in _CVAL] == ref["cval"]


@pytest.mark.parametrize("lag", ["short", "long"])
def test_phillips_ouliaris_pz_without_deterministic_terms_matches_urca(lag):
    ref = R["phillips_ouliaris"]["urca"][f"none.{lag}.Pz"]
    res = sp.phillips_ouliaris(COINT, trend="n", lags=lag, test="Pz")
    close(res.statistic, ref["statistic"])
    assert [res.critical_values[a] for a in _CVAL] == ref["cval"]


def test_phillips_ouliaris_pz_is_urca_on_series_cleared_of_the_trend_terms():
    """Convention: with a constant (and trend) our ``M_zz`` is the moment
    matrix of the demeaned (detrended) series, so Pz does not depend on the
    levels; urca forms it from the series as given. The two are the same
    number once urca is handed demeaned (detrended) series."""
    u = R["phillips_ouliaris"]["urca"]
    raw = sp.phillips_ouliaris(COINT, trend="c", test="Pz")
    close(raw.statistic, u["constant.short.Pz.demeaned"]["statistic"])
    demeaned = sp.phillips_ouliaris(COINT - COINT.mean(), trend="c", test="Pz")
    close(demeaned.statistic, raw.statistic)
    assert [raw.critical_values[a] for a in _CVAL] == u["constant.short.Pz"]["cval"]
    with_trend = sp.phillips_ouliaris(COINT, trend="ct", test="Pz")
    close(with_trend.statistic, u["trend.short.Pz.detrended"]["statistic"])
    assert [with_trend.critical_values[a] for a in _CVAL] == u["trend.short.Pz"]["cval"]


def test_phillips_ouliaris_two_series_matches_urca_and_tseries():
    two = COINT[["y", "x1"]]
    ref = R["phillips_ouliaris"]["urca"]["constant.short.Pu.two"]
    res = sp.phillips_ouliaris(two, test="Pu")
    close(res.statistic, ref["statistic"])
    assert [res.critical_values[a] for a in _CVAL] == ref["cval"]
    za = R["phillips_ouliaris"]["tseries"]["c.short.two"]
    close(sp.phillips_ouliaris(two, test="Zalpha").statistic, za["statistic"])


@pytest.mark.parametrize("trend", ["c", "n"])
@pytest.mark.parametrize("lag", ["short", "long"])
def test_phillips_ouliaris_zalpha_matches_tseries(trend, lag):
    ref = R["phillips_ouliaris"]["tseries"][f"{trend}.{lag}"]
    res = sp.phillips_ouliaris(COINT, trend=trend, lags=lag, test="Zalpha")
    close(res.statistic, ref["statistic"])
    assert res.lags == ref["lag"]


@pytest.mark.parametrize("trend", ["c", "ct", "n"])
@pytest.mark.parametrize("lag", [2, 8])
def test_phillips_ouliaris_z_statistics_match_stata_pperron_on_residuals(trend, lag):
    """Stata: ``regress y x1 x2 [t] [, noconstant]``, ``predict u, resid``,
    ``pperron u, noconstant lags(l)``. ``convention='stata'`` puts Stata's
    ``n - 1`` in the regression variance of Z(t); Z(rho) needs no option."""
    zt = sp.phillips_ouliaris(
        COINT, trend=trend, lags=lag, test="Zt", convention="stata"
    )
    close(zt.statistic, G[f"po.{trend}.{lag}.Zt"])
    za = sp.phillips_ouliaris(COINT, trend=trend, lags=lag, test="Zalpha")
    close(za.statistic, G[f"po.{trend}.{lag}.Zrho"])


# ----------------------------------------------------------------------
# threshold VAR
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "tag, kwargs",
    [
        ("l2_d1", {"lags": 2, "delay": 1, "trim": 0.15}),
        ("l2_d2", {"lags": 2, "delay": 2, "trim": 0.15}),
        ("l1_d1_trim10", {"lags": 1, "delay": 1, "trim": 0.10}),
        ("l2_d1_none", {"lags": 2, "delay": 1, "trim": 0.15, "trend": "n"}),
    ],
)
def test_tvar_matches_tsdyn(tag, kwargs):
    """tsDyn ``TVAR(d, lag, nthresh = 1, thDelay, trim, mTh = 1, include)``:
    the threshold is searched over every observed value between the
    trimming ranks on both sides, so it is the same number, not a grid
    point near it."""
    ref = R["tvar"][tag]
    fit = sp.tvar(_csv("tvar"), ["y1", "y2"], **kwargs)
    assert fit.threshold == pytest.approx(ref["threshold"], rel=1e-13)
    close(fit.ssr, ref["ssr"])
    close(fit.aic, ref["aic"])
    close(fit.bic, ref["bic"])
    close(fit.log_likelihood, ref["loglik"])
    n = ref["t"]
    assert fit.n_regime["low"] == round(ref["nobs"][0] * n)
    assert fit.n_regime["high"] == round(ref["nobs"][1] * n)
    for regime, key in (("low", "Bdown"), ("high", "Bup")):
        ours = np.vstack([fit.coefs[regime][c].to_numpy() for c in ("y1", "y2")])
        close(ours, ref[key], atol=1e-12)
    if ref["lr"] is not None:  # TVAR.LRtest(test = "1vs"), with a constant
        close(fit.lr_statistic, ref["lr"])


# ----------------------------------------------------------------------
# hierarchies
# ----------------------------------------------------------------------
_HIER_SPECS = {
    # Total -> state -> region -> purpose: hts(y, nodes = list(2, c(2, 1), c(2, 2, 2)))
    "hts": [
        ["all"],
        ["all", "state"],
        ["all", "state", "region"],
        ["all", "state", "region", "purpose"],
    ],
    # state crossed with purpose: gts(y, groups = rbind(state, purpose, both))
    "gts": [
        ["all"],
        ["all", "state"],
        ["all", "purpose"],
        ["all", "state", "purpose"],
        ["all", "state", "region", "purpose"],
    ],
}


@pytest.mark.parametrize("kind", ["hts", "gts"])
def test_hierarchy_matches_hts(kind):
    ref = R["hierarchy"][kind]
    h = sp.hierarchy(_csv("hier"), _HIER_SPECS[kind], time="t", value="y")
    bottom = [f"Total/{b}" for b in R["hierarchy"]["bottom"]]
    S = h.S[bottom].to_numpy()
    assert np.array_equal(S, np.asarray(ref["S"], dtype=float))
    # sums of at most six numbers: a few ulps
    close(h.Y.to_numpy(), ref["Y"], rtol=1e-13)
    close(h.Y.to_numpy(), h.Y[bottom].to_numpy() @ S.T, rtol=1e-13)


# ----------------------------------------------------------------------
# seasonal dummies
# ----------------------------------------------------------------------
def test_seasonal_dummies_match_forecast():
    """``forecast::seasonaldummy`` drops the last season, the ``season``
    term of ``tslm`` the first (our default); the columns of the seasons
    both keep are the same zeros and ones."""
    s = {k: np.asarray(v, dtype=float) for k, v in R["seasonal_dummies"].items()}
    full = sp.seasonal_dummies(22, 4, drop_first=False)
    assert full.columns.tolist() == ["season_1", "season_2", "season_3", "season_4"]
    assert np.array_equal(full.to_numpy()[:, :3], s["q22"])
    ahead = sp.seasonal_dummies(6, 4, start=23, drop_first=False)
    assert np.array_equal(ahead.to_numpy()[:, :3], s["q22_h6"])
    # a monthly series whose first observation is in season 5
    full = sp.seasonal_dummies(40, 12, start=5, drop_first=False)
    assert np.array_equal(full.to_numpy()[:, :11], s["m40_start5"])
    ahead = sp.seasonal_dummies(14, 12, start=45, drop_first=False)
    assert np.array_equal(ahead.to_numpy()[:, :11], s["m40_start5_h14"])
    assert np.array_equal(sp.seasonal_dummies(30, 7).to_numpy(), s["w30_tslm"])
    assert np.array_equal(
        sp.seasonal_dummies(40, 12, start=5).to_numpy(), s["m40_start5_tslm"]
    )
    assert (full.to_numpy().sum(axis=1) == 1).all()


# ----------------------------------------------------------------------
# Box-Cox parameter
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", ["quarterly", "monthly", "level"])
def test_boxcox_lambda_is_the_minimiser_of_forecasts_criterion(name):
    """``forecast::BoxCox.lambda`` stops ``optimize`` at its default
    tolerance (about 1.2e-4); the fixture also holds the minimiser of the
    same criterion (``forecast:::guer.cv``) at ``tol = 1e-12``. A minimum
    is located to the square root of rounding, about 1e-8, on each side:
    hence 1e-6 absolute (observed 2.2e-8). ``level`` sits on the lower
    bound -1, and with the search confined to [0, 1] every series ends on
    a bound."""
    ref = R["boxcox_lambda"][name]
    fs = pd.read_csv(FIX / "forecasting_series.csv", float_precision="round_trip")
    part = fs[fs["series"] == name]
    y, m = part["y"].to_numpy(dtype=float), int(part["period"].iloc[0])
    lam = sp.boxcox_lambda(y, m)
    assert lam == pytest.approx(ref["tight"], abs=1e-6)
    assert abs(lam - ref["default"]) < 2e-4  # R's own answer, to its tolerance
    inside = sp.boxcox_lambda(y, m, lower=0.0, upper=1.0)
    assert inside == pytest.approx(ref["tight_0_1"], abs=1e-6)


# ----------------------------------------------------------------------
# threshold AR simulation
# ----------------------------------------------------------------------
def test_tar_simulate_reproduces_tsa_tar_sim_from_the_same_shocks():
    """``TSA::tar.sim(..., xstart, e)`` puts ``xstart`` in positions
    ``1..p`` and draws position ``p + i`` with ``e[p + i]``, so its first
    ``p`` shocks are never used; ours draws the first value after ``start``
    with ``shocks[0]``. Dropping those ``p`` shocks gives the same path."""
    e = _csv("tar_shocks")["e"].to_numpy()
    ref = np.asarray(R["tar_simulate"]["ar1"], dtype=float)
    y = sp.tar_simulate(
        [0.0, 0.5],
        [0.0, -1.8],
        -1.0,
        sigma=(1, 2),
        n=499,
        burnin=200,
        start=[0.0],
        shocks=e[1:],
    )
    close(y, ref, atol=1e-12)
    # two lags, delay 2, a start that matters (no burn-in), oldest value first
    ref = np.asarray(R["tar_simulate"]["ar2_d2"], dtype=float)
    y = sp.tar_simulate(
        [0.5, 0.4, -0.3],
        [-0.2, -0.5, 0.2],
        0.3,
        delay=2,
        sigma=(0.7, 1.5),
        n=698,
        burnin=0,
        start=[0.2, -0.1],
        shocks=e[2:],
    )
    close(y, ref, atol=1e-12)


def test_tar_simulate_obeys_its_recursion():
    e = _csv("tar_shocks")["e"].to_numpy()[:300]
    y = sp.tar_simulate(
        [0.5, 0.4, -0.3],
        [-0.2, -0.5, 0.2],
        0.3,
        delay=2,
        sigma=(0.7, 1.5),
        n=300,
        burnin=0,
        start=[0.2, -0.1],
        shocks=e,
    )
    path = np.concatenate([[0.2, -0.1], y])
    for t in range(2, len(path)):
        low = path[t - 2] <= 0.3
        a, s = ([0.5, 0.4, -0.3], 0.7) if low else ([-0.2, -0.5, 0.2], 1.5)
        want = a[0] + a[1] * path[t - 1] + a[2] * path[t - 2] + s * e[t - 2]
        assert path[t] == pytest.approx(want, rel=1e-12, abs=1e-12)


# ----------------------------------------------------------------------
# Riccati equation, steady state of the Kalman filter
# ----------------------------------------------------------------------
PROBLEMS = json.loads((FIX / "ts3_closure_riccati.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["integrator", "unstable3", "cross3"])
def test_dare_matches_controlcompr(name):
    """``ctrl_dare(A, B, Q, R, S)``: an ordered generalised Schur
    decomposition in LAPACK ``dgges`` on its side, scipy's on ours. The
    second problem has an unstable ``A``, the third a cross weight."""
    ref = R["dare"][name]
    res = sp.dare(**PROBLEMS[name])
    assert res.stable
    close(res.X, np.atleast_2d(ref["X"]), atol=1e-11)
    close(res.gain, np.atleast_2d(ref["gain"]), atol=1e-11)
    close(np.abs(res.eigenvalues), ref["poles_mod"])


@pytest.mark.parametrize("name", ["kalman3", "kalman_level"])
def test_kalman_steady_state_matches_controlcompr_and_the_kfas_limit(name):
    """``ctrl_kalman``: ``P`` is the prior covariance, ``Z`` the posterior
    one, ``M`` the innovation gain, ``L`` the predictor gain. KFAS: the
    covariances of ``KFS`` after 400 dates of a filter with constant
    matrices, by which its recursion has stopped moving (the fixture keeps
    the size of its last step)."""
    p = PROBLEMS[name]
    res = sp.kalman_steady_state(**p)
    cc = R["kalman_steady_state"][name]["controlcompR"]
    close(res.predicted_cov, np.atleast_2d(cc["predicted_cov"]), atol=1e-11)
    close(res.filtered_cov, np.atleast_2d(cc["filtered_cov"]), atol=1e-11)
    close(res.gain, np.atleast_2d(cc["gain"]), atol=1e-11)
    close(res.prediction_gain, np.atleast_2d(cc["prediction_gain"]), atol=1e-11)
    close(np.abs(res.eigenvalues), np.atleast_1d(cc["poles_mod"]))
    kf = R["kalman_steady_state"][name]["KFAS"]
    assert kf["step"] < 1e-12
    close(res.predicted_cov, np.atleast_2d(kf["predicted_cov"]), atol=1e-11)
    close(res.filtered_cov, np.atleast_2d(kf["filtered_cov"]), atol=1e-11)
    # KFAS filters one observable at a time, so only its first innovation
    # variance is an element of the joint innovation covariance
    close(res.innovations_cov[0, 0], np.atleast_1d(kf["innovations_cov"])[0])
    Gm, Rm = np.atleast_2d(p["G"]), np.atleast_2d(p["R"])
    P = np.atleast_2d(cc["predicted_cov"])
    close(res.innovations_cov, Gm @ P @ Gm.T + Rm)
    slowest = max(np.atleast_1d(cc["poles_mod"]))
    close(res.half_life, math.log(0.5) / math.log(slowest))


# ----------------------------------------------------------------------
# runs test
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "tag, column, kwargs",
    [
        ("y", "y", {}),
        ("y_mean_cc", "y", {"threshold": "mean", "continuity": True}),
        ("k", "k", {}),  # ties at the median count as below
        ("k_thr2", "k", {"threshold": 2}),
        ("k_drop", "k", {"ties": "drop"}),
        ("walk_mean", "walk", {"threshold": "mean"}),
        ("stat_thr6_cc", "stat", {"threshold": 6, "continuity": True}),
    ],
)
def test_runtest_matches_stata(tag, column, kwargs):
    res = sp.runtest(TS, column, **kwargs)
    ref = {s: G[f"run.{tag}.{s}"] for s in ("N", "n_runs", "N_below", "N_above")}
    assert (res.n_obs, res.n_runs, res.n_below, res.n_above) == tuple(ref.values())
    close(res.statistic, G[f"run.{tag}.z"])
    # two-sided normal tail, down to 1e-24 here
    close(res.pvalue, G[f"run.{tag}.p"], rtol=1e-9)


# ----------------------------------------------------------------------
# portmanteau test
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "column, lags, tag",
    [("stat", 12, "stat.12"), ("y", 5, "y.5"), ("u", 40, "u.default")],
)
def test_ljungbox_matches_stata_wntestq(column, lags, tag):
    """``wntestq`` without ``lags()`` uses ``min(n / 2 - 2, 40)``, 40 here."""
    row = sp.ljungbox(TS[column].to_numpy(), lags=lags).loc[lags]
    close(row["statistic"], G[f"q.{tag}.stat"])
    assert row["df"] == G[f"q.{tag}.df"]
    # down to 9e-210; the third is 0 on both sides
    close(row["p_value"], G[f"q.{tag}.p"], rtol=1e-8)


# ----------------------------------------------------------------------
# unit-root tests
# ----------------------------------------------------------------------
SERIES = ["walk", "stat"]


@pytest.mark.parametrize("v", SERIES)
@pytest.mark.parametrize("lags", [0, 2])
def test_adf_matches_stata_dfuller_and_urca(v, lags):
    urca = R["unitroot"][v]
    for trend, r_type in (("c", "drift"), ("ct", "trend"), ("n", "none")):
        res = sp.unitroot(TS, v, test="adf", trend=trend, lags=lags)
        close(res.statistic, G[f"adf.{v}.{trend}.{lags}.stat"])
        close(res.statistic, urca[f"adf.{r_type}.{lags}"])
        if trend != "n":  # MacKinnon's approximate p-value
            close(res.pvalue, G[f"adf.{v}.{trend}.{lags}.p"], rtol=1e-8)
    # dfuller, drift: the same statistic referred to Student's t
    drift = sp.unitroot(TS, v, test="adf", trend="drift", lags=lags)
    close(drift.statistic, G[f"adf.{v}.drift.{lags}.stat"])
    close(drift.pvalue, G[f"adf.{v}.drift.{lags}.p"], rtol=1e-8)


@pytest.mark.parametrize("v", SERIES)
@pytest.mark.parametrize("trend", ["c", "ct"])
def test_dfgls_matches_stata_and_urca(v, trend):
    """Stata's ``dfgls y, maxlag(4)`` runs every order on the sample of
    order 4 (``common_sample=True``); ``urca::ur.ers(lag.max = k)`` runs
    order ``k`` on every observation it allows (the default)."""
    for k in (1, 2, 3, 4):
        row = sp.unitroot(
            TS, v, test="dfgls", trend=trend, lags=k, max_lags=4, common_sample=True
        )
        close(row.statistic, G[f"dfgls.{v}.{trend}.{k}.stat"])
    model = {"c": "constant", "ct": "trend"}[trend]
    for k in (1, 3):
        res = sp.unitroot(TS, v, test="dfgls", trend=trend, lags=k)
        close(res.statistic, R["unitroot"][v][f"dfgls.{model}.{k}"])
    for rule, key in (("maic", "maiclag"), ("sic", "siclag"), ("seqt", "optlag")):
        res = sp.unitroot(
            TS, v, test="dfgls", trend=trend, lags=rule, max_lags=4, common_sample=True
        )
        # no order passes the sequential t test: Stata prints -1, we return 0
        assert res.lags == max(G[f"dfgls.{v}.{trend}.{key}"], 0)


@pytest.mark.parametrize("v", SERIES)
@pytest.mark.parametrize("trend", ["c", "ct"])
@pytest.mark.parametrize("lag_max", [1, 3])
def test_ers_point_optimal_test_matches_urca(v, trend, lag_max):
    """``ur.ers(type = "P-test", lag.max = k)`` picks the order of its
    spectral regression by BIC over ``1..k``: ``lags='bic', max_lags=k``."""
    model = {"c": "constant", "ct": "trend"}[trend]
    ref = R["unitroot"][v][f"ers.{model}.{lag_max}"]
    res = sp.unitroot(TS, v, test="ers", trend=trend, lags="bic", max_lags=lag_max)
    close(res.statistic, ref["statistic"])
    assert [res.critical_values[a] for a in ("1%", "5%", "10%")] == ref["cval"]


@pytest.mark.parametrize("v", SERIES)
def test_phillips_perron_matches_stata_pperron(v):
    for lags in (0, 4):
        for trend in ("c", "ct", "n"):
            res = sp.unitroot(TS, v, test="pp", trend=trend, lags=lags)
            close(res.statistic, G[f"pp.{v}.{trend}.{lags}.Zt"])
            close(res.z_rho, G[f"pp.{v}.{trend}.{lags}.Zrho"])
            if trend != "n":
                close(res.pvalue, G[f"pp.{v}.{trend}.{lags}.p"], rtol=1e-8)
    auto = sp.unitroot(TS, v, test="pp")
    assert auto.lags == G[f"pp.{v}.c.default.lags"]
    close(auto.statistic, G[f"pp.{v}.c.default.Zt"])
    # without a correction the statistic is the Dickey-Fuller t
    plain = sp.unitroot(TS, v, test="pp", trend="ct", lags=0)
    close(plain.statistic, sp.unitroot(TS, v, test="adf", trend="ct", lags=0).statistic)


@pytest.mark.parametrize("v", SERIES)
@pytest.mark.parametrize("rule", ["short", "long"])
def test_phillips_perron_z_rho_is_tseries_pp_test_up_to_its_trend_moment(v, rule):
    """Convention located by arithmetic on the outputs: with ``n``
    observations in the regression on a constant, a trend and the lag,
    ``tseries::pp.test`` multiplies the serial-correlation correction of
    Z(alpha) by ``n^2 / (n^2 - 1)`` relative to Stata's ``pperron`` (and to
    us): the determinant of the trend regressors with ``n^4`` in place of
    ``n^2 (n^2 - 1)``. Rescaling our correction gives its number."""
    ref = R["unitroot"][v][f"pp_tseries.alpha.{rule}"]
    n = len(TS) - 1
    lags = int(ref["lag"])
    plain = sp.unitroot(TS, v, test="pp", trend="ct", lags=0).z_rho  # n (rho - 1)
    ours = sp.unitroot(TS, v, test="pp", trend="ct", lags=lags).z_rho
    close(plain + (ours - plain) * n**2 / (n**2 - 1), ref["statistic"])


@pytest.mark.parametrize("v", SERIES)
def test_kpss_matches_stata_urca_and_tseries(v):
    urca = R["unitroot"][v]
    for trend, r_type in (("c", "mu"), ("ct", "tau")):
        for lags in (0, 4):
            res = sp.unitroot(TS, v, test="kpss", trend=trend, lags=lags)
            close(res.statistic, G[f"kpss.{v}.{trend}.{lags}"])
            close(res.statistic, urca[f"kpss.{r_type}.{lags}"])
    # default truncation lag: the rule of tseries::kpss.test(lshort = TRUE)
    for trend, null in (("c", "level"), ("ct", "trend")):
        ref = urca[f"kpss_tseries.{null}"]
        res = sp.unitroot(TS, v, test="kpss", trend=trend)
        assert res.lags == ref["lag"]
        close(res.statistic, ref["statistic"])


# ----------------------------------------------------------------------
# structural VAR
# ----------------------------------------------------------------------
def test_svar_estimates_and_standard_errors_match_stata_to_1e_6():
    """The Stata ``svar`` numbers of the syllabus fixture
    (``textbook_syllabus_Stata.csv`` on ``textbook_ts.csv``), held here to
    the 1e-6 of a strict comparison: two optimisers at the maximum of one
    concentrated likelihood (observed 4e-7 on the over-identified model,
    1e-12 elsewhere) and Stata's numerical second derivatives (2e-8)."""
    t = pd.read_csv(FIX / "textbook_syllabus_Stata.csv", skipinitialspace=True)
    ref = {k: float(v) for k, v in zip(t["key"], t["value"])}
    data = pd.read_csv(FIX / "textbook_ts.csv", float_precision="round_trip")
    fit = sp.var(data, variables=["c1", "c2", "c3"], lags=2)
    nan = np.nan
    short = sp.svar(
        fit,
        A=[[1, 0, 0], [nan, 1, 0], [nan, nan, 1]],
        B=[[nan, 0, 0], [0, nan, 0], [0, 0, nan]],
    ).table
    for cell, key in (("A[2,1]", "A21"), ("A[3,2]", "A32"), ("B[1,1]", "B11")):
        close(short.loc[cell, "estimate"], ref[f"svar.{key}"], rtol=1e-6)
        close(short.loc[cell, "se"], ref[f"svar.se_{key}"], rtol=1e-6)
    over = sp.svar(fit, A=[[1, 0, 0], [0, 1, 0], [nan, nan, 1]])
    close(over.table.loc["A[3,2]", "estimate"], ref["svaro.A32"], rtol=1e-6)
    close(over.table.loc["A[3,2]", "se"], ref["svaro.se_A32"], rtol=1e-6)
    close(over.overid["statistic"], ref["svaro.chi2"], rtol=1e-6)
    long_run = sp.svar(
        fit, long_run=[[nan, 0, 0], [nan, nan, 0], [nan, nan, nan]]
    ).table
    for key in ("C11", "C21", "C32"):
        cell = f"C[{key[1]},{key[2]}]"
        close(long_run.loc[cell, "estimate"], ref[f"svarl.{key}"], rtol=1e-6)
        close(long_run.loc[cell, "se"], ref[f"svarl.se_{key}"], rtol=1e-6)


# ----------------------------------------------------------------------
# unobserved components
# ----------------------------------------------------------------------
UCM = {
    "strend_s4": {"y": "u", "model": "strend", "seasonal": 4},
    "rwdrift_s4": {"y": "u", "model": "rwdrift", "seasonal": 4},
    "llevel_walk": {"y": "walk", "model": "llevel"},
    "lldtrend_stat": {"y": "stat", "model": "lldtrend"},
    "strend_s4_x": {"y": "u2", "model": "strend", "seasonal": 4, "exog": ["x"]},
    "llevel_walk_x": {"y": "walk", "model": "llevel", "exog": ["x"]},
    "llevel_s4_x": {"y": "u2", "model": "llevel", "seasonal": 4, "exog": ["x"]},
}


def _stata_name(param: str, y: str) -> str:
    if param.startswith("sigma2."):
        part = param.split(".", 1)[1]
        return f"/var({y if part == 'irregular' else part})"
    return f"{y}:{param}"


@functools.lru_cache(maxsize=None)
def _ucm(tag):
    kw = UCM[tag]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.exceptions.ConvergenceWarning)
        res = sp.ucm(data=TS, **kw)
    b = {p: G[f"ucm.{tag}.b.{_stata_name(p, kw['y'])}"] for p in res.params.index}
    se = {p: G[f"ucm.{tag}.se.{_stata_name(p, kw['y'])}"] for p in res.params.index}
    return res, pd.Series(b), pd.Series(se)


@pytest.mark.parametrize("tag", [t for t in UCM if t != "llevel_s4_x"])
def test_ucm_matches_stata(tag):
    """Stata ``ucm`` iterated to ``nrtolerance(1e-11)``, OIM standard
    errors. Variances are compared on Stata's scale (``/var(...)``)."""
    res, b, se = _ucm(tag)
    assert G[f"ucm.{tag}.converged"] == 1
    close(res.log_likelihood, G[f"ucm.{tag}.ll"])
    close(res.params, b, rtol=1e-6)
    close(res.se, se, rtol=1e-6)


@pytest.mark.parametrize("tag", list(UCM))
def test_ucm_likelihood_at_stata_estimates_is_stata_likelihood(tag):
    """The exact diffuse likelihood is the same function on both sides,
    whatever either optimiser does with it."""
    res, b, _ = _ucm(tag)
    close(res._res.model.loglike(b.to_numpy()), G[f"ucm.{tag}.ll"])


def test_ucm_reaches_a_higher_likelihood_where_stata_does_not_converge():
    """Local level, seasonal and a regressor on ``u2``: the irregular
    variance is zero at the maximum. Stata backs up for 500 iterations and
    stops with ``e(converged) = 0`` at a point where the score of the free
    parameters is far from zero. Ours is the constrained maximum: the
    variance on the boundary with a negative score, the others stationary."""
    res, _, _ = _ucm("llevel_s4_x")
    assert G["ucm.llevel_s4_x.converged"] == 0
    assert res.log_likelihood > G["ucm.llevel_s4_x.ll"] + 0.1
    assert res.model_info["boundary"] == ["sigma2.irregular"]
    assert np.isnan(res.se["sigma2.irregular"])
    score = pd.Series(
        res._res.model.score(res.params.to_numpy()), index=res.params.index
    )
    assert score["sigma2.irregular"] < 0
    free = score.drop("sigma2.irregular")
    assert np.abs(free).max() < 1e-6 * abs(score["sigma2.irregular"])
