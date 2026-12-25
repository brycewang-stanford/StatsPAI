"""Options of the time-series functions that no other comparison uses, against R.

Reference: ``_fixtures/_generate_option_values_ts_R.R`` (TSA, NTS, tsDyn, uroot,
urca, strucchange, cointReg, vars, GVARX, MTS, forecast and stats, run as black
boxes) on ``nonlinear_ts_data.csv``, ``option_gaps_st_ts.csv`` and
``dec20_ts2_*.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import schmidt_phillips

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "option_values_ts_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(HERE / "nonlinear_ts_data.csv")
TS = pd.read_csv(HERE / "option_gaps_st_ts.csv")
AIR = np.array(R["stl"]["y"])

#: least squares and closed forms on the same numbers
EXACT = 1e-9


def series(name):
    return DATA[name].dropna().to_numpy(dtype=float)


def close(a, b, rtol=EXACT, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float).ravel(),
        np.asarray(b, dtype=float).ravel(),
        rtol=rtol,
        atol=atol,
    )


# -- threshold autoregression --------------------------------------------------

TAR = {
    "tar_nocons": dict(p1=2, p2=2, constant=False, order_select=False),
    "tar_onecons": dict(p1=2, p2=1, constant=(True, False), order_select=False),
    "tar_orders": dict(p1=3, p2=2, delay=2, order_select=False),
    "tar_known": dict(p1=2, p2=2, order_select=False, threshold=0.25),
    "tar_known_select": dict(p1=3, p2=3, order_select=True, threshold=0.25),
    "tar_nocons_select": dict(p1=3, p2=3, constant=False),
}


@pytest.mark.parametrize("key", sorted(TAR))
def test_tar_constants_orders_and_known_threshold(key):
    ref, fit = R[key], sp.tar(series("tar"), trim=0.1, **TAR[key])
    close(fit.threshold, ref["thd"])
    assert fit.n_regime == {"low": ref["n1"], "high": ref["n2"]}
    close(fit.params, np.hstack([ref["coef1"], ref["coef2"]]), 1e-8)
    close(fit.sigma2["low"], ref["rms1"])
    high = np.ravel(ref["rms2"])[0]
    if key == "tar_onecons":
        # TSA takes one coefficient too few for the regime without a constant
        # when only that one lacks it: it divides by n2, and reports p2 = 0
        assert ref["p2"] == 0
        high *= ref["n2"] / (ref["n2"] - 1)
    close(fit.sigma2["high"], high)


def test_tar_test_ordered_by_another_series():
    ref, y, z = R["thr"], series("sv_a"), series("sv_b")

    def stat(p, d, z=None):
        kw = {} if z is None else {"threshold_var": z}
        return sp.tar_test(y, p, d, method="arranged", initial=50, **kw).statistic

    close([stat(1, 1, z), stat(1, 2, z), stat(2, 2, z)], [ref[k] for k in P1])
    # NTS lags thrV by max(p, d) instead of d: given y itself as thrV it does
    # not return its own default, which ours does
    close(stat(2, 1), ref["default_p2d1"])
    close(stat(2, 1, y), ref["default_p2d1"])
    close(ref["own_p2d1"], ref["default_p2d2"])
    assert abs(ref["own_p2d1"] / ref["default_p2d1"] - 1) > 0.5
    close(stat(2, 1, np.roll(z, 1)), ref["p2d1"])


P1 = ("p1d1", "p1d2", "p2d2")


def test_tsay_test_without_a_constant():
    res = sp.tsay_test(series("tar"), order=3, constant=False)
    close(res.statistic, R["tsay_nocons"]["F"])
    assert list(res.df) == R["tsay_nocons"]["df"]


@pytest.mark.parametrize("lags", [1, 2])
def test_tvecm_without_a_constant(lags):
    pair, ref = DATA[["tv_a", "tv_b"]].dropna(), R["tvecm_n"][f"l{lags}"]
    fit = sp.tvecm(
        pair, lags=lags, beta=1.0, threshold=ref["th"], criterion="ssr", trend="n"
    )
    close(fit.ssr, ref["ssr"])
    close(fit.coefs["low"].T, ref["coef"]["Bdown"], 1e-8)
    close(fit.coefs["high"].T, ref["coef"]["Bup"], 1e-8)


# -- unit roots, breaks --------------------------------------------------------


@pytest.mark.parametrize("key", sorted(R["hegy"]))
def test_hegy_lag_order_by_bic_and_aicc(key):
    name, ic, det = key.split("_")
    trend = {"100": "c", "101": "cs", "111": "cts"}[det]
    if name == "air":
        y, period = AIR, 12
    else:
        hegy = json.loads((HERE / "hegy_uroot.json").read_text(encoding="utf-8"))
        y, period = np.array(hegy["data"]["ukgas"]), 4
    res = sp.hegy_test(y, period, trend=trend, lags=ic.lower(), max_lags=8, n_sim=200)
    assert res.lags == R["hegy"][key]


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["lev", "y1"])
def test_schmidt_phillips_statistics_with_the_weights_of_urca(name, degree):
    """Everything but the lag weights is that of ``ur.sp``. Its weights,
    ``(2 (L - j) / L) ** 2``, tend to 4 at short lags instead of 1, so the long-run
    variance is not consistent; ours are Bartlett's."""
    y = TS[name].to_numpy()
    last = int(12 * (len(y) / 100) ** 0.25)
    j = np.arange(1, last + 1)
    tau, rho, omega2 = (
        float(v[0])
        for v in schmidt_phillips._statistics(y, degree, (2 * (last - j) / last) ** 2)
    )
    close(tau / np.sqrt(omega2), R["ursp"][f"{name}_{degree}_tau"]["stat"])
    close(rho / omega2, R["ursp"][f"{name}_{degree}_rho"]["stat"])
    res = sp.schmidt_phillips_test(y, degree=degree, lags=last, n_sim=200)
    close([res.tau, res.rho], [tau, rho])


@pytest.mark.parametrize("vce", ["hc0", "hc1"])
def test_break_statistics_with_robust_covariance_and_candidates(vce):
    ref = R["fstats"]
    cases = {
        "0.15": dict(method="sup-f"),
        "40": dict(method="sup-f", candidates=range(40, 91)),
        "77": dict(method="chow", candidates=[77]),
    }
    for key, kw in cases.items():
        res = sp.structural_break(TS, y="y1", x=["y2"], vce=vce, **kw)
        want = ref[f"{vce.upper()}_{key}"]
        # strucchange reports the Wald statistic, two restrictions here
        close(np.asarray(res.f_path) * 2, want["F"])
        assert res.sup_break == want["bp"]


# -- cointegrating regressions -------------------------------------------------


@pytest.mark.parametrize("kernel", ["bartlett", "parzen"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_fully_modified_deterministic_terms(trend, kernel):
    # cointReg takes the regressors as they are (their differences have no mean
    # removed), runs the first regression on every row and multiplies the
    # one-sided covariance by T where the sums have T - 1 rows: with T put in,
    # the coefficients are the same
    fit = sp.cointreg(
        TS,
        "y1",
        "y2",
        trend=trend,
        x_trend="c",
        kernel=kernel,
        bandwidth=5.0,
        first_step_sample="all",
    )
    ref = R["cointreg"][f"fm_{trend}_{kernel[:2]}"]
    b, se = np.atleast_1d(ref["b"]), np.atleast_1d(ref["se"])
    # deterministic terms first there
    b, se = np.r_[b[-1:], b[:-1]], np.r_[se[-1:], se[:-1]]
    close(fit.std_errors, se, 1e-8)
    n = len(TS)
    t = np.arange(1.0, n + 1)
    k = {"n": 0, "c": 1, "ct": 2, "ctt": 3}[trend]
    X = np.column_stack([TS["y2"], np.ones(n), t, t**2])[1:, : k + 1]
    omega, one = (np.asarray(fit.long_run[key]) for key in ("omega", "one_sided"))
    lam = one[1, 0] - one[1, 1] / omega[1, 1] * omega[1, 0]
    shift = np.linalg.solve(X.T @ X, np.r_[lam, np.zeros(k)])
    close(fit.params - shift, b, 1e-8)


@pytest.mark.parametrize("x_trend", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_deterministic_terms_of_the_regressors(trend, x_trend):
    """The published estimator around cointReg's long-run covariance."""
    fit = sp.cointreg(TS, "y1", "y2", trend=trend, x_trend=x_trend, bandwidth=5.0)
    ref = R["cointreg"][f"x_{trend}_{x_trend}"]
    close(fit.params, ref["b"], 1e-8)
    close(fit.std_errors, ref["se"], 1e-8)


# -- spectra and decompositions ------------------------------------------------

SPEC = {
    "none_pad": dict(detrend="none", pad=0.17, taper=0.1),
    "linear_pad": dict(detrend="linear", pad=0.5, taper=0.0),
    "mean_pad": dict(detrend="mean", pad=0.17, taper=0.2),
}


@pytest.mark.parametrize("key", sorted(SPEC))
def test_cross_spectrum_detrending_and_padding(key):
    ref = R["spec"][key]
    res = sp.cross_spectrum(TS["y1"], TS["y2"], spans=(3, 5), **SPEC[key])
    tab = res.table
    close(tab.iloc[:, 0], ref["freq"])
    spec = np.array(ref["spec"])
    close(tab["spec_x"], spec[:, 0])
    close(tab["spec_y"], spec[:, 1])
    close(tab["coherence"], ref["coh"])
    close(tab["phase"], ref["phase"], atol=1e-9)


@pytest.mark.parametrize("key", [k for k in R["stl"] if k != "y"])
def test_stl_degrees(key):
    s, t, low = (int(c) for c in key[1:])
    fit = sp.stl(
        AIR,
        12,
        seasonal=9,
        trend=21,
        low_pass=13,
        seasonal_deg=s,
        trend_deg=t,
        low_pass_deg=low,
        seasonal_jump=1,
        trend_jump=1,
        low_pass_jump=1,
        inner_iter=2,
        outer_iter=0,
    )
    # the same loess recursion in Fortran there
    close(fit.trend, R["stl"][key]["trend"], 1e-7)
    close(np.ravel(fit.seasonal), R["stl"][key]["seasonal"], 1e-7, atol=1e-9)


# -- vector autoregressions ----------------------------------------------------


@pytest.mark.parametrize("harmonics", [1, 3])
def test_its_harmonics(harmonics):
    fit = sp.its(
        TS,
        "sta",
        intervention=100,
        seasonality_period=12,
        seasonality_harmonics=harmonics,
        hac_lag=4,
    )
    ref, tab = R["its"][str(harmonics)], fit.coefficients
    close(tab["coef"], ref["b"], 1e-8)
    close(tab["se"], ref["se"], 1e-8)
    close([fit.level_change, fit.slope_change], ref["b"][2:4], 1e-8)


def _gvarx_name(unit, var, term):
    if term in ("const", "trend"):
        return f"{unit}.{var}:" + {"const": "_cons", "trend": "_trend"}[term]
    first, name, lag = term.split(".")
    if first != "F":
        return f"{unit}.{var}:{lag}.{name}"
    k = int(lag[3:])
    return f"{unit}.{var}:{name}*" if k == 0 else f"{unit}.{var}:L{k}.{name}*"


@pytest.mark.parametrize("trend, key", [("n", "none"), ("ct", "both")])
def test_gvar_deterministic_terms(trend, key):
    data = pd.read_csv(HERE / "dec20_ts2_global.csv")
    weights = pd.read_csv(HERE / "dec20_ts2_weights.csv").set_index("unit")
    # GVARX loses 2 p periods, ours max(lags, foreign_lags)
    fit = sp.gvar(
        data[data["period"] > 1],
        ["gdp", "inf"],
        weights,
        id="unit",
        time="period",
        trend=trend,
    )
    for unit, eqs in zip(("AA", "BB", "CC", "DD"), R["gvar"][key]):
        for var in ("gdp", "inf"):
            eq = eqs[f"{unit}.{var}"]
            keep = [i for i, t in enumerate(eq["terms"]) if t not in ("const",)]
            names = [_gvarx_name(unit, var, eq["terms"][i]) for i in keep]
            k = len(eq["terms"])
            # the constant moves with the origin of the trend
            close(fit.params[names], np.array(eq["b"])[keep], 1e-8)
            factor = np.sqrt(fit.n_obs / (fit.n_obs - k))
            close(fit.std_errors[names] * factor, np.array(eq["se"])[keep], 1e-8)


@pytest.mark.parametrize("trend, key", [("n", "none"), ("ct", "both")])
def test_mfvar_trends_orders_and_divisors(trend, key):
    high = pd.read_csv(HERE / "dec20_ts2_high.csv")
    low = pd.read_csv(HERE / "dec20_ts2_low.csv")
    kw = dict(lags=1, ratio=3, trend=trend)
    fit = sp.mfvar(high[["x"]], low[["y"]], se_df="unbiased", **kw)
    ml = sp.mfvar(high[["x"]], low[["y"]], se_df="ml", **kw)
    first = sp.mfvar(high[["x"]], low[["y"]], order="low_first", se_df="r", **kw)
    assert first.var_names == ["y", "x_1", "x_2", "x_3"]
    for eq in ("x_1", "x_2", "x_3", "y"):
        tab = R["mfvar"][key][eq]
        keep = [i for i, t in enumerate(tab["terms"]) if t != "const"]
        names = [
            (
                f"{eq}:_trend"
                if tab["terms"][i] == "trend"
                else f"{eq}:L1." + tab["terms"][i].rsplit(".l", 1)[0]
            )
            for i in keep
        ]
        b, se = np.array(tab["b"])[keep], np.array(tab["se"])[keep]
        for res in (fit, first):
            close(res.params[names], b, 1e-8)
            close(res.std_errors[names], se, 1e-8)
        ratio = np.sqrt((fit.n_obs - len(tab["b"])) / fit.n_obs)
        close(ml.std_errors[names], se * ratio, 1e-8)


# -- exponential smoothing -----------------------------------------------------


def test_damped_trend_model():
    """``forecast::ets`` stops before the maximum: its likelihood, evaluated
    with our recursion at its own numbers, equals its own, and ours is higher."""
    ref = R["ets_damped"]
    fit = sp.ets(AIR, model="AAdN")
    par = ref["par"]
    level, slope, rss = par["l"], par["b"], 0.0
    for y in AIR:
        e = y - level - par["phi"] * slope
        level += par["phi"] * slope + par["alpha"] * e
        slope = par["phi"] * slope + par["beta"] * e
        rss += e * e
    n = len(AIR)
    close(-0.5 * n * np.log(rss), ref["loglik"])
    assert fit.log_likelihood > ref["loglik"]
    assert fit.log_likelihood - ref["loglik"] < 0.2
