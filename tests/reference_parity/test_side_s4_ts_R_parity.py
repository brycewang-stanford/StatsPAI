"""Time-series functions vs R.

These functions were compared with Stata only. R side:
``_fixtures/_generate_side_s4_ts.R`` -- ``mFilter``, ``KFAS``, ``depmixS4``
(forward recursion of the hidden Markov chain), ``MSwM``, ``hwwntest``,
``EventStudy``, ``stats::glm`` and ``stats::anova``. Tolerance 1e-9 relative
unless a line says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp
from statspai.timeseries import _mswitch_core as core

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s4_ts_R.csv", index_col="key")["value"]
MS = pd.read_csv(FIX / "mswitch.csv")
NT = pd.read_csv(FIX / "nonlinear_ts_data.csv")
TS3 = pd.read_csv(FIX / "ts3_closure_ts.csv")


def vec(key):
    n = sum(k.startswith(key + "[") for k in S.index)
    assert n, key
    return S[[f"{key}[{i}]" for i in range(n)]].to_numpy()


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


# ------------------------------------------------------ benchmark forecasts
@pytest.mark.parametrize("biasadj", [False, True])
def test_simple_forecast_mean_boxcox(biasadj):
    """``forecast::meanf(lambda = 0.3)``: t limits, transformed back."""
    v = np.maximum(pd.read_csv(FIX / "tsfilter.csv")["y"][:30], 1)
    f = sp.simple_forecast(v, "mean", boxcox=0.3, biasadj=biasadj).forecast(1)
    cols = ["forecast", "lower_80", "lower_95", "upper_80", "upper_95"]
    close(f[cols].iloc[0], vec(f"sf.boxcox.{str(biasadj).upper()}"))


# ----------------------------------------------------------------- filters
FILTERS = {
    "hp1600": dict(method="hp", smooth=1600),
    "hp100": dict(method="hp", smooth="annual"),
    "bk": dict(method="bk", low=6, high=32, K=12),
    "bk_2_8_3": dict(method="bk", low=2, high=8, K=3),
    "cf": dict(method="cf", low=6, high=32, drift=False),
    "cf_drift": dict(method="cf", low=6, high=32, drift=True),
    "cf_st": dict(method="cf", low=6, high=32, drift=False, stationary=True),
    "bw": dict(method="bw", high=32, order=2),
    "bw_o4": dict(method="bw", high=12, order=4),
}


@pytest.mark.parametrize("key", list(FILTERS))
def test_tsfilter(key):
    y = pd.read_csv(FIX / "tsfilter.csv")["y"]
    r = sp.tsfilter(y, **FILTERS[key])
    cycle, trend = vec(f"tsf.{key}.c"), vec(f"tsf.{key}.t")
    if key == "cf_drift":  # mFilter's trend leaves the drift line out
        n = len(y)
        trend = trend + np.arange(n) * (y.iloc[-1] - y.iloc[0]) / (n - 1)
    assert np.array_equal(np.isnan(cycle), np.isnan(r.cycle))
    # absolute error against the size of the series, about 1000
    close(r.cycle, cycle, rtol=0, atol=1e-11 * y.abs().max())
    close(r.trend, trend, rtol=1e-11)


def test_mfilter_butterworth_does_not_remove_a_line():
    assert np.abs(vec("tsf.bw_line")).min() > 1
    line = sp.tsfilter(pd.Series(np.arange(1.0, 151)), method="bw", high=32, order=2)
    assert np.abs(line.cycle).max() < 1e-9


# ----------------------------------------------------- unobserved components
UCM = {
    "strend_s4": (dict(y="u", model="strend", seasonal=4), 5),
    "rwdrift_s4": (dict(y="u", model="rwdrift", seasonal=4), 5),
    "llevel_walk": (dict(y="walk", model="llevel"), 1),
    "lldtrend_stat": (dict(y="stat", model="lldtrend"), 2),
    "strend_s4_x": (dict(y="u2", model="strend", seasonal=4, exog=["x"]), 5),
    "llevel_walk_x": (dict(y="walk", model="llevel", exog=["x"]), 1),
}


@pytest.mark.parametrize("key", list(UCM))
def test_ucm(key):
    kw, n_diffuse = UCM[key]
    r = sp.ucm(data=TS3, **kw)
    # KFAS leaves log(2 pi) / 2 out for every diffuse state
    const = n_diffuse * np.log(2 * np.pi) / 2
    close(r.log_likelihood, S[f"ucm.{key}.ll"] - const, rtol=1e-11)
    close(r.params, vec(f"ucm.{key}.b"), rtol=1e-6)
    close(r.se, vec(f"ucm.{key}.se"), rtol=1e-6)


# --------------------------------------------------------- Markov switching
MSW = {
    "mean": (dict(y="y_mean"), ["state1:const", "state2:const", "all:sigma"]),
    "var": (
        dict(y="y_var", switch_variance=True),
        ["state1:const", "state2:const", "state1:sigma", "state2:sigma"],
    ),
    "z": (
        dict(y="y_z", switch="z"),
        ["state1:const", "state2:const", "state1:z", "state2:z", "all:sigma"],
    ),
    "drlag": (
        dict(y="y_ar", ar=1),
        ["state1:const", "state2:const", "all:ar.L1", "all:sigma"],
    ),
}


def _ms_table(r):
    t = r.params.copy()
    t.index = t["state"] + ":" + t["term"]
    p = r.transition_table
    p = p[p["from"] != p["to"]]
    return t, p


@pytest.mark.parametrize("key", list(MSW))
def test_mswitch(key):
    """The likelihood is depmixS4's forward recursion started from the
    ergodic probabilities, maximised in R; standard errors from numDeriv."""
    kw, names = MSW[key]
    r = sp.mswitch(data=MS, **kw)
    t, p = _ms_table(r)
    b, se = vec(f"ms.{key}.b"), vec(f"ms.{key}.se")
    close(r.log_likelihood, S[f"ms.{key}.ll"], rtol=1e-11)
    close(np.r_[t.loc[names, "estimate"], p["estimate"]], b, rtol=1e-6)
    close(np.r_[t.loc[names, "se"], p["se"]], se, rtol=1e-6)
    ours = np.asarray(r.smoothed)[:50, 0]
    close(ours, vec(f"ms.{key}.smooth"), rtol=1e-5, atol=1e-7)


def test_mswm_also_estimates_the_initial_distribution():
    init = vec("mswm.init")
    assert init.min() < 1e-15  # a point mass on MSwM's second state
    r = sp.mswitch("y_mean", data=MS, initial="free")
    assert r.model_info["initial_state"] == "state1"  # the low-mean state
    close(r.log_likelihood, S["mswm.ll"])
    # MSwM's EM algorithm was run to a change of 1e-12
    est = [*vec("mswm.mean")[::-1], S["mswm.sigma"]]
    close(r.params["estimate"], est, rtol=1e-7)
    P = np.array(vec("mswm.P")).reshape(2, 2)  # P[from, to]
    close(r.transition, P[::-1, ::-1], rtol=1e-5)
    # one Newton step on the same likelihood from MSwM's point lands on ours
    spec, data = r._state["spec"], r._state["data"]
    q = np.log([P[1, 0] / P[1, 1], P[0, 0] / P[0, 1]])
    th = np.r_[est[:2], np.log(est[2]), q]
    step = np.linalg.solve(-core.hessian(spec, data, th), core.gradient(spec, data, th))
    assert 1e-6 < np.max(np.abs(step)) < 1e-5
    close(r.theta, th + step, rtol=1e-8)
    # the default starts from the ergodic distribution, another likelihood
    d = sp.mswitch("y_mean", data=MS)
    assert d.model_info["initial_state"] is None
    assert S["mswm.ll_ergodic"] < d.log_likelihood < r.log_likelihood
    with pytest.raises(sp.MethodIncompatibility):
        sp.mswitch("y_mean", data=MS, initial="fixed")


# --------------------------------------------- price changes, STAR linearity
def test_price_change_model():
    df = NT[["tick", "tick_x"]].dropna()
    r = sp.price_change_model("tick", data=df, activity=["L1.A", "tick_x"])
    for part, key in (
        ("activity", "activity"),
        ("direction", "direction"),
        ("size_up", "size1"),
        ("size_down", "size-1"),
    ):
        names = [n for n in r.params.index if n.startswith(part + ":")]
        close(r.params[names], vec(f"pcm.{key}.b"), rtol=1e-8)
        close(r.std_errors[names], vec(f"pcm.{key}.se"), rtol=1e-8)
        close(r.parts.loc[part, "log_likelihood"], S[f"pcm.{key}.ll"])


def test_star_test():
    r = sp.star_test(NT["star"].dropna(), order=2, delay=1)
    close([r.statistic, *r.df, r.pvalue], vec("star"), rtol=1e-8)
    pair = NT[["sv_a", "sv_b"]].dropna()
    r = sp.star_test(pair, order=1, delay=1, threshold_var="sv_b")
    close([r.statistic, *r.df, r.pvalue], vec("stvar"), rtol=1e-8)


def test_cumulative_periodogram():
    """hwwntest::cumperiod is the same curve. bartlettB.test measures its
    distance from (k + 1) / q at the k-th ordinate, one frequency ahead of
    the line k / (n / 2) that Stata's wntestb and stats::cpgram use."""
    data = pd.read_csv(FIX / "spectral.csv")
    for v in ("x", "z"):
        r = sp.cumulative_periodogram_test(data[v].dropna())
        F, n = r.table["cumulative"].to_numpy()[1:], r.n
        close(F, vec(f"cp.{v}.F"))
        q = n // 2 + 1
        k = np.arange(1, q)
        close(np.sqrt(q) * np.max(np.abs(F - 2 * k / n)), r.statistic)
        s = sp.cumulative_periodogram_test(data[v].dropna(), line="ordinate")
        B, p = vec(f"cp.{v}.B")
        close(s.statistic, B)
        close(s.pvalue, p, atol=1e-10)
        close(s.table["expected"][1:], (k + 1) / q)
    with pytest.raises(sp.MethodIncompatibility):
        sp.cumulative_periodogram_test(data["x"], line="other")


# ------------------------------------------------------------- event studies
RET = pd.read_csv(FIX / "event_study_returns.csv")
EV = pd.read_csv(FIX / "event_study_events.csv")
EV = EV[EV["id"] != "s03"]  # missing returns: the package drops the security


@pytest.mark.parametrize("model", ["market", "market_adjusted", "mean_adjusted"])
def test_abnormal_returns(model):
    def run(window, **kw):
        return sp.abnormal_returns(
            *(RET, EV),
            market="mkt",
            model=model,
            event_window=window,
            estimation_window=(-200, -11),
            **kw,
        )

    r = run((-1, 1), correlation="event")
    # prices rebuilt from returns carry the rounding of a cumulated product
    close(r.ar.to_numpy().T.ravel(), vec(f"es.{model}.ar"), rtol=1e-7, atol=1e-13)
    close(np.sqrt(r.events["resid_var"]), vec(f"es.{model}.sigma"))
    close(r.aar["aar"], vec(f"es.{model}.aar"))
    close(r.aar["caar"], vec(f"es.{model}.caar"))
    days = [run((k, k), correlation="event") for k in (-1, 0, 1)]

    def stat(name):
        return [d.tests.loc[name, "statistic"] for d in days]

    close(stat("cross_sectional"), vec(f"es.{model}.cs_day"))
    close(r.tests.loc["cross_sectional", "statistic"], vec(f"es.{model}.cs")[2])
    # Patell, BMP and Kolari-Pynnonen: the package standardises daily returns
    kw = dict(correlation="event", standardize="daily")
    days = [run((k, k), **kw) for k in (-1, 0, 1)]
    whole = run((-1, 1), **kw)
    for name in ("patell", "bmp", "kp"):
        close(stat(name), vec(f"es.{model}.{name}_day"))
        close(whole.tests.loc[name, "statistic"], vec(f"es.{model}.{name}")[2])
    same = ["cross_sectional", "grank", "sign_rank"]
    close(whole.tests.loc[same], r.tests.loc[same], atol=1e-15)
    pd.testing.assert_frame_equal(whole.events, r.events)
    # the default: Patell's sum of CARs over their forecast-error SDs
    scar, dof = r.events["scar"], r.events["dof"]
    close(
        r.tests.loc["patell", "statistic"], scar.sum() / (dof / (dof - 2)).sum() ** 0.5
    )
    with pytest.raises(sp.MethodIncompatibility):
        run((-1, 1), standardize="none")
