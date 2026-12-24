"""Closed-form time-series statistics vs Stata 18.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_ts_Stata.do`` -- ``dmariano``, ``giacross``,
``fcstats``, ``wntstmvq``, ``ivreg2``, ``kpss``, ``ocsb`` (SSC), ``hegy``
(Stata Journal st0453), and the official ``estat aroots``, ``estat acplot``,
``psdensity``, ``irf``, ``pac, yw``, ``threshold``, ``pca``, ``regress`` and
``_pctile``. Tolerance 1e-9 relative unless a line says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s4_ts_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"]
DM = pd.read_csv(FIX / "probe_ts_dm_errors.csv")
MULTI = pd.read_csv(FIX / "dec20_ts2_multi.csv")[["r1", "r2", "r3"]]
AIR = pd.read_csv(FIX / "probe_ts_airpassengers.csv")["y"]
_FS = pd.read_csv(FIX / "forecasting_series.csv")


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def mat(key):
    idx = [k for k in S.index if k.startswith(key + "[") and ";" in k]
    ij = np.array([[int(v) for v in k[len(key) + 1 : -1].split(";")] for k in idx])
    out = np.full(ij.max(axis=0), np.nan)
    out[ij[:, 0] - 1, ij[:, 1] - 1] = S[idx]
    return out


def vec(key):
    idx = [k for k in S.index if k.startswith(key + "[") and ";" not in k]
    assert idx, key
    lab = np.array([int(k[len(key) + 1 : -1]) for k in idx])
    return pd.Series(S[idx].to_numpy(), index=lab)


def series(name):
    return _FS.loc[_FS["series"] == name, "y"].to_numpy()


# ------------------------------------------------------ forecast comparison
@pytest.mark.parametrize("kernel, est", [("uniform", "acf"), ("bartlett", "bartlett")])
@pytest.mark.parametrize("crit, power", [("MSE", 2), ("MAE", 1)])
def test_dm_test(kernel, est, crit, power):
    # dmariano: no small-sample factor, normal p-value, lags 0 .. h - 1
    r = sp.dm_test(DM.e1, DM.e2, h=4, power=power, varestimator=est, harvey=False)
    key = f"dm.{kernel}.{crit}"
    ref = [S[f"{key}.{c}"] for c in ("s1", "p", "dbar")]
    close([r["statistic"], r["pvalue"], r["mean_loss_diff"]], ref)
    one = sp.dm_test(DM.e1, DM.e2, harvey=False)
    close([one["statistic"], one["pvalue"]], [S["dm.h1.s1"], S["dm.h1.p"]])


def test_fluctuation_test():
    r = sp.fluctuation_test(DM.e1, DM.e2, window=30, hac_lags=3, variance="window")
    close(r["path"], mat("fluct")[:, 0])
    close(r["statistic"], S["fluct.sup"], rtol=1e-7)  # taken from a float column
    # the default holds one variance for the whole period
    full = sp.fluctuation_test(DM.e1, DM.e2, window=30, hac_lags=3)
    scale = np.sqrt(r["lrvar"] / full["lrvar"])
    close(full["path"], r["path"] * scale, atol=1e-12)
    with pytest.raises(sp.MethodIncompatibility):
        sp.fluctuation_test(DM.e1, DM.e2, window=30, variance="rolling")
    with pytest.raises(sp.MethodIncompatibility, match="hac_lags"):
        sp.fluctuation_test(DM.e1, DM.e2, window=5, hac_lags=5, variance="window")


@pytest.mark.parametrize("f", ["f1", "f2"])
def test_forecast_accuracy(f):
    act = 200 + DM.e1
    r = sp.forecast_accuracy(act, act - DM["e" + f[1]]).iloc[0]
    close(
        [r["RMSE"], r["MAE"], r["MAPE"] / 100],
        [S[f"acc.{f}.{c}"] for c in ("rmse", "mae", "mape")],
    )


# --------------------------------------------- portmanteau, long-run variance
def test_mq():
    r = sp.mq(MULTI, lags=4, variant="ljung_box")
    close(r["Q"], [S[f"mq.Q{m}"] for m in (1, 2, 3, 4)])
    close(r["p"], [S[f"mq.p{m}"] for m in (1, 2, 3, 4)], rtol=1e-7)
    a = sp.mq(MULTI, lags=4, variant="ljung_box", adj=9).iloc[-1]
    close([a["Q"], a["df"]], [S["mq.var.Q"], S["mq.var.df"]])
    close(a["p"], S["mq.var.p"], rtol=1e-7)
    # MTS centres each block and weights by T^2: a different, close statistic
    d = sp.mq(MULTI, lags=4)
    assert 1e-3 < abs(d["Q"].iloc[-1] / r["Q"].iloc[-1] - 1) < 3e-2
    with pytest.raises(sp.MethodIncompatibility):
        sp.mq(MULTI, lags=4, variant="hosking")


@pytest.mark.parametrize(
    "key, kernel, bw",
    [
        ("bar4", "bartlett", 4),
        ("bar9", "bartlett", 9),
        ("par5", "parzen", 5),
        ("tuk6", "tukey-hanning", 6),
        ("qs3.2", "quadratic-spectral", 3.2),
        ("tru3", "truncated", 3),
    ],
)
def test_lrvar(key, kernel, bw):
    r = sp.lrvar(MULTI, ["r1", "r2"], kernel=kernel, bandwidth=bw)
    v1, v2, v12 = (S[f"lr.{key}.{c}"] for c in ("cr1", "cr2", "c12"))
    close(np.diag(r.lrvar), [v1, v2])
    close(r.lrvar[0, 1], (v12 - v1 - v2) / 2, rtol=1e-8)


def test_avar_rescales_the_autocovariances():
    """Why ivreg2 and not avar is the reference: avar's lag-1 term is
    (T - 1) / T times the autocovariance ivreg2 and newey use."""
    x = MULTI["r1"].to_numpy() - MULTI["r1"].mean()
    T = len(x)
    g1 = x[1:] @ x[:-1] / T
    close(S["lr.avar.g0"], x @ x / T)
    close((S["lr.avar.s1"] - S["lr.avar.g0"]) / 2, g1 * (T - 1) / T)


# ------------------------------------------------------------- HEGY, KPSS
@pytest.mark.parametrize("tag, lags", [("cs", 2), ("cts", 2), ("ct", 1)])
def test_hegy_monthly(tag, lags):
    r = sp.hegy_test(np.log(AIR), 12, trend=tag, lags=lags, n_sim=200)
    t = r.table["statistic"]
    names = ["t1", "t2", "F1", "F2", "F3", "F4", "F5", "F25", "F15"]
    close(t, [S[f"hegy.m.{tag}.{c}"] for c in names], rtol=1e-8)
    assert r.nobs == S[f"hegy.m.{tag}.N"]


def test_hegy_quarterly():
    t = sp.hegy_test(series("quarterly"), 4, trend="cs", lags=1, n_sim=200).table
    names = ["t1", "t2", "F34", "F234", "F1234"]
    close(t["statistic"], [S[f"hegy.q.cs.{c}"] for c in names], rtol=1e-8)


def test_ndiffs():
    mo = series("monthly")
    data = {k: series(k) for k in ("level", "trend", "arma", "walk")}
    data["monthly"] = mo[12:] - mo[:-12]
    for name, y in data.items():
        assert sp.ndiffs(y) == S[f"ndiffs.{name}"], name


def test_nsdiffs_is_another_criterion_than_ocsb():
    """ocsb_ndiff differences until the OCSB unit-root test rejects; nsdiffs
    asks whether the STL seasonal strength exceeds 0.64. On the strongly
    seasonal monthly series the unit-root test already rejects at D = 0."""
    for name, m in (("quarterly", 4), ("walk", 4), ("monthly", 12)):
        y = series(name)
        rule = int(sp.stl(y, m).strength["seasonal"] > 0.64)
        assert sp.nsdiffs(y, m) == rule
    assert sp.nsdiffs(series("quarterly"), 4) == S["ocsb.quarterly"] == 1
    assert sp.nsdiffs(series("walk"), 4) == S["ocsb.walk"] == 0
    assert sp.nsdiffs(series("monthly"), 12) == 1 and S["ocsb.monthly"] == 0


# ------------------------------------------------------ benchmark forecasts
def test_simple_forecast():
    y = series("quarterly")
    fit = sp.simple_forecast(y, "mean")
    m = fit.forecast(1).iloc[0]
    close(
        [m["forecast"], m["lower_80"], m["upper_80"], m["lower_95"], m["upper_95"]],
        [S[f"sf.mean.{c}"] for c in ("f", "lo80", "hi80", "lo95", "hi95")],
    )
    # dist="normal": the same standard deviation and a normal quantile
    z = fit.forecast(1, dist="normal").iloc[0]
    ratio = stats.norm.ppf(0.975) / stats.t.ppf(0.975, len(y) - 1)
    close(z["upper_95"] - z["forecast"], (m["upper_95"] - m["forecast"]) * ratio)
    with pytest.raises(sp.MethodIncompatibility):
        sp.simple_forecast(y, "naive").forecast(1, dist="t")
    h = range(1, 7)
    for method, side, col in (
        ("drift", "lo", "lower_95"),
        ("naive", "lo", "lower_95"),
        ("snaive", "hi", "upper_95"),
    ):
        f = sp.simple_forecast(y, method, period=4).forecast(6)
        close(f["forecast"], [S[f"sf.{method}.f{i}"] for i in h])
        close(f[col], [S[f"sf.{method}.{side}{i}"] for i in h])


def test_tscv():
    y = series("quarterly")
    for method in ("mean", "drift"):
        r = sp.tscv(y, method, horizon=2, initial=20)
        ref = vec(f"cv.{method}.h1")
        close(r.errors["h=1"].dropna(), ref)
    close(r.errors["h=2"].dropna(), vec("cv.drift.h2"))
    w = sp.tscv(y, "mean", horizon=1, window=12, initial=20)
    close(w.errors["h=1"].dropna(), vec("cv.mean12.h1"))


def test_fourier_terms_and_seasonal_dummies():
    X = mat("det")
    close(sp.fourier_terms(30, 7, 3), X[:, :6], atol=1e-13)
    close(sp.seasonal_dummies(30, 4), X[:, 6:])


# --------------------------------------------------- ARMA polynomials
MODELS = {
    "a21": dict(ar=[0.5, 0.3], ma=[0.4], sigma2=2.0),
    "a10": dict(ar=[-0.6], ma=None, sigma2=1.0),
    "a02": dict(ar=None, ma=[0.5, 0.25], sigma2=1.0),
}


@pytest.mark.parametrize("key", list(MODELS))
def test_arma_acf_and_ma_weights(key):
    p = {k: MODELS[key][k] for k in ("ar", "ma")}
    acf = sp.arma_acf(**p, lag_max=7)
    ref = vec(f"{key}.acf").to_numpy()  # lag 0 first
    close(acf.loc[1:7], ref[1:], atol=1e-14)
    close(sp.arma_to_ma(**p, lag_max=8).loc[1:8], vec(f"{key}.psi"), atol=1e-14)


def test_arma_to_ar_is_the_model_with_the_polynomials_exchanged():
    pi = sp.arma_to_ar(ar=[0.5, 0.3], ma=[0.4], lag_max=8)
    psi = vec("a21x.psi")
    # x_t = sum pi_j x_{t-j} + e_t: the weights of the exchanged model, negated
    ours = pi.loc[1:8].to_numpy()
    sign = np.sign(ours[0] * psi.iloc[0])
    close(sign * ours, psi, atol=1e-14)


@pytest.mark.parametrize("key", list(MODELS))
def test_arma_roots(key):
    """estat aroots: eigenvalues of the companion matrix, inverses of the
    roots of the lag polynomial."""
    p = {k: MODELS[key][k] for k in ("ar", "ma")}
    t = sp.arma_roots(**p)
    for poly in ("ar", "ma"):
        if p[poly] is None:
            assert not (t["polynomial"] == poly).any()
            continue
        r = t[t["polynomial"] == poly]
        inv = 1 / (r["real"].to_numpy() + 1j * r["imag"].to_numpy())
        ref = mat(f"{key}.re_{poly}")[0] + 1j * mat(f"{key}.im_{poly}")[0]
        # the two real roots of the MA side carry the sign of 1 + theta z
        a = np.sort_complex(np.round(inv, 12))
        b = np.sort_complex(np.round(ref, 12))
        close(a.real, b.real, atol=1e-11)
        close(np.abs(a.imag), np.abs(b.imag), atol=1e-11)
        close(np.sort(1 / r["modulus"]), np.sort(mat(f"{key}.mod_{poly}")[0]))


@pytest.mark.parametrize("key", list(MODELS))
def test_arma_spectrum(key):
    """psdensity divides by 2 pi and by the variance of the process."""
    p = MODELS[key]
    om = vec(f"{key}.om").to_numpy()
    n = 144  # psdensity's grid: pi (i - 1) / (n - 1)
    at = vec(f"{key}.om").index - 1
    s = sp.arma_spectrum(**p, n_freq=n).iloc[at]
    close(s["omega"], om, atol=1e-14)
    unit = sp.arma_spectrum(**p, n_freq=n, scale="radians", normalize=True)
    close(unit["spectrum"].iloc[at], vec(f"{key}.sd"))
    psi = sp.arma_to_ma(ar=p["ar"], ma=p["ma"], lag_max=600).to_numpy()
    psi = psi if psi[0] == 1.0 else np.r_[1.0, psi]
    gamma0 = p["sigma2"] * float(psi @ psi)
    close(s["spectrum"] / (2 * np.pi * gamma0), vec(f"{key}.sd"))


def test_ar_yw():
    last = [sp.ar_yw(AIR, order_max=k, aic=False).params.iloc[-1] for k in range(1, 7)]
    close(last, vec("yw"))
    close(sp.ar_yw(AIR, order_max=6, aic=False).partial_acf, vec("yw"))


# ------------------------------------------------- threshold, factors, VaR
def test_tar():
    y = np.log10(pd.read_csv(FIX / "probe_ts_lynx.csv")["y"])
    r = sp.tar(y, 2, delay=2, method="cls")
    order = [f"{g}:{c}" for g in ("low", "high") for c in ("L1", "L2", "_cons")]
    close(r.params[order], mat("tar.b")[0])
    close(r.threshold, mat("tar.r")[0, 1])
    close(r.rss["low"] + r.rss["high"], S["tar.ssr"])
    # threshold pools one residual variance, ssr / (N - k), over the regimes;
    # the default (as TSA::tar) has one variance per regime
    one = sp.tar(y, 2, delay=2, method="cls", error_variance="pooled")
    close(one.params, r.params)
    close(one.std_errors[order], np.sqrt(mat("tar.V")[0]))
    pooled = S["tar.ssr"] / (r.n_obs - 6)
    close(list(one.sigma2.values()), [pooled, pooled])
    res = one.residuals
    close(one.std_residuals, res / np.sqrt(pooled))
    ll = stats.norm.logpdf(res, scale=np.sqrt(np.mean(res**2))).sum()
    close([one.log_likelihood, one.aic], [ll, 2 * 8 - 2 * ll])
    assert one.log_likelihood < r.log_likelihood
    with pytest.raises(sp.MethodIncompatibility):
        sp.tar(y, 2, delay=2, error_variance="pooled")


def test_asymptotic_pca():
    x = pd.read_csv(FIX / "mts_varma_data.csv", skipinitialspace=True)
    r = sp.asymptotic_pca(x, 2)
    T, k = x.shape
    ev, L, F = mat("apca.ev")[0], mat("apca.L"), mat("apca.F")
    close(r.eigenvalues[:9], ev[:9] * (T - 1) / T / k)
    root = np.sqrt(ev[:2] * (T - 1) / T)
    sign = np.sign(np.sum(r.loadings.to_numpy() * L, axis=0))
    close(r.loadings.to_numpy() * sign, L * root, rtol=1e-8, atol=1e-10)
    close(r.factors.to_numpy()[:20] * sign, F / root, rtol=1e-8, atol=1e-10)


def test_rolling_var():
    x = pd.read_csv(FIX / "risk_tail_returns.csv")["r"]
    h = sp.rolling_var(x, 250, 0.05, type=2).forecasts
    g = sp.rolling_var(x, 250, 0.05, method="normal").forecasts
    for ours, tag in ((h, "hist"), (g, "gauss")):
        for col in ("var", "es"):
            ref = vec(f"{col}.{tag}")
            # the window ending at observation o forecasts row o
            close(ours[col].loc[ref.index], ref)
