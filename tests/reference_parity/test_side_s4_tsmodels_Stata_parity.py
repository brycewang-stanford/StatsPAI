"""Likelihood-based time-series functions vs Stata 18.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_tsmodels_Stata.do`` -- ``arima`` with
regressors, ``etsauto`` (SSC), ``vec`` with ``bconstraints()`` and
``aconstraints()``, ``sspace``, and, for the regression with random-walk
coefficients that ``sspace`` cannot hold, the conditional means and
variances of the joint normal vector built in Mata. Tolerance 1e-9
relative unless a line says otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.timeseries import _ets_core as core

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s4_tsmodels_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"]
D = pd.read_csv(FIX / "side_s4_arimax.csv")
D["pulse"] = (D["t"] == 90).astype(float)
D["ao"] = (D["t"] == 100).astype(float)
D["y_from_2"] = D["y"].where(D["t"] > 1)
_FS = pd.read_csv(FIX / "forecasting_series.csv")
SS = pd.read_csv(FIX / "statespace.csv")
SPEC = json.loads((FIX / "statespace_spec.json").read_text(encoding="utf-8"))


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def mat(key):
    idx = [k for k in S.index if k.startswith(key + "[") and ";" in k]
    assert idx, key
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


# ---------------------------------------------------- ARIMA with regressors
ARIMAX = {
    "plain": (
        lambda: sp.arimax("y", (1, 0, 1), data=D, exog=["x", "pulse"]),
        ["x", "pulse", "const", "ar.L1", "ma.L1"],
    ),
    "numer": (
        lambda: sp.arimax("y_from_2", (1, 0, 0), data=D, transfer={"x": (0, 1)}),
        ["x:omega0", "x:omega1", "const", "ar.L1"],
    ),
    "seas": (
        lambda: sp.arimax("w", (0, 1, 1), (0, 1, 1, 12), data=D[:144], exog="ao"),
        ["ao", "ma.L1", "ma.S.L12"],
    ),
}


@pytest.mark.parametrize("key", list(ARIMAX))
def test_arimax(key):
    call, names = ARIMAX[key]
    r, b = call(), mat(f"{key}.b")[0]
    close(r.log_likelihood, S[f"{key}.ll"], rtol=1e-11)
    close(r.params[names], b[:-1], rtol=1e-6)
    close(np.sqrt(r.sigma2), b[-1], rtol=1e-6)
    # numerical Hessian here, analytic in Stata
    close(r.std_errors[names], np.sqrt(mat(f"{key}.V")[0][:-1]), rtol=1e-6)


def test_arimax_denominator():
    """w0 / (1 - d B) x: Stata's arima on the filtered input, its likelihood
    maximised over d by hand."""
    r = sp.arimax("y", (1, 0, 0), data=D, transfer={"x": (1, 0)})
    b = mat("denom.b")[0]
    close(r.log_likelihood, S["denom.ll"], rtol=1e-11)
    close(r.params["x:delta1"], S["denom.delta"], rtol=2e-6)
    # the search over d stops 5e-7 from the maximum, which moves these alike
    close(r.params[["x:omega0", "const", "ar.L1"]], b[:3], rtol=2e-6)


# ---------------------------------------------------- exponential smoothing
ETS = {
    "level_ANN": ("level", "ANN", 1, None),
    "trend_AAN": ("trend", "AAN", 1, False),
    "trend_MAN": ("trend", "MAN", 1, False),
    "arma_AAdN": ("arma", "AAN", 1, True),
    "quarterly_AAA": ("quarterly", "AAA", 4, False),
    "quarterly_MNM": ("quarterly", "MNM", 4, None),
    "quarterly_MAM": ("quarterly", "MAM", 4, False),
}


@pytest.mark.parametrize("key", list(ETS))
def test_ets(key):
    name, model, m, damped = ETS[key]
    r = sp.ets(series(name), model, period=m, damped=damped)
    # (i) the same objective: our filter at the parameters etsauto reached
    err, tr, se = int(model[0] == "M"), int(model[1] == "A"), "NAM".index(model[2])
    init = mat(f"{key}.init")[0]
    par = [S[f"{key}.{p}"] for p in ("alpha", "beta", "gamma", "phi")]
    alpha, beta, gamma, phi = np.where(np.isnan(par), [0.0, 0.0, 0.0, 1.0], par)
    y = series(name)
    n, k = len(y), 1 + tr
    states = np.zeros((n + 1, 2 + (m if se else 0)))
    s0 = init[k:] if se else np.zeros(1)
    b0 = init[1] if tr else 0.0
    sse, sumlog, bad = core.ets_filter(
        *(y, m, err, tr, se, alpha, beta, gamma, phi, init[0], b0, s0, states),
        *(np.zeros(n), np.zeros(n)),
    )
    assert bad == 0
    close(-0.5 * core.neg2loglik(sse, sumlog, n, err), S[f"{key}.ll"])
    fc = mat(f"{key}.fc")
    arg = (m, tr, se, alpha, beta, gamma, phi, S[f"{key}.sigma2"])
    mu = core.point_forecast(8, m, tr, se, phi, states[-1])
    if se == 2:
        mu, var = core.class3_moments(8, m, tr, *arg[3:], states[-1])
    elif err:
        var = core.class2_variance(mu, *arg)
    else:
        var = core.class1_variance(8, *arg)
    close(mu, fc[:, 2])
    z = stats.norm.ppf(0.975)
    close(mu - z * np.sqrt(var), fc[:, 3])
    close(mu + z * np.sqrt(var), fc[:, 4])
    # (ii) our search ends no lower. etsauto ports the Nelder-Mead search of
    # R's ets(), which stops short: by 4e-7 (ANN) to 3.9 log points (MNM)
    gain = r.log_likelihood - S[f"{key}.ll"]
    assert 0 <= gain < 4.0
    if gain < 1e-6:
        close(r.forecast(8)["forecast"], fc[:, 2], rtol=1e-5)


def test_ets_automatic_choice():
    for name, m in (("level", 1), ("quarterly", 4)):
        r = sp.ets(series(name), period=m)
        assert r.aicc <= S[f"auto_{name}.aicc"]


# ------------------------------------------------------- cointegration tests
VTREND = {"constant": "c", "rconstant": "rc", "rtrend": "rt"}


@pytest.mark.parametrize("tr", list(VTREND))
def test_johansen_lrtest(tr):
    d = pd.read_csv(FIX / "johansen_lrtest.csv")
    kw = dict(rank=2, lags=2, trend=VTREND[tr])
    H = np.array([[1, 0, -1, 0], [0, 1, -1, 0], [0, 0, 0, 1]], dtype=float).T
    t = sp.johansen_lrtest(d, beta=H, **kw)
    close(t.statistic, S[f"vec.{tr}.beta_chi2"], rtol=1e-8)
    close(t.pvalue, S[f"vec.{tr}.beta_p"], rtol=1e-8)
    assert t.df == S[f"vec.{tr}.beta_df"]
    # vec counts lags in levels, so lags(3) there; it normalises the restricted
    # vectors on the first two series
    B = mat(f"vec.{tr}.beta_B").reshape(2, -1).T
    ours = t.beta.to_numpy()
    close((ours @ np.linalg.inv(ours[:2]))[:4], B[:4], rtol=1e-7, atol=1e-12)
    t = sp.johansen_lrtest(d, beta_known=[1, 0, -1, 0], **kw)
    close(t.statistic, S[f"vec.{tr}.known"], rtol=1e-8)
    t = sp.johansen_lrtest(d, loading=np.eye(4)[:, :3], **kw)
    close(t.statistic, S[f"vec.{tr}.loading"], rtol=1e-8)


# -------------------------------------------------------------- state space
def _states(out, key, k, skip=0):
    for m, what in (
        ("onestep", "predicted"),
        ("filter", "filtered"),
        ("smooth", "smoothed"),
    ):
        mean = np.asarray(getattr(out, f"{what}_state"))
        cov = np.asarray(getattr(out, f"{what}_cov"))
        for j in range(k):
            x, r = vec(f"{key}.{m}.x{j + 1}"), vec(f"{key}.{m}.r{j + 1}")
            i = x.index[x.index > skip]
            close(mean[i - 1, j], x[i])
            close(np.sqrt(cov[i - 1, j, j]), r[i])


def test_kalman_filter_stationary():
    s = SPEC["ar2"]
    out = sp.kalman_filter(SS["ar2"], **{k: s[k] for k in "FGQRA"})
    close(out.loglik, S["ar2.ll"], rtol=1e-11)
    _states(out, "ar2", 2)
    s = SPEC["biv"]
    out = sp.kalman_filter(SS[["level", "ar2"]], **{k: s[k] for k in "FGQRA"})
    close(out.loglik, S["biv.ll"], rtol=1e-11)
    _states(out, "biv", 2)


def test_kalman_filter_diffuse():
    out = sp.kalman_filter(SS["level"], F=1.0, G=1.0, Q=0.3, R=1.2, init="exact")
    close(out.loglik, S["rw.ll"], rtol=1e-11)
    _states(out, "rw", 1, skip=1)


def test_statespace():
    y = pd.read_csv(FIX / "mts_varma_data.csv", skipinitialspace=True)
    y = y[["y1", "y2", "y3"]]

    def build(p):
        return {
            "F": p[0],
            "G": [[1.0], [p[2]], [p[4]]],
            "A": [p[1], p[3], p[5]],
            "Q": np.exp(p[6]),
            "R": np.diag(np.exp(p[7:])),
        }

    b = np.delete(mat("ml.b")[0], 1)
    V = np.delete(mat("ml.V")[0], 1)
    start = np.array([0.8, 1.0, 1.0, 1.0, 1.0, 2.0, 0, 0, 0, 0])
    r = sp.statespace(
        y, build, start, tol=1e-8, transform=lambda p: np.r_[p[:6], np.exp(p[6:])]
    )
    assert r.converged
    close(r.loglik, S["ml.ll"], rtol=1e-11)
    close(r.aic, S["ml.aic"], rtol=1e-11)
    t = r.transformed
    close(t["estimate"], b, rtol=1e-6)
    # extrapolated numerical Hessian: 1.9e-8
    close(t["se"], np.sqrt(V), rtol=1e-7)


# ------------------------------------- regression, random-walk coefficients
def test_tvp_var():
    d = pd.read_csv(FIX / "tvp_var.csv")
    W = 0.002 * (np.add.outer(np.arange(1, 4), np.arange(1, 8)) % 3)
    fit = sp.tvp_var(d, lags=2, obs_var=[1.0, 0.9, 0.7], state_var=W, C0=4.0)
    ll = [fit.model_info["equation_loglik"][v] for v in fit.var_names]
    close(ll, vec("tvp.ll"), rtol=1e-11)
    for h, what in ((0, "filtered"), (1, "smoothed")):
        for i in range(3):
            ref, se = mat(f"tvp.b{h}.{i + 1}"), mat(f"tvp.se{h}.{i + 1}")
            t = np.flatnonzero(~np.isnan(ref[:, 0]))
            close(getattr(fit, f"coef_{what}")[t, i], ref[t], rtol=1e-8, atol=1e-10)
            close(getattr(fit, f"se_{what}")[t, i], se[t], rtol=1e-8)
