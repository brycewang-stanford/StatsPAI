"""Time-series and spatial references run to the end.

Older tests compare with the ordinary output of ``stats::arima``, Stata's
``arima``, ``spatialreg::spautolm`` and ``splm::spreml``, whose searches stop
at a default tolerance and whose standard errors come from one coarse
difference. Here the reference is each package's own likelihood, maximised by
Newton steps on extrapolated derivatives (``_generate_ts_spatial_tight_R.R``),
or the same Stata command with tight tolerances
(``_generate_ts_tight_Stata.do``). What was 1e-5 to 1e-2 apart agrees to 1e-6,
so the gaps recorded in the older tests are the references'.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
T = json.loads((FIX / "ts_spatial_tight_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "ts_tight_Stata.csv", skipinitialspace=True)
STATA["name"] = STATA["name"].astype(str)
STATA = {k: g.set_index("name") for k, g in STATA.groupby("case")}
_SER = pd.read_csv(FIX / "forecasting_series.csv")


def _json(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def series(name):
    return _SER.loc[_SER["series"] == name, "y"].to_numpy(dtype=float)


def probe(name):
    return pd.read_csv(FIX / f"probe_ts_{name}.csv")["y"].to_numpy(dtype=float)


def close(ours, ref, rtol=1e-6, atol=0.0):
    ours = np.asarray(ours, float).ravel()
    np.testing.assert_allclose(ours, np.ravel(ref), rtol=rtol, atol=atol)


# ---------------------------------------------------------------- sp.arima
BC = (np.sqrt(series("quarterly")) - 1) / 0.5
DYN = pd.DataFrame({"y": series("dyn_y"), "x": series("dyn_x")})
GDP = pd.read_csv(FIX / "dynamic_modelling.csv")["gdp"].to_numpy(dtype=float)
AIRLINE = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
XF = np.array([0.5, -0.5, 1, 0, 0.25, -1]).reshape(-1, 1)
# name: (series, arguments, our names in R's order)
ARIMA = {
    "nile": (probe("nile"), dict(order=(0, 1, 1)), "ma.L1"),
    "lynx": (np.log10(probe("lynx")), dict(order=(2, 0, 0)), "ar.L1 ar.L2 const"),
    "air": (np.log(probe("airpassengers")), AIRLINE, "ma.L1 ma.S.L12"),
    "arma_201": (series("arma"), dict(order=(2, 0, 1)), "ar.L1 ar.L2 ma.L1 const"),
    "walk_011_drift": (
        series("walk"),
        dict(order=(0, 1, 1), trend="c"),
        "ma.L1 drift",
    ),
    "dyn_100_x": (
        "y",
        dict(order=(1, 0, 0), exog=["x"], data=DYN),
        "ar.L1 const x",
    ),
    "gdp_110": (GDP, dict(order=(1, 1, 0)), "ar.L1"),
    "gdp_011": (GDP, dict(order=(0, 1, 1)), "ma.L1"),
    "gdp_021": (GDP, dict(order=(0, 2, 1)), "ma.L1"),
    "gdp_110_drift": (GDP, dict(order=(1, 1, 0), trend="c"), "ar.L1 drift"),
    "qbc": (BC, dict(order=(1, 0, 0), seasonal_order=(0, 1, 1, 4)), "ar.L1 ma.S.L4"),
}
# the likelihood of these rises until the seasonal MA root is on the circle
EDGE = {
    "monthly_011_011": (series("monthly"), AIRLINE, "ma.L1 ma.S.L12"),
    "quarterly_log_100_011_drift": (
        np.log(series("quarterly")),
        dict(order=(1, 0, 0), seasonal_order=(0, 1, 1, 4), trend="c"),
        "ar.L1 ma.S.L4 drift",
    ),
}


def _arima(y, kw, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(y, **kw, **more)


@pytest.mark.parametrize("key", list(ARIMA))
def test_arima_is_the_maximum_of_rs_likelihood(key):
    """Estimates in standard errors, standard errors relative. Differenced
    models: ``stats::arima`` of the differenced series, see the next test."""
    y, kw, names = ARIMA[key]
    fit, ref = _arima(y, kw, vce="oim"), T["arima"][key]
    names = names.split()
    assert fit.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    gap = (fit.params[names].to_numpy() - np.ravel(ref["b"])) / np.ravel(ref["se"])
    close(gap, 0 * gap, atol=1e-6)
    close(fit.std_errors[names], ref["se"], rtol=2e-6)
    close(fit.params["sigma2"], ref["sigma2"])


@pytest.mark.parametrize("key", list(T["arima_level"]))
def test_arima_forecasts_without_rs_finite_prior(key):
    """R gives the level of a differenced series a N(0, kappa sigma2) prior,
    kappa = 1e6, where the diffuse likelihood is the limit. At fixed
    coefficients its log likelihood, forecasts and their standard errors,
    extrapolated in 1 / kappa, are ours; at the default kappa the log
    likelihood is off by up to 1e-3."""
    y, kw, names = {**ARIMA, **EDGE}[key]
    ref = T["arima_level"][key]
    fit = _arima(y, kw)
    # at the edge ours stops within 1e-7 of the limit of the likelihood
    assert fit.log_likelihood == pytest.approx(ref["ll"], abs=2e-7)
    if key in EDGE:
        b = fit.params[names.split()].to_numpy()
        close(b, T["arima"][key]["b"], rtol=1e-4)
        assert T["arima"][key]["b"][1] == -1
    more = {"exog": XF} if key == "dyn_100_x" else {}
    fc = fit.forecast(len(ref["mean"]), level=95, **more)
    close(fc["forecast"], ref["mean"])
    half = (fc["upper_95"] - fc["lower_95"]) / 2 / 1.959963984540054
    close(half, ref["se"])
    if kw["order"][1] or "seasonal_order" in kw:
        assert 5e-7 < abs(ref["ordinary_ll"] - ref["ll"]) < 1e-3


@pytest.mark.parametrize("biasadj", [False, True])
def test_boxcox_arima_forecasts(biasadj):
    """The same forecasts through the inverse transformation, lambda = 0.5;
    the mean adds half the variance times the second derivative (1/2)."""
    kw = ARIMA["qbc"][1]
    fit = _arima(series("quarterly"), dict(kw, boxcox=0.5, biasadj=biasadj))
    ref = T["arima_level"]["qbc"]
    f, se = np.array(ref["mean"]), np.array(ref["se"])
    fc = fit.forecast(8, level=95)
    close(fc["forecast"], (0.5 * f + 1) ** 2 + (se**2 / 4 if biasadj else 0))
    close(fc["upper_95"], (0.5 * (f + 1.959963984540054 * se) + 1) ** 2)


@pytest.mark.parametrize("vce", ["opg", "oim"])
@pytest.mark.parametrize("key", ["nile", "lynx", "air"])
def test_arima_matches_stata_run_to_the_end(key, vce):
    """Stata's tight search still ends up to 5e-6 standard errors from the
    maximum of the first test, which is R's."""
    y, kw, _ = ARIMA[key]
    fit, ref = _arima(y, kw, vce=vce), STATA[f"{key}.{vce}"]
    ours = {"ARMA:L.ma": "ma.L1", "ARMA12:L.ma": "ma.S.L12", "ly:_cons": "const"}
    ours.update({"ARMA:L.ar": "ar.L1", "ARMA:L2.ar": "ar.L2"})
    rows = ref.loc[[k for k in ref.index if k in ours]]
    b = fit.params[[ours[k] for k in rows.index]].to_numpy()
    se = fit.std_errors[[ours[k] for k in rows.index]].to_numpy()
    close((b - rows["b"]) / rows["se"].astype(float), 0 * b, atol=1e-5)
    close(se, rows["se"].astype(float), rtol=1e-5)
    assert fit.log_likelihood == pytest.approx(ref.loc["_ll", "b"], abs=1e-10)


@pytest.mark.parametrize("key", ["gdp_110", "gdp_110_drift", "gdp_021"])
@pytest.mark.parametrize("method", ["statespace", "innovations_mle"])
def test_arima_of_an_integrated_series_matches_stata(key, method):
    """test_dynamic_modelling_parity.py quotes Stata with the data in single
    precision and default tolerances, 1e-4 away; here in double, tight."""
    y, kw, _ = ARIMA[key]
    fit, ref = _arima(y, kw, vce="oim", method=method), STATA[f"{key}.oim"]
    names = {"ARMA:L.ar": "ar.L1", "ARMA:L.ma": "ma.L1", "gdp:_cons": "drift"}
    ours = [names[k] for k in ref.index[:-2]]
    se = ref["se"].iloc[:-2].to_numpy(float)
    gap = (fit.params[ours].to_numpy() - ref["b"].iloc[:-2].to_numpy()) / se
    close(gap, 0 * gap, atol=2e-5)
    close(fit.std_errors[ours], se, rtol=1e-5)
    close(np.sqrt(fit.params["sigma2"]), ref.loc["sigma:_cons", "b"])
    assert fit.log_likelihood == pytest.approx(ref.loc["_ll", "b"], abs=1e-9)


def test_arima_residuals_match_stata_run_to_the_end():
    fit = _arima(*ARIMA["air"][:2])
    e = np.asarray(fit.residuals, dtype=float)
    ref = STATA["air.resid"]["b"]
    close([e[int(k) - 1] for k in ref.index], ref)
    q = sp.ljungbox(e[13:], lags=24).loc[24]
    close([q["statistic"], q["p_value"]], STATA["air.q24"]["b"][["stat", "p"]])


@pytest.mark.parametrize("order", [(1, 0, 0), (2, 0, 0), (1, 0, 1), (0, 0, 2)])
@pytest.mark.parametrize("method", ["statespace", "innovations_mle"])
def test_arima_methods_match_stata_run_to_the_end(order, method):
    y = pd.read_csv(FIX / "arima_default_stata.csv")["y"].to_numpy()
    fit = _arima(y, dict(order=order, method=method), vce="oim")
    ref = STATA["default" + "".join(map(str, order)) + ".oim"]
    ref, ll = ref.iloc[:-2], ref.loc["_ll", "b"]  # less sigma and _ll
    b, se = ref["b"].to_numpy(), ref["se"].to_numpy(float)
    close((fit.params.to_numpy()[:-1] - b) / se, 0 * b, atol=1e-5)
    close(fit.std_errors.to_numpy()[:-1], se, rtol=1e-5)
    assert fit.log_likelihood == pytest.approx(ll, abs=1e-10)


# ------------------------------------------------------------- sp.spautolm
@pytest.mark.parametrize("key", list(T["spautolm"]))
def test_spautolm_lambda_standard_error(key):
    """``llprof=`` gives spautolm's profile log likelihood at chosen lambdas.
    Its curvature there is our standard error; the one spautolm prints comes
    from a forward difference, up to 4e-4 off."""
    R = _json("spatial_rates_esda_R.json")
    _, family, style, weighted = key.split("_")
    n = 49
    W = np.zeros((n, n))
    for i, row in enumerate(R["columbus"]["nb"]):
        W[i, row] = 1.0  # stored from zero
    df = pd.DataFrame({k: R["columbus"][k] for k in ("CRIME", "INC", "HOVAL")})
    df["w"] = df["HOVAL"] / 10
    fit = sp.spautolm(
        W,
        df,
        "CRIME ~ INC + HOVAL",
        family=family,
        weights="w" if weighted == "TRUE" else None,
        row_normalize=style == "W",
    )
    ref = T["spautolm"][key]
    assert abs(fit.params["lambda"] - ref["b"]) < 1e-6 * ref["se"]
    close(fit.std_errors["lambda"], ref["se"])
    assert fit.diagnostics["Log-Likelihood"] == pytest.approx(ref["ll"], abs=1e-10)


# -------------------------------------------------------- sp.spatial_panel
@pytest.mark.parametrize("key", list(T["spreml"]))
def test_spreml(key):
    """spreml's own log likelihood at chosen parameters, maximised. Its
    printed standard errors of the error parameters are up to 1.2% off."""
    from .test_spatial_panel_serial_R_parity import W, _fit

    panel = pd.read_csv(FIX / "spatial_panel_serial.csv")
    kw = {}
    if key.startswith("w2_"):
        Wr = W / W.sum(1, keepdims=True)
        kw["W_error"] = ((Wr @ Wr) > 0).astype(float)
        np.fill_diagonal(kw["W_error"], 0.0)
    lag = key.startswith(("lag_", "w2_"))
    fit = _fit(panel, key.removeprefix("lag_").removeprefix("w2_"), lag, **kw)
    ref = T["spreml"][key]
    ours = {"rho": "lambda", "rho2": "lambda", "rho1": "lambda_u"}
    ours.update({"psi": "psi", "lag": "rho"})
    b, se = [], []
    for name in np.atleast_1d(ref["names"]):
        if name == "phi":
            b.append(fit.variance_components["phi"])
            se.append(fit.variance_components["se_phi"])
        else:
            b.append(fit.params[ours[name]])
            se.append(fit.std_errors[ours[name]])
    assert fit.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    gap = (np.array(b) - ref["b"]) / ref["se"]
    close(gap, 0 * gap, atol=1e-6)
    close(se, ref["se"], rtol=2e-6)
    close(fit.params.iloc[:3], ref["at"]["b"])
    close(fit.std_errors.iloc[:3], ref["at"]["vb"])
