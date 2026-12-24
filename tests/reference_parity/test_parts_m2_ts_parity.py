"""Options and outputs of the time-series functions that earlier parity files
left out, against R and Stata.

Fixtures: ``parts_m2_ts_R.json`` (``_generate_parts_m2_ts.R``) and
``parts_m2_ts_Stata.csv`` (``_generate_parts_m2_ts.do``); the data are files
committed by other generators. Entries named ``*_composed`` in the R fixture are
written from ``lm`` / ``sandwich`` / ``car`` / ``numDeriv`` because no package
reports the quantity.

Tolerance: 1e-6 relative at most; 1e-9 where nothing is iterated.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "parts_m2_ts_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(FIX / "parts_m2_ts_Stata.csv", skipinitialspace=True)
S = S.set_index("key")["value"]


def rd(name, **kw):
    return pd.read_csv(FIX / name, float_precision="round_trip", **kw)


def num(x):
    """Nested JSON lists as floats; R writes missing values as "NA"."""
    frame = pd.DataFrame(x) if x and isinstance(x[0], list) else pd.Series(x)
    return frame.replace("NA", np.nan).to_numpy(dtype=float)


def close(a, b, rel=1e-9, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), rtol=rel, atol=atol
    )


NL = rd("nonlinear_ts_data.csv")
DM = rd("dynamic_modelling.csv")


def series(name):
    return NL[name].dropna().to_numpy(float)


def forecasting(name):
    d = rd("forecasting_series.csv")
    return d.loc[d["series"] == name, "y"].to_numpy(float)


# ------------------------------------------------------------------ chow_test
def test_chow_robust_matches_sandwich_and_stata():
    for vce in ("hc0", "hc1"):
        ref = R["chow"][vce.upper()]
        out = sp.chow_test(DM, "y", ["x"], break_point=100, vce=vce)
        close([out["statistic"], out["pvalue"]], [ref["F"], ref["p"]])
        assert [out["df1"], out["df2"]] == ref["df"]
    # regress, vce(robust); estat sbknown
    close([out["chi2"], out["chi2_pvalue"]], S[["chow_robust.chi2", "chow_robust.p"]])


# ----------------------------------------------------------------------- ardl
def _growth():
    g = pd.DataFrame({"dg": DM["gdp"].diff(), "x": DM["x"], "r": DM["ret"]})
    return g.dropna().reset_index(drop=True)


@pytest.mark.parametrize("ic", ["BIC", "AIC"])
def test_ardl_order_search_matches_auto_ardl(ic):
    """``auto_ardl(max_order = 3, grid = TRUE, start = 4)``. R keeps the
    current value of every regressor, our search may also leave one out (order
    -1), so the ranking is compared on the candidates both have. R's criteria
    are ``n (1 + log 2 pi) + n * ours`` plus the penalty of the variance."""
    ref = R["ardl"][ic]
    key = ic.lower()
    fit = sp.ardl(
        _growth(),
        "dg",
        ["x", "r"],
        lags=key,
        x_lags=key,
        max_lags=3,
        contemporaneous=True,
    )
    n = ref["n"]
    table = fit.ic_table.reset_index()
    order = [c for c in table.columns if c not in ("bic", "aic", "nobs")]
    assert (table["nobs"] == n).all()
    ours = {tuple(int(v) for v in r[order]): r[key] for _, r in table.iterrows()}
    extra = np.log(n) if ic == "BIC" else 2.0
    theirs = {tuple(int(v) for v in row[:3]): row[3] for row in ref["table"]}
    assert len(theirs) >= 20
    for spec, value in theirs.items():
        close(n * (1 + np.log(2 * np.pi)) + n * ours[spec] + extra, value)
    common = {k: v for k, v in ours.items() if k[0] >= 1 and min(k[1:]) >= 0}
    p, q1, q2 = min(common, key=common.get)
    assert [p, q1, q2] == ref["best"]
    best = sp.ardl(
        _growth().iloc[3 - max(p, q1, q2) :],
        "dg",
        ["x", "r"],
        lags=p,
        x_lags={"x": q1, "r": q2},
        contemporaneous=True,
    )
    assert best.nobs == n
    close(best.params, ref["coef"])


def _adl(**kw):
    return sp.ardl(_growth(), "dg", ["x", "r"], lags=2, x_lags={"x": 2, "r": 1}, **kw)


@pytest.mark.parametrize(
    "vce, r_key, s_key",
    [("nonrobust", "const", "ols"), ("hc1", "HC1", "robust"), ("hac", "NW4", None)],
)
def test_ardl_granger_matches_r_and_stata(vce, r_key, s_key):
    out = _adl(vce=vce, **({"hac_lags": 4} if vce == "hac" else {})).granger("x")
    ref = R["ardl"]["granger"][r_key]
    close([out["statistic"], out["pvalue"]], [ref["F"], ref["p"]])
    if s_key:  # testparm L(1/2).x
        close(
            [out["statistic"], out["pvalue"]],
            S[[f"granger.{s_key}.F", f"granger.{s_key}.p"]],
        )


def test_ardl_dynamic_forecasts_match_stata_forecast_solve():
    ahead = np.arange(1, 7)
    exog = pd.DataFrame({"x": 0.1 * ahead, "r": -0.05 * ahead})
    fc = _adl().forecast(steps=6, exog=exog)
    # forecast solve iterates to its own tolerance: observed 3e-10
    close(fc["forecast"], S[[f"ardl.fc.{j}" for j in ahead]], 1e-8)
    psi = np.asarray(R["ardl"]["psi"])  # stats::ARMAtoMA
    close(fc["rmsfe"], S["ardl.sigma"] * np.sqrt(np.cumsum(psi**2)))


# ------------------------------------------------------------------- cointreg
@pytest.mark.parametrize(
    "kernel, key", [("bartlett", "ba"), ("parzen", "pa"), ("qs", "qs")]
)
def test_cointreg_newey_west_bandwidth_matches_cointreg_r(kernel, key):
    """``cointRegFM(bandwidth = "nw")``. R's first regression uses every row
    (``first_step_sample="all"``). Its coefficients multiply the one-sided
    covariance by T where the sums have T - 1 rows; putting T in gives them."""
    ref = R["cointreg"]["fm"][key]
    d = rd("cointreg_data.csv")
    fit = sp.cointreg(
        d,
        "y",
        ["x1", "x2"],
        kernel=kernel,
        bandwidth="newey-west",
        first_step_sample="all",
    )
    close(fit.long_run["bandwidth"], ref["bw"])
    close(R["cointreg"]["bw"][key], ref["bw"])
    names = ["Intercept", "x1", "x2"]
    close(fit.std_errors[names], ref["se"])
    X = np.column_stack([np.ones(len(d) - 1), d[["x1", "x2"]].to_numpy()[1:]])
    omega, one = (np.asarray(fit.long_run[k]) for k in ("omega", "one_sided"))
    lam = one[1:, 0] - one[1:, 1:] @ np.linalg.solve(omega[1:, 1:], omega[1:, 0])
    shift = np.linalg.solve(X.T @ X, np.r_[0.0, lam])
    close(fit.params[names] - shift, ref["theta"])


# ------------------------------------------------------------- cross_spectrum
@pytest.mark.parametrize(
    "key, kw",
    [
        ("m33", {"spans": (3, 3), "kernel": "modified.daniell", "fast": True}),
        ("d5", {"spans": 11, "kernel": "daniell", "taper": 0, "fast": False}),
    ],
)
def test_cross_spectrum_bands_match_the_ones_r_draws(key, kw):
    """The curves of ``plot(spec, plot.type = "coherency" / "phase", ci =
    0.95)``, read off the display list. The phase band of R uses the 0.95
    quantile of t, so it is the 90 percent band."""
    d, ref = rd("ts1_xy.csv"), R["cross"][key]
    t = sp.cross_spectrum(d, "x", "y", **kw).table
    close(t["coherence"], ref["coh"][0])
    close(t["coh_upper"], ref["coh"][1])
    close(t["coh_lower"], ref["coh"][2])
    t = sp.cross_spectrum(d, "x", "y", alpha=0.10, **kw).table

    def turn(a, b):  # pi and -pi are the same angle
        return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))

    # where the band is the whole circle R draws +/- arcsin(0.9999)
    free = (t["phase_upper"] - t["phase"]).to_numpy() > np.pi / 2
    assert free.sum() == (16 if key == "m33" else 0)
    upper, lower = np.array(ref["phase"][1]), np.array(ref["phase"][2])
    close(turn(t["phase"], ref["phase"][0]), np.zeros(len(t)), atol=1e-11)
    zero = np.zeros((~free).sum())
    close(turn(t["phase_upper"], upper)[~free], zero, atol=1e-11)
    close(turn(t["phase_lower"], lower)[~free], zero, atol=1e-11)
    close((upper - ref["phase"][0])[free], np.full(free.sum(), np.arcsin(0.9999)))
    wide = sp.cross_spectrum(d, "x", "y", **kw).table
    assert (wide["phase_upper"] >= t["phase_upper"]).all()


# ------------------------------------------------------------------------ ets
@pytest.mark.parametrize("ref", R["ets_boxcox"], ids=lambda r: r["series"])
def test_ets_with_a_transformation_matches_forecast(ref):
    """``ets(y, lambda=, biasadj=)``: forecasts and limits on the original
    scale from R's parameters and states; our own maximum is not lower."""
    d = rd("forecasting_series.csv")
    d = d[d["series"] == ref["series"]]
    period = int(d["period"].iloc[0]) if ref["model"][2] != "N" else 1
    fit = sp.ets(
        d["y"].to_numpy(),
        model=ref["model"],
        period=period,
        damped=False,
        boxcox=ref["lambda"],
        biasadj=ref["biasadj"],
    )
    assert fit.log_likelihood >= ref["loglik"] - 1e-8
    at_r = dataclasses.replace(
        fit,
        params=pd.Series(ref["par"]),
        states=pd.DataFrame(ref["states"], columns=fit.states.columns),
        sigma2=ref["sigma2"],
    )
    fc = at_r.forecast(8)
    close(fc["forecast"], ref["mean"])
    close(fc[["lower_80", "lower_95"]], ref["lower"])
    close(fc[["upper_80", "upper_95"]], ref["upper"])


# --------------------------------------------------- forecast_accuracy, tscv
@pytest.mark.parametrize("method", ["snaive", "drift"])
def test_theil_u_matches_forecast_accuracy(method):
    y = forecasting("quarterly")
    train, test = y[:-8], y[-8:]
    fc = sp.simple_forecast(train, method, period=4).forecast(8)
    out = sp.forecast_accuracy(test, fc, train=train, period=4)
    close(out["TheilU"].iloc[0], R["accuracy"][method]["Theil's U"])


def test_theil_u_is_undefined_after_a_zero_outcome():
    with pytest.warns(UserWarning, match="zero"):
        out = sp.forecast_accuracy([1.0, 0.0, 2.0], [1.0, 1.0, 1.0])
    assert np.isnan(out["TheilU"].iloc[0])
    # the no-change forecast has U = 1
    y = np.array([3.0, 4.0, 2.0, 5.0])
    close(sp.forecast_accuracy(y, np.r_[3.0, y[:-1]])["TheilU"].iloc[0], 1.0)


def test_interval_scores_match_their_definition_in_r():
    y = forecasting("quarterly")
    fc = sp.simple_forecast(y[:-8], "drift").forecast(8, level=[80, 95])
    out = sp.forecast_accuracy(y[-8:], fc, crps=True).iloc[0]
    ref = R["accuracy"]["interval_composed"]
    close(out[["winkler_80", "winkler_95"]], [ref["w80"], ref["w95"]])
    # R integrates the squared distance of the distribution functions
    close(out["CRPS"], ref["crps"], 1e-8)


def _ar1(x, h):
    x = np.asarray(x)
    X = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    b = np.linalg.lstsq(X, x[1:], rcond=None)[0]
    out = [x[-1]]
    for _ in range(h):
        out.append(b[0] + b[1] * out[-1])
    return np.array(out[1:])


@pytest.mark.parametrize(
    "key, name, forecaster, kw",
    [
        ("drift_w20", "walk", "drift", {"horizon": 3, "window": 20}),
        ("mean_w20", "walk", "mean", {"horizon": 2, "window": 20}),
        (
            "snaive_w12",
            "quarterly",
            "snaive",
            {"horizon": 4, "window": 12, "period": 4},
        ),
        ("ar1_w25", "walk", _ar1, {"horizon": 2, "window": 25}),
        ("ar1", "walk", _ar1, {"horizon": 2, "initial": 10}),
    ],
)
def test_tscv_rolling_window_matches_forecast(key, name, forecaster, kw):
    cv = sp.tscv(forecasting(name), forecaster, **kw)
    ref, rows = num(R["tscv"][key]), cv.errors.index.to_numpy()
    close(cv.errors, ref[rows])
    assert np.isnan(np.delete(ref, rows, axis=0)).all()


# ------------------------------------------------- gph, rescaled_range_test
@pytest.mark.parametrize("ref", R["gph"], ids=lambda r: str(r["m"]))
def test_gph_with_m_given_matches_fdgph(ref):
    fit = sp.gph(rd("ts1_fd.csv"), "y", m=ref["m"])
    assert fit.m == ref["m"]
    close([fit.d, fit.se_asymptotic], [ref["d"], ref["sd_as"]])
    # fdGPH divides the residual sum of squares by m - 1
    close(fit.se_regression * np.sqrt((fit.m - 2) / (fit.m - 1)), ref["sd_reg"])


def test_rescaled_range_stata_convention_is_lomodrs():
    data = json.loads((FIX / "long_memory_r.json").read_text(encoding="utf-8"))
    table = rd("long_memory_lomodrs.csv")
    assert len(table) == 12
    gaps = []
    for row in table.itertuples():
        x = np.array(data["series"][row.series], float)
        res = sp.rescaled_range_test(x, int(row.lags), convention="stata")
        assert res.nobs == row.nobs
        close(res.statistic, row.statistic, 1e-12)
        default = sp.rescaled_range_test(x, int(row.lags))
        gaps.append(abs(default.statistic / row.statistic - 1))
    assert 1e-3 < max(gaps) < 0.1


# ----------------------------------------------------------------------- gvar
def _wide(frame, value, by):
    return frame.pivot_table(
        index=["unit", "variable"], columns=by, values=value, sort=False
    ).to_numpy()


def test_gvar_responses_shares_and_forecasts_match_r():
    """Recursions in R from the matrices and residuals of ``GVARX::GVAR_GF``,
    which drops the first p periods."""
    ref = R["gvar_composed"]
    data = rd("dec20_ts2_global.csv")
    w = rd("dec20_ts2_weights.csv").set_index("unit")
    kw = dict(id="unit", time="period", lags=2, foreign_lags=2)
    fit = sp.gvar(data[data["period"] > 2], ["gdp", "inf"], w, **kw)
    assert [".".join(c) for c in fit.columns] == ref["names"]
    fc = fit.forecast(6)
    close(_wide(fc, "forecast", "horizon"), ref["forecast"])
    close(_wide(fc, "se", "horizon"), ref["se"])
    shock = fit.columns[0]
    close(_wide(fit.girf(shock, 8), "girf", "period"), ref["girf"])
    other = fit.girf(shock, 8, innovation="global")
    close(_wide(other, "girf", "period"), ref["girf_global"])
    close(fit.gfevd(8, normalize=False), ref["gfevd"])
    full = sp.gvar(data, ["gdp", "inf"], w, **kw).weak_exogeneity(lags=2)
    assert full["unit"].tolist() == [r["unit"] for r in ref["weak"]]
    assert full["variable"].tolist() == [r["variable"] for r in ref["weak"]]
    close(full[["F", "pvalue"]], [[r["F"], r["p"]] for r in ref["weak"]])


# ---------------------------------------------------------------------- mfvar
def test_mixed_frequency_responses_match_vars_irf():
    fit = sp.mfvar(
        rd("dec20_ts2_high.csv")[["x"]],
        rd("dec20_ts2_low.csv")[["y"]],
        lags=2,
        se_df="r",
    )
    for orthogonal, key in ((True, "ortho"), (False, "plain")):
        for shock in ("x_2", "y"):
            out = fit.mixed_irf(shock, periods=6, orthogonal=orthogonal)
            out["col"] = np.where(out["response"] == "y", 3, out["subperiod"] - 1)
            table = out.pivot_table(index="period", columns="col", values="irf")
            close(table, R["mfvar"][key][shock])


@pytest.mark.parametrize("stamp", ["timestamps", "periods"])
def test_mixed_frequency_dates_match_r_calendar(stamp):
    """400 months from March 1990 against 130 quarters from 1990 Q1: R assigns
    the months to quarters and keeps the quarters with three of them."""
    ref = R["mfvar"]["dated"]
    high = rd("dec20_ts2_high.csv")[["x"]].iloc[:400]
    low = rd("dec20_ts2_low.csv")[["y"]].iloc[:130]
    months = pd.date_range("1990-03-01", periods=400, freq="MS")
    high.index = months if stamp == "timestamps" else months.to_period("M")
    low.index = pd.date_range("1990-01-01", periods=130, freq="QS")
    fit = sp.mfvar(high, low, lags=1)
    terms = ["L1.x_1", "L1.x_2", "L1.x_3", "L1.y", "_cons"]
    assert ref["terms"] == ["x_1.l1", "x_2.l1", "x_3.l1", "y.l1", "const"]
    ours = [fit.coefs[v]["coef"].loc[terms] for v in ("x_1", "x_2", "x_3", "y")]
    close(ours, ref["coef"])


# ----------------------------------------------------------------------- midas
@pytest.mark.parametrize(
    "key, kw",
    [
        ("exog", {"exog": ["w"]}),
        ("noint", {"intercept": False}),
        ("both", {"exog": ["w"], "intercept": False}),
    ],
)
def test_midas_with_a_plain_regressor_or_no_constant_matches_midasr(key, kw):
    lags = sp.midas_lags(rd("dec20_ts2_high.csv")["x"], m=3, lags=12)
    frame = pd.concat([lags, rd("dec20_ts2_low.csv")[["y", "w"]]], axis=1)
    fit, ref = sp.midas(frame, "y", list(lags.columns), **kw), R["midas"][key]
    # midas_r is BFGS with a relative tolerance of 1e-15: observed 2e-8
    close(fit.ssr, ref["ssr"], 1e-12)
    close(fit.params, ref["coef"], 1e-6)
    close(fit.std_errors, ref["se"], 1e-6)


# ------------------------------------------------------------------------ nnar
def test_nnar_mean_combination_is_the_mean_of_nnet_predictions():
    ref = R["nnar"]
    fit = sp.nnar(series("tar"), lags=2, size=2, decay=0.1, combine="mean", repeats=4)
    close([fit._state["center"], fit._state["spread"]], [ref["center"], ref["spread"]])
    fit.weights = pd.DataFrame(ref["weights"], index=fit.weights.index)
    close(fit._step(np.asarray(ref["X"])), ref["mean_prediction"])


# ------------------------------------------------------------------- reconcile
def test_single_level_reconciliation_matches_hts():
    """``forecast.gts(fmethod = "rw")``, whose base forecasts are the last
    observed values."""
    ref = R["reconcile"]
    S_ = np.array(ref["S"], float)
    n, nb = S_.shape
    names = [f"s{i}" for i in range(n)]
    summing = pd.DataFrame(S_, index=names, columns=names[-nb:])
    history = pd.DataFrame(np.array(ref["bottom"]) @ S_.T, columns=names)
    close(history.iloc[-1], ref["base"])
    base = pd.concat([history.iloc[[-1]]] * 3, ignore_index=True)

    def run(**kw):
        return sp.reconcile(base, summing, **kw).forecasts

    close(run(method="bottom_up"), ref["bu"])
    top = dict(method="top_down", history=history)
    close(run(proportions="average", **top), ref["tdgsa"])
    close(run(proportions="of_averages", **top), ref["tdgsf"])
    close(run(proportions="forecast", **top), ref["tdfp"])
    middle = dict(method="middle_out", middle=names[1:4], proportions="forecast")
    close(run(**middle), ref["mo"])


@pytest.mark.parametrize("method", ["ols", "wls_var", "mint_shrink"])
def test_reconciled_standard_deviations_match_r(method):
    ref = R["reconcile_sd_composed"]
    S_ = pd.read_csv(FIX / "forecasting_hts_S.csv", header=None).astype(float)
    names = [f"s{i}" for i in range(len(S_))]
    S_.index, S_.columns = names, names[-S_.shape[1] :]
    base = rd("forecasting_hts_base.csv", header=None).to_numpy()[:1]
    resid = rd("forecasting_hts_res.csv", header=None).to_numpy()
    sd = np.array(ref["sd"])[None]
    out = sp.reconcile(base, S_, method=method, residuals=resid, sd=sd)
    close(np.ravel(out.sd), ref[method])
    if method == "mint_shrink":
        close(out.shrinkage, ref["lambda"])


# -------------------------------------------------------------- reg_var_errors
def test_reg_var_errors_standard_errors_match_the_hessian_in_r():
    """The conditional likelihood written in R, maximised by Newton steps on
    ``numDeriv`` derivatives (parameters to 1e-9, numerical Hessian 5e-7)."""
    ref = R["reg_var_errors_composed"]
    fit = sp.reg_var_errors(
        rd("mts_varma_data.csv"), ["w1", "w2"], ["x1", "x2"], lags=2
    )
    close(fit.log_likelihood, ref["loglik"], 1e-12)
    close(fit.params, ref["par"], 1e-7)
    close(fit.std_errors, ref["se"], 1e-6)


# ------------------------------------------------------------------- star_test
def test_star_test_nested_sequence_and_lm_form_match_lm():
    fit, ref = sp.star_test(series("star"), order=2, delay=1), R["star"]
    row = fit.table.iloc[0]
    close(
        row[["H04", "H03", "H02"]].astype(float),
        [ref[h] for h in ("H04", "H03", "H02")],
    )
    close(fit.lm_statistic, ref["LM"])


# ----------------------------------------------------------------------- stvar
def test_stvar_responses_match_sstvars_linear_irf():
    pair = NL[["sv_a", "sv_b"]].dropna()
    fit = sp.stvar(pair, lags=1, threshold_var="sv_b", covariance="regime")
    for i, regime in enumerate(("low", "high")):
        ours = fit.irf(regime, 8).to_numpy().reshape(9, 2, 2).transpose(0, 2, 1)
        close(ours, R["stvar"][i], 1e-6)


# ------------------------------------------------------------------------- tar
def test_tar_standard_errors_and_skeleton_match_r():
    fit, ref = sp.tar(series("tar"), 4, 4, 2, trim=0.1), R["tar"]
    assert fit.threshold == ref["thd"]
    assert fit.orders == (ref["p1"], ref["p2"])
    close(fit.params, ref["b1"] + ref["b2"])
    close(fit.params, ref["qr1"] + ref["qr2"])  # TSA's own regressions
    close(fit.std_errors, ref["se1"] + ref["se2"])  # summary(lm) by regime
    # tar.skeleton returns the last 50 of its 60 values, the three given first
    path = fit.skeleton(57, burnin=0, start=[0.5, -0.4, 0.3])
    close(path[7:], ref["skeleton"], 1e-9)


# ------------------------------------------------------------------------ tvar
def test_tvar_with_an_outside_threshold_variable_matches_tsdyn():
    ref = R["tvar"]
    data = rd("ts3_closure_tvar.csv")[["y1", "y2"]].assign(z=ref["z"])
    fit = sp.tvar(data, ["y1", "y2"], lags=1, threshold_var="z", delay=1, trim=0.15)
    close(fit.threshold, ref["threshold"], 1e-13)
    close(fit.ssr, ref["ssr"])
    for regime, key in (("low", "Bdown"), ("high", "Bup")):
        ours = np.vstack([fit.coefs[regime][c] for c in ("y1", "y2")])
        close(ours, ref[key])


# ----------------------------------------------------------------------- tvecm
@pytest.mark.parametrize("terms", ["all", "ect"])
def test_tvecm_with_estimated_beta_is_tsdyn_at_its_grid_point_and_better(terms):
    """``TVECM(ngridBeta = 60, ngridTh = 400)`` picks the best point of an
    even grid. At that point the two sums of squares are equal; the search of
    ``sp.tvecm`` over a refined grid of beta and every observed threshold ends
    lower (by 0.8% with all coefficients varying)."""
    ref = R["tvecm"][terms]
    pair = NL[["tv_a", "tv_b"]].dropna().set_axis(["a", "b"], axis=1)
    kw = dict(criterion="ssr", regime_terms=terms, trim=0.1)
    at = sp.tvecm(pair, beta=ref["beta"], threshold=ref["th"], **kw)
    close(at.ssr, ref["ssr"])
    if terms == "all":
        close(at.coefs["low"].T, ref["coef"]["Bdown"])
        close(at.coefs["high"].T, ref["coef"]["Bup"])
    best = sp.tvecm(pair, **kw)
    assert best.beta_estimated
    assert best.ssr < ref["ssr"]


# ------------------------------------------------------------------------- acm
@pytest.mark.parametrize("family", ["poisson", "negbin"])
def test_acm_standard_errors_match_the_hessian_in_r(family):
    fit, ref = sp.acm(series("acm_nb"), family=family), R["acm"][family]
    close(fit.log_likelihood, ref["loglik"], 1e-12)
    close(fit.params, ref["par"], 1e-7)
    close(fit.std_errors, ref["se"], 1e-6)  # numDeriv::hessian: observed 8e-7


def test_acm_standard_errors_printed_by_nts_are_those_of_its_stopping_point():
    """``NTS::ACMx`` stops up to 1.6e-4 from the maximum (same likelihood to 1e-6) and
    prints seven digits; the gap in the standard errors has the size of the gap
    in the estimates."""
    printed, ref = np.array(R["acm"]["nts_poisson"]), R["acm"]["poisson"]
    gap = np.abs(printed / np.column_stack([ref["par"], ref["se"]]) - 1)
    assert 1e-5 < gap[:, 0].max() < 2e-4
    assert gap[:, 1].max() < 2e-4


# ------------------------------------------------------------------------- acd
@pytest.mark.parametrize("dist", ["exponential", "weibull"])
def test_acd_covariance_estimators_match_analytic_scores_in_r(dist):
    ref = R["acd"][dist]
    x = rd("ts1_dur.csv")["x"]
    for vce, key in (("oim", "se"), ("opg", "opg"), ("robust", "robust")):
        fit = sp.acd(x, dist=dist, presample="acdm", vce=vce)
        close(fit.std_errors, ref[key], 1e-6)
    close(fit.params, ref["par"], 1e-6)
    close(fit.log_likelihood, ref["loglik"], 1e-12)
    # ACDm's inverse Hessian, at its own stopping point
    close(ref["acdm_se"], ref["se"], 2e-3)


def test_acdm_robust_errors_are_not_the_sandwich():
    """``robustSE`` of ACDm 1.1.0 (exponential only) is half the sandwich
    ``H^-1 B H^-1`` formed from analytic scores at the same estimates."""
    ref = R["acd"]["exponential"]
    ratio = np.array(ref["acdm_robust"]) / np.array(ref["robust"])
    assert ratio.min() > 0.4 and ratio.max() < 0.65
    assert R["acd"]["weibull"]["acdm_robust"] in (None, {}, [])


def test_generalised_gamma_likelihood_is_acdm_s():
    """ACDm's ``kappa`` is our ``shape`` and its ``gamma`` our ``power``."""
    from statspai.timeseries.acd import _log_density, _psi_path

    ref, x = R["acd"]["gengamma"], rd("ts1_dur.csv")["x"].to_numpy()
    omega, alpha, beta, kappa, gam = ref["coef"]
    path = _psi_path(x, omega, np.array([alpha]), np.array([beta]), 1, x.mean())
    ll = _log_density(x / path, "gengamma", np.array([gam, kappa])) - np.log(path)
    close(ll.sum(), ref["loglik"], 1e-10)
    fit = sp.acd(x, dist="gengamma", presample="acdm")
    assert 0 <= fit.log_likelihood - ref["loglik"] < 1e-4


# ------------------------------------------------------------------------- ucm
@pytest.mark.parametrize(
    "key, kw",
    [
        ("rw_s4", {"y": "u", "model": "strend", "seasonal": 4}),
        ("ll_x", {"y": "walk", "model": "llevel", "exog": ["x"]}),
        ("drift", {"y": "u", "model": "rwdrift", "seasonal": 4}),
    ],
)
def test_ucm_dynamic_predictions_match_stata(key, kw):
    """``predict, xb dynamic() rmse()`` inside and after the sample."""
    fit = sp.ucm(data=rd("ts3_closure_ts.csv"), **kw)
    close(fit.log_likelihood, S[f"ucm.{key}.ll"])
    ahead = 0.25 * np.arange(1, 9) if "exog" in kw else None
    fc = fit.forecast(8, exog=ahead)
    rows = np.array([1, 2, 5, 8])
    close(
        fc["forecast"].to_numpy()[rows - 1], S[[f"ucm.{key}.f{j}" for j in rows]], 1e-7
    )
    close(fc["se"].to_numpy()[rows - 1], S[[f"ucm.{key}.s{j}" for j in rows]], 1e-7)
    inside, rows = fit.predict(dynamic=120), np.array([40, 121, 130, 160])
    close(
        inside["prediction"].to_numpy()[rows - 1],
        S[[f"ucm.{key}.d{j}" for j in rows]],
        1e-7,
    )
    close(
        inside["rmse"].to_numpy()[rows - 1], S[[f"ucm.{key}.e{j}" for j in rows]], 1e-7
    )
