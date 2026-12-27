"""Options of the univariate time-series functions that no comparison had used,
against R (``_fixtures/_generate_opt27_ts_univariate.R``: stats, forecast,
tseries, urca, fracdiff, astsa, NTS, ltsa, glarma and sandwich, run as black
boxes) on ``opt27_ts_data.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_univariate.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


# -- arima ------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["css_ml", "innovations_mle", "statespace"])
@pytest.mark.parametrize(
    "key, y, order",
    [("ar2", "w", (2, 0, 0)), ("arma11", "w", (1, 0, 1)), ("ma2", "y3", (0, 0, 2))],
)
def test_arima_method_reaches_the_maximum_of_r(method, key, y, order):
    ref = R["ml"][key]
    fit = sp.arima(y, order=order, data=D, method=method)
    ours = fit.params.drop("sigma2")
    ours = np.r_[ours.drop("const"), ours["const"]]
    # arima() of R stops up to 3e-6 of a coefficient short; Newton steps on its
    # own likelihood end where ours does
    close(ours, ref["top"], 1e-7 if method != "statespace" else 1e-6)
    close(fit.log_likelihood, ref["top_ll"], 1e-12)
    close(ours, ref["b"], 1e-5)
    assert fit.log_likelihood >= ref["ll"] - 1e-10


@pytest.mark.parametrize(
    "key, bounds",
    [
        ("D0", dict(max_D=0, max_P=1, max_Q=1)),
        ("d0", dict(max_d=0, max_P=1, max_Q=1)),
        ("P0", dict(max_P=0, max_Q=1)),
        ("Q0", dict(max_P=2, max_Q=0)),
    ],
)
def test_bounds_of_the_order_search_match_auto_arima(key, bounds):
    fit = sp.arima(
        "q", data=D, auto=True, stepwise=False, period=4, max_p=2, max_q=2, **bounds
    )
    assert list(fit.order) + list(fit.seasonal_order[:3]) == R["auto"][key]["order"]
    has = bool({"drift", "const"} & set(fit.params.index))
    assert has == R["auto"][key]["drift"]


# -- spectra --------------------------------------------------------------------------
def test_cross_spectrum_in_cycles_per_year():
    ref, spec = R["cross"], np.array(R["cross"]["spec"])
    fit = sp.cross_spectrum(
        D, "y1", "y2", spans=(3, 5), taper=0.1, detrend="linear", frequency=12.0
    )
    tab = fit.table
    close(tab["freq"], ref["freq"])
    close(tab["spec_x"], spec[:, 0])
    close(tab["spec_y"], spec[:, 1])
    close(tab["coherence"], ref["coh"])
    close(tab["phase"], ref["phase"], atol=1e-12)
    close([fit.bandwidth, fit.df], [ref["bw"], ref["df"]])


def test_lagged_regression_on_leads_matches_lagreg():
    """``LagReg(inverse = TRUE)``. Its equation has the leads only, ours also
    lag 0, which stays below the threshold here."""
    ref, betas = R["lagreg"], np.array(R["lagreg"]["betas"])
    kw = dict(ends="astsa", spans=(3, 3), n_terms=20, threshold=0.15)
    fit = sp.lagged_regression(D["y2"], D["x2"], lags="future", **kw)
    assert list(fit.coefficients.index) == betas[:, 0].tolist()
    close(fit.coefficients, betas[:, 1], atol=1e-12)
    keep = betas[(betas[:, 0] <= 0) & (np.abs(betas[:, 1]) > 0.15), 0]
    assert fit.used == keep.astype(int).tolist() and max(fit.used) < 0
    theirs = np.array(ref["fit"])[:, 1]
    assert fit.fitted.notna().sum() == theirs.size
    close(fit.fitted.dropna(), theirs, atol=1e-11)
    # all lags: the two one-sided sets together
    past = sp.lagged_regression(D["y2"], D["x2"], lags="past", **kw)
    every = sp.lagged_regression(D["y2"], D["x2"], lags="both", **kw)
    assert every.used == fit.used + past.used
    close(every.coefficients, fit.coefficients, 1e-14)
    x, y = D["x2"].to_numpy(), D["y2"].to_numpy()
    at = np.flatnonzero(every.fitted.notna())
    b = every.coefficients[every.used].to_numpy()
    line = (
        y.mean()
        - b.sum() * x.mean()
        + sum(w * x[at - s] for s, w in zip(every.used, b))
    )
    close(every.fitted.iloc[at], line, atol=1e-12)


@pytest.mark.parametrize(
    "key, kw",
    [
        ("none", dict(detrend="none")),
        ("mean", dict(detrend="mean")),
        ("linear", dict(detrend="linear")),
        ("taper", dict(taper=0.2)),
    ],
)
def test_frequency_response_after_detrending_and_tapering(key, kw):
    """Composed in R from the coherency and the phase of ``spec.pgram``."""
    ref = R["gain"][key]
    fit = sp.lagged_regression(D["y2"], D["x2"], spans=(5, 3), n_terms=20, **kw)
    gain = fit.model_info["gain"].to_numpy()[1:11]
    theirs = np.array(ref["mod"]) * np.exp(-1j * np.array(ref["arg"]))
    close(gain.real, theirs.real, atol=1e-12)
    close(gain.imag, theirs.imag, atol=1e-12)


def test_extract_signal_frequency_is_a_change_of_unit():
    one = sp.extract_signal(D["q"], (0, 0.1), n_terms=20)
    year = sp.extract_signal(D["q"], (0, 1.2), n_terms=20, frequency=12.0)
    close(year.weights, one.weights, 1e-12, 1e-15)
    close(year.signal.dropna(), one.signal.dropna(), 1e-12)


# -- decomposition -----------------------------------------------------------------------
@pytest.mark.parametrize("iterate", [1, 2, 4])
def test_passes_over_two_seasonal_periods_match_mstl(iterate):
    ref = np.array(R["mstl"][f"i{iterate}"])
    fit = sp.stl(np.array(R["mstl"]["x"]), [4, 10], seasonal=[9, 13], iterate=iterate)
    close(fit.trend, ref[:, 0])
    for j, period in enumerate((4, 10)):
        close(fit.seasonal_components[period], ref[:, 1 + j], atol=1e-9)


# -- memory ---------------------------------------------------------------------------------
def test_smoothed_gph_with_the_two_counts_given_matches_fdsperio():
    d, se, _ = R["sperio"]
    fit = sp.smoothed_gph(D["y3"], m=18, lag=11)
    assert (fit.m, fit.lag) == (18, 11)
    close(fit.d, d)
    rule = sp.smoothed_gph(
        D["y3"],
        bandwidth=np.log(18.5) / np.log(240),
        beta=np.log(11.5) / np.log(240),
    )
    close([rule.d, rule.se_asymptotic], [fit.d, fit.se_asymptotic], 1e-13)
    # fdSperio: 0.0238508803, ours 0.0238508961
    close(fit.se_asymptotic, se, 1e-6)


def test_arma_series_from_given_shocks_match_dlsimulate():
    ref = R["arma_sim"]
    x = sp.arfima_simulate(50, 0.0, ar=[0.5, 0.2], ma=0.4, innovations=ref["e"])
    close(x, ref["x"], atol=1e-12)


# -- unit roots ---------------------------------------------------------------------------------
@pytest.mark.parametrize("lags", ["auto", "aic"])
@pytest.mark.parametrize("key, y, trend", [("level", "w", "c"), ("trend", "w", "ct")])
def test_default_kpss_lags_are_those_of_tseries_and_urca(lags, key, y, trend):
    fit = sp.unitroot(D, y, test="kpss", trend=trend, lags=lags)
    for program in ("kpss", "kpss_urca"):
        assert fit.lags == R[program][key]["lag"]
        close(fit.statistic, R[program][key]["stat"])


@pytest.mark.parametrize("ic", ["aic", "bic"])
def test_zivot_andrews_lags_chosen_again_at_every_break(ic):
    """Composed in R from ``lm`` and ``AIC`` / ``BIC``: no package has it."""
    ref = np.array(R["za_break"][ic])
    fit = sp.zivot_andrews(
        D,
        "q",
        model="both",
        lags=ic,
        max_lags=4,
        lag_selection="break",
        trim=0.05,
        time="t",
    )
    at = R["za_break"]["breaks"]
    close(fit.path.loc[at], ref[:, 1])
    assert (fit.lags_path.loc[at].to_numpy() == ref[:, 0]).all()
    assert fit.break_label == str(fit.break_index) or fit.break_label == fit.break_index


# -- forecast comparison ----------------------------------------------------------------------------
@pytest.mark.parametrize("h", [1, 3])
def test_dm_test_of_a_given_loss_differential(h):
    ref, e1, e2 = R["dm"], D["y1"], 0.8 * D["y2"]
    for var in ("acf", "bartlett"):
        out = sp.dm_test(loss_diff=e1.abs() - e2.abs(), h=h, varestimator=var)
        close([out["statistic"], out["pvalue"]], ref[f"h{h}{var}"])
    # a one-sided loss: the mean over its Newey-West standard error, composed in
    # R from lm(), NeweyWest() and coeftest()
    loss = np.maximum(e1, 0) - np.maximum(e2, 0)
    out = sp.dm_test(loss_diff=loss, h=h, varestimator="bartlett", harvey=False)
    mean, _, t = ref[f"linex{h}"]
    close([out["mean_loss_diff"], out["statistic"]], [mean, t])


def _pena_rodriguez(x, m, df):
    """What ``NTS::PRnd`` prints for ``p + q = df``: the root of the gamma
    approximation, and the statistic with the two departures of its version
    1.1.3 (see test_dec20_ts2_parity.py)."""
    n, xc = x.size, x - x.mean()
    k = np.arange(1, m + 1)
    r = np.array([xc[j:] @ xc[: n - j] for j in k]) / (xc @ xc) * (n + 2) / (n - k)
    corr = np.eye(m + 1)
    for j in k:
        corr += r[j - 1] * (np.eye(m + 1, k=j) + np.eye(m + 1, k=-j))
    d = -n / (m + 1) * np.linalg.slogdet(corr)[1]
    c = 2 * m * (2 * m + 1) - 12 * (m + 1) * df
    a, b = 3 * (m + 1) * (m - 2 * df) ** 2 / (2 * c), 3 * (m + 1) * (m - 2 * df) / c
    lam = 1 / (
        1
        - 2
        * (m / 2 - df)
        * (m * m / (4 * (m + 1)) - df)
        / (3 * (m * (2 * m + 1) / (6 * (m + 1)) - df) ** 2)
    )
    centre = (a / b) ** (1 / lam) * (1 - (lam - 1) / (2 * a * lam**2))
    stat = (a / b) ** (-1 / lam) * lam / np.sqrt(a) * (d ** (1 / lam) - centre)
    return lam, stat, a, b


@pytest.mark.parametrize("df", [0, 2, 3])
def test_prnd_gamma_law_of_the_residuals_of_an_arma_model(df):
    x = D["y3"].to_numpy()
    lam, stat, a, b = _pena_rodriguez(x, 12, df)
    close([lam, stat], R["prnd"][f"df{df}"][:2])
    fit = sp.prnd_test(x, lags=12, model_df=df)
    close([fit.shape, fit.rate], [a, b])


# -- counts -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key, kw", [("poi_ma", dict(ma=2)), ("poi_ar", dict(ar=1))])
def test_glarma_with_an_offset_matches_glarma(key, kw):
    ref = R["glarma"][key]
    data = pd.read_csv(FIX / "nonlinear_ts_data.csv").iloc[:400]
    data = data.assign(off=R["glarma"]["offset"])
    fit = sp.glarma("gl_y", ["gl_x"], data=data, offset="off", **kw)
    close(fit.params, ref["delta"])
    close(fit.std_errors, ref["se"], 1e-8)
    close(fit.log_likelihood, ref["ll"])


@pytest.mark.parametrize("tol", [1e-7, 1e-3, 5e-2])
def test_long_run_variance_drops_the_kernel_weights_below_tol(tol):
    ref = R["lrvar"][{1e-7: "1e-07", 1e-3: "0.001", 5e-2: "0.05"}[tol]]
    fit = sp.lrvar(D[["y1", "y2"]], kernel="qs", bandwidth=4.3, tol=tol)
    close(fit.lrvar, ref)


# -- the same number by another name --------------------------------------------------------------------
@pytest.mark.parametrize("method", ["naive", "snaive", "drift", "mean", "arima"])
def test_bagged_forecast_is_the_mean_of_the_forecasts_of_its_samples(method):
    """The samples are those of ``sp.bootstrap_series``; each forecast is
    compared with R in test_forecasting_r_parity.py."""
    y, kw = D["q"].iloc[:80], dict(period=4, seed=5, block_size=6, boxcox=0.5)
    more = dict(order=(1, 1, 0)) if method == "arima" else {}
    bag = sp.bagged_forecast(y, method, horizon=6, n_boot=4, **kw, **more)
    samples = sp.bootstrap_series(y, 4, **kw)
    each = []
    for c in samples:
        if method == "arima":
            fit = sp.arima(samples[c].to_numpy(), order=(1, 1, 0))
        else:
            fit = sp.simple_forecast(samples[c], method, period=4)
        each.append(np.asarray(fit.forecast(6)["forecast"]))
    close(bag.forecast["forecast"], np.mean(each, axis=0), 1e-10)


def test_beveridge_nelson_arma_reads_an_order_as_a_pair():
    one = sp.beveridge_nelson("q", data=D, order=2, arma=True)
    pair = sp.beveridge_nelson("q", data=D, order=(2, 0))
    close(one.cycle.dropna(), pair.cycle.dropna(), 1e-12)


def test_tidy_corrgram_has_the_same_numbers():
    kw = dict(lags=6, boxpierce=True, se=True)
    one, tidy = sp.corrgram(D, "q", **kw), sp.corrgram(D, "q", tidy=True, **kw)
    names = {
        "ac": "AC",
        "pac": "PAC",
        "statistic": "Q",
        "p_value": "Prob>Q",
        "p_value_bp": "Prob>BP",
        "std_error_ac": "se_AC",
        "std_error_pac": "se_PAC",
    }
    for new, old in names.items():
        assert (tidy[new].to_numpy() == one[old].to_numpy()).all()


def test_a_column_and_its_values_give_the_same_result():
    for fn in (sp.ar_yw, sp.eacf, sp.cumulative_periodogram_test):
        a, b = fn(D, "q").__dict__, fn(D["q"].to_numpy()).__dict__
        for k, v in a.items():
            if isinstance(v, (float, np.ndarray)) and np.asarray(v).dtype == float:
                close(v, b[k], 1e-13)
    kw = dict(lambdas=[0.0, 0.5, 1.0], order_max=4)
    close(
        sp.boxcox_ar(D, "q", **kw).loglik,
        sp.boxcox_ar(D["q"].to_numpy(), **kw).loglik,
        1e-13,
    )


def test_ets_iteration_limit():
    y, kw = D["q"].iloc[:100], dict(period=4, damped=False)
    fit = sp.ets(y, "AAA", **kw)
    for limit in (500, 20000):
        other = sp.ets(y, "AAA", maxiter=limit, **kw)
        close(other.log_likelihood, fit.log_likelihood, 1e-11)
