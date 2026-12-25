"""Options of the nonlinear, state-space and cointegration models no other
comparison uses, against Stata 18: no constant, two orders, delayed and
exponential transitions, uncorrelated random coefficients, ``opg`` and robust
variances, deterministic terms, divisors of the residual covariance.

Reference: ``_fixtures/_generate_option_values_ts_Stata.do`` on
``nonlinear_ts_data.csv`` and ``option_gaps_st_ts.csv``. The nonlinear models
are written out in Stata (``nl``, ``nlsur``, ``mlexp`` with the scores given).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
_REF = pd.read_csv(HERE / "option_values_ts_Stata.csv", skipinitialspace=True)
REF = {k: g.set_index("coef")[["b", "se"]] for k, g in _REF.groupby("key")}
DATA = pd.read_csv(HERE / "nonlinear_ts_data.csv")
TS = pd.read_csv(HERE / "option_gaps_st_ts.csv")
TS["lag_sta"] = TS["sta"].shift()
PAIR = DATA[["sv_a", "sv_b"]].dropna()

#: nonlinear least squares: both searches stop where the sum of squares is flat
MAXIMUM = 1e-6


def series(name):
    return DATA[name].dropna().to_numpy(dtype=float)


def scalar(key):
    return float(REF[key].loc["scalar", "b"])


def close(a, b, rtol=MAXIMUM, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol
    )


def check(fit, key, names, rtol=MAXIMUM, atol=0.0, scale=1.0, ll=True):
    """``names``: our label for each coefficient of Stata."""
    ref = REF[key]
    rows = ref.loc[[f"{c}:_cons" if ":" not in c else c for c in names]]
    ours = list(names.values())
    close(fit.params[ours], rows["b"], rtol, atol)
    close(fit.std_errors[ours] * scale, rows["se"], rtol, atol)
    if ll:
        assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-9)


# -- smooth transitions --------------------------------------------------------


def test_star_without_a_constant_and_with_two_orders():
    tail = {"g": "gamma", "c": "c"}
    names = {"a1": "low:L1", "a2": "low:L2", "b1": "high:L1", "b2": "high:L2"}
    fit = sp.star(series("star"), order=2, delay=2, constant=False)
    check(fit, "star_nocons", {**names, **tail}, ll=False)
    assert fit.ssr == pytest.approx(scalar("star_nocons_rss"), rel=1e-10)
    names = {"a0": "low:_cons", "a1": "low:L1", "a2": "low:L2"}
    names.update({"b0": "high:_cons", "b1": "high:L1"}, **tail)
    fit = sp.star(series("star"), order=2, order_high=1, delay=2)
    check(fit, "star_high", names, ll=False)
    assert fit.ssr == pytest.approx(scalar("star_high_rss"), rel=1e-10)


@pytest.mark.parametrize("terms", [1, 2, 3])
def test_star_test_terms_and_delay(terms):
    res = sp.star_test(series("star"), order=2, delay=2, terms=terms)
    assert res.statistic == pytest.approx(scalar(f"star_test_{terms}"), rel=1e-9)
    assert res.df[0] == 2 * terms


def _stvar_names(first, lags, constant):
    out = {}
    for eq, letters in (("sv_a", first[:2]), ("sv_b", first[2:])):
        for regime, (letter, start) in zip(("low", "high"), letters):
            if constant:
                out[f"{letter}{start}"] = f"{eq}:{regime}:_cons"
            j = start + 1
            for lag in range(1, lags + 1):
                for v in ("sv_a", "sv_b"):
                    out[f"{letter}{j}"] = f"{eq}:{regime}:L{lag}.{v}"
                    j += 1
    return {**out, "g": "gamma", "c": "c"}


@pytest.mark.parametrize("vce", ["oim", "robust"])
@pytest.mark.parametrize("trend", ["c", "n"])
def test_logistic_stvar(trend, vce):
    fit = sp.stvar(PAIR, lags=1, threshold_var="sv_b", trend=trend, vce=vce)
    names = _stvar_names(
        [("a", 0), ("a", 3), ("b", 0), ("b", 3)], 1, constant=trend == "c"
    )
    check(fit, f"stvar_log_{trend}_{vce}", names)


def test_exponential_stvar_with_two_lags_and_delay_two():
    fit = sp.stvar(PAIR, lags=2, delay=2, threshold_var="sv_b", model="exponential")
    # the regime of the exponential transition at its centre is Stata's a / b
    names = _stvar_names([("a", 0), ("d", 0), ("b", 0), ("f", 0)], 2, constant=True)
    check(fit, "stvar_exp", names)


# -- random coefficients -------------------------------------------------------

RCAR = {"b0": "_cons", "b1": "L1.ar", "b2": "L2.ar", "s2": "sigma2"}
RCAR.update({"w11": "omega[1,1]", "w22": "omega[2,2]"})


@pytest.mark.parametrize("vce", ["oim", "opg", "robust"])
def test_uncorrelated_random_coefficients(vce):
    # Stata multiplies the sandwich by N / (N - 1)
    def scale(fit):
        return np.sqrt(fit.n_obs / (fit.n_obs - 1)) if vce == "robust" else 1.0

    fit = sp.rcar(series("rca"), 2, covariance="diagonal", vce=vce)
    check(fit, f"rcar_diag_{vce}", RCAR, scale=scale(fit))
    y = series("charma")
    fit = sp.charma(y, order=2, covariance="diagonal", constant=False, vce=vce)
    names = {k: RCAR[k] for k in ("s2", "w11", "w22")}
    check(fit, f"charma_diag_{vce}", names, scale=scale(fit))


def test_one_random_coefficient_without_a_constant():
    fit = sp.rcar(series("rca"), 2, random_lags=1, constant=False)
    check(fit, "rcar_one", {k: RCAR[k] for k in ("b1", "b2", "s2", "w11")})


# -- price changes -------------------------------------------------------------


@pytest.mark.parametrize("vce", ["oim", "robust"])
def test_price_change_parts_have_their_own_regressors(vce):
    df = DATA[["tick", "tick_x"]].dropna()
    df = df.assign(price=df["tick"] * 0.25)
    fit = sp.price_change_model(
        "price",
        data=df,
        tick=0.25,
        direction=["L1.D", "tick_x"],
        size=["tick_x"],
        size_down=["L1.S"],
        vce=vce,
    )
    n = int(((df["tick"] != 0) & df["tick"].shift().notna()).sum())
    names = {"U:L.D": "direction:L1.D", "U:tick_x": "direction:tick_x"}
    names["U:_cons"] = "direction:_cons"
    scale = np.sqrt(n / (n - 1)) if vce == "robust" else 1.0
    check(fit, f"pc_direction_{vce}", names, scale=scale, ll=False)
    if vce == "oim":
        for part, x in (("up", "tick_x"), ("down", "L1.S")):
            names = {"b0": f"size_{part}:_cons", "b1": f"size_{part}:{x}"}
            check(fit, f"pc_size_{part}", names, ll=False)


# -- unobserved components -----------------------------------------------------


def test_ucm_opg_is_that_of_the_equivalent_arima():
    """``ucm`` has no ``vce(opg)`` in Stata. The local level model is an
    ARIMA(0,1,1) of the differences: the outer product of the scores moves from
    one set of parameters to the other by the chain rule."""
    fit = sp.ucm("lev", model="llevel", data=TS, vce="opg")
    ref = REF["arima_opg"]
    theta, sigma = ref.loc["ARMA:L.ma", "b"], ref.loc["sigma:_cons", "b"]
    noise, level = -theta * sigma**2, (1 + theta) ** 2 * sigma**2
    close(fit.params, [noise, level])
    # Stata's ucm counts the constant of the first, diffuse, observation
    constant = 0.5 * np.log(2 * np.pi)
    assert fit.log_likelihood + constant == pytest.approx(ref.loc["ll", "b"], rel=1e-9)
    # columns: theta, sigma
    jac = np.array(
        [[-(sigma**2), -2 * theta * sigma], [2 * (1 + theta) * sigma**2, 0.0]]
    )
    jac[1, 1] = 2 * (1 + theta) ** 2 * sigma
    back = np.linalg.solve(jac, np.linalg.solve(jac, np.asarray(fit.vcov)).T)
    close(np.sqrt(np.diag(back)), ref.loc[["ARMA:L.ma", "sigma:_cons"], "se"])


# -- Markov switching ----------------------------------------------------------


MSW = {
    "msw_dr": dict(),
    "msw_dr_var": dict(switch_variance=True),
    "msw_dr_nocons": dict(switch=["lag_sta"], constant=False),
    "msw_ar": dict(model="ar", ar=1),
    "msw_ar_sw": dict(model="ar", ar=1, switch_ar=True),
    "msw_ar_var": dict(model="ar", ar=1, switch_variance=True),
}


@pytest.mark.parametrize("key", sorted(MSW))
def test_markov_switching_options(key):
    data = TS.dropna(subset=["lag_sta"]) if key == "msw_dr_nocons" else TS
    fit = sp.mswitch("sta", data=data, starts=10, seed=1, **MSW[key])
    ref = REF[key]
    assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-9)
    names = {
        "state1:const": "State1:_cons",
        "state2:const": "State2:_cons",
        "state1:lag_sta": "State1:L.sta",
        "state2:lag_sta": "State2:L.sta",
        "state1:ar.L1": "State1:L.ar",
        "state2:ar.L1": "State2:L.ar",
        "ar.L1": "sta:L.ar",
        "lnsigma": "lnsigma:_cons",
        "lnsigma1": "lnsigma1:_cons",
        "lnsigma2": "lnsigma2:_cons",
        "q11": "p11:_cons",
        "q21": "p21:_cons",
    }
    rows = ref.loc[[names[k] for k in fit.std_errors.index]]
    # Stata's search stops about 1e-5 standard errors from the maximum: shown by
    # Newton steps on exact derivatives in test_mswitch_parity.py
    # (test_gap_to_stata_is_its_stopping_point_and_its_derivatives)
    gap = np.abs(fit.theta - rows["b"].to_numpy()) / rows["se"].to_numpy()
    assert gap.max() < 5e-5
    close(fit.std_errors, rows["se"], 5e-5)


@pytest.mark.parametrize("key", ["msw_dr_var", "msw_ar_sw", "msw_ar_var"])
def test_lr_statistic_of_the_number_of_states(key):
    """Twice the gap to the linear model with the same regressors."""
    kw = MSW[key]
    res = sp.mswitch_lrtest("sta", data=TS, reps=1, starts=10, seed=1, **kw)
    y = TS["sta"].to_numpy()
    x = np.ones((len(y), 1))
    if kw.get("ar"):
        x, y = np.column_stack([np.ones(len(y) - 1), y[:-1]]), y[1:]
    s2 = np.mean((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2)
    null = -0.5 * len(y) * (np.log(2 * np.pi * s2) + 1)
    assert res.loglik_null == pytest.approx(null, rel=1e-10)
    gap = 2 * (REF[key].loc["ll", "b"] - null)
    assert res.statistic == pytest.approx(gap, rel=1e-6)


# -- cointegration -------------------------------------------------------------


@pytest.mark.parametrize("trend, term", [("rc", "_cons"), ("rt", "_trend")])
def test_vec_restriction_on_the_restricted_deterministic_term(trend, term):
    fit = sp.vec(
        TS,
        ["y1", "y2", "y3"],
        lags=1,
        trend=trend,
        beta_constraints=["[_ce1]y1 = 1", f"[_ce1]{term} = 0"],
    )
    ref = REF[f"vec_{trend}"]
    rows = ref.drop(index="ll")
    close(fit.params[rows.index], rows["b"], 1e-6, atol=1e-9)
    close(fit.std_errors[rows.index], rows["se"])
    assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-9)
    assert fit.restriction_test["statistic"] == pytest.approx(
        scalar(f"vec_{trend}_lr"), rel=1e-6
    )


@pytest.mark.parametrize("trend, stata", [("n", "none"), ("ct", "trend")])
def test_johansen_lrtest_trends(trend, stata):
    beta = np.array([[1, 0], [0, 1], [0, 0]])
    res = sp.johansen_lrtest(
        TS, ["y1", "y2", "y3"], rank=1, lags=1, trend=trend, beta=beta
    )
    assert res.statistic == pytest.approx(scalar(f"lrt_{stata}_lr"), rel=1e-6)


# -- distributed lags and vector autoregressions -------------------------------


def test_ardl_without_a_constant_and_on_a_window():
    names = {"y1_L1": "L.y1", "y1_L2": "L2.y1", "y2_L1": "L.y2", "y2_L2": "L2.y2"}
    kw = dict(lags=2, x_lags=2)
    fit = sp.ardl(TS, "y1", "y2", trend="n", **kw)
    rows = REF["ardl_n"].loc[list(names.values())]
    close(fit.params[list(names)], rows["b"], 1e-9)
    close(fit.std_errors[list(names)], rows["se"], 1e-9)
    names.update({"_trend": "t", "Intercept": "_cons"})
    fit = sp.ardl(TS, "y1", "y2", trend="ct", sample=(20, 150), time="t", **kw)
    rows = REF["ardl_window"].loc[list(names.values())]
    # Stata counts t from the start of the data
    ours, se = fit.params[list(names)], fit.std_errors[list(names)]
    close(ours[:5], rows["b"][:5], 1e-9)
    close(se[:5], rows["se"][:5], 1e-9)


@pytest.mark.parametrize(
    "names, key", [(("stata", "ml"), "ml"), (("r", "unbiased"), "small")]
)
def test_divisor_of_the_residual_covariance(names, key):
    fit = sp.var(TS, ["y1", "y2"], lags=2)
    path = REF[f"irf_{key}"]["b"]
    assert len(path) == 7
    for name in names:
        res = sp.granger_causality(
            data=TS, caused="y1", causing="y2", lags=2, se_df=name
        )
        assert res["chi2"] == pytest.approx(scalar(f"granger_{key}"), rel=1e-9)
    label = "ml" if key == "ml" else "unbiased"
    res = sp.irf(fit, periods=6, impulse="y1", response="y2", sigma_df=label)
    close(res["irf"]["y1 -> y2"], path, 1e-7)


@pytest.mark.parametrize("lags", [1, 2])
def test_hegy_without_deterministic_terms(lags):
    res = sp.hegy_test(TS["lev"].to_numpy(), 4, trend="n", lags=lags, n_sim=200)
    want = [scalar(f"hegy_n_{lags}_{c}") for c in ("t1", "t2", "F34", "F234", "F1234")]
    close(res.table["statistic"], want, 1e-8)
