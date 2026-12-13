"""sp.arima fixes from the December 2026 book problem reports.

Series from the books are in
``tests/reference_parity/_fixtures/book_dec05_arima_series.json``; the
reference numbers come from Stata 18 (``arima``) and R 4 (``stats``), with
the command next to each one.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility
from statspai.timeseries import _arima_helpers as H

_FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
SERIES = json.loads((_FIX / "book_dec05_arima_series.json").read_text(encoding="utf-8"))


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# --- Brooks 1 / 6: ARMA(5,4) on the UK house-price returns ------------------


def test_brooks_arma54_reaches_a_higher_maximum_than_stata_and_nests_arma43():
    y = np.asarray(SERIES["dhp"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        big = sp.arima(y, order=(5, 0, 4))
    # no statsmodels start-value noise (Brooks 6)
    assert not [w for w in rec if "starting" in str(w.message)]
    small = _quiet(sp.arima, y, order=(4, 0, 3))
    # ARMA(5,4) nests ARMA(4,3) (a common factor of the two polynomials):
    # its maximum cannot be lower
    assert big.log_likelihood >= small.log_likelihood - 1e-6
    # Stata 18: arima dhp, arima(5,0,4) -> e(ll) = -447.0531020753, a lower
    # local maximum; Stata's own likelihood at our estimates,
    # arima dhp, arima(5,0,4) from(b, copy) iterate(0), is -433.5574198971
    assert big.log_likelihood > -447.0531020753 + 10.0
    assert big.log_likelihood >= -433.5574198971 - 1e-4  # flat boundary ridge


def test_no_start_value_warning_from_statsmodels_on_arma43():
    y = np.asarray(SERIES["dhp"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sp.arima(y, order=(4, 0, 3))
    cats = {type(w.message).__name__ for w in rec}
    assert "EstimationWarning" not in cats


# --- Tsay B1 / Bekes-Kezdi B2: large-scale regressors -----------------------


def _trend_series():
    rng = np.random.default_rng(5008)
    n = 6000
    e = rng.normal(0, 0.009, n + 50)
    u = np.zeros(n + 50)
    for t in range(2, n + 50):
        u[t] = 0.07 * u[t - 1] - 0.04 * u[t - 2] + e[t]
    tdx = np.arange(1, n + 1, dtype=float)
    return np.round(4e-4 - 1.5e-8 * tdx + u[50:], 10), tdx


def _gls_beta(y, X, phi):
    """Exact GLS coefficients of a regression with stationary AR(2)
    errors: the maximum-likelihood regression coefficients given phi."""
    from statsmodels.tsa.arima_process import arma_acovf

    g = arma_acovf(np.r_[1.0, -phi], [1.0], nobs=3)
    G = np.array([[g[0], g[1]], [g[1], g[0]]])
    L = np.linalg.cholesky(np.linalg.inv(G))

    def whiten(v):
        out = np.empty_like(v)
        out[:2] = L.T @ v[:2]
        out[2:] = v[2:] - phi[0] * v[1:-1] - phi[1] * v[:-2]
        return out

    Xs = np.column_stack([whiten(X[:, j]) for j in range(X.shape[1])])
    return np.linalg.lstsq(Xs, whiten(y), rcond=None)[0]


def test_trend_regressor_coefficient_is_the_gls_solution():
    y, tdx = _trend_series()
    r = sp.arima(y, order=(2, 0, 0), exog=pd.DataFrame({"tdx": tdx}), vce="oim")
    phi = r.params[["ar.L1", "ar.L2"]].to_numpy()
    beta = _gls_beta(y, np.column_stack([np.ones_like(tdx), tdx]), phi)
    # first-order condition of the regression part at the maximum; releases
    # through 1.47.0 stopped 1e-3 (relative) away on the trend
    assert r.params["tdx"] == pytest.approx(beta[1], rel=1e-4)
    assert r.params["const"] == pytest.approx(beta[0], rel=1e-4)
    # Stata 18: arima y tdx, ar(1 2) vce(oim) -> e(ll) = 19785.3415889827,
    # tdx -3.31278927e-08 (se 6.8906469e-08); Stata stops slightly short
    assert r.log_likelihood >= 19785.3415889827 - 1e-9
    assert r.params["tdx"] == pytest.approx(-3.31278927e-08, rel=2e-3)
    assert r.se["tdx"] == pytest.approx(6.8906469e-08, rel=1e-3)  # numerical Hessian


def test_estimates_do_not_depend_on_the_unit_of_the_regressor():
    y, tdx = _trend_series()
    a = sp.arima(y, order=(2, 0, 0), exog=pd.DataFrame({"tdx": tdx}))
    b = sp.arima(y, order=(2, 0, 0), exog=pd.DataFrame({"tdx": tdx / 1000.0}))
    assert b.log_likelihood == pytest.approx(a.log_likelihood, abs=1e-8)
    assert b.params["tdx"] / 1000.0 == pytest.approx(a.params["tdx"], rel=1e-5)
    assert b.se["tdx"] / 1000.0 == pytest.approx(a.se["tdx"], rel=1e-4)


def test_bekes_monthly_dummies_and_trend_match_stata_likelihood():
    p = np.asarray(SERIES["bk_p"])
    t = np.arange(1, p.size + 1, dtype=float)
    month = (t - 1) % 12 + 1
    X = np.column_stack([(month == k).astype(float) for k in range(2, 13)] + [t])
    r = _quiet(sp.arima, p, order=(2, 0, 0), exog=X, trend="c")
    # Stata 18: arima p mo2-mo12 t, ar(1 2) -> e(ll) = -257.4738316910
    # (1.47.0: -257.4738317182). Changing the data by 1e-15 moves ours by up
    # to 1.2e-8, which is also the gap on Windows; 2e-8 still refuses 1.47.0.
    assert r.log_likelihood == pytest.approx(-257.4738316910, abs=2e-8)
    # Stata e(b): t .597261928, ar L1 1.933117342. Next to the near-unit AR
    # root the trend sits on a flat ridge: with the likelihood equal to 1e-8,
    # t lands 4e-6 (macOS) or 1.6e-5 (Linux BLAS) off Stata, 3e-5 of its SE
    # (0.337), so it is pinned to 1e-4 of an SE.
    assert r.params["x12"] == pytest.approx(0.597261928, abs=1e-4 * r.se["x12"])
    assert r.params["ar.L1"] == pytest.approx(1.933117342, rel=1e-5)


# --- Tsay B3 / Brooks 6: convergence warnings -------------------------------


def test_failed_line_search_at_the_maximum_is_not_a_convergence_warning():
    a = np.asarray(SERIES["adjcp679"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sp.arima(a, order=(3, 0, 0), trend="n")
    assert not [w for w in rec if issubclass(w.category, ConvergenceWarning)]


def test_stationary_point_check_tells_a_slope_from_a_maximum():
    def f(x):
        return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 2.0) ** 2)

    assert H.near_stationary_point(f, np.array([1.0, -2.0]))
    assert not H.near_stationary_point(f, np.array([1.01, -2.0]))
    # an infeasible point (penalty value) is never a converged one
    assert not H.near_stationary_point(lambda x: 1.0e10, np.array([0.0]))


# --- Ruppert-Matteson B2 / Tsay B2: the estimation sample -------------------


def test_n_used_is_the_differenced_sample_and_bic_uses_it():
    y = np.asarray(SERIES["koeps"])
    r = sp.arima(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 4), vce="oim")
    assert r.n == 107
    # Stata 18: arima koeps, arima(0,1,1) sarima(0,1,1,4) noconstant
    # vce(oim); estat ic -> N 102, AIC -202.5033318605, BIC -194.6284134206
    assert r.n_used == 102
    assert r.model_info["n_used"] == 102
    assert r.aic == pytest.approx(-202.5033318605, abs=1e-6)
    assert r.bic == pytest.approx(-194.6284134206, abs=1e-6)
    assert "102 after differencing" in r.summary()
    assert r.to_dict()["n_used"] == 102


def test_n_used_equals_n_without_differencing():
    r = _quiet(sp.arima, np.asarray(SERIES["dhp"]), order=(1, 0, 0))
    assert r.n_used == r.n == 326
    assert "after differencing" not in r.summary()


# --- Tsay C1: subset ARMA ---------------------------------------------------


def _subset_series():
    rng = np.random.default_rng(20261205)
    n = 300
    e = rng.standard_normal(n + 60)
    y = np.zeros(n + 60)
    for t in range(10, n + 60):
        y[t] = (
            0.4 * y[t - 1]
            + 0.25 * y[t - 3]
            + e[t]
            + 0.3 * e[t - 1]
            - 0.2 * e[t - 3]
            + 0.25 * e[t - 9]
        )
    return np.round(y[60:] + 2.0, 6)


def test_subset_ar_matches_stata():
    y = _subset_series()
    r = sp.arima(y, order=([1, 3], 0, 0), trend="c")
    # Stata 18: arima y, ar(1 3) -> e(ll) = -432.3518761628,
    # _cons 1.8299422719, L.ar .5590936854, L3.ar .0139228658,
    # OPG se .13706026 .04667867 .0523126
    assert r.log_likelihood == pytest.approx(-432.3518761628, abs=1e-6)
    assert list(r.params.index) == ["const", "ar.L1", "ar.L3", "sigma2"]
    np.testing.assert_allclose(
        r.params[["const", "ar.L1", "ar.L3"]],
        [1.8299422719, 0.5590936854, 0.0139228658],
        atol=5e-5,  # Stata's stopping rule on a flat likelihood
    )
    np.testing.assert_allclose(
        r.se[["const", "ar.L1", "ar.L3"]],
        [0.13706026, 0.04667867, 0.0523126],
        rtol=1e-3,
    )
    assert r.order == ((1, 3), 0, 0)
    assert r.n_arma_params == 2


def test_subset_arma_with_ma_lags_matches_stata():
    y = _subset_series()
    r = sp.arima(y, order=([1, 3], 0, [1, 3, 9]), trend="c")
    # Stata 18: arima y, ar(1 3) ma(1 3 9) -> e(ll) = -425.8958435889;
    # e(b) 1.8246823887 .3893024651 .1022483309 .2447262286 -.0852103671
    # .1706285951; OPG var(_cons) .02221385, var(L9.ma) .00419278
    assert r.log_likelihood >= -425.8958435889 - 1e-9
    assert r.log_likelihood == pytest.approx(-425.8958435889, abs=1e-6)
    np.testing.assert_allclose(
        r.params.iloc[:6],
        [
            1.8246823887,
            0.3893024651,
            0.1022483309,
            0.2447262286,
            -0.0852103671,
            0.1706285951,
        ],
        atol=1e-4,
    )
    assert r.se["const"] == pytest.approx(np.sqrt(0.02221385), rel=2e-3)
    assert r.se["ma.L9"] == pytest.approx(np.sqrt(0.00419278), rel=2e-3)
    assert r.model_info["root_moduli"]["ma"] > 1.0
    fc = r.forecast(3)
    assert fc.shape == (3, 3) and np.isfinite(fc.to_numpy()).all()


def test_full_lag_list_is_the_full_model():
    y = _subset_series()
    a = sp.arima(y, order=([1, 2], 0, 0))
    b = sp.arima(y, order=(2, 0, 0))
    assert a.order == (2, 0, 0)
    assert a.log_likelihood == b.log_likelihood


@pytest.mark.parametrize(
    "order",
    [([0, 1], 0, 0), ([1, 1], 0, 0), (1, [1], 0), ("a", 0, 0), (1, 0), (-1, 0, 0)],
)
def test_bad_orders_are_refused(order):
    with pytest.raises(MethodIncompatibility):
        sp.arima(_subset_series(), order=order)


def test_subset_lags_refused_where_not_supported():
    y = _subset_series()
    with pytest.raises(MethodIncompatibility, match="statespace"):
        sp.arima(y, order=([1, 3], 0, 0), method="innovations_mle")
    with pytest.raises(MethodIncompatibility, match="seasonal_order"):
        sp.arima(y, order=(1, 0, 0), seasonal_order=([1, 2], 0, 0, 4))


# --- Hyndman 1: forecast standard errors ------------------------------------


def test_forecast_se_is_the_exact_finite_sample_value_as_in_r():
    y = np.asarray(SERIES["cement"])
    r = sp.arima(y, order=(1, 0, 1), seasonal_order=(2, 1, 1, 4), trend="n")
    fc = r.forecast(2)
    se = ((fc["upper"] - fc["forecast"]) / 1.959963984540054).to_numpy()
    # R 4: arima(ts(y, frequency=4), c(1,0,1), seasonal=list(order=c(2,1,1),
    # period=4), method="ML"); predict(f, n.ahead=2)$se -> 105.707347247,
    # 128.534729994 (sqrt(sigma2) = 105.684155854)
    np.testing.assert_allclose(se, [105.707347247, 128.534729994], rtol=1e-5)
    # one step ahead the exact MSE exceeds the innovation variance
    assert se[0] > np.sqrt(r.sigma2)
