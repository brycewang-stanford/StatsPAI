"""sp.arima: common-factor starts, the MA-unit-root standard-error warning
and ``ic=`` for the automatic search (book problem reports, 2026-12-08).

Reference numbers come from Stata 18 ``arima`` and R ``forecast`` 9.0.2
on the series in ``tests/fixtures/book_dec08_arima/series.json``; the
command that produced each one is next to it.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility
from statspai.timeseries._arima_starts import common_factor_starts

_DATA = json.loads(
    (Path(__file__).parent / "fixtures" / "book_dec08_arima" / "series.json").read_text(
        encoding="utf-8"
    )
)


def _series(key: str) -> np.ndarray:
    return np.asarray(_DATA[key], dtype=float)


def _fit(key, order, seasonal_order=None, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sp.arima(_series(key), order=order, seasonal_order=seasonal_order, **kw)
    return res, [w for w in caught if issubclass(w.category, AssumptionWarning)]


# ---------------------------------------------------------------------------
# ARIMA(1,1,1) on weekly stock-index windows (finance:pfaff A1)
# ---------------------------------------------------------------------------

# Stata 18: arima y, arima(1,1,1) noconstant from(b, copy), started at the
# estimates below; Stata stays there (e(ll), e(b)). The default Stata start
# stops lower (631.1666 for SP500_251), as releases through 1.47.0 did.
_RIDGE = {
    "SP500_251": (632.050610, -0.97318243, 0.94372317),
    "GDAX_251": (581.914796, 0.98559852, -0.96774239),
}


@pytest.mark.parametrize("key", sorted(_RIDGE))
def test_arima111_reaches_the_maximum_on_the_common_factor_ridge(key):
    ll, ar, ma = _RIDGE[key]
    res, _ = _fit(key, (1, 1, 1))
    # Stata prints the log likelihood to six decimals
    assert res.log_likelihood == pytest.approx(ll, abs=2e-6)
    # the ridge is flat along phi = -theta: coefficients agree to about 1e-6
    # of the likelihood, i.e. to 1e-5 in the coefficients
    assert res.params["ar.L1"] == pytest.approx(ar, abs=1e-5)
    assert res.params["ma.L1"] == pytest.approx(ma, abs=1e-5)


def _boundary_warned(flags):
    return any("boundary_maximum" in str(w.message) for w in flags)


def test_arima111_interior_maximum_and_recorded_boundary_maximum():
    # HSI_201. Stata 18, arima y, arima(1,1,1) noconstant from(b, copy)
    # started at our estimates stays at e(ll) = 593.902680, e(b) =
    # .99744372 -.99084997 (the Stata multistart answer of the report);
    # its default start stops at 593.352115, as 1.47.0 did. A higher point
    # has the MA root on the unit circle: Stata evaluates it with
    #   matrix b = (-0.9727560376, 0.9999999849, sqrt(0.0005922473436))
    #   arima y, arima(1,1,1) noconstant from(b, copy) iterate(0)
    # at e(ll) = 594.124833. It is recorded, not adopted, and not warned
    # about (a gap of 0.22).
    res, flags = _fit("HSI_201", (1, 1, 1))
    assert res.log_likelihood == pytest.approx(593.902680, abs=2e-6)
    assert res.params["ar.L1"] == pytest.approx(0.99744372, abs=1e-5)
    assert res.params["ma.L1"] == pytest.approx(-0.99084997, abs=1e-5)
    edge = res.model_info["boundary_maximum"]
    assert edge["log_likelihood"] == pytest.approx(594.124833, abs=2e-6)
    assert edge["ma_root_modulus"] == pytest.approx(1.0, abs=1e-6)
    assert not _boundary_warned(flags)


def test_a_fit_already_at_the_global_maximum_is_unchanged():
    # N225_1: Stata 18 arima y, arima(1,1,1) noconstant from(b, copy) with b
    # at our estimates: e(ll) = 474.490205, e(b) = -.76878841 .81923363.
    # This was the 1.47.0 answer too; the new starts must not move it.
    res, flags = _fit("N225_1", (1, 1, 1))
    # Stata's e(ll) 474.4902047 stops at its own convergence tolerance;
    # ours (474.4902058, also the 1.47.0 value) is 1e-6 higher
    assert res.log_likelihood == pytest.approx(474.4902047, abs=2e-6)
    # Stata's coefficients stop about 1e-4 short on this flat maximum
    # (a likelihood difference of 1e-6)
    assert res.params["ar.L1"] == pytest.approx(-0.76878841, abs=2e-4)
    assert res.params["ma.L1"] == pytest.approx(0.81923363, abs=2e-4)
    assert not flags


# ---------------------------------------------------------------------------
# ARMA(3,2) on npext unemployment (ts_b:pfaff-cointegrated B2)
# ---------------------------------------------------------------------------


def test_arma32_npext_returns_rs_maximum_and_reports_statas():
    # R 4.x: arima(y, order=c(3,0,2), method="ML") -> loglik -47.16349
    # (also with transform.pars=FALSE), the 1.47.0 answer, kept.
    # Stata 18: arima y, arima(3,0,2) -> e(ll) = -44.032579 with an MA root
    # on the unit circle, e(b) = 1.72294174 1.20744058 .02751164
    # -.31168757 -.22768445 -.77231545: recorded and warned about (a gap
    # of 3.13, above the 1.92 of a 5% likelihood-ratio test).
    res, flags = _fit("npext", (3, 0, 2))
    assert res.log_likelihood == pytest.approx(-47.16349, abs=1e-5)
    edge = res.model_info["boundary_maximum"]
    assert edge["log_likelihood"] == pytest.approx(-44.032579, abs=2e-6)
    stata = [1.20744058, 0.02751164, -0.31168757, -0.22768445, -0.77231545]
    names = ["ar.L1", "ar.L2", "ar.L3", "ma.L1", "ma.L2"]
    # a root on the unit circle leaves the coefficients determined to
    # about 1e-6 of the likelihood: 1e-5 in the coefficients
    np.testing.assert_allclose([edge["arma"][k] for k in names], stata, atol=1e-5)
    assert _boundary_warned(flags)


# ---------------------------------------------------------------------------
# SARIMA(5,1,1)(0,1,1)12 on log10 AirPassengers (causal_b:tlverse A2)
# ---------------------------------------------------------------------------


def test_sarima_air_reaches_a_higher_interior_maximum():
    # Stata 18 on the same 106 observations:
    #   arima y, arima(5,1,1) sarima(0,1,1,12) noconstant   -> 250.977621
    #   (the 1.47.0 answer). Started at our estimates with from(b, copy),
    #   Stata stays at e(ll) = 251.205625, e(b) = -1.31620255 -.46438272
    #   -.34047152 -.38342192 -.13623883 .95657888 -.59486850 (converged).
    #   With iterate(0) at the recorded boundary point (ma.L1 = -1):
    #   251.858336.
    res, flags = _fit("air", (5, 1, 1), (0, 1, 1, 12))
    assert res.log_likelihood == pytest.approx(251.205625, abs=2e-6)
    stata = [-1.31620255, -0.46438272, -0.34047152, -0.38342192, -0.13623883]
    np.testing.assert_allclose(res.params.to_numpy()[:5], stata, atol=1e-5)
    assert res.params["ma.L1"] == pytest.approx(0.95657888, abs=1e-5)
    assert res.params["ma.S.L12"] == pytest.approx(-0.59486850, abs=1e-5)
    edge = res.model_info["boundary_maximum"]
    assert edge["log_likelihood"] == pytest.approx(251.858336, abs=2e-6)
    assert not _boundary_warned(flags)


# ---------------------------------------------------------------------------
# OPG standard errors at a non-invertible fit (ts_a:shumway-stoffer B1)
# ---------------------------------------------------------------------------


def test_ma_unit_root_warning_says_the_standard_errors_are_no_guide():
    x = np.random.default_rng(666).standard_normal(1000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opg = sp.arima(x, order=(3, 0, 3))
    msgs = [str(w.message) for w in caught if issubclass(w.category, AssumptionWarning)]
    assert any("vce='oim'" in m and "not a guide" in m for m in msgs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        oim = sp.arima(x, order=(3, 0, 3), vce="oim")
    msgs = [str(w.message) for w in caught if issubclass(w.category, AssumptionWarning)]
    assert any("not a guide" in m for m in msgs)
    assert not any("vce='oim'" in m for m in msgs)
    # the claim in the warning: OPG standard errors many times the OIM ones
    assert opg.se["sigma2"] > 10 * oim.se["sigma2"]


# ---------------------------------------------------------------------------
# auto=True with ic= (ts_b:pfaff-cointegrated C7)
# ---------------------------------------------------------------------------

# R forecast 9.0.2:
#   auto.arima(y, ic=ic, stepwise=FALSE, approximation=FALSE)
#   aicc: ARIMA(1,0,0) with mean, loglik -113.035542, aicc 232.386873
#   aic : ARIMA(5,0,0) with mean, loglik -108.568666, aic  231.137332
#   bic : ARIMA(1,0,0) no mean,   loglik -114.450284, bic  237.664621
# and auto.arima(y, ic="aic") (stepwise): ARIMA(1,0,0) with mean, aic
# 232.071084.
_IC = {
    ("aicc", False): ((1, 0, 0), True, -113.035542, 232.386873),
    ("aic", False): ((5, 0, 0), True, -108.568666, 231.137332),
    ("bic", False): ((1, 0, 0), False, -114.450284, 237.664621),
    ("aic", True): ((1, 0, 0), True, -113.035542, 232.071084),
}


@pytest.mark.parametrize("ic,stepwise", sorted(_IC))
def test_auto_ic_matches_forecast_auto_arima(ic, stepwise):
    order, mean, ll, crit = _IC[(ic, stepwise)]
    res = sp.arima(_series("sim6"), auto=True, ic=ic, stepwise=stepwise)
    assert res.order == order
    assert ("const" in res.params.index) is mean
    # R prints six decimals
    assert res.log_likelihood == pytest.approx(ll, abs=2e-6)
    assert getattr(res, ic) == pytest.approx(crit, abs=2e-6)
    assert ic in res.candidates.columns
    assert res.candidates[ic].min() == pytest.approx(getattr(res, ic), abs=1e-6)


def test_ic_is_validated():
    y = _series("sim6")
    with pytest.raises(MethodIncompatibility):
        sp.arima(y, auto=True, ic="hqic")
    with pytest.raises(MethodIncompatibility):
        sp.arima(y, order=(1, 0, 0), ic="bic")


# ---------------------------------------------------------------------------
# the start builder itself
# ---------------------------------------------------------------------------


def test_common_factor_start_is_the_product_of_the_polynomials():
    names = ["const", "ar.L1", "ar.L2", "ma.L1", "ma.L2"]
    known = {"const": 1.5, "ar.L1": 0.4, "ma.L1": 0.3}
    (v,) = common_factor_starts(names, known, 2, 2, roots=[0.9], ratio=0.98)
    # (1 - 0.4 B)(1 - 0.9 B) = 1 - 1.3 B + 0.36 B^2
    # (1 + 0.3 B)(1 - 0.882 B) = 1 - 0.582 B - 0.2646 B^2
    np.testing.assert_allclose(v, [1.5, 1.3, -0.36, -0.582, -0.2646], atol=1e-14)


def test_common_factor_starts_need_both_ar_and_ma_terms():
    assert common_factor_starts(["ar.L1"], {}, 1, 0) == []
    assert common_factor_starts(["ma.L1"], {}, 0, 1) == []
