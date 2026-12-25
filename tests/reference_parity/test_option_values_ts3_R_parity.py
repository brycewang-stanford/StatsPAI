"""Three option values of the time-series functions against TSA 1.3.1 and
stats of R 4.5.2 (``_fixtures/_generate_option_values_ts3_R.R``)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "option_values_ts3_R.json").read_text(encoding="utf-8"))
Y = np.array(R["y"], dtype=float)  # AirPassengers
Z = np.log(Y)


@pytest.mark.parametrize("order", [1, 3, 11, 13])
def test_boxcox_profile_at_a_given_highest_order(order):
    fit = sp.boxcox_ar(
        Y, lambdas=np.arange(-1, 1.01, 0.25), method="yule-walker", order_max=order
    )
    np.testing.assert_allclose(fit.loglik, R["boxcox"][f"o{order}"], rtol=1e-12)


def test_tsa_does_not_use_its_order_argument():
    # BoxCox.ar(order = 1) and (order = 13) return the profile at the order
    # chosen for the log series, here 11
    for key in ("o1", "o13", "default"):
        np.testing.assert_allclose(R["tsa"][key], R["boxcox"]["o11"], rtol=1e-12)


def test_arimax_drift():
    x = pd.Series(np.sin(np.arange(1, len(Z) + 1) * 0.7), name="x")
    fit = sp.arimax(Z, (1, 1, 0), exog=x, trend="c")
    ref = R["drift"]
    b = fit.params.rename({"ar.L1": "ar1"})
    for name, value in ref["b"].items():
        assert b[name] == pytest.approx(value, rel=1e-6)
    assert fit.log_likelihood == pytest.approx(ref["ll"], abs=1e-10)
    # a constant is the default without differencing only
    y = pd.Series(np.diff(Z))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given, default = (sp.arimax(y, (1, 0, 0), trend=t) for t in ("c", None))
    np.testing.assert_allclose(given.params, default.params, rtol=1e-12)


def test_beveridge_nelson_order_by_aic():
    fit = sp.beveridge_nelson(Z, max_order=5, ic="aic")
    np.testing.assert_allclose(fit.selection["aic"], R["bn_aic"], rtol=1e-11)
    assert fit.order == int(np.argmin(R["bn_aic"]))
    fixed = sp.beveridge_nelson(Z, order=fit.order)
    np.testing.assert_allclose(fit.cycle.dropna(), fixed.cycle.dropna(), rtol=1e-12)


def test_arima_outliers_of_one_kind():
    """Both statistics are compared with TSA in test_arimax_parity.py."""
    y = Z.copy()
    y[60] += 0.8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.arima(y, order=(1, 1, 0), trend="n")
    both = sp.arima_outliers(fit, kind="both")
    for kind in ("ao", "io"):
        one = sp.arima_outliers(fit, kind=kind)
        stat = both.statistics[f"{kind}_stat"]
        assert set(one.outliers["type"].str.lower()) == {kind}
        hit = stat.index[stat.abs() > one.critical]
        assert sorted(one.outliers.index) == sorted(hit)
        np.testing.assert_allclose(
            one.outliers["statistic"].sort_index(), stat[hit].sort_index(), rtol=1e-12
        )
