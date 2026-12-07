"""sp.ar_yw against R stats::ar(x, method = "yule-walker").

R 4.x:
    x <- read.csv("ar2.csv")$x
    a <- ar(x, method = "yule-walker"); a$ar; a$var.pred; a$aic; a$asy.var.coef
    predict(a, n.ahead = 4)
    ar(x, aic = FALSE, order.max = 3); ar(x, aic = FALSE, order.max = 3, demean = FALSE)
Data rebuilt by tests/_book_dec05r2_ts_arima_data.ar2_and_arma11.
"""

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ts_arima_data import ar2_and_arma11


@pytest.fixture(scope="module")
def x():
    return ar2_and_arma11()["ar2"]["x"].to_numpy()


def test_aic_order_and_coefficients(x):
    a = sp.ar_yw(x)
    assert a.order == 2 and a.order_max == 23
    np.testing.assert_allclose(
        a.params.to_numpy(), [0.516977668052114, -0.219159559813625], rtol=1e-12
    )
    assert a.var_pred == pytest.approx(1.10173916313361, rel=1e-12)
    assert a.x_mean == pytest.approx(4.9879745, rel=1e-14)
    np.testing.assert_allclose(
        a.aic.to_numpy()[:6],
        [45.48926599, 7.844543199, 0.0, 1.914285587, 3.188590176, 4.498350903],
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        a.partial_acf[:4],
        [0.424044304857967, -0.219159559813625, 0.0206997643147059, 0.0601822406134685],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        a.vcov.to_numpy(),
        [
            [0.0048323303926005, -0.0020491221821743],
            [-0.0020491221821743, 0.0048323303926005],
        ],
        rtol=1e-11,
    )


def test_predict(x):
    p = sp.ar_yw(x).predict(4)
    np.testing.assert_allclose(
        p["forecast"],
        [4.6354756587005, 4.97893668258585, 5.06055564112296, 5.02747805316847],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        p["se"],
        [1.04963763420221, 1.18160758390463, 1.18268598964044, 1.1863227789747],
        rtol=1e-12,
    )


def test_fixed_order_and_no_demean(x):
    a3 = sp.ar_yw(x, order_max=3, aic=False)
    np.testing.assert_allclose(
        a3.params, [0.52151421928757, -0.22986087569827, 0.0206997643147059], rtol=1e-11
    )
    assert a3.var_pred == pytest.approx(1.10688579931079, rel=1e-12)
    a0 = sp.ar_yw(x, order_max=3, aic=False, demean=False)
    np.testing.assert_allclose(
        a0.params,
        [0.831202454794457, -0.123702424219216, 0.269334901380502],
        rtol=1e-11,
    )
    assert a0.var_pred == pytest.approx(1.71563170308588, rel=1e-12)
