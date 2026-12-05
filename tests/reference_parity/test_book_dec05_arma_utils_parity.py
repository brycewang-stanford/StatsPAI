"""sp.arma_to_ma / sp.arma_to_ar / sp.arma_acf / sp.arma_roots against R.

Reference values from R 4 (``stats``), printed with ``sprintf("%.17g")``;
the command is next to each block. The model throughout is

    x_t = 1.2 x_{t-1} - 0.5 x_{t-2} + e_t - 0.3 e_{t-1} + 0.2 e_{t-2} + 0.1 e_{t-3}
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

AR = [1.2, -0.5]
MA = [-0.3, 0.2, 0.1]
TOL = 1e-12  # closed-form recursions; R and numpy differ by rounding only


def test_psi_weights_match_r_armatoma():
    # ARMAtoMA(c(1.2,-0.5), c(-0.3,0.2,0.1), 12)
    r = [
        0.89999999999999991,
        0.7799999999999998,
        0.58599999999999985,
        0.31319999999999992,
        0.082839999999999969,
        -0.057192000000000007,
        -0.11005039999999999,
        -0.10346447999999997,
        -0.069132175999999962,
        -0.031226371199999964,
        -0.002905557439999977,
        0.01212651667200001,
    ]
    psi = sp.arma_to_ma(AR, MA, lag_max=12)
    assert list(psi.index) == list(range(1, 13))
    np.testing.assert_allclose(psi.to_numpy(), r, rtol=0, atol=TOL)


def test_pi_weights_match_r_armatoma_of_the_inverted_model():
    # -ARMAtoMA(-c(-0.3,0.2,0.1), -c(1.2,-0.5), 12)
    r = [
        0.89999999999999991,
        -0.030000000000000027,
        -0.088999999999999996,
        -0.11069999999999999,
        -0.012409999999999994,
        0.027317000000000004,
        0.021747099999999998,
        0.0023017299999999975,
        -0.0063906010000000018,
        -0.0045522363,
        -0.00031772368999999926,
        0.0014541902530000005,
    ]
    np.testing.assert_allclose(
        sp.arma_to_ar(AR, MA, lag_max=12).to_numpy(), r, rtol=0, atol=TOL
    )


def test_pi_weights_of_a_pure_ar_are_its_coefficients():
    pi = sp.arma_to_ar(ar=[0.5, -0.2], lag_max=4)
    np.testing.assert_allclose(pi.to_numpy(), [0.5, -0.2, 0.0, 0.0], atol=0)


def test_acf_matches_r_armaacf():
    # ARMAacf(c(1.2,-0.5), c(-0.3,0.2,0.1), 12)
    r = [
        1,
        0.79034236075625952,
        0.5484363822176801,
        0.29744404701073068,
        0.082714665304036747,
        -0.049464425140521254,
        -0.10071464282064388,
        -0.096125358814512035,
        -0.0649931091670925,
        -0.029929051593254985,
        -0.0034183073283597307,
        0.010862557002595816,
        0.014744222067294845,
    ]
    acf = sp.arma_acf(AR, MA, lag_max=12)
    assert list(acf.index) == list(range(13))
    np.testing.assert_allclose(acf.to_numpy(), r, rtol=0, atol=TOL)


def test_pacf_matches_r_armaacf_pacf():
    # ARMAacf(c(1.2,-0.5), c(-0.3,0.2,0.1), 12, pacf=TRUE)
    r = [
        0.79034236075625952,
        -0.20301810952108534,
        -0.17659202216052036,
        -0.087773843553430972,
        0.027969319703312075,
        0.043346566957659198,
        0.016179253493392068,
        -0.0066009898552682657,
        -0.0095483426770423593,
        -0.0031621932876300528,
        0.0016209901577366904,
        0.0020735463304538742,
    ]
    pacf = sp.arma_acf(AR, MA, lag_max=12, pacf=True)
    assert list(pacf.index) == list(range(1, 13))
    np.testing.assert_allclose(pacf.to_numpy(), r, rtol=0, atol=TOL)
    # ARMAacf(ma=c(0.5,-0.4), lag.max=4, pacf=TRUE)
    np.testing.assert_allclose(
        sp.arma_acf(ma=[0.5, -0.4], lag_max=4, pacf=True).to_numpy(),
        [
            0.21276595744680848,
            -0.3445550813971866,
            0.18358475207398806,
            -0.18659323666495653,
        ],
        rtol=0,
        atol=TOL,
    )


def test_roots_match_r_polyroot():
    out = sp.arma_roots(AR, MA)
    ar = out[out["polynomial"] == "ar"]
    ma = out[out["polynomial"] == "ma"]
    # polyroot(c(1,-1.2,0.5)): 1.2 +/- 0.74833147735479366i, modulus
    # 1.414213562373108
    np.testing.assert_allclose(sorted(ar["real"]), [1.2, 1.2], atol=1e-12)
    np.testing.assert_allclose(
        sorted(ar["imag"]), [-0.74833147735479366, 0.74833147735479366], atol=1e-12
    )
    np.testing.assert_allclose(ar["modulus"], 1.414213562373108, atol=1e-12)
    # sort(Mod(polyroot(c(1,-0.3,0.2,0.1))))
    np.testing.assert_allclose(
        ma["modulus"],
        [1.6659782308386752, 1.6659782308386757, 3.602975886486151],
        atol=1e-12,
    )
    assert out.attrs["stationary"] and out.attrs["invertible"]
    # a unit root is not stationary
    assert not sp.arma_roots(ar=[1.0]).attrs["stationary"]


def test_fitted_model_input_multiplies_out_the_seasonal_polynomials():
    rng = np.random.default_rng(3)
    e = rng.standard_normal(260)
    y = np.cumsum(e)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.arima(y, order=(1, 1, 1), seasonal_order=(0, 0, 1, 4))
    phi = fit.params["ar.L1"]
    th, Th = fit.params["ma.L1"], fit.params["ma.S.L4"]
    # (1 + th B)(1 + Th B^4) = 1 + th B + Th B^4 + th Th B^5
    ma = [th, 0.0, 0.0, Th, th * Th]
    np.testing.assert_allclose(
        sp.arma_to_ma(fit, lag_max=10).to_numpy(),
        sp.arma_to_ma([phi], ma, lag_max=10).to_numpy(),
        atol=1e-14,
    )


def test_bad_input_is_refused():
    with pytest.raises(MethodIncompatibility, match="not stationary"):
        sp.arma_acf(ar=[1.1])
    with pytest.raises(MethodIncompatibility, match="lag_max"):
        sp.arma_to_ma([0.5], lag_max=0)
    with pytest.raises(MethodIncompatibility, match="finite"):
        sp.arma_to_ma([np.nan])
