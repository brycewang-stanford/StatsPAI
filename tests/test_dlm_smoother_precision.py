"""Smoothed variances of ``sp.dlm`` and ``sp.tvp_var`` next to a diffuse prior.

The prior variance is 1e7 by default. Through 1.66.0 the smoother subtracted
matrices of that order, so the standard deviations of the first dates were
wrong: by 13% with a state variance of 0.01, by a factor of 15 with one of
1e-14 (which maximum likelihood returns for a constant coefficient), or zero.
The truth is the same recursion with 60 digits.
"""

from __future__ import annotations

import sys
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_big = np.vectorize(lambda v: Decimal(float(v)), otypes=[object])


def _inverse(a):
    det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    return np.array([[a[1, 1], -a[0, 1]], [-a[1, 0], a[0, 0]]], dtype=object) / det


def _exact(y, X, V, W, C0):
    """Means and variances of two random-walk coefficients, textbook form."""
    with localcontext() as context:
        context.prec = 60
        m, C, R = [_big(np.zeros(2))], [_big(C0 * np.eye(2))], []
        y, X, V, W = _big(y), _big(X), Decimal(V), _big(np.diag(W))
        for x, obs in zip(X, y):
            R.append(C[-1] + W)
            Q = x @ R[-1] @ x + V
            K = R[-1] @ x / Q
            m.append(m[-1] + K * (obs - x @ m[-1]))
            C.append(R[-1] - np.outer(K, K) * Q)
        s, S = [m[-1]], [C[-1]]
        for t in range(len(y) - 1, -1, -1):
            J = C[t] @ _inverse(R[t])
            s.insert(0, m[t] + J @ (s[0] - m[t]))
            S.insert(0, C[t] + J @ (S[0] - R[t]) @ J.T)
        variances = np.array([np.diag(v) for v in S])
        return np.array(s).astype(float)[1:], variances.astype(float)[1:]


def _data(n=25):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return x, 2 + x + 0.3 * rng.normal(size=n)


@pytest.mark.parametrize("V", [0.002, 1.0])
@pytest.mark.parametrize(
    "W", [(8e-15, 5e-3), (1e-10, 1e-3), (0.01, 0.02), (0.0, 0.02), (5.0, 3.0)]
)
def test_dlm_smoothed_moments_of_every_date(W, V):
    x, y = _data()
    fit = sp.dlm("y ~ x", pd.DataFrame({"y": y, "x": x}), obs_var=V, state_var=list(W))
    mean, variance = _exact(y, np.column_stack([np.ones(len(x)), x]), V, W, 1e7)
    terms = [c for c in fit.smoothed.columns if f"{c}_sd" in fit.smoothed]
    sd = fit.smoothed[[f"{c}_sd" for c in terms]].to_numpy()
    # the filter itself keeps about eight digits next to 1e7
    np.testing.assert_allclose(fit.smoothed[terms].to_numpy(), mean, atol=1e-7)
    np.testing.assert_allclose(sd, np.sqrt(variance), rtol=1e-6)


def test_compiled_and_plain_smoother_agree():
    module = sys.modules["statspai.timeseries.dlm"]
    x, y = _data()
    X, W = np.column_stack([np.ones(len(x)), x]), np.array([1e-12, 0.02])
    m, C, R = module._filter_py(y, X, 0.1, W, np.zeros(2), 1e7 * np.eye(2))[:3]
    pairs = zip(module._smooth_py(m, C, R), module._kernels()["smooth"](m, C, R))
    for plain, compiled in pairs:
        np.testing.assert_allclose(plain, compiled, rtol=1e-6, atol=1e-9)


def test_tvp_var_standard_errors_of_a_constant_coefficient():
    """A coefficient whose innovation variance is (nearly) zero is one number:
    its smoothed standard error is the same at every date."""
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    fit = sp.tvp_var(data, lags=1, obs_var=[1.0, 1.0], state_var=[1e-14, 1e-14, 1e-3])
    lags = fit.se_smoothed[:, :, :2]
    assert (lags > 0.01).all()
    np.testing.assert_allclose(lags, lags[-1:] * np.ones((79, 1, 1)), rtol=1e-6)


def _exact_trend(y, V, W, C0):
    """Local linear trend, textbook recursion with 60 digits."""
    with localcontext() as context:
        context.prec = 60
        F, W, V = _big([[1.0, 1.0], [0.0, 1.0]]), _big(np.diag(W)), Decimal(V)
        g = _big(np.array([1.0, 0.0]))
        a, m, C, R = [], [_big(np.zeros(2))], [_big(C0 * np.eye(2))], []
        for obs in _big(y):
            a.append(F @ m[-1])
            R.append(F @ C[-1] @ F.T + W)
            Q = g @ R[-1] @ g + V
            K = R[-1] @ g / Q
            m.append(a[-1] + K * (obs - g @ a[-1]))
            C.append(R[-1] - np.outer(K, K) * Q)
        S = [C[-1]]
        for t in range(len(y) - 1, -1, -1):
            J = C[t] @ F.T @ _inverse(R[t])
            S.insert(0, C[t] + J @ (S[0] - R[t]) @ J.T)
        return np.array([np.diag(v) for v in S]).astype(float)[1:]


@pytest.mark.parametrize(
    "V, W", [(0.25, (1.0, 0.01)), (0.002, (1e-10, 0.001)), (1.0, (0.5, 0.0))]
)
def test_kalman_filter_smoothed_covariance_under_the_approximate_start(V, W):
    """Through 1.66.0 these were 1% to 4% off, or negative, at the first dates."""
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=25)) + 0.5 * rng.normal(size=25)
    system = dict(F=[[1.0, 1.0], [0.0, 1.0]], G=[[1.0, 0.0]], Q=np.diag(W), R=[[V]])
    want = _exact_trend(y, V, W, 1e7)
    # the same start given as P0 is the same model
    for start in ({"init": "diffuse"}, {"P0": 1e7 * np.eye(2)}):
        fit = sp.kalman_filter(y, **system, **start)
        got = np.einsum("tii->ti", fit.smoothed_cov)
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("V", [0.0, 1e-12])
def test_kalman_filter_smoothed_covariance_without_measurement_error(V):
    """A singular ``R`` leaves no information form; the slope variance of the
    first date was 9% off. The limit for large ``kappa`` differs from the
    value at 1e7 by about 1e-7."""
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=25))
    F, G, Q = [[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]], np.diag([0.5, 0.01])
    want = _exact_trend(y, V, (0.5, 0.01), 1e7)[:, 1]
    fit = sp.kalman_filter(y, F=F, G=G, Q=Q, R=[[V]])
    np.testing.assert_allclose(fit.smoothed_cov[:, 1, 1], want, rtol=1e-6)
    # a start that is not large next to the states is not replaced by a limit
    fit = sp.kalman_filter(y, F=F, G=G, Q=Q, R=[[V]], kappa=100.0)
    want = _exact_trend(y, V, (0.5, 0.01), 100.0)[:, 1]
    np.testing.assert_allclose(fit.smoothed_cov[:, 1, 1], want, rtol=1e-6)
