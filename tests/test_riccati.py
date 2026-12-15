"""sp.dare, sp.kalman_steady_state and kalman_filter(init='steady_state')."""

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceFailure, MethodIncompatibility

F = np.array([[0.9, 0.2, 0.0], [0.0, 0.7, 0.1], [0.1, 0.0, 0.5]])
G = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]])
Q = np.array([[1.0, 0.3, 0.1], [0.3, 0.8, 0.0], [0.1, 0.0, 0.5]])
R = np.diag([0.5, 1.2])


def test_scalar_equation_is_the_golden_ratio():
    # X = X - X^2 / (1 + X) + 1  <=>  X^2 - X - 1 = 0
    res = sp.dare(A=1.0, B=1.0, Q=1.0, R=1.0)
    assert res.X[0, 0] == pytest.approx((1 + np.sqrt(5)) / 2, rel=1e-13)
    assert res.stable


def test_dare_is_the_limit_of_the_finite_horizon_problem():
    A, B = np.array([[1.1, 0.3], [0.0, 0.9]]), np.array([[0.0], [1.0]])
    S = np.array([[0.1], [0.0]])
    X = np.zeros((2, 2))
    for _ in range(2000):
        H = B.T @ X @ A + S.T
        M = np.eye(1) + B.T @ X @ B
        X = A.T @ X @ A - H.T @ np.linalg.solve(M, H) + np.eye(2)
    res = sp.dare(A, B, np.eye(2), np.eye(1), S)
    np.testing.assert_allclose(res.X, X, rtol=1e-10)
    np.testing.assert_allclose(res.gain, np.linalg.solve(M, H), rtol=1e-10)
    assert np.abs(res.eigenvalues).max() < 1
    np.testing.assert_allclose(res.closed_loop, A - B @ res.gain, rtol=1e-12)


@pytest.mark.parametrize("q, r", [(0.25, 1.0), (4.0, 0.5), (1e-4, 1.0)])
def test_local_level_closed_form(q, r):
    ss = sp.kalman_steady_state(F=1.0, G=1.0, Q=q, R=r)
    P = (q + np.sqrt(q * q + 4 * q * r)) / 2
    assert ss.predicted_cov[0, 0] == pytest.approx(P, rel=1e-10)
    assert ss.filtered_cov[0, 0] == pytest.approx(P - q, rel=1e-8)
    assert ss.gain[0, 0] == pytest.approx(P / (P + r), rel=1e-10)
    assert ss.half_life == pytest.approx(np.log(0.5) / np.log(r / (P + r)), rel=1e-8)


def test_steady_state_is_the_limit_of_the_filter():
    ss = sp.kalman_steady_state(F, G, Q, R)
    y = np.random.default_rng(0).normal(size=(120, 2))
    f = sp.kalman_filter(y, F=F, G=G, Q=Q, R=R)
    np.testing.assert_allclose(f.predicted_cov[-1], ss.predicted_cov, rtol=1e-10)
    np.testing.assert_allclose(f.filtered_cov[-1], ss.filtered_cov, rtol=1e-10)
    np.testing.assert_allclose(ss.prediction_gain, F @ ss.gain, rtol=1e-10)
    g = sp.kalman_filter(y, F=F, G=G, Q=Q, R=R, init="steady_state")
    assert g.init == "steady_state"
    for P in g.predicted_cov:
        np.testing.assert_allclose(P, ss.predicted_cov, rtol=1e-10)


def test_observation_without_error():
    """An AR(2) seen without noise: only the new shock is unknown."""
    ss = sp.kalman_steady_state(
        [[0.5, 0.3], [1.0, 0.0]], [1.0, 0.0], np.diag([1.0, 0.0]), 0.0
    )
    np.testing.assert_allclose(ss.predicted_cov, np.diag([1.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(ss.filtered_cov, np.zeros((2, 2)), atol=1e-12)


def test_no_steady_state_is_refused():
    with pytest.raises(ConvergenceFailure, match="kalman_steady_state"):
        sp.kalman_steady_state(1.1, 0.0, 1.0, 1.0)  # unstable and unseen
    with pytest.raises(ConvergenceFailure, match="kalman_steady_state"):
        sp.kalman_steady_state(1.0, 1.0, 0.0, 1.0)  # a constant is learnt fully
    with pytest.raises(MethodIncompatibility, match="steady_state"):
        sp.kalman_filter(
            np.zeros(5), F=1.0, G=np.ones((5, 1, 1)), Q=1.0, R=1.0, init="steady_state"
        )
    with pytest.raises(MethodIncompatibility, match="dare"):
        sp.dare(np.eye(2), np.ones((3, 1)), np.eye(2), 1.0)
