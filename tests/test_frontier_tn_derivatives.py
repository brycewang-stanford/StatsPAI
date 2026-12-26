"""Derivatives of the normal / truncated-normal frontier likelihood."""

import numpy as np
import pytest

from statspai.frontier import _core as fc
from statspai.frontier._tn_derivs import negloglik_derivatives, newton_finish


@pytest.fixture(params=[-1, 1], ids=["production", "cost"])
def problem(request):
    """A frontier with a covariate in every index, and its likelihood."""
    sign = request.param
    rng = np.random.default_rng(7)
    n = 300
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    W, R, Z = (np.column_stack([np.ones(n), rng.normal(size=n)]) for _ in range(3))
    theta = np.array([1.0, 0.5, -0.3, -0.4, 0.2, -1.0, 0.1, 0.3, -0.4])
    u = np.abs(Z @ theta[7:] + np.exp(W @ theta[3:5]) * rng.normal(size=n))
    y = X @ theta[:3] + sign * u + np.exp(R @ theta[5:7]) * rng.normal(size=n)

    def parts(t):
        return y - X @ t[:3], np.exp(W @ t[3:5]), np.exp(R @ t[5:7]), Z @ t[7:]

    def f(t):
        e, su, sv, m = parts(t)
        return -float(fc.loglik_truncated_normal(e, sv, su, m, sign).sum())

    def derivatives(t):
        return negloglik_derivatives(*parts(t), sign, X, W, R, Z)

    return f, derivatives, theta


def test_gradient_and_hessian_match_differences(problem):
    f, derivatives, theta = problem
    g, H = derivatives(theta)
    h = fc.curvature_scaled_steps(f, theta)
    np.testing.assert_allclose(
        g, fc.central_gradient(f, theta, step=h), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(H, H.T)
    # fourth-order differences of the exact gradient
    D = np.empty_like(H)
    for j, k in enumerate(h):
        e = np.zeros(theta.size)
        e[j] = k / 4

        def grad(c, e=e):
            return derivatives(theta + c * e)[0]

        D[:, j] = (8 * (grad(1) - grad(-1)) - (grad(2) - grad(-2))) / (12 * e[j])
    np.testing.assert_allclose(H, D, rtol=0, atol=1e-7 * np.abs(H).max())


def test_tails_are_finite():
    """``mu`` far below zero and ``sigma_u`` small: both ``ln Phi`` in the tail."""
    e, one = np.linspace(-2.0, 2.0, 9), np.ones(9)
    g, H = negloglik_derivatives(
        e, 0.05 * one, 0.4 * one, -20.0 * one, 1, one[:, None], None, None, None
    )
    assert np.isfinite(g).all() and np.isfinite(H).all()


def test_no_maximum_is_left_to_the_caller():
    """A Hessian that is not positive definite returns the start unchanged."""
    x = np.array([0.5, 0.5])
    box = [(-1.0, 1.0)] * 2
    out, H = newton_finish(
        lambda t: float(t[0] ** 2 - t[1] ** 2),
        lambda t: (np.array([2 * t[0], -2 * t[1]]), np.diag([2.0, -2.0])),
        x,
        box,
    )
    assert H is None and out is x
