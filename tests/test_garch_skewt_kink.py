"""Standard errors of the skewed t GARCH with a shock at the joint.

The two halves of the Fernandez-Steel density meet with different second
derivatives. A difference step that carries a shock across the joint adds a
piece of that jump to the information matrix, so sp.garch holds each shock on
its side. The reference is the same likelihood written with NumPy alone."""

import numpy as np
from scipy.special import gammaln

import statspai as sp


def _joint(nu, xi):
    m1 = 2 * np.sqrt(nu - 2) / (nu - 1)
    m1 *= np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / np.sqrt(np.pi)
    mean = m1 * (xi - 1 / xi)
    return mean, np.sqrt(xi**2 + 1 / xi**2 - 1 - mean**2)


def _shocks(theta, y):
    """Position of each shock relative to the joint, and the variances."""
    mu, omega, alpha, beta, nu, xi = theta
    e = y - mu
    h = np.empty(len(y))
    h[0] = omega + (alpha + beta) * np.mean(e**2)
    for t in range(1, len(y)):
        h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
    mean, sd = _joint(nu, xi)
    return e / np.sqrt(h) * sd + mean, h


def _loglik(theta, y, right):
    nu, xi = theta[4:]
    x, h = _shocks(theta, y)
    u = np.where(right, x / xi, x * xi)
    t = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log((nu - 2) * np.pi)
    t = t - (nu + 1) / 2 * np.log1p(u**2 / (nu - 2))
    scale = np.log(2 / (xi + 1 / xi)) + np.log(_joint(nu, xi)[1])
    return np.sum(t + scale - 0.5 * np.log(h))


def _reference_se(theta, width, y):
    right = _shocks(theta, y)[0] >= 0

    def hessian(step):
        d = np.diag(step * width)
        H = np.empty((6, 6))
        for i in range(6):
            for k in range(6):
                H[i, k] = sum(
                    s * q * _loglik(theta + s * d[i] + q * d[k], y, right)
                    for s in (1, -1)
                    for q in (1, -1)
                )
                H[i, k] /= 4 * d[i, i] * d[k, k]
        return H

    H = (4 * hessian(0.01) - hessian(0.02)) / 3
    return np.sqrt(np.diag(np.linalg.inv(-H)))


def _sample():
    rng = np.random.default_rng(5)
    z = rng.standard_t(7, 700) * np.sqrt(5 / 7)
    z = np.where(z >= 0, 1.2 * z, z)
    z = (z - z.mean()) / z.std()
    y, h = np.empty(700), 1.0
    for t in range(700):
        y[t] = np.sqrt(h) * z[t]
        h = 0.05 + 0.1 * y[t] ** 2 + 0.85 * h
    return y


def test_skewed_t_information_with_a_shock_at_the_joint():
    y = _sample()
    for _ in range(4):  # put shock 300 on the joint of the fitted density
        fit = sp.garch(y, dist="skewt", vce="oim")
        theta = fit.params.to_numpy(float)
        x, h = _shocks(theta, y)
        mean, sd = _joint(*theta[4:])
        y[300] = theta[0] - mean / sd * np.sqrt(h[300])
    fit = sp.garch(y, dist="skewt", vce="oim")
    theta, se = fit.params.to_numpy(float), fit.std_errors.to_numpy(float)
    assert abs(_shocks(theta, y)[0][300]) < 1e-5
    np.testing.assert_allclose(
        fit.log_likelihood, _loglik(theta, y, _shocks(theta, y)[0] >= 0), rtol=1e-10
    )
    np.testing.assert_allclose(se, _reference_se(theta, se, y), rtol=2e-5)
