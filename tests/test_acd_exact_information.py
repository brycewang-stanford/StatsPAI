"""Standard errors of sp.acd against analytic second derivatives.

With tens of thousands of durations and two nearly collinear betas, the
rounding error of a differenced log-likelihood reached the fourth digit of
the standard errors. The reference is the Hessian of the exponential
ACD(1,2) from the recursions of the first and second derivatives of psi."""

import numpy as np
from scipy.signal import lfilter

import statspai as sp


def _durations(n=40_000):
    rng = np.random.default_rng(11)
    e = rng.exponential(size=n)
    x = np.empty(n)
    psi = [1.0, 1.0]
    x[0] = x[1] = 1.0
    for t in range(2, n):
        now = 0.013 + 0.057 * x[t - 1] + 0.54 * psi[-1] + 0.39 * psi[-2]
        x[t] = now * e[t]
        psi = [psi[-1], now]
    return x


def _analytic_se(theta, x):
    omega, alpha, b1, b2 = theta
    a = np.array([1.0, -b1, -b2])
    n, m = len(x), x.mean()

    def run(drive, before=0.0):
        """v_t = drive_t + b1 v_{t-1} + b2 v_{t-2} for t >= 2."""
        zi = np.array([(b1 + b2) * before, b2 * before])
        tail = lfilter([1.0], a, drive[2:], zi=zi)[0]
        return np.concatenate([[before, before], tail])

    def lag(v, j):
        return np.concatenate([np.zeros(j), v[: n - j]])

    psi = run(omega + alpha * lag(x, 1), before=m)
    d = [run(np.ones(n)), run(lag(x, 1)), run(lag(psi, 1)), run(lag(psi, 2))]
    zero = np.zeros(n)
    H = np.empty((4, 4))
    u, w = -1.0 / psi + x / psi**2, 1.0 / psi**2 - 2.0 * x / psi**3
    for i in range(4):
        for k in range(4):
            drive = zero.copy()
            if i >= 2:
                drive = drive + lag(d[k], i - 1)
            if k >= 2:
                drive = drive + lag(d[i], k - 1)
            H[i, k] = np.sum((w * d[i] * d[k] + u * run(drive))[2:])
    return np.sqrt(np.diag(np.linalg.inv(-H)))


def test_acd_standard_errors_equal_the_analytic_hessian():
    x = _durations()
    fit = sp.acd(x, order=(1, 2))
    exact = _analytic_se(fit.params.to_numpy(), x)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), exact, rtol=2e-6)


def test_acd_complex_step_covers_every_distribution():
    x = _durations(3_000)
    for dist in ("exponential", "weibull", "gengamma"):
        oim = sp.acd(x, dist=dist).std_errors
        opg = sp.acd(x, dist=dist, vce="opg").std_errors
        robust = sp.acd(x, dist=dist, vce="robust").std_errors
        assert np.all(np.isfinite(np.r_[oim, opg, robust]))
        # the model is true, so the three agree up to sampling error
        np.testing.assert_allclose(opg, oim, rtol=0.5)
        np.testing.assert_allclose(robust, oim, rtol=0.5)
