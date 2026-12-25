"""``sp.arima`` reaches maxima with a near-cancelling pair of complex roots.

An ARMA(p, q) likelihood can be highest where a pair of MA roots on the unit
circle almost cancels a pair of AR roots just outside it. Starts that share
one real root do not reach it, so ``boundary='adopt'`` returned a lower
maximum and the default did not mention the higher one. The likelihoods are
checked here with the multivariate normal density, computed from the
autocovariances, without the code of ``sp.arima``.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve, toeplitz

import statspai as sp
from statspai.timeseries._arima_starts import common_pair_starts


def _series(seed: int) -> np.ndarray:
    """An AR(2) of 160 values with a weak cycle of 7.3 periods."""
    rng = np.random.default_rng(seed)
    n = 160
    e = rng.normal(size=n + 50)
    y = np.zeros(n + 50)
    for t in range(2, n + 50):
        y[t] = 0.5 * y[t - 1] + 0.2 * y[t - 2] + e[t]
    return np.round(y[50:] + 0.5 * np.sin(2 * np.pi * np.arange(n) / 7.3 + seed), 3)


def _fit(y, order, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(y, order=order, **kwargs)


def _gaussian_loglik(y, ar, ma) -> float:
    """Exact ARMA log-likelihood, mean and variance concentrated out.

    The autocovariances solve the Yule-Walker equations of the model.
    """
    n, p, q = len(y), len(ar), len(ma)
    a, b = np.r_[1.0, -np.asarray(ar)], np.r_[1.0, np.asarray(ma)]
    psi = np.zeros(q + 1)
    for j in range(q + 1):
        psi[j] = b[j] + sum(ar[i - 1] * psi[j - i] for i in range(1, min(j, p) + 1))
    m = max(p, q)
    rhs = np.array(
        [sum(b[j] * psi[j - k] for j in range(k, q + 1)) for k in range(m + 1)]
    )
    A = np.zeros((m + 1, m + 1))
    for k in range(m + 1):
        for i in range(p + 1):
            A[k, abs(k - i)] += a[i]
    gamma = np.zeros(n)
    gamma[: m + 1] = np.linalg.solve(A, rhs)
    for k in range(m + 1, n):
        gamma[k] = sum(ar[i - 1] * gamma[k - i] for i in range(1, p + 1))
    factor = cho_factor(toeplitz(gamma), lower=True)
    one = np.ones(n)
    v1 = cho_solve(factor, one)
    u = y - (v1 @ y) / (v1 @ one)
    s2 = float(u @ cho_solve(factor, u)) / n
    logdet = 2.0 * float(np.sum(np.log(np.diag(factor[0]))))
    return -0.5 * (n * np.log(2 * np.pi * s2) + logdet + n)


def test_pair_start_leaves_the_likelihood_unchanged():
    """A common factor cancels: ARMA(3, 3) equals the ARMA(1, 1) it extends."""
    y = _series(0)
    names = ["ar.L1", "ar.L2", "ar.L3", "ma.L1", "ma.L2", "ma.L3"]
    starts = common_pair_starts(names, {"ar.L1": 0.6, "ma.L1": 0.2}, 3, 3, ratio=1.0)
    small = _gaussian_loglik(y, [0.6], [0.2])
    assert len(starts) == 5
    for v in starts:
        # the pair has modulus 0.97, so the covariance matrix stays regular
        assert _gaussian_loglik(y, v[:3], v[3:]) == pytest.approx(small, abs=1e-7)


@pytest.mark.parametrize(
    "seed, order, missed",
    # ``missed``: where releases through 1.63.0 stopped
    [(1, (2, 0, 2), -219.3005), (5, (3, 0, 3), -229.2327), (12, (3, 0, 3), -228.3586)],
)
def test_adopt_reaches_the_higher_boundary_maximum(seed, order, missed):
    y = _series(seed)
    fit = _fit(y, order, boundary="adopt")
    ar = [fit.params[f"ar.L{j}"] for j in range(1, order[0] + 1)]
    ma = [fit.params[f"ma.L{j}"] for j in range(1, order[2] + 1)]
    assert _gaussian_loglik(y, ar, ma) == pytest.approx(fit.log_likelihood, abs=1e-4)
    assert fit.log_likelihood > missed + 1.0


def test_default_reports_the_boundary_maximum_it_does_not_return():
    y = _series(12)
    with pytest.warns(UserWarning, match="the likelihood is higher"):
        fit = sp.arima(y, order=(3, 0, 3))
    edge = fit.model_info["boundary_maximum"]
    adopted = _fit(y, (3, 0, 3), boundary="adopt")
    assert edge["log_likelihood"] == pytest.approx(adopted.log_likelihood, abs=1e-6)
    assert edge["ma_root_modulus"] < 1.001


def test_larger_model_is_not_below_the_models_it_contains():
    y = _series(5)
    top = {
        o: _fit(y, o, boundary="adopt").log_likelihood
        for o in ((3, 0, 3), (2, 0, 3), (3, 0, 2), (2, 0, 2))
    }
    assert top[3, 0, 3] >= max(top[2, 0, 3], top[3, 0, 2]) - 1e-6
    assert min(top[2, 0, 3], top[3, 0, 2]) >= top[2, 0, 2] - 1e-6
