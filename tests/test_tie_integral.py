"""The integral behind ``ties="exact"`` of ``sp.rologit`` and
``ties="exactm"`` of ``sp.cox``, against its closed form.

With equal scores every order is equally likely, so ``d`` tied members precede
``m`` others with probability ``d! m! / (d + m)!``. The grid was fixed until
2026-12: right to 4e-7 with 15 tied, off by 1e-4 with 30 and by 0.3 with 60.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import gammaln

from statspai.regression._rank_likelihood import _exact_stage


@pytest.mark.parametrize("m", [1, 20, 500])
@pytest.mark.parametrize("d", [2, 5, 6, 15, 30, 60, 150, 1000])
def test_equal_scores_give_the_binomial_coefficient(d, m):
    n = d + m
    got, _, _ = _exact_stage(
        np.zeros(n), np.zeros((n, 1)), np.arange(d), np.arange(d, n)
    )
    want = gammaln(d + 1) + gammaln(m + 1) - gammaln(n + 1)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=2e-11)


@pytest.mark.parametrize("spread", [0.5, 6.0])
@pytest.mark.parametrize("d", [4, 25, 90])
def test_gradient_and_hessian_are_the_derivatives(d, spread):
    """Also with scores that differ by many orders of magnitude."""
    rng = np.random.default_rng(d)
    X = rng.normal(size=(d + 40, 2)) * [spread, 1.0]
    b = np.array([0.7, -0.4])
    tied, below = np.arange(d), np.arange(d, d + 40)

    def stage(beta):
        return _exact_stage(X @ beta, X, tied, below)

    _, grad, hess = stage(b)
    h = 1e-5
    for j, step in enumerate(np.eye(2) * h):
        up, down = stage(b + step), stage(b - step)
        np.testing.assert_allclose((up[0] - down[0]) / (2 * h), grad[j], rtol=1e-6)
        np.testing.assert_allclose((up[1] - down[1]) / (2 * h), hess[j], rtol=1e-6)
