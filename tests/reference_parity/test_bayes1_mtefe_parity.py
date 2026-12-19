"""``sp.policy_weight_observed_prte`` against Stata ``mtefe, prte()``.

Carneiro, Heckman and Vytlacil's PRTE weight for the policy that moves
every propensity score by ``shift`` is
``w(u) = [F_P(u) - F_P(u - shift)] / shift``. Stata ``mtefe`` (SSC) stores
its estimate at the 99 support points 0.01, ..., 0.99 in ``e(weightsprte)``.
Run as a black box (``_fixtures/_generate_bayes1_mtefe_Stata.do``, Stata 18
MP, mtefe 20190513) on ``_fixtures/bayes1_mte.csv`` with the policies
``p + 0.1`` and ``p - 0.1``, its numbers are the empirical distribution
function version of that formula divided by 99, in both directions.

Two conventions separate the functions, both located and pinned below:

* StatsPAI smooths ``F_P`` with a Gaussian kernel (Scott's rule by
  default); ``mtefe`` uses the empirical distribution function. With the
  kernel switched off (``bw_method=1e-7``) StatsPAI reproduces ``mtefe``
  to 1e-9.
* For a contraction (``shift < 0``) StatsPAI returns the weights with a
  negative sign, ``mtefe`` (and the formula) non-negative ones. The sign
  cancels in ``BayesianMTEResult.policy_effect``, which divides by the
  integral of the weights.

The propensity scores are the probit scores Stata computed, so the first
stage is not part of the comparison.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
P = pd.read_csv(_FIX / "bayes1_mtefe_Stata_p.csv", float_precision="round_trip")[
    "p"
].to_numpy()
W = pd.read_csv(_FIX / "bayes1_mtefe_Stata_w.csv", float_precision="round_trip")
U = W["support"].to_numpy()
N_SUPPORT = 99


def test_fixture_is_the_one_the_generator_wrote():
    meta = (_FIX / "bayes1_mtefe_Stata_meta.txt").read_text(encoding="utf-8")
    assert "mtefe 20190513" in meta
    assert U.size == N_SUPPORT and P.size == 400
    # no score sits within the kernel width used below of a support point
    # or of a support point moved by the shift, so the step function is
    # evaluated away from its jumps
    gaps = np.abs(P[:, None] - np.concatenate([U, U - 0.1, U + 0.1])[None, :])
    assert gaps.min() > 1e-5


@pytest.mark.parametrize(
    "shift, col, sign", [(0.1, "w_up", 1.0), (-0.1, "w_down", -1.0)]
)
def test_empirical_cdf_weights_match_mtefe(shift, col, sign):
    w = sp.policy_weight_observed_prte(P, shift, bw_method=1e-7)(U)
    # counts of scores in an interval divided by n |shift|: exact up to the
    # division (observed 2e-13); mtefe spreads the weight over its 99
    # support points
    np.testing.assert_allclose(sign * w / N_SUPPORT, W[col].to_numpy(), rtol=1e-9)
    # the form policy_effect uses: weights divided by their integral
    np.testing.assert_allclose(
        w / np.trapezoid(w, U),
        W[col].to_numpy() / np.trapezoid(W[col].to_numpy(), U),
        rtol=1e-9,
    )


@pytest.mark.parametrize("shift", [0.1, -0.1])
def test_default_kernel_weights_are_the_smoothed_distribution_function(shift):
    """The default is the same formula with the kernel estimate of ``F_P``:
    a mixture of normal distribution functions with Scott's bandwidth
    ``n^(-1/5) sd(p)``. Closed form, written independently of
    ``scipy.stats.gaussian_kde``."""
    h = P.size ** (-0.2) * P.std(ddof=1)

    def cdf(x):
        return stats.norm.cdf((x[:, None] - P[None, :]) / h).mean(axis=1)

    expected = (cdf(U) - cdf(U - shift)) / shift
    got = sp.policy_weight_observed_prte(P, shift)(U)
    # the documented formula gives non-negative weights in both directions;
    # StatsPAI returns them with the sign of the shift
    np.testing.assert_allclose(np.sign(shift) * got, expected, rtol=1e-10, atol=1e-14)
