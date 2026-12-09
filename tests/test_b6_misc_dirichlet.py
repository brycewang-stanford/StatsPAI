"""sp.dirichlet_mle on a concentrated Dirichlet (Ramirez-Hassan ch. 3).

The bookmakers' implied probabilities of Liverpool vs Manchester City are
fitted by a Dirichlet whose precision sum(alpha) is about 5,400. Minka's
fixed point (the former algorithm) needed 89,025 iterations there and the
default maxiter=1000 stopped about 6% off; the Newton iteration converges in
a handful of steps.

Reference: Stata 18 MP, Mata Newton-Raphson on alpha with the analytic
Hessian solved by ``lusolve`` (independent of the Sherman-Morrison step used
in StatsPAI), started at alpha = (1000, 1000, 1000). Score at the solution
below 3e-14. Stata output:

    1599.01543567539  1342.60554829639  2482.99380437791
    ll 179.060593884191
    se 326.419254446376  274.076338391712  506.872534188121

Tolerance 1e-9 relative on alpha: the likelihood is nearly flat along the
precision direction, so rounding alone moves alpha by about 5e-12 between
Newton steps (seen in both implementations); 1e-9 is far below the 6% error
the old default produced.
"""

import warnings

import numpy as np
import pytest

import statspai as sp

ODDS = np.array(
    [
        [3.15, 4.05, 2.05],
        [3.4, 4.12, 2.09],
        [3.15, 3.75, 2.0],
        [3.15, 3.7, 2.08],
        [3.1, 3.75, 2.1],
        [3.1, 3.9, 2.05],
        [3.1, 3.75, 2.0],
        [3.25, 3.95, 2.12],
        [3.25, 3.95, 2.12],
        [3.2, 3.75, 2.05],
        [3.2, 4.0, 2.05],
        [3.1, 3.75, 2.1],
        [3.4, 3.87, 2.09],
        [3.15, 3.65, 2.05],
        [3.13, 3.78, 2.15],
        [3.2, 3.75, 2.1],
        [3.45, 3.91, 2.11],
        [3.34, 4.05, 2.05],
        [3.14, 3.69, 2.08],
        [3.25, 3.95, 2.12],
        [3.32, 3.8, 2.05],
        [3.25, 3.75, 2.1],
        [3.45, 3.91, 2.11],
        [3.25, 3.75, 2.05],
    ]
)
STATA_ALPHA = np.array([1599.01543567539, 1342.60554829639, 2482.99380437791])
STATA_LL = 179.060593884191
STATA_SE = np.array([326.419254446376, 274.076338391712, 506.872534188121])


def _probs():
    inv = 1.0 / ODDS
    return inv / inv.sum(axis=1, keepdims=True)


def test_concentrated_dirichlet_matches_stata_with_default_maxiter():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ConvergenceWarning at the default
        fit = sp.dirichlet_mle(_probs(), names=["liv", "draw", "man"])
    assert fit.converged
    assert fit.iterations <= 20
    np.testing.assert_allclose(fit.alpha.to_numpy(), STATA_ALPHA, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), STATA_SE, rtol=1e-9)
    assert fit.loglik == pytest.approx(STATA_LL, rel=1e-12)
    assert fit.model_info["algorithm"] == "newton"
    assert fit.model_info["fixed_point_steps"] == 0


def test_solution_is_a_stationary_point():
    """Known truth: the score n (psi(A) - psi(a_k) + s_k) vanishes at the MLE."""
    fit = sp.dirichlet_mle(_probs())
    scale = 24 * np.abs(fit.model_info["mean_log_share"].to_numpy()).max()
    assert fit.model_info["max_abs_score"] <= 1e-10 * scale


@pytest.mark.parametrize("seed", range(4))
def test_newton_agrees_with_the_fixed_point(seed):
    """Both algorithms solve the same concave problem; on a well-conditioned
    sample the fixed-point identity a_k = psi^{-1}(psi(A) + s_k) holds."""
    from scipy import special

    from statspai.mcmc.dirichlet import _inv_digamma

    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6))
    x = rng.dirichlet(rng.gamma(2.0, 2.0, size=k), size=400)
    fit = sp.dirichlet_mle(x)
    a = fit.alpha.to_numpy()
    s = fit.model_info["mean_log_share"].to_numpy()
    fp = _inv_digamma(special.digamma(a.sum()) + s)
    np.testing.assert_allclose(fp, a, rtol=1e-10)


def test_maxiter_too_small_still_warns():
    with pytest.warns(sp.exceptions.ConvergenceWarning):
        fit = sp.dirichlet_mle(_probs(), maxiter=1)
    assert not fit.converged
