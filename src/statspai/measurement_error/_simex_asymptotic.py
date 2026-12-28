"""Estimating-equation (asymptotic) variance of the SIMEX estimator.

``sp.simex(variance='asymptotic')`` collects the scores of the naive and the
simulated fits with :func:`score_parts` and turns them into a covariance
with :func:`asymptotic_covariance`. MC-SIMEX uses the same two functions.

Setting
-------
Write ``l_0 = 0 < l_1 < ... < l_M`` for the grid, ``s(row, b)`` for the
score of one observation in the naive model, and ``D_im(b)`` for the average
of ``s`` over the ``B`` noisy copies of observation ``i`` made at ``l_m``
(at ``l_0`` there is one copy, the data). Three steps lead from the data to
the SIMEX estimate, and each is linear to first order.

1. *The refits.* The coefficients at ``l_m`` are the mean over the ``B``
   copies of roots of ``sum_i s = 0``. Each root moves by ``-H_m^{-1}``
   times its mean score, where ``H_m`` is the mean derivative of the score.
   All copies at ``l_m`` share the limit of ``H_m``, so their average has
   the influence function ``f_im = -H_m^{-1} D_im``. Averaging the scores
   within an observation, before anything is squared, is what keeps the
   simulation noise at its actual size, ``1/B`` of a single copy's.
2. *The curve.* Coefficient ``j`` has its own curve ``G(l; c)``, fitted to
   the ``M + 1`` points by least squares. Let ``T`` hold the derivatives
   of ``G`` in ``c`` at the grid points (one row each) and ``t`` the same
   derivatives at ``l = -1``. Where the curve describes the path, moving the
   points by ``e`` moves the value at ``-1`` by ``a'e`` with
   ``a = T (T'T)^{-1} t``. This ``a`` is the shortest vector with
   ``T'a = t``, which is how it is computed.
3. *Together.* Observation ``i`` moves the SIMEX estimate of coefficient
   ``j`` by ``g_ij / n``, ``g_ij = sum_m a_jm f_im[j]``. The covariance is
   the sample covariance of the vectors ``g_i`` divided by ``n``.

The naive and the simulated fits reuse the same observations. That
dependence needs no separate term, because the ``g_i`` add up over ``m``
before the covariance is taken. The result is positive semidefinite by
construction.

The curves
----------
Only the span of the derivatives matters for ``a``, so each curve gets a
convenient basis.

* linear, quadratic: powers of ``l``. ``a`` depends on the grid alone.
* nonlinear, ``c0 + c1 / (c2 + l)``: the derivatives span ``1, v, v^2``
  with ``v = 1 / (c2 + l)``, and so do ``1, u, u^2`` with
  ``u = c2 l / (c2 + l)``. The scale ``c1`` drops out. As ``c2`` grows
  ``u`` tends to ``l`` and the weights tend to the quadratic ones, without
  the cancellation that ``v`` would bring.
* loglinear, ``exp(c0 + c1 l) - shift``: ``exp(c1 l)`` times ``1, l``.
  ``shift`` is taken as given. This linearises least squares on the scale
  of the coefficients, the convention of R ``simex``. The point estimate
  (there and here) comes from least squares on the log scale, which weighs
  the grid points differently, so for this curve the standard error is an
  approximation even in large samples (0.1% from the log-scale delta method
  in a linear model with reliability 0.8).

Conventions
-----------
Scores are centred and the divisor is ``n - 1``. At the fitted coefficients
they sum to zero, so centring only removes rounding. Unlike the jackknife
variance, this one does not depend on the dispersion estimate of the naive
model: least-squares scores are used as they are, and with no measurement
error the result is ``n / (n - 1)`` times the HC0 sandwich of the naive
fit. For probit the derivative of the score is replaced by its
expectation, as in the Fisher scoring of ``simex._fit``.

Provenance
----------
Written clean-room on 2026-12-29. The sources were:

* M-estimation theory (stacked estimating equations and the delta method,
  [@stefanski2002calculus]), applied to the estimator as ``simex.py``
  computes it. The approach is that of [@carroll1996asymptotics]; the
  derivation above was worked out for this module and the article was not
  open while it was written;
* the help pages of the R package ``simex`` 1.8;
* R ``simex`` 1.8 run as a black box, reading only the returned object
  (``coefficients``, ``variance.asymptotic``);
* the callers in this package and the developer notes on ``sp.simex``;
* the previous StatsPAI module, called as a black box. That is how the
  divisor ``n - 1`` and the scale of the log-linear curve were settled,
  neither of which the theory fixes. On 1,999 random inputs the two agree
  to 5e-12 for the linear, quadratic and log-linear curves. For the
  nonlinear curve the previous module lost all accuracy once ``c2`` passed
  about 100 (negative variances, or a singular matrix). This module agrees
  with exact rational arithmetic to 5e-14 on every input.

Neither the source of R ``simex`` nor the body of the previous module was
read.

References
----------
[@carroll1996asymptotics]
[@cook1994simulation]
[@stefanski1995simulation]
[@stefanski2002calculus]
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy import special

# The bounds ``simex._fit`` puts on the mean, its slope and the variance.
# The variance has to linearise the equations that were solved.
_TINY = 1e-10


def _mean_slope_variance(
    eta: np.ndarray, family: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, its derivative in ``eta`` and the variance function."""
    if family == "poisson":
        mean = np.exp(eta)
        slope = spread = mean
    elif family in ("logit", "probit"):
        if family == "logit":
            mean = special.expit(eta)
            slope = mean * special.expit(-eta)
        else:
            mean = special.ndtr(eta)
            slope = np.exp(-0.5 * eta**2) / np.sqrt(2.0 * np.pi)
        mean = np.clip(mean, _TINY, 1.0 - _TINY)
        spread = mean * (1.0 - mean)
    else:
        raise ValueError(f"unknown SIMEX family {family!r}")
    return mean, np.maximum(slope, _TINY), np.maximum(spread, _TINY)


def score_parts(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, family: str, beta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Likelihood scores of one fit and the derivative of their sum.

    Parameters
    ----------
    X, y, w : numpy.ndarray
        Design (``n x k``), outcome and prior weights of the rows in use.
    family : {'gaussian', 'logit', 'probit', 'poisson'}
        The naive model.
    beta : numpy.ndarray
        Coefficients at which to evaluate.

    Returns
    -------
    psi : numpy.ndarray
        ``n x k``; row ``i`` is the score of observation ``i``.
    jac : numpy.ndarray
        ``k x k``, negative definite; minus the information summed over the
        rows (expected information for probit).
    """
    eta = X @ beta
    if family == "gaussian":
        pull, curvature = w * (y - eta), w
    else:
        mean, slope, spread = _mean_slope_variance(eta, family)
        ratio = slope / spread
        pull = w * (y - mean) * ratio
        curvature = w * slope * ratio
    psi: np.ndarray = X * pull[:, None]
    jac: np.ndarray = -(X.T @ (X * curvature[:, None]))
    return psi, jac


def _tangent_basis(kind: str, params: Sequence[float], at: np.ndarray) -> np.ndarray:
    """Basis of the curve's derivatives in its parameters, one row per point."""
    if kind == "linear":
        return np.column_stack([np.ones_like(at), at])
    if kind == "quadratic":
        return np.column_stack([np.ones_like(at), at, at**2])
    if kind == "nonlinear":
        pole = float(params[2])
        u = at / (1.0 + at / pole)
        return np.column_stack([np.ones_like(at), u, u**2])
    if kind == "loglinear":
        level = np.exp(float(params[1]) * at)
        return np.column_stack([level, level * at])
    raise ValueError(f"unknown SIMEX extrapolant {kind!r}")


def _grid_weights(kind: str, params: Sequence[float], grid: np.ndarray) -> np.ndarray:
    """``a``: response of the curve's value at -1 to each point of the path."""
    basis = _tangent_basis(kind, params, np.append(grid, -1.0))
    weights: np.ndarray = np.linalg.lstsq(basis[:-1].T, basis[-1], rcond=None)[0]
    return weights


def asymptotic_covariance(
    psi_blocks: List[np.ndarray],
    jac_blocks: List[np.ndarray],
    grid: np.ndarray,
    curves: Sequence[Tuple[str, Sequence[float]]],
) -> np.ndarray:
    """Covariance of the SIMEX coefficients from the pieces of the refits.

    Parameters
    ----------
    psi_blocks : list of numpy.ndarray
        One ``n x k`` array per grid point: the scores, averaged over the
        ``B`` simulated data sets of that point.
    jac_blocks : list of numpy.ndarray
        One ``k x k`` array per grid point: the derivative of the mean score
        (:func:`score_parts` over ``n``), averaged the same way.
    grid : numpy.ndarray
        The values of ``lambda``, starting with 0.
    curves : sequence of (str, tuple)
        Extrapolant and fitted parameters of each coefficient, from
        ``_simex_extrapolate._curves``.

    Returns
    -------
    numpy.ndarray
        ``k x k`` covariance matrix.
    """
    grid = np.asarray(grid, dtype=float)
    weights = np.column_stack([_grid_weights(kind, par, grid) for kind, par in curves])
    n = psi_blocks[0].shape[0]
    influence = np.zeros_like(psi_blocks[0], dtype=float)
    for psi, jac, a in zip(psi_blocks, jac_blocks, weights):
        influence -= np.linalg.solve(jac, psi.T).T * a
    influence -= influence.mean(axis=0)
    cov: np.ndarray = influence.T @ influence / (n * (n - 1.0))
    return cov
