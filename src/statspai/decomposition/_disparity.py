"""Estimators behind :func:`statspai.disparity_decompose`.

Causal decomposition of a disparity between a comparison group
(``G = 1``) and a reference group (``G = 0``) in the sense of Jackson and
VanderWeele (2018): how much of the disparity would remain if the
mediator's distribution in the comparison group were made equal to the
reference group's, given the covariates. Park, Kang and Lee (2024) review
the estimators; two are implemented here with the specification of R
``causal.decomp`` for a continuous mediator and a continuous outcome:

* :func:`pocr` -- product of coefficients. With covariates ``C`` (centred),
  intermediate confounders ``S``,

  .. code-block:: text

      M = a0 + a1 G + a2 C + e_m
      Y = b0 + b1 G + b2 S + b3 M + b4 G M + b5 C + e_y

  the disparity reduction is ``a1 (b3 + b4)``; the initial disparity is
  the coefficient of ``G`` in ``Y ~ G + C``; the remaining disparity is
  their difference. Deterministic.

* :func:`smi` -- single-mediator imputation. The initial disparity is
  ``E[Y | G=1, c] - E[Y | G=0, c]`` at the centred covariates, each the
  intercept of a regression of ``Y`` on ``C`` within the group. For each
  unit of the comparison group a mediator value is drawn from the fitted
  mediator model with ``G`` set to 0 (normal errors with the model's
  residual standard deviation), the outcome is predicted from the outcome
  model with that value, and ``E[Y(G_m(0)) | G=1, c]`` is the intercept of
  a regression of the predictions on ``C`` among the comparison group.
  One draw per unit, so the estimate is random.

Both are conditional on the covariates at their sample means.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = _lstsq(X, y, rcond=None)
    return np.asarray(beta)


def _design(*blocks: np.ndarray) -> np.ndarray:
    n = blocks[0].shape[0]
    cols = [np.ones((n, 1))]
    for b in blocks:
        b = np.asarray(b, dtype=float)
        cols.append(b.reshape(n, -1))
    return np.hstack(cols)


def _group_intercept(y: np.ndarray, C: np.ndarray) -> float:
    """Intercept of ``y ~ C``: the fitted mean at ``C = 0``."""
    return float(_ols(y, _design(C))[0])


def _outcome_fit(
    Y: np.ndarray, G: np.ndarray, M: np.ndarray, S: np.ndarray, C: np.ndarray
) -> np.ndarray:
    # columns: 1, G, S..., M, G*M, C...
    X = _design(G, S, M, G * M, C)
    return _ols(Y, X)


def _outcome_predict(
    beta: np.ndarray, G: np.ndarray, M: np.ndarray, S: np.ndarray, C: np.ndarray
) -> np.ndarray:
    return np.asarray(_design(G, S, M, G * M, C) @ beta)


def pocr(
    Y: np.ndarray,
    G: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
) -> Dict[str, float]:
    """Product-of-coefficients estimator (see module docstring)."""
    Cc = C - C.mean(axis=0, keepdims=True)
    initial = float(_ols(Y, _design(G, Cc))[1])
    a = _ols(M, _design(G, Cc))
    b = _outcome_fit(Y, G, M, S, Cc)
    k_s = S.shape[1]
    b_m = float(b[2 + k_s])
    b_gm = float(b[3 + k_s])
    reduction = float(a[1]) * (b_m + b_gm)
    return {
        "initial": initial,
        "reduction": reduction,
        "remaining": initial - reduction,
        "mediator_gap": float(a[1]),
        "mediator_slope_comparison": b_m + b_gm,
    }


def smi(
    Y: np.ndarray,
    G: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Single-mediator-imputation estimator (see module docstring)."""
    Cc = C - C.mean(axis=0, keepdims=True)
    g1 = G == 1
    g0 = ~g1
    e_y1 = _group_intercept(Y[g1], Cc[g1])
    e_y0 = _group_intercept(Y[g0], Cc[g0])
    initial = e_y1 - e_y0

    Xm = _design(G, Cc)
    a = _ols(M, Xm)
    resid = M - Xm @ a
    df = M.shape[0] - _matrix_rank(Xm)
    sigma = float(np.sqrt(resid @ resid / df))
    b = _outcome_fit(Y, G, M, S, Cc)

    n1 = int(g1.sum())
    m_mean = _design(np.zeros(n1), Cc[g1]) @ a
    m_draw = m_mean + rng.normal(0.0, sigma, size=n1)
    y_cf = _outcome_predict(b, np.ones(n1), m_draw, S[g1], Cc[g1])
    e_cf = _group_intercept(y_cf, Cc[g1])
    remaining = e_cf - e_y0
    return {
        "initial": initial,
        "reduction": initial - remaining,
        "remaining": remaining,
        "mediator_sigma": sigma,
    }


def resolve_seed(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)
