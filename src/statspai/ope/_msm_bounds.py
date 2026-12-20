"""Bounds on a policy value under the marginal sensitivity model.

Notation: row ``i`` carries the reward ``r``, the target probability ``v`` of
the logged action, and its nominal logging probability ``e``. The marginal
sensitivity model lets the odds of the true logging probability differ from
the nominal odds by a factor in ``[1/gamma, gamma]``, so the inverse
probability ``w`` ranges over

    ``1 + (1 - e) / (gamma e)  <=  w  <=  1 + gamma (1 - e) / e``.

:func:`hajek_upper` maximises ``sum(w v r) / sum(w v)`` over that box, a
linear-fractional program that a sort solves. :func:`balanced_upper` adds, for
every action, the constraints that ``w`` and ``1 / e`` give the same weighted
total of 1 and of a quantile of the reward [@dorn2023sharp], which turns the
problem into a linear program whose dual is a weighted quantile regression.
Lower bounds are the negated upper bounds of ``-r``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core._collinear import independent_columns
from ..regression.quantile import _qreg_fit

__all__ = [
    "weight_box",
    "hajek_upper",
    "ratio_box_upper",
    "conditional_quantile",
    "balanced_upper",
]

#: a quantile that varies less than this share of its size is a constant, and
#: balancing it adds nothing to balancing 1
_CONSTANT = 1e-9


def weight_box(e: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Range of the inverse logging probability under the odds-ratio model."""
    odds = (1.0 - e) / e
    return 1.0 + odds / gamma, 1.0 + odds * gamma


def ratio_box_upper(r: np.ndarray, v: np.ndarray, e: np.ndarray, gamma: float) -> float:
    """Unnormalised mean with each ratio ``w e`` free in ``[1/gamma, gamma]``."""
    factor = np.where(r >= 0, gamma, 1.0 / gamma)
    return float(np.mean(factor * v / e * r))


def hajek_upper(r: np.ndarray, v: np.ndarray, e: np.ndarray, gamma: float) -> float:
    """Largest ``sum(w v r) / sum(w v)`` with every ``w`` in its box.

    The maximiser gives the large weight to the rewards above some cut and
    the small weight to the others, so the best of the ``n + 1`` cuts is the
    optimum.
    """
    lo, hi = weight_box(e, gamma)
    order = np.argsort(-r, kind="stable")
    r, lo, step = r[order], (lo * v)[order], ((hi - lo) * v)[order]
    num = np.sum(lo * r) + np.concatenate([[0.0], np.cumsum(step * r)])
    den = np.sum(lo) + np.concatenate([[0.0], np.cumsum(step)])
    return float(np.max(num / den))


def _check_fit(
    y: np.ndarray, H: np.ndarray, c: Optional[np.ndarray], tau: float
) -> np.ndarray:
    """Coefficients that minimise ``sum(c * check_tau(y - H b))``.

    ``c = None`` is equal weights. Rewards and columns are put on a unit
    scale first, so the solver does not see the units of the data. A
    dependent column gets a zero coefficient.
    """
    keep, _ = independent_columns(
        H, ["Intercept"] + [f"h{j}" for j in range(1, H.shape[1])]
    )
    size = np.abs(H[:, keep]).max(axis=0)
    centre = float(np.median(y))
    spread = float(np.abs(y - centre).max())
    beta = np.zeros(H.shape[1])
    if spread <= 1e-14 * abs(centre):
        beta[0] = centre
        return beta
    weight = np.ones(y.size) if c is None else c / c.max()
    b = _qreg_fit(
        weight * (y - centre) / spread, weight[:, None] * H[:, keep] / size, tau
    )
    beta[keep] = b * spread / size
    beta[0] += centre
    return beta


def conditional_quantile(
    r: np.ndarray, groups: Sequence[np.ndarray], X: Optional[np.ndarray], tau: float
) -> np.ndarray:
    """Linear quantile regression of ``r`` on ``X``, one fit per action.

    ``X`` has no intercept column; ``None`` fits a constant per action.
    Returns the fitted quantile of every row.
    """
    out = np.empty(r.size)
    for rows in groups:
        one = np.ones((rows.size, 1))
        H = one if X is None else np.column_stack([one, X[rows]])
        out[rows] = H @ _check_fit(r[rows], H, None, tau)
    return out


def _check_loss(u: np.ndarray, tau: float) -> np.ndarray:
    return np.where(u >= 0, tau * u, (tau - 1.0) * u)


def balanced_upper(
    r: np.ndarray,
    v: np.ndarray,
    e: np.ndarray,
    gamma: float,
    groups: Sequence[np.ndarray],
    quantile: np.ndarray,
) -> float:
    """Largest ``sum(w v r) / sum(v / e)`` with balanced weights.

    Within each action the weights reproduce the nominal totals,
    ``sum(w v) = sum(v / e)`` and ``sum(w v q) = sum(v q / e)`` with ``q`` the
    fitted quantile at ``gamma / (1 + gamma)``. Writing
    ``w = lo + t (hi - lo)`` with ``t`` in ``[0, 1]``, the program is the dual
    of the quantile regression of ``r`` on ``(1, q)`` with weights
    ``v (1 - e) / e``, so its value is the nominal estimate plus
    ``(gamma - 1 / gamma)`` times the minimised check loss.
    """
    tau = gamma / (1.0 + gamma)
    cost = v * (1.0 - e) / e
    loss: List[float] = []
    for rows in groups:
        rows = rows[cost[rows] > 0]
        if rows.size == 0:
            continue
        y, q, c = r[rows], quantile[rows], cost[rows]
        H = np.ones((rows.size, 1))
        if np.ptp(q) > _CONSTANT * max(float(np.abs(q).max()), np.ptp(y)):
            H = np.column_stack([H, q])
        fitted = H @ _check_fit(y, H, c, tau)
        loss.append(float(np.sum(c * _check_loss(y - fitted, tau))))
    nominal = float(np.sum(v * r / e))
    total = float(np.sum(v / e))
    return (nominal + (gamma - 1.0 / gamma) * sum(loss)) / total
