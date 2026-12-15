"""Order-statistic rules of conformal prediction, shared by
``sp.conformal_regression`` and ``sp.inferences``.

* split conformal: the ``ceil((1 - alpha)(n + 1))``-th smallest score of the
  ``n`` calibration rows [@lei2018distribution];
* jackknife+ and CV+: the ``floor(alpha (n + 1))``-th smallest of
  ``mu_{-i}(x) - r_i`` and the ``ceil((1 - alpha)(n + 1))``-th smallest of
  ``mu_{-i}(x) + r_i``, ``mu_{-i}`` the fit without (the fold of) row ``i``
  and ``r_i`` its absolute residual there [@barber2021predictive].

An end whose rank falls outside ``1..n`` is infinite.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["fold_labels", "order_statistic_rank", "plus_interval", "split_quantile"]

# alpha (n + 1) is often a whole number that floating point misses by an ulp
_ROUND = 1e-9


def order_statistic_rank(n: int, alpha: float) -> Tuple[int, int]:
    """``(floor(alpha (n + 1)), ceil((1 - alpha)(n + 1)))``."""
    low = int(np.floor(alpha * (n + 1) + _ROUND))
    return low, n + 1 - low


def split_quantile(scores: np.ndarray, alpha: float) -> float:
    """The conformal quantile of the calibration scores."""
    scores = np.sort(np.asarray(scores, dtype=float))
    _, k = order_statistic_rank(len(scores), alpha)
    return float(scores[k - 1]) if k <= len(scores) else float("inf")


def plus_interval(
    left_out: np.ndarray, residual: np.ndarray, alpha: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Jackknife+ / CV+ interval at ``m`` points.

    ``left_out[j, i]`` is the prediction at point ``j`` of the model fitted
    without row ``i`` (or its fold), ``residual[i]`` the absolute residual
    of row ``i`` under that model.
    """
    n = len(residual)
    k_low, k_high = order_statistic_rank(n, alpha)
    low = np.sort(left_out - residual[None, :], axis=1)
    high = np.sort(left_out + residual[None, :], axis=1)
    m = left_out.shape[0]
    lower = low[:, k_low - 1] if k_low >= 1 else np.full(m, -np.inf)
    upper = high[:, k_high - 1] if k_high <= n else np.full(m, np.inf)
    return lower, upper


def fold_labels(n: int, folds: int, rng: np.random.Generator) -> np.ndarray:
    """A random assignment of ``n`` rows to folds of (nearly) equal size;
    with ``folds = n`` every row is its own fold."""
    labels = np.arange(n) % folds
    return np.asarray(rng.permutation(labels))
