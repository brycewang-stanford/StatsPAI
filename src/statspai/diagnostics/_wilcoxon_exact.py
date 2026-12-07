"""Exact sensitivity bounds for the Wilcoxon signed-rank statistic.

Under hidden bias of at most ``Gamma`` the upper bound on the one-sided
p-value of the signed-rank test compares the observed statistic with the
distribution of ``T = sum_i r_i B_i``, where the ``B_i`` are independent
``Bernoulli(Gamma / (1 + Gamma))`` and ``r_i`` are the ranks of the absolute
pair differences. :func:`exact_upper_tail` computes ``P(T >= t)`` exactly by
convolution, which is what R's ``DOS2::senWilcoxExact`` reports; the normal
approximation of :func:`statspai.rosenbaum_bounds` is its large-sample
version.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def _integer_scores(ranks: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ranks as integers and the factor they were multiplied by.

    Mid-ranks are multiples of one half, so doubling them is always enough.
    """
    for factor in (1.0, 2.0):
        scaled = ranks * factor
        rounded = np.rint(scaled)
        if np.all(np.abs(scaled - rounded) < 1e-9):
            return rounded.astype(np.int64), factor
    raise ValueError("exact Wilcoxon bound: ranks must be multiples of 1/2")


def exact_upper_tail(ranks: np.ndarray, positive: np.ndarray, p: float) -> float:
    """``P(sum_i r_i B_i >= T_obs)`` with ``B_i ~ Bernoulli(p)`` independent.

    ``T_obs`` is the sum of ``ranks`` where ``positive`` is true. Ranks of
    zero (Pratt's treatment of zero differences) contribute nothing.
    """
    ranks = np.asarray(ranks, dtype=float)
    scores, factor = _integer_scores(ranks)
    t_obs = int(np.rint(float(np.sum(ranks[positive])) * factor))
    scores = np.sort(scores[scores > 0])
    total = int(scores.sum())
    dist = np.zeros(total + 1)
    dist[0] = 1.0
    reach = 0
    q = 1.0 - p
    for s in scores:
        s = int(s)
        new_reach = reach + s
        shifted = dist[: reach + 1] * p
        dist[: reach + 1] *= q
        dist[s : new_reach + 1] += shifted
        reach = new_reach
    if t_obs <= 0:
        return 1.0
    if t_obs > total:
        return 0.0
    return float(min(1.0, np.sum(dist[t_obs:])))


def boundary(rejected: Callable[[float], bool], lo: float, hi: float) -> float:
    """The shift at which a test that rejects small shifts stops rejecting.

    ``rejected`` must be true up to some point of ``[lo, hi]`` and false
    after it. Returns ``-inf`` when it is false already at ``lo`` and
    ``inf`` when it is still true at ``hi`` (no finite end); otherwise the
    middle of the final bisection bracket, which is the jump point of the
    step function to within ``1e-13`` relative.
    """
    if not rejected(lo):
        return float("-inf")
    if rejected(hi):
        return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if rejected(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(lo), abs(hi)):
            break
    return 0.5 * (lo + hi)
