"""Interval for the replay-corrected p-value.

Inverts one-sided signed-likelihood-ratio tests, maximising over the
nuisance parameter inside a Clopper-Pearson rectangle (Berger-Boos).
Translated from ``code/lib/replay.R`` (``replay_interval_lr``) in the
replication package of Gunsilius, Van Dijcke and Wüthrich
[@gunsilius2026inference], which carries this notice:

    Copyright (c) 2026 Florian Gunsilius, David Van Dijcke and
    Kaspar Wüthrich. MIT License.

Notation follows the original: ``x1`` of ``n1`` tail replays and ``x0``
of ``n0`` body replays select the analysis, ``w`` is the uncorrected
p-value and ``t`` a candidate for the corrected one.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
from scipy import special

from .._deferred import stats

Event = Callable[[float, float], float]
_ROOT_TOL = 1e-5
_NUISANCE_TOL = 1e-5
_MAX_BOXES = 1024
_MAX_CELLS = 512
_GUARD = 1e-10
_STAT_GUARD = 1e-7


def _xlog(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(special.xlogy(x, p))


def _stat(
    i: np.ndarray, n1: int, j: np.ndarray, n0: int, t: float, w: float
) -> np.ndarray:
    """Signed root of the likelihood ratio for corrected p-value ``t``."""
    i, j = np.broadcast_arrays(np.asarray(i, float), np.asarray(j, float))
    if t == 0:
        return np.where(i == 0, 0.0, np.inf)
    if t == 1:
        return np.where(j == 0, 0.0, -np.inf)
    a, b = t * (1 - w), (1 - t) * w
    c1, c0 = a / max(a, b), b / max(a, b)
    k = i + j
    qa = c1 * c0 * (n1 + n0)
    qb = c1 * (n1 + j) + c0 * (n0 + i)
    disc = np.maximum(0.0, qb * qb - 4 * qa * k)
    z = np.clip(np.where(k == 0, 0.0, 2 * k / (qb + np.sqrt(disc))), 0.0, 1.0)
    p1, p0 = c1 * z, c0 * z
    fit = _xlog(i, p1) + _xlog(n1 - i, 1 - p1) + _xlog(j, p0) + _xlog(n0 - j, 1 - p0)
    sat = (
        _xlog(i, i / n1)
        + _xlog(n1 - i, 1 - i / n1)
        + _xlog(j, j / n0)
        + _xlog(n0 - j, 1 - j / n0)
    )
    direction = np.sign((1 - t) * w * (i / n1) - t * (1 - w) * (j / n0))
    out = direction * np.sqrt(np.maximum(0.0, 2 * (sat - fit)))
    return np.where((k == 0) | (direction == 0), 0.0, out)


def _event(
    x1: int,
    n1: int,
    x0: int,
    n0: int,
    lo: float,
    hi: float,
    w: float,
    greater: bool,
    j: np.ndarray,
) -> Event:
    """Upper bound, over ``t`` in [lo, hi], of the tail event's probability.

    ``j`` holds the body counts that carry probability (:func:`_support`).
    """
    obs = float(_stat(np.array(x1), n1, np.array(x0), n0, hi if greater else lo, w))
    at = lo if greater else hi

    def inside(i: np.ndarray) -> np.ndarray:
        s = _stat(i, n1, j, n0, at, w)
        z = s >= obs - _STAT_GUARD if greater else s <= obs + _STAT_GUARD
        return np.asarray(z | np.isnan(s))

    left: np.ndarray = np.full(len(j), -1)
    right: np.ndarray = np.full(len(j), n1 + 1)
    while np.any(right - left > 1):
        mid = (left + right) // 2
        yes = inside(np.clip(mid, 0, n1))
        active = right - left > 1
        to_right = active & (yes if greater else ~yes)
        to_left = active & ~to_right
        right = np.where(to_right, mid, right)
        left = np.where(to_left, mid, left)
    cut = right if greater else left
    # P(X >= cut) or P(X <= cut) for X ~ Binomial(n1, p).
    if greater:
        sure, never = cut <= 0, cut > n1
        a, b = cut, n1 - cut + 1
    else:
        sure, never = cut >= n1, cut < 0
        a, b = n1 - cut, cut + 1
    mixed = ~(sure | never)
    log_choose = (
        special.gammaln(n0 + 1) - special.gammaln(j + 1) - special.gammaln(n0 - j + 1)
    )

    def probability(p1: float, p0: float) -> float:
        tails = np.where(sure, 1.0, 0.0)
        tails[mixed] = special.betainc(a[mixed], b[mixed], p1 if greater else 1 - p1)
        mass = np.exp(log_choose + special.xlogy(j, p0) + special.xlog1py(n0 - j, -p0))
        return float(np.dot(mass, tails))

    return probability


def _sup(
    t: float,
    w: float,
    greater: bool,
    c1: Tuple[float, float],
    c0: Tuple[float, float],
    event: Event,
    alpha: float,
    beta: float,
) -> float:
    """Upper bound of the event's probability over the nuisance ray."""
    a, b = (1 - t) * w, t * (1 - w)
    if a == 0:
        if greater:
            return min(1.0, event(c1[1], c0[0]) + _GUARD)
        return 0.0 if c0[0] > 0 else min(1.0, event(c1[0], 0.0) + _GUARD)
    r = b / a
    if not np.isfinite(r):
        return 1.0
    if greater:
        start = (np.inf if c1[0] > 0 else 0.0) if r == 0 else c1[0] / r
        lo, hi = max(c0[0], start), c0[1]
    else:
        lo, hi = c0[0], min(c0[1], np.inf if r == 0 else c1[1] / r)

    def a1(v: float) -> float:
        return min(c1[1], r * v) if greater else max(c1[0], r * v)

    if lo > hi:
        return 0.0

    def at(v: float) -> float:
        return event(a1(v), v)

    def bound(low: float, high: float) -> float:
        return event(a1(high), low) if greater else event(a1(low), high)

    los, his, ubs = [lo], [hi], [bound(lo, hi)]
    lower = max(at(lo), at(hi), at((lo + hi) / 2))
    while True:
        upper = min(1.0, max(ubs) + _GUARD)
        if not np.isfinite(upper):
            return 1.0
        if (
            upper + beta < alpha
            or lower - _GUARD + beta >= alpha
            or upper - lower <= _NUISANCE_TOL
            or len(ubs) >= _MAX_BOXES
        ):
            return upper
        k = int(np.argmax(ubs))
        m, high = (los[k] + his[k]) / 2, his[k]
        if m in (los[k], high):
            return upper
        his[k], ubs[k] = m, bound(los[k], m)
        los.append(m)
        his.append(high)
        ubs.append(bound(m, high))
        lower = max(lower, at(m))


def _edge(bound: Event, greater: bool, alpha: float) -> float:
    """Outermost value that cannot be excluded at level ``alpha``."""
    stack: List[Tuple[float, float]] = [(0.0, 1.0)]
    seen = 0
    while stack:
        lo, hi = stack.pop()
        outer = lo if greater else hi
        if seen >= _MAX_CELLS:
            return outer
        seen += 1
        if bound(lo, hi) < alpha:
            continue
        m = (lo + hi) / 2
        if hi - lo <= _ROOT_TOL or m in (lo, hi):
            return outer
        halves = [(m, hi), (lo, m)]
        stack.extend(halves if greater else halves[::-1])
    return 1.0 if greater else 0.0


def _rectangle(x: int, n: int, error: float) -> Tuple[float, float]:
    lower = 0.0 if x == 0 else float(stats.beta.ppf(error, x, n - x + 1))
    upper = 1.0 if x == n else float(stats.beta.ppf(1 - error, x + 1, n - x))
    return max(0.0, lower - _GUARD), min(1.0, upper + _GUARD)


def _support(n0: int, c0: Tuple[float, float]) -> np.ndarray:
    """Body counts outside which every p0 in the rectangle puts a mass
    below 2e-14. The authors' code sums over all counts; what is left out
    is far below the 1e-10 added to every bound, and the endpoints in
    ``tests/test_replay.py`` are unchanged."""
    first = max(0, int(stats.binom.ppf(1e-14, n0, c0[0])) - 1)
    last = min(n0, int(stats.binom.isf(1e-14, n0, c0[1])) + 1)
    return np.arange(first, last + 1)


def corrected_interval(
    w: float, x1: int, n1: int, x0: int, n0: int, gamma: float
) -> Tuple[float, float]:
    """Two-sided ``1 - gamma`` interval for the corrected p-value."""
    beta = gamma / 20
    c1, c0 = _rectangle(x1, n1, beta / 4), _rectangle(x0, n0, beta / 4)

    j = _support(n0, c0)

    def edge(greater: bool) -> float:
        def bound(lo: float, hi: float) -> float:
            event = _event(x1, n1, x0, n0, lo, hi, w, greater, j)
            top = _sup(
                hi if greater else lo, w, greater, c1, c0, event, gamma / 2, beta
            )
            return min(1.0, beta + top)

        return _edge(bound, greater, gamma / 2)

    ends = sorted((edge(True), edge(False)))
    return ends[0], ends[1]
