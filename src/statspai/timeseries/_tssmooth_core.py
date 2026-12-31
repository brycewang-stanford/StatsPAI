"""Recursions and start-up rules of :func:`statspai.tssmooth`.

Each smoother follows ``[TS] tssmooth`` of Stata 18: the forecasting
equation, the rule for the initial values, and the updating equations.
The functions here take plain arrays and parameters; argument checking is
in :mod:`.tssmooth`.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .._deferred import optimize
from ..core._linalg import lstsq as _lstsq

# ---------------------------------------------------------------------------
# initial values
# ---------------------------------------------------------------------------


def half_sample(n: int) -> int:
    """Stata's default ``samp0``: the first half of the sample, ``n // 2``."""
    return n // 2


def half_years(n: int, period: int) -> int:
    """Stata's default number of years for ``shwinters`` starting values:
    half the number of (possibly incomplete) years, rounded down."""
    return int(np.ceil(n / period)) // 2


def line_on_time(x: np.ndarray) -> Tuple[float, float]:
    """Intercept and slope of ``x`` on time ``1, 2, ...``."""
    t = np.arange(1.0, x.size + 1.0)
    slope, intercept = np.polyfit(t, x, 1)
    return float(intercept), float(slope)


def seasonal_starts(
    x: np.ndarray,
    period: int,
    years: int,
    multiplicative: bool,
    line: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, np.ndarray]:
    """``a(0)``, ``b(0)`` and ``s(1 - L) .. s(0)`` from the first ``years``
    years (``[TS] tssmooth shwinters``, Methods and formulas).

    Multiplicative: ``b(0)`` from the first and last yearly means, ``a(0) =
    mean_1 - L b(0) / 2``, seasonal factors from the deviation-adjusted
    values, scaled to sum to ``L``. Additive: the regression of ``x`` on
    time and ``L`` seasonal dummies, ``a(0)`` the season-1 intercept and the
    seasonal terms relative to it. ``line`` replaces ``(a(0), b(0))``; the
    multiplicative factors, which are ratios to the trend, then use its slope.
    """
    L = period
    block = x[: years * L]
    if multiplicative:
        Y = block.reshape(years, L)
        means = Y.mean(axis=1)
        b0 = (means[-1] - means[0]) / ((years - 1) * L)
        a0 = means[0] - L / 2.0 * b0
        if line is not None:
            a0, b0 = line
        j = np.arange(1.0, L + 1.0)
        S = Y / (means[:, None] - ((L + 1) / 2.0 - j)[None, :] * b0)
        s = S.mean(axis=0)
        return float(a0), float(b0), s * L / s.sum()
    t = np.arange(1.0, block.size + 1.0)
    D = np.tile(np.eye(L), (years, 1))
    coef = _lstsq(np.column_stack([t, D]), block, rcond=None)[0]
    a0 = float(coef[1])
    seasonal = coef[1:] - a0
    if line is not None:
        return line[0], line[1], seasonal
    return a0, float(coef[0]), seasonal


def alternative_starts(
    x: np.ndarray, period: int, years: int, multiplicative: bool
) -> Tuple[float, float, np.ndarray]:
    """Stata's ``altstarts``: ``a(0)`` and ``b(0)`` from the regression of the
    first ``years`` years on time alone, the seasonal terms from the season
    means relative to the overall mean (ratios or differences)."""
    block = x[: years * period]
    a0, b0 = line_on_time(block)
    means = block.reshape(years, period).mean(axis=0)
    mu = block.mean()
    return a0, b0, means / mu if multiplicative else means - mu


def normalise_seasonal(
    level: float, slope: float, seasonal: np.ndarray, multiplicative: bool
) -> Tuple[float, float, np.ndarray]:
    """Seasonal terms with mean one (multiplicative) or zero (additive), the
    level (and slope) changed so that every forecast stays what it was."""
    m = float(seasonal.mean())
    if multiplicative:
        return level * m, slope * m, seasonal / m
    return level + m, slope, seasonal - m


# ---------------------------------------------------------------------------
# recursions: each returns (one-step forecasts, stored series, final state)
# ---------------------------------------------------------------------------


def run_exponential(
    x: np.ndarray, alpha: float, s0: float, horizon: int
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    n = x.size
    out = np.empty(n + horizon)
    s = s0
    for t in range(n):
        out[t] = s
        s = alpha * x[t] + (1.0 - alpha) * s
    out[n:] = s
    return out[:n].copy(), out, {"level": s}


def run_dexponential(
    x: np.ndarray, alpha: float, s1: float, s2: float, horizon: int
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    n = x.size
    out = np.empty(n + horizon)
    fc = np.empty(n)
    start = {"s1_0": s1, "s2_0": s2}
    ratio = alpha / (1.0 - alpha)
    for t in range(n):
        fc[t] = 2.0 * s1 - s2 + ratio * (s1 - s2)
        s1 = alpha * x[t] + (1.0 - alpha) * s1
        s2 = alpha * s1 + (1.0 - alpha) * s2
        out[t] = s2
    level, slope = 2.0 * s1 - s2, ratio * (s1 - s2)
    out[n:] = level + slope * np.arange(1.0, horizon + 1.0)
    return fc, out, {"level": level, "slope": slope, **start}


def run_hwinters(
    x: np.ndarray, alpha: float, beta: float, a: float, b: float, horizon: int
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    n = x.size
    out = np.empty(n + horizon)
    for t in range(n):
        out[t] = a + b
        a_new = alpha * x[t] + (1.0 - alpha) * (a + b)
        b = beta * (a_new - a) + (1.0 - beta) * b
        a = a_new
    out[n:] = a + b * np.arange(1.0, horizon + 1.0)
    return out[:n].copy(), out, {"level": a, "slope": b}


def run_shwinters(
    x: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    a: float,
    b: float,
    seasonal: np.ndarray,
    multiplicative: bool,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    n = x.size
    L = seasonal.size
    s = np.empty(n + L)
    s[:L] = seasonal  # s(1 - L) .. s(0)
    out = np.empty(n + horizon)
    for t in range(n):
        old = s[t]  # s(t - L)
        if multiplicative:
            out[t] = (a + b) * old
            a_new = alpha * x[t] / old + (1.0 - alpha) * (a + b)
        else:
            out[t] = a + b + old
            a_new = alpha * (x[t] - old) + (1.0 - alpha) * (a + b)
        b = beta * (a_new - a) + (1.0 - beta) * b
        a = a_new
        if multiplicative:
            s[t + L] = gamma * x[t] / a + (1.0 - gamma) * old
        else:
            s[t + L] = gamma * (x[t] - a) + (1.0 - gamma) * old
    last = s[n : n + L]  # s(T - L + 1) .. s(T)
    for k in range(1, horizon + 1):
        season = last[(k - 1) % L]
        trend = a + b * k
        out[n + k - 1] = trend * season if multiplicative else trend + season
    return out[:n].copy(), out, {"level": a, "slope": b, "seasonal": last.copy()}


# ---------------------------------------------------------------------------
# least-squares parameters
# ---------------------------------------------------------------------------


def minimise_sse(
    sse: Callable[[np.ndarray], float], k: int
) -> Tuple[np.ndarray, float]:
    """Smoothing parameters in ``[0, 1]^k`` that minimise ``sse``.

    A grid of starting points (Stata's ``0.5`` in every coordinate among
    them) is evaluated first; bounded quasi-Newton runs from the two best.
    """
    if k == 1:
        res = optimize.minimize_scalar(
            lambda a: sse(np.array([a])),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return np.array([float(res.x)]), float(res.fun)
    grid = [np.array(p) for p in itertools.product((0.1, 0.5, 0.9), repeat=k)]
    ranked = sorted(grid, key=sse)[:2]
    best_x: Optional[np.ndarray] = None
    best_f = np.inf
    for start in ranked:
        res = optimize.minimize(
            sse,
            start,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * k,
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000},
        )
        if res.fun < best_f:
            best_x, best_f = np.asarray(res.x, dtype=float), float(res.fun)
    assert best_x is not None
    return best_x, best_f


# ---------------------------------------------------------------------------
# nonlinear smoothers (tssmooth nl)
# ---------------------------------------------------------------------------


def running_median(x: np.ndarray, span: int, offset: int = 0) -> np.ndarray:
    """Running median of any span.

    Odd span: one value per input value, the window shrinking near the ends
    to the longest odd window that fits, so the end points are copied. Even
    span: the medians sit half-way between observations, the window shrinking
    to the longest even window that fits, and the two end values are copied.
    ``offset`` says where the input sits: 0 on the observations, 1 on the
    half-way points (one value more than there are observations). An even
    span moves from one to the other, so a pair of them returns a series of
    the original length, whose end values are the ends of the half-point
    series, copied.
    """
    n = x.size
    if span % 2:
        out = x.copy()
        h = span // 2
        for t in range(n):
            k = min(h, t, n - 1 - t)
            out[t] = np.median(x[t - k : t + k + 1])
        return out
    h = span // 2
    mids = np.empty(n - 1)
    for t in range(1, n):  # between x[t - 1] and x[t]
        k = min(h, t, n - t)
        mids[t - 1] = np.median(x[t - k : t + k])
    if offset:
        mids[0], mids[-1] = x[0], x[-1]
        return mids
    return np.asarray(np.r_[x[0], mids, x[-1]])


def hanning(x: np.ndarray) -> np.ndarray:
    """``(x[t-1] + 2 x[t] + x[t+1]) / 4``, end points copied."""
    out = x.copy()
    out[1:-1] = (x[:-2] + 2.0 * x[1:-1] + x[2:]) / 4.0
    return out


def _end_rule(end: float, inner: float, next_inner: float) -> float:
    """Median of the end value, its neighbour and the straight line through the
    next two, ``3 inner - 2 next_inner``. Written so that the extrapolation of
    a flat stretch is exactly its level: ``3 v - 2 v`` need not equal ``v`` in
    floating point, and the splitting operator compares values for equality."""
    return float(np.median([end, inner, inner + 2.0 * (inner - next_inner)]))


def end_point(z: np.ndarray) -> np.ndarray:
    """Tukey's end-point rule at both ends of the series."""
    out = z.copy()
    out[0] = _end_rule(z[0], z[1], z[2])
    out[-1] = _end_rule(z[-1], z[-2], z[-3])
    return out


def repeated_median(x: np.ndarray, span: int) -> np.ndarray:
    """Odd-span running median repeated until nothing changes."""
    y = x
    for _ in range(10 * x.size + 10):
        z = running_median(y, span)
        if np.array_equal(z, y):
            break
        y = z
    return y


def split(y: np.ndarray) -> np.ndarray:
    """Tukey's splitting operator: wherever two adjacent equal values form a
    peak or a valley, the series is cut between them, the end-point rule
    sets the two values from their own side, and the rejoined series is
    smoothed by repeated medians of three. As in Stata's ``smooth``, a flat in
    positions 2 and 3 is left alone (there is no second value before it to
    extrapolate from), and of one in positions ``n - 2`` and ``n - 1`` only
    the left value is reset."""
    n = y.size
    out = y.copy()
    for t in range(2, n - 2):
        if y[t] != y[t + 1]:
            continue
        if (y[t - 1] - y[t]) * (y[t + 2] - y[t]) > 0.0:
            out[t] = _end_rule(y[t], y[t - 1], y[t - 2])
            if t + 3 < n:
                out[t + 1] = _end_rule(y[t], y[t + 2], y[t + 3])
    return repeated_median(out, 3)


def nonlinear(x: np.ndarray, steps: Sequence[str]) -> np.ndarray:
    """Apply the parsed smoother steps left to right: a digit is a running
    median of that span, a digit or ``"s"`` followed by ``"r"`` is repeated
    until nothing changes, ``"s"`` is splitting, ``"h"`` hanning and ``"e"``
    the end-point rule. Even spans come in pairs (checked by the caller)."""
    y = x.copy()
    offset = 0
    for i, step in enumerate(steps):
        repeat = i + 1 < len(steps) and steps[i + 1] == "r"
        if step.isdigit():
            span = int(step)
            if span % 2 == 0:
                y = running_median(y, span, offset)
                offset = 1 - offset
            elif repeat:
                y = repeated_median(y, span)
            else:
                y = running_median(y, span)
        elif step == "s":
            z = split(y)
            for _ in range(10 * x.size + 10 if repeat else 0):
                if np.array_equal(z, y):
                    break
                y, z = z, split(z)
            y = z
        elif step == "h":
            y = hanning(y)
        elif step == "e":
            y = end_point(y)
    return y


# ---------------------------------------------------------------------------
# moving average (tssmooth ma)
# ---------------------------------------------------------------------------


def moving_average(x: np.ndarray, weights: np.ndarray, center: int) -> np.ndarray:
    """Weighted moving average; near the ends only the terms that exist are
    used and the weights are rescaled to them. An observation with no
    term in its window gets ``nan``."""
    n = x.size
    out = np.full(n, np.nan)
    for t in range(n):
        num = den = 0.0
        for j, w in enumerate(weights):
            s = t + j - center
            if 0 <= s < n and w != 0.0:
                num += w * x[s]
                den += w
        if den != 0.0:
            out[t] = num / den
    return out
