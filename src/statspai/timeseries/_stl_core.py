"""Compiled STL recursion, for any odd low-pass window.

The procedure is that of Cleveland, Cleveland, McRae and Terpenning (1990).
The code is a port of ``statsmodels/tsa/stl/_stl.pyx`` ((c) 2019 Kevin Sheppard,
BSD-3-Clause, itself based on the netlib STL code). ``statsmodels`` refuses a
low-pass window that is not above the period; R's ``stats::stl`` takes the
period itself when it is odd, and so must this one.

Loaded on use: importing it loads ``numba``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def _fit_at(y, n, window, degree, xs, left, right, w, weights):  # type: ignore
    """Local fit at ``xs`` (counted from 1) to ``y[left - 1:right]``."""
    h = max(xs - left, right - xs)
    if window > n:
        h += (window - n) // 2
    total = 0.0
    for j in range(left - 1, right):
        w[j] = 0.0
        r = abs(j + 1 - xs)
        if r <= 0.999 * h:
            w[j] = 1.0 if r <= 0.001 * h else (1.0 - (r / h) ** 3) ** 3
            if weights.size:
                w[j] *= weights[j]
            total += w[j]
    if total <= 0:
        return np.nan
    for j in range(left - 1, right):
        w[j] /= total
    if h > 0 and degree > 0:
        centre = 0.0
        for j in range(left - 1, right):
            centre += w[j] * (j + 1)
        spread = 0.0
        for j in range(left - 1, right):
            spread += w[j] * (j + 1 - centre) ** 2
        if np.sqrt(spread) > 0.001 * (n - 1.0):
            slope = (xs - centre) / spread
            for j in range(left - 1, right):
                w[j] *= slope * (j + 1 - centre) + 1.0
    out = 0.0
    for j in range(left - 1, right):
        out += w[j] * y[j]
    return out


@njit(cache=True)
def _loess(y, n, window, degree, jump, weights, out, w):  # type: ignore
    """Smooth ``y[:n]`` into ``out``: every ``jump``-th point, lines between."""
    if n < 2:
        out[0] = y[0]
        return
    jump = min(jump, n - 1)
    left, right = 1, min(window, n)
    half = (window + 2) // 2 if jump == 1 else (window + 1) // 2
    for i in range(0, n, jump):
        if window < n:
            if jump == 1:
                if i + 1 > half and right != n:
                    left += 1
                    right += 1
            elif i + 1 < half:
                left, right = 1, window
            elif i + 1 >= n - half + 1:
                left, right = n - window + 1, n
            else:
                left, right = i + 2 - half, window + i + 1 - half
        value = _fit_at(y, n, window, degree, i + 1, left, right, w, weights)
        out[i] = y[i] if np.isnan(value) else value
    if jump == 1:
        return
    for i in range(0, n - jump, jump):
        delta = (out[i + jump] - out[i]) / jump
        for j in range(i + 1, i + jump):
            out[j] = out[i] + delta * (j - i)
    k = ((n - 1) // jump) * jump + 1
    if k != n:
        # the window is the one of the last point evaluated, as in the original
        value = _fit_at(y, n, window, degree, n, left, right, w, weights)
        out[n - 1] = y[n - 1] if np.isnan(value) else value
        delta = (out[n - 1] - out[k - 1]) / (n - k)
        for j in range(k, n - 1):
            out[j] = out[k - 1] + delta * (j + 1 - k)


@njit(cache=True)
def _moving_average(x, n, length, out):  # type: ignore
    total = 0.0
    for i in range(length):
        total += x[i]
    out[0] = total / length
    for j in range(1, n - length + 1):
        total += x[length + j - 1] - x[j - 1]
        out[j] = total / length


@njit(cache=True)
def _cycle_subseries(y, n, m, window, degree, jump, weights, out):  # type: ignore
    """Smooth the values of each season and extend them by one cycle."""
    longest = (n - 1) // m + 1
    sub, w = np.empty(longest), np.empty(longest)
    fit = np.empty(longest + 2)
    for j in range(m):
        k = (n - (j + 1)) // m + 1
        for i in range(k):
            sub[i] = y[i * m + j]
        sub_weights = weights[j::m].copy() if weights.size else weights
        _loess(sub, k, window, degree, jump, sub_weights, fit[1:], w)
        first = _fit_at(sub, k, window, degree, 0, 1, min(window, k), w, sub_weights)
        fit[0] = fit[1] if np.isnan(first) else first
        last = _fit_at(
            sub, k, window, degree, k + 1, max(1, k - window + 1), k, w, sub_weights
        )
        fit[k + 1] = fit[k] if np.isnan(last) else last
        for i in range(k + 2):
            out[i * m + j] = fit[i]


@njit(cache=True)
def _bisquare(y, fit):  # type: ignore
    """Robustness weights from the residuals; none when half of these are zero
    up to rounding, which would make the weights a matter of the last digit."""
    n = y.shape[0]
    r = np.abs(y - fit)
    ordered = np.sort(r)
    scale = 3.0 * (ordered[n // 2] + ordered[n - n // 2 - 1])
    if scale <= 1e-12 * np.max(np.abs(y)):
        return np.empty(0)
    out = np.ones(n)
    for i in range(n):
        if r[i] > 0.999 * scale:
            out[i] = 0.0
        elif r[i] > 0.001 * scale:
            out[i] = (1.0 - (r[i] / scale) ** 2) ** 2
    return out


@njit(cache=True)
def _recursion(y, m, windows, degrees, jumps, inner, outer):  # type: ignore
    n = y.shape[0]
    season, trend = np.zeros(n), np.zeros(n)
    cycle, average = np.empty(n + 2 * m), np.empty(n + 2 * m)
    work, low = np.empty(n + 2 * m), np.empty(n)
    w = np.empty(n)
    none = np.empty(0)
    weights = none
    for k in range(outer + 1):
        for _ in range(inner):
            _cycle_subseries(
                y - trend, n, m, windows[0], degrees[0], jumps[0], weights, cycle
            )
            _moving_average(cycle, n + 2 * m, m, average)
            _moving_average(average, n + m + 1, m, work)
            _moving_average(work, n + 2, 3, average)
            _loess(average, n, windows[2], degrees[2], jumps[2], none, low, w)
            season = cycle[m : m + n] - low
            _loess(y - season, n, windows[1], degrees[1], jumps[1], weights, trend, w)
        if k < outer:
            weights = _bisquare(y, trend + season)
            if weights.size == 0:
                return season, trend, k
    return season, trend, outer


def stl_fit(
    y: np.ndarray,
    period: int,
    windows: Tuple[int, int, int],
    degrees: Tuple[int, int, int],
    jumps: Tuple[int, int, int],
    inner: int,
    outer: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """``(seasonal, trend, robustness passes done)``.

    The triples are for season, trend and low-pass.
    """
    y = np.ascontiguousarray(y, dtype=float)
    season, trend, done = _recursion(y, period, windows, degrees, jumps, inner, outer)
    return np.asarray(season), np.asarray(trend), int(done)
