"""Diegert-Masten-Poirier bounds with a bounded outcome equation.

``rybar`` bounds the omitted variable's index in the outcome equation
relative to the comparison controls' index there, as ``rxbar`` does in the
treatment equation. With ``W1`` whitened and ``var(W2) = 1``, write ``c`` for
``cov(W1, W2)``, ``s = sqrt(1 - |c|^2)`` and ``z`` for the covariance of ``X``
with the standardised part of ``W2`` that ``W1`` leaves. For a deviation
``d = beta_long - beta_medium`` the long regressions are then

* treatment: coefficient ``z / s`` on ``W2`` and ``w_x - (z / s) c`` on ``W1``;
* outcome: ``-d k0 / (z s)`` on ``W2`` and ``g - d w_x + d k0 / (z s) c`` on
  ``W1``, where ``k0 = var(X | W1)``, ``w_x = cov(W1, X)`` and ``g`` is the
  coefficient of ``W1`` in the medium regression;

and the residual variance of ``Y`` is non-negative iff
``d^2 <= k z^2 / (k0 - z^2)``. Both remaining restrictions loosen in ``|z|``,
so ``z`` sits at the largest value ``rxbar`` allows, and ``d`` then solves a
quadratic. Only ``c`` is left to search, by its length and its direction in the plane of
``w_x`` and ``g`` (a part of ``c`` outside that plane tightens every bound).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ._dmp import zbar_x

_EDGE = 1e-12


def _largest(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, top: np.ndarray
) -> np.ndarray:
    """Largest ``x`` in ``[0, top]`` with ``a x^2 + 2 b x - c <= 0``, ``c >= 0``."""
    with np.errstate(all="ignore"):
        disc = b * b + a * c
        root = np.sqrt(np.maximum(disc, 0.0))
        # the first positive root, in the form that does not cancel
        first = np.where(b >= 0, c / (b + root), (root - b) / a)
        up = np.minimum(first, top)
        # opening downwards: free beyond the second root, or everywhere
        second = (-b - root) / a
        down = np.where(
            (disc < 0) | (b <= 0) | (top >= second),
            top,
            np.minimum(c / (b + root), top),
        )
        flat = np.where(b > 0, np.minimum(c / (2 * b), top), top)
    out = np.where(a > 0, up, np.where(a < 0, down, flat))
    return np.where(c <= 0, np.where((a <= 0) & (b <= 0), top, 0.0), out)


def _reach(
    c1: np.ndarray,
    c2: np.ndarray,
    s: np.ndarray,
    flip: float,
    geo: Tuple[float, float, float, float, float],
    rx: float,
    ry: float,
) -> np.ndarray:
    """Largest deviation upwards at each ``c``; ``flip`` is the sign of ``z``."""
    wx, g1, g2, k0, k = geo
    s = np.maximum(s, _EDGE)
    tau2 = 1.0 - s * s
    far = np.full_like(s, np.inf)
    t = _largest(
        1.0 - rx**2 * tau2, flip * rx**2 * c1 * wx, np.full_like(s, (rx * wx) ** 2), far
    )
    with np.errstate(all="ignore"):
        z = np.minimum(t * s, np.sqrt(k0))
        room = k0 - z * z
        top = np.where(room > 0, np.sqrt(k * z * z / np.maximum(room, 1e-300)), np.inf)
        big = k0 / (z * s)
        q1, q2, q3 = (
            wx - flip * big * c1,
            -flip * big * c2,
            big**2 * (np.maximum(tau2 - c1 * c1 - c2 * c2, 0.0)),
        )
        # divide by big^2 so that small z stays in range
        u2 = (q1 * q1 + q2 * q2 + q3) / big**2
        out = _largest(
            1.0 - ry**2 * u2,
            ry**2 * (g1 * q1 + g2 * q2) / big**2,
            ry**2 * (g1 * g1 + g2 * g2) / big**2,
            top,
        )
    return np.where(z > 0, out, 0.0)


def _over_angle(
    omega: np.ndarray,
    geo: Tuple[float, float, float, float, float],
    rx: float,
    ry: float,
    flip: float,
    dim: int,
) -> np.ndarray:
    """:func:`_reach` maximised over the direction of ``c``, for each length."""

    def value(angle: np.ndarray) -> np.ndarray:
        r, s = np.sin(omega)[:, None], np.cos(omega)[:, None]
        c1, c2 = r * np.cos(angle), r * np.sin(angle)
        return _reach(c1, c2, np.broadcast_to(s, c1.shape), flip, geo, rx, ry)

    m = np.arange(omega.size)
    if dim == 1:
        return np.asarray(value(np.tile([0.0, np.pi], (m.size, 1))).max(axis=1))
    a = np.linspace(-np.pi, np.pi, 121)
    v = value(np.tile(a, (m.size, 1)))
    top = v.max(axis=1)
    peak = (v >= np.roll(v, 1, axis=1)) & (v >= np.roll(v, -1, axis=1))
    first = np.argsort(-np.where(peak, v, -1.0), axis=1)[:, :3]
    offsets = np.linspace(-1.0, 1.0, 21)
    for j in range(first.shape[1]):
        at, h = a[first[:, j]].copy(), a[1] - a[0]
        while h > 1e-11:
            trial = at[:, None] + h * offsets
            v = value(trial)
            k = v.argmax(axis=1)
            at, top = trial[m, k], np.maximum(top, v[m, k])
            h *= 0.12
    return np.asarray(top)


def _search(
    geo: Tuple[float, float, float, float, float],
    rx: float,
    ry: float,
    clow: float,
    cbar: float,
    dim: int,
) -> float:
    """Maximum of :func:`_reach` over ``c``.

    The maximum lies on a kink where two restrictions bind together, along
    which a joint search creeps; one variable at a time does not.
    """
    lo, hi = float(np.arcsin(clow)), float(np.arcsin(cbar))
    omega = np.linspace(lo, hi, 41) if hi > lo else np.array([lo])
    best = 0.0
    for flip in (1.0, -1.0):
        v = _over_angle(omega, geo, rx, ry, flip, dim)
        best = max(best, float(v.max()))
        if not np.isfinite(best):
            return float("inf")
        if omega.size == 1:
            continue
        peak = (v >= np.r_[-1.0, v[:-1]]) & (v >= np.r_[v[1:], -1.0])
        for i in np.argsort(-np.where(peak, v, -1.0))[:3]:
            at, h = omega[i], omega[1] - omega[0]
            while h > 1e-10:
                trial = np.clip(at + h * np.linspace(-1.0, 1.0, 21), lo, hi)
                w = _over_angle(trial, geo, rx, ry, flip, dim)
                k = int(w.argmax())
                at, best = trial[k], max(best, float(w[k]))
                if not np.isfinite(best):
                    return float("inf")
                h *= 0.12
    return best


def rybar_bounds(
    geo: Tuple[float, float, float, float, float],
    beta_medium: float,
    rx: float,
    ry: float,
    clow: float,
    cbar: float,
    dim: int,
    side: Optional[str] = None,
) -> Tuple[float, float]:
    """The identified set at ``(rxbar, rybar, [clow, cbar])``.

    ``geo`` holds ``|w_x|``, the two coordinates of ``g`` along and across
    ``w_x``, ``k0`` and ``k``; ``dim`` is the number of comparison controls.
    ``side`` limits the work to one end.
    """
    if rx <= 0 or ry <= 0:
        return beta_medium, beta_medium
    # unbounded once both equations allow X to be explained entirely
    if zbar_x(min(rx, ry), geo[0] ** 2, clow, cbar) ** 2 >= geo[3]:
        return float("-inf"), float("inf")
    wx, g1, g2, k0, k = geo
    down = up = float("nan")
    if side != "upper":
        down = beta_medium - _search((wx, -g1, -g2, k0, k), rx, ry, clow, cbar, dim)
    if side != "lower":
        up = beta_medium + _search(geo, rx, ry, clow, cbar, dim)
    return down, up


def rybar_breakdown(
    geo: Tuple[float, float, float, float, float],
    beta_medium: float,
    b: float,
    sign: str,
    ry: Optional[float],
    clow: float,
    cbar: float,
    dim: int,
    start: float,
    cap: float = 1e4,
) -> float:
    """Largest ``rxbar`` with the hypothesis true on the whole set.

    ``ry=None`` moves ``rybar`` together with ``rxbar``. ``start`` is the
    breakdown point with the outcome equation free, which is never larger.
    """
    from scipy.optimize import brentq

    gap = beta_medium - b if sign == ">" else b - beta_medium
    if gap <= 0:
        return 0.0
    side = "lower" if sign == ">" else "upper"

    def slack(rx: float) -> float:
        ends = rybar_bounds(
            geo, beta_medium, rx, rx if ry is None else ry, clow, cbar, dim, side
        )
        left = ends[0] - b if sign == ">" else b - ends[1]
        return float(max(left, -1e6 * gap))

    if ry is not None and ry <= 0:
        return float("inf")
    lo, hi = (start, 2 * start) if 0 < start < cap else (0.0, 1.0)
    if slack(lo) <= 0:
        return float(lo)
    while slack(hi) > 0:
        lo, hi = hi, 2 * hi
        if hi > cap:
            return float("inf")
    return float(brentq(slack, lo, hi, xtol=1e-12, rtol=1e-11))
