"""Seasonal component of the ``CausalImpact`` model (``nseasons``,
``season.duration``).

With ``S`` seasons of ``d`` dates each, ``bsts::AddSeasonal`` (its help page)
adds ``gamma_t``, constant within a season. When a season begins,

    gamma_new = -(sum of the previous S - 1 seasons) + N(0, sigma_season^2),

so ``S`` consecutive effects sum to zero up to noise. The first date starts a
season. The state is ``(mu, gamma, S - 2 earlier gammas)``. The priors of the
object R builds: the ``S - 1`` initial effects are ``N(0, sdy^2)`` and
``1 / sigma_season^2 ~ Gamma(0.005, 0.005 (0.01 sdy)^2)`` with ``sigma_season
<= sdy``.

The path of level and season is drawn in one block with the simulation
smoother of Durbin and Koopman (2002): a path simulated from the model plus
the smoothed mean of the difference between the data and its simulated data.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

SEASON_PRIOR_DF = 0.01
SEASON_SIGMA_GUESS = 0.01

_K: Dict[str, Any] = {}


def _filter_py(
    z: np.ndarray,
    so2: float,
    sl2: float,
    ss2: float,
    S: int,
    dur: int,
    a1: float,
    p1: float,
    pg: float,
    F: np.ndarray,
    v: np.ndarray,
    K: np.ndarray,
) -> float:
    """Kalman filter; fills the innovations ``v``, their variances ``F`` and
    the gains ``K`` and returns the log-likelihood."""
    n = z.shape[0]
    a = np.zeros(S)
    a[0] = a1
    P = np.zeros((S, S))
    P[0, 0] = p1
    for j in range(1, S):
        P[j, j] = pg
    ll = 0.0
    for t in range(n):
        PZ = P[:, 0] + P[:, 1]
        F[t] = PZ[0] + PZ[1] + so2
        v[t] = z[t] - a[0] - a[1]
        ll -= 0.5 * (np.log(2.0 * np.pi * F[t]) + v[t] * v[t] / F[t])
        for i in range(S):
            K[t, i] = PZ[i] / F[t]
        for i in range(S):
            a[i] += K[t, i] * v[t]
            for j in range(S):
                P[i, j] -= K[t, i] * PZ[j]
        if (t + 1) % dur == 0:  # the next date starts a season
            total = 0.0
            for j in range(1, S):
                total += a[j]
            for j in range(S - 1, 1, -1):
                a[j] = a[j - 1]
            a[1] = -total
            for i in range(S):
                total = 0.0
                for j in range(1, S):
                    total += P[i, j]
                for j in range(S - 1, 1, -1):
                    P[i, j] = P[i, j - 1]
                P[i, 1] = -total
            for j in range(S):
                total = 0.0
                for i in range(1, S):
                    total += P[i, j]
                for i in range(S - 1, 1, -1):
                    P[i, j] = P[i - 1, j]
                P[1, j] = -total
            P[1, 1] += ss2
        P[0, 0] += sl2
    return ll


def _advance_py(a: np.ndarray, w: float) -> None:
    """Start a season: ``a = (mu, gamma, earlier gammas)`` in place."""
    total = 0.0
    for j in range(1, a.shape[0]):
        total += a[j]
    for j in range(a.shape[0] - 1, 1, -1):
        a[j] = a[j - 1]
    a[1] = w - total


def _loglik_py(
    z: np.ndarray,
    so2: float,
    sl2: float,
    ss2: float,
    S: int,
    dur: int,
    a1: float,
    p1: float,
    pg: float,
) -> float:
    n = z.shape[0]
    return float(
        _filter_py(
            z, so2, sl2, ss2, S, dur, a1, p1, pg, np.empty(n), np.empty(n),
            np.empty((n, S)),
        )
    )  # fmt: skip


def _draw_py(
    rng: Any,
    z: np.ndarray,
    so2: float,
    sl2: float,
    ss2: float,
    S: int,
    dur: int,
    a1: float,
    p1: float,
    pg: float,
    n_post: int,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """One draw of the level and the season at ``n + n_post`` dates given the
    first ``n`` (post dates by simulation), with the sums of squares of the
    level and season innovations over the first ``n`` dates."""
    n = z.shape[0]
    N = n + n_post
    so, sl, ss = np.sqrt(so2), np.sqrt(sl2), np.sqrt(ss2)
    # a path and data from the model, initial mean zero
    a = np.empty(S)
    a[0] = np.sqrt(p1) * rng.standard_normal()
    for j in range(1, S):
        a[j] = np.sqrt(pg) * rng.standard_normal()
    first = a.copy()
    e_level, e_season = np.zeros(n), np.zeros(n)
    diff = np.empty(n)
    for t in range(n):
        diff[t] = z[t] - a[0] - a[1] - so * rng.standard_normal()
        if t < n - 1:
            e_level[t] = sl * rng.standard_normal()
            a[0] += e_level[t]
            if (t + 1) % dur == 0:
                e_season[t] = ss * rng.standard_normal()
                _advance_py(a, e_season[t])
    # smoothed mean of the disturbances given the difference
    F, v, K = np.empty(n), np.empty(n), np.empty((n, S))
    _filter_py(diff, so2, sl2, ss2, S, dur, a1, p1, pg, F, v, K)
    r = np.zeros(S)
    for t in range(n - 1, -1, -1):
        e_level[t] += sl2 * r[0]
        if (t + 1) % dur == 0:
            e_season[t] += ss2 * r[1]
            head = r[1]  # transpose of the season step
            for j in range(1, S - 1):
                r[j] = r[j + 1] - head
            r[S - 1] = -head
        kr = 0.0
        for i in range(S):
            kr += K[t, i] * r[i]
        r[0] += v[t] / F[t] - kr
        r[1] += v[t] / F[t] - kr
    a[0] = first[0] + a1 + p1 * r[0]
    for j in range(1, S):
        a[j] = first[j] + pg * r[j]
    level, season = np.empty(N), np.empty(N)
    q_level = q_season = 0.0
    for t in range(N):
        level[t], season[t] = a[0], a[1]
        if t == N - 1:
            break
        if t < n - 1:
            wl, ws = e_level[t], e_season[t]
            q_level += wl * wl
            q_season += ws * ws
        else:
            wl, ws = sl * rng.standard_normal(), 0.0
            if (t + 1) % dur == 0:
                ws = ss * rng.standard_normal()
        a[0] += wl
        if (t + 1) % dur == 0:
            _advance_py(a, ws)
    return level, season, q_level, q_season


def kernels() -> Dict[str, Any]:
    """Compiled log-likelihood and path draw."""
    if not _K:
        from numba import njit  # type: ignore[import-untyped]

        g = globals()
        for name in ("_filter_py", "_advance_py"):
            g[name] = njit(cache=True)(g[name])
        _K["loglik"] = njit(cache=True)(_loglik_py)
        _K["draw"] = njit(cache=True)(_draw_py)
    return _K
