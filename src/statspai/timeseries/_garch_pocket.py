"""Search helpers of :func:`statspai.timeseries.garch.garch` under
``constraints='positive_variance'``.

Without the sign restrictions the set of parameters whose conditional
variances stay positive is not convex. For a fixed lagged-variance
polynomial ``beta`` the variances are linear in the other coefficients of
the variance equation (``omega``, the ARCH and threshold terms), so that
slice of the set *is* convex: it is cut out by one linear inequality per
date. Two consequences are used here.

* A feasible point for given ``beta`` (and the rest of the vector) is the
  solution of a linear programme, :func:`linear_block_fit`; a fixed
  ``beta`` with poor starting values for ``omega`` no longer fails.
* A local maximum whose lagged-variance polynomial has a root close to the
  unit circle can sit next to a better maximum on the other side, where
  the recursion is explosive along that root and the variances stay
  positive only for a narrow set of the other coefficients. A
  quasi-Newton search cannot step across (the variances turn negative in
  between); :func:`across_unit_root` moves the root just outside the
  circle and re-solves the linear block there. A climb from there counts
  only when it ends at a stationary point (:func:`pocket_search`).

Stata's ``arch`` imposes nothing, and its BFGS steps (which back up across
infeasible points) can end in such a pocket; Cryer and Chan's GARCH(2,2)
fit of a simulated GARCH(1,1) (Exhibit 12.23) is one.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy.optimize import linprog, minimize

#: target moduli of the root moved across the unit circle
_TARGETS = (1.005, 1.0075, 1.01, 1.0125, 1.015, 1.02)
#: a local maximum is a candidate when its largest root is at least this
_NEAR_UNIT = 0.95
#: score statistic below which a climb from beyond the unit circle ended
#: at a maximum: a quasi-Newton stop is below 1e-11, a climb stuck at its
#: start above 2
_POCKET_STATIONARY = 1e-2


def variance_roots(beta: np.ndarray) -> np.ndarray:
    """Roots of ``lambda^p - beta_1 lambda^(p-1) - ... - beta_p``: the
    variance recursion is explosive along a root of modulus above one."""
    beta = np.asarray(beta, float)
    if beta.size == 0:
        return np.zeros(0)
    return np.roots(np.concatenate([[1.0], -beta]))


def largest_root(beta: np.ndarray) -> float:
    """Largest modulus of :func:`variance_roots` (0 without GARCH terms)."""
    lam = variance_roots(beta)
    return float(np.max(np.abs(lam))) if lam.size else 0.0


def linear_block_fit(
    theta: np.ndarray,
    lin_idx: Sequence[int],
    s2_of: Callable[[np.ndarray], np.ndarray],
    objective: Callable[[np.ndarray], float],
    var0: float,
    floor: float,
) -> Optional[np.ndarray]:
    """``theta`` with the coefficients at ``lin_idx`` (``omega``, ARCH,
    threshold) re-estimated, the rest held.

    The variances are ``P + C z`` in those coefficients ``z``; the
    starting point maximises the smallest variance (a linear programme),
    then a simplex climbs the likelihood inside the (convex) feasible
    slice. ``None`` when no point of the slice keeps every variance above
    ``floor`` or the variances are not linear in ``z`` (``theta`` must be
    a full parameter vector, ``objective`` the negative log-likelihood
    with its feasibility wall).
    """
    theta = np.asarray(theta, float).copy()
    lin = list(lin_idx)
    if not lin:
        return None
    base = theta.copy()
    base[lin] = 0.0
    with np.errstate(all="ignore"):
        P = np.asarray(s2_of(base), float)
        C = np.empty((P.size, len(lin)))
        for k, i in enumerate(lin):
            e = base.copy()
            e[i] = 1.0
            C[:, k] = np.asarray(s2_of(e), float) - P
        if not (np.all(np.isfinite(P)) and np.all(np.isfinite(C))):
            return None
        # the variances must be linear in z (Gaussian or Student t GARCH and
        # GJR with the mean held); anything else is left alone
        check = np.asarray(s2_of(theta), float)
        pred = P + C @ theta[lin]
    tol = 1e-8 * max(float(np.max(np.abs(check))), var0)
    if not np.all(np.isfinite(check)) or np.max(np.abs(check - pred)) > tol:
        return None
    # maximise t subject to P + C z >= t * var0
    bounds = [(0.0, 10.0 * var0)] + [(-2.0, 2.0)] * (len(lin) - 1) + [(None, 1.0)]
    A = np.column_stack([-C, np.full(P.size, var0)])
    lp = linprog(
        np.concatenate([np.zeros(len(lin)), [-1.0]]),
        A_ub=A,
        b_ub=P,
        bounds=bounds,
        method="highs",
    )
    if lp.status != 0 or not lp.x[-1] * var0 > floor:
        return None

    def sub(z: np.ndarray) -> float:
        th = theta.copy()
        th[lin] = z
        return objective(th)

    z0 = np.asarray(lp.x[:-1], float)
    if not sub(z0) < 1e15:
        return None
    res = minimize(
        sub,
        z0,
        method="Nelder-Mead",
        options={"maxiter": 300 * len(lin), "xatol": 1e-9, "fatol": 1e-9},
    )
    out = theta.copy()
    out[lin] = res.x if float(res.fun) <= sub(z0) else z0
    return out


def _move_root(beta: np.ndarray, target: float) -> np.ndarray:
    """``beta`` with its largest root (and its conjugate) rescaled to
    modulus ``target``."""
    lam = variance_roots(beta)
    k = int(np.argmax(np.abs(lam)))
    new = lam.astype(complex)
    new[k] = lam[k] / abs(lam[k]) * target
    if abs(lam[k].imag) > 1e-12:
        others = [i for i in range(lam.size) if i != k]
        j = min(others, key=lambda i: abs(lam[i] - np.conj(lam[k])))
        new[j] = np.conj(new[k])
    return np.asarray(-np.real(np.poly(new))[1:], float)


def across_unit_root(
    theta: np.ndarray,
    beta_idx: Sequence[int],
    lin_idx: Sequence[int],
    s2_of: Callable[[np.ndarray], np.ndarray],
    objective: Callable[[np.ndarray], float],
    var0: float,
    floor: float,
) -> List[np.ndarray]:
    """Starting points on the far side of the unit circle from the local
    maximum ``theta``, one per target modulus of its largest
    lagged-variance root; empty when that root is not near the circle."""
    b_idx = list(beta_idx)
    beta = np.asarray(theta, float)[b_idx]
    top = largest_root(beta)
    if not _NEAR_UNIT <= top < _TARGETS[0]:
        return []
    out: List[np.ndarray] = []
    for target in _TARGETS:
        th = np.asarray(theta, float).copy()
        th[b_idx] = _move_root(beta, target)
        cand = linear_block_fit(th, lin_idx, s2_of, objective, var0, floor)
        if cand is not None:
            out.append(cand)
    return out


def distinct_optima(
    points: Sequence[np.ndarray], values: Sequence[float], keep: int = 3
) -> List[np.ndarray]:
    """The ``keep`` best of ``points`` (by ``values``, smaller first),
    dropping repeats of the same optimum."""
    order = np.argsort(np.asarray(values, float))
    out: List[np.ndarray] = []
    last: List[float] = []
    for i in order:
        if not np.isfinite(values[i]) or values[i] >= 1e15:
            continue
        if any(abs(values[i] - v) < 1e-6 for v in last):
            continue
        out.append(np.asarray(points[i], float))
        last.append(float(values[i]))
        if len(out) == keep:
            break
    return out


def pocket_search(
    points: Sequence[np.ndarray],
    values: Sequence[float],
    beta_idx: Sequence[int],
    lin_idx: Sequence[int],
    s2_of: Callable[[np.ndarray], np.ndarray],
    objective: Callable[[np.ndarray], float],
    climb: Callable[[np.ndarray], tuple],
    var0: float,
    floor: float,
    statistic: Callable[[np.ndarray], float],
) -> Optional[tuple]:
    """Climb (``climb(x0) -> (value, x)``) from :func:`across_unit_root`
    of each distinct local optimum in ``points``; the best ``(value, x)``
    found at a maximum, or ``None``.

    ``statistic(x)`` is the score statistic of ``x``. A climb that ends
    with it above ``_POCKET_STATIONARY`` stalled at its start: beyond the
    unit circle the likelihood can rise without a maximum until the
    variances turn negative (a root of 1.02 multiplies the pre-sample
    terms by 1.02^T, so the variances are a cancellation of very large
    numbers). Such a point is not kept, whatever its likelihood: its value
    is set by the largest target root, and 1e-12 changes in the data
    decided whether a search reached it at all.
    """
    best: Optional[tuple] = None
    for th in distinct_optima(points, values, keep=6):
        for x0 in across_unit_root(
            th, beta_idx, lin_idx, s2_of, objective, var0, floor
        ):
            val, x = climb(x0)
            if not np.isfinite(val) or (best is not None and val >= best[0]):
                continue
            if not statistic(x) < _POCKET_STATIONARY:
                continue
            best = (float(val), np.asarray(x, float))
    return best


def neg_lag_weights(n: int, c: float) -> np.ndarray:
    """Weights ``(-c, 0, ..., 0, 1 + c)`` summing to one: a negative first
    lagged-variance coefficient and the persistence on the last lag."""
    w = np.zeros(n)
    w[0] = -c
    w[-1] += 1.0 + c
    return w


def warn_if_explosive(beta: np.ndarray, stacklevel: int = 3) -> Optional[float]:
    """Warn when the lagged-variance polynomial of an estimate has a root
    outside the unit circle; return that modulus (``None`` otherwise)."""
    import warnings

    top = largest_root(beta)
    if not top > 1.0:
        return None
    warnings.warn(
        f"garch: the lagged-variance coefficients have a root of modulus "
        f"{top:.6f} > 1, so the variance recursion is explosive along it. "
        "The variances stay positive only through a cancellation tuned to "
        "the pre-sample values, the likelihood is very sharply curved there "
        "and the standard errors (a local quadratic approximation) are not "
        "reliable. Stata's arch, which imposes nothing, can end at such a "
        "maximum; constraints='stationary' rules it out.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )
    return top
