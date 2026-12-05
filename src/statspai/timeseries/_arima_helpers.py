"""Helpers of :func:`statspai.arima`: lag specifications (subset ARMA
models), the rescaling of the regressors for the likelihood search, and
the stationarity check of a search that reports a failed line search.

Kept apart from ``arima.py`` so that the fitting code stays readable.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np

from ..exceptions import MethodIncompatibility

LagSpec = Union[int, Tuple[int, ...]]


def normalise_lags(spec: Any, what: str) -> LagSpec:
    """An AR or MA order as given to ``sp.arima``: a non-negative integer
    (every lag up to it) or a sequence of positive lags (a subset model,
    Stata's ``arima y, ar(1 3)``).

    A sequence that holds every lag from 1 to its maximum is the full
    model and is returned as that integer, so ``[1, 2]`` and ``2`` fit
    the same model by the same code. Other sequences come back as a
    sorted tuple of distinct lags.
    """
    if isinstance(spec, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"arima: the {what} order must be an integer or a list of lags, "
            f"got {spec!r}.",
            recovery_hint="e.g. order=(2, 0, 1), or order=([1, 3], 0, 0) for "
            "a model with lags 1 and 3 only.",
        )
    if isinstance(spec, (int, np.integer)) or (
        isinstance(spec, (float, np.floating)) and float(spec).is_integer()
    ):
        k = int(spec)
        if k < 0:
            raise MethodIncompatibility(
                f"arima: the {what} order must be non-negative, got {spec!r}.",
                recovery_hint="Use 0 for no terms.",
            )
        return k
    try:
        items = list(spec)
    except TypeError:
        raise MethodIncompatibility(
            f"arima: the {what} order must be an integer or a list of lags, "
            f"got {spec!r}.",
            recovery_hint="e.g. order=([1, 3], 0, [1, 3, 9]) for Stata's "
            "arima y, ar(1 3) ma(1 3 9).",
        ) from None
    lags: List[int] = []
    for v in items:
        ok = isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
        if not ok and isinstance(v, (float, np.floating)) and float(v).is_integer():
            ok = True
        if not ok or int(v) < 1:
            raise MethodIncompatibility(
                f"arima: the {what} lags must be positive integers, got " f"{spec!r}.",
                recovery_hint="e.g. [1, 3] for lags one and three.",
            )
        lags.append(int(v))
    if not lags:
        return 0
    if len(set(lags)) != len(lags):
        raise MethodIncompatibility(
            f"arima: the {what} lags {spec!r} repeat a lag.",
            recovery_hint="List each lag once.",
        )
    lags.sort()
    if lags == list(range(1, lags[-1] + 1)):
        return lags[-1]
    return tuple(lags)


def normalise_order(order: Any) -> Tuple[Any, int, Any]:
    """``(p, d, q)`` with ``p`` / ``q`` an integer or a tuple of lags."""
    try:
        p, d, q = order
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            f"arima: order must be (p, d, q), got {order!r}.",
            recovery_hint="e.g. order=(1, 0, 1); order=([1, 3], 0, 0) fits "
            "AR lags 1 and 3 only.",
        ) from None
    scalar = isinstance(d, (int, np.integer, float, np.floating)) and not isinstance(
        d, (bool, np.bool_)
    )
    d_ = normalise_lags(d, "differencing") if scalar else ()
    if not scalar or isinstance(d_, tuple):
        raise MethodIncompatibility(
            f"arima: the number of differences d must be an integer, got {d!r}.",
            recovery_hint="Lag lists are for the AR and MA orders.",
        )
    return (normalise_lags(p, "AR"), int(d_), normalise_lags(q, "MA"))


def normalise_seasonal(seasonal_order: Any) -> Tuple[int, int, int, int]:
    """``(P, D, Q, s)`` as integers; seasonal lag lists are refused."""
    try:
        vals = list(seasonal_order)
    except TypeError:
        vals = []
    bad = len(vals) != 4 or any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, (int, np.integer, float, np.floating))
        or not float(v).is_integer()
        or int(v) < 0
        for v in vals
    )
    if bad:
        raise MethodIncompatibility(
            f"arima: seasonal_order must be four non-negative integers "
            f"(P, D, Q, s), got {seasonal_order!r}.",
            recovery_hint="Seasonal lag lists are not supported; a subset "
            "model can list the seasonal lags in the non-seasonal orders, "
            "e.g. order=([1, 4], 0, 0).",
        )
    return (int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]))


def lag_list(spec: LagSpec) -> List[int]:
    """The lags a normalised order includes."""
    if isinstance(spec, tuple):
        return list(spec)
    return list(range(1, int(spec) + 1))


def n_lags(spec: LagSpec) -> int:
    """Number of coefficients of a normalised order."""
    return len(spec) if isinstance(spec, tuple) else int(spec)


def max_lag(spec: LagSpec) -> int:
    """Degree of the lag polynomial of a normalised order."""
    return int(spec[-1]) if isinstance(spec, tuple) else int(spec)


def is_subset(spec: LagSpec) -> bool:
    return isinstance(spec, tuple)


def drop_last_lag(spec: LagSpec) -> Optional[LagSpec]:
    """The order with its highest lag removed (None when there is none)."""
    if isinstance(spec, tuple):
        rest = spec[:-1]
        if not rest:
            return 0
        return normalise_lags(list(rest), "")
    return None if int(spec) == 0 else int(spec) - 1


def order_label(order: Tuple[Any, Any, Any]) -> str:
    """``(p, d, q)`` for messages, lag lists written as lists."""

    def one(v: Any) -> str:
        return str(list(v)) if isinstance(v, tuple) else str(int(v))

    return "(" + ", ".join(one(v) for v in order) + ")"


def scatter_positions(ar: LagSpec, ma: LagSpec) -> Optional[np.ndarray]:
    """Positions of the free ARMA coefficients in the full vector
    ``[ar 1..p_max, ma 1..q_max]``; None for a model without subset
    lags (the vectors are then the same)."""
    if not (is_subset(ar) or is_subset(ma)):
        return None
    p_max = max_lag(ar)
    pos = [lag - 1 for lag in lag_list(ar)] + [p_max + lag - 1 for lag in lag_list(ma)]
    return np.asarray(pos, dtype=np.int64)


def min_root_modulus(coefs: np.ndarray, sign: float) -> float:
    """Smallest root modulus of ``1 + sign * sum_j coefs[j-1] B^j``."""
    if coefs.size == 0 or not np.any(coefs != 0.0):
        return np.inf
    poly = np.r_[1.0, sign * coefs]
    last = np.flatnonzero(poly)[-1]
    roots = np.roots(poly[: last + 1][::-1])
    return float(np.min(np.abs(roots))) if roots.size else np.inf


def regressor_transform(
    X: Optional[np.ndarray],
    diff: Callable[[np.ndarray], np.ndarray],
    has_const: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """A linear reparameterisation of the regressors for the search.

    The likelihood does not depend on the units of the regressors, but a
    quasi-Newton search does: a time trend running to 14,661 has a
    coefficient of order 1e-9 and the search stops on the change in the
    likelihood before that direction is resolved. Each regressor whose
    spread on the differenced scale (the scale the search sees) lies
    outside ``[0.1, 10]`` is divided by that spread; with a constant in
    the model (no differencing), one whose mean exceeds ten spreads is
    centred too, so that it is not nearly collinear with the constant.

    Returns ``(X_s, A)`` with ``X_s = X @ A``: the coefficients of the
    original regressors are ``A @ beta_s``. ``(X, None)`` when nothing is
    changed, which keeps every well-scaled fit exactly as it was.
    """
    if X is None:
        return X, None
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    dX = diff(X)
    const_col = None
    if has_const:
        ones = np.flatnonzero(np.all(X == 1.0, axis=0))
        const_col = int(ones[0]) if ones.size else None
    A = np.eye(k)
    changed = False
    for j in range(k):
        if j == const_col:
            continue
        col = dX[:, j]
        rms = float(np.sqrt(np.mean(col * col))) if col.size else 0.0
        if not np.isfinite(rms) or 0.1 <= rms <= 10.0 or rms == 0.0:
            continue
        centre = 0.0
        if const_col is not None and col.size > 1:
            centre = float(np.mean(col))
        s = float(np.sqrt(np.mean((col - centre) ** 2)))
        if not np.isfinite(s) or s <= 0.0:
            continue
        changed = True
        A[j, j] = 1.0 / s
        if centre != 0.0 and const_col is not None:
            A[const_col, j] = -centre / s
    if not changed:
        return X, None
    return X @ A, A


def near_stationary_point(
    fun: Callable[[np.ndarray], float], x: np.ndarray, tol: float = 1e-5
) -> bool:
    """Whether ``x`` is a stationary point of ``fun`` to a tolerance.

    L-BFGS-B reports a failed line search ("ABNORMAL_TERMINATION") when
    it can no longer make progress, which happens at the maximum itself
    once the change in the likelihood is down to rounding error. A
    central-difference gradient (``fun`` is the mean negative
    log-likelihood per observation) tells that case from a search that
    stopped on a slope.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return True
    f0 = fun(x)
    if not np.isfinite(f0) or f0 >= 1.0e10:
        return False
    g = np.empty(x.size)
    for i in range(x.size):
        h = 1e-5 * max(1.0, abs(x[i]))
        e = np.zeros_like(x)
        e[i] = h
        fp, fm = fun(x + e), fun(x - e)
        if not (np.isfinite(fp) and np.isfinite(fm)) or max(fp, fm) >= 1.0e10:
            return False
        g[i] = (fp - fm) / (2.0 * h)
    return bool(np.max(np.abs(g)) < tol)
