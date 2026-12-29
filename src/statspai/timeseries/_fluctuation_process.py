"""Fluctuation processes of recursive and moving estimates and moving sums.

``sp.cusum_test`` accumulates residuals; the processes here compare
estimates from growing or rolling windows with the full-sample estimate
(Ploberger, Kraemer and Kontrus 1989; Chu, Hornik and Kuan 1995), or sum
residuals over a window. They are the types ``RE``, ``ME`` and
``OLS-MOSUM`` of R ``strucchange::efp``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["fluctuation_process", "bridge_increment_sup"]

_REPS, _STEPS = 20_000, 1_000


def _root(A: np.ndarray) -> np.ndarray:
    """Symmetric square root."""
    w, v = np.linalg.eigh(A)
    out: np.ndarray = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T
    return out


@lru_cache(maxsize=16)
def bridge_increment_sup(window: int) -> np.ndarray:
    """Sorted draws of ``sup_t |B0(t + h) - B0(t)|``, ``B0`` a Brownian
    bridge and ``h = window / 1000``: 20,000 paths on 1,000 steps from a
    fixed seed, so the Monte Carlo error of a p-value near 0.05 is 0.0015."""
    rng = np.random.default_rng(20251214)
    out = np.empty(_REPS)
    size = 2_000
    for start in range(0, _REPS, size):
        steps = rng.normal(size=(size, _STEPS)) / np.sqrt(_STEPS)
        steps -= steps.mean(axis=1, keepdims=True)
        path = np.concatenate([np.zeros((size, 1)), np.cumsum(steps, axis=1)], axis=1)
        moves = path[:, window:] - path[:, :-window]
        out[start : start + size] = np.abs(moves).max(axis=1)
    out.sort()
    return out


def _sup_law(kind: str, h: float) -> Any:
    """Survival function and quantile function of one coordinate."""
    from scipy.stats import kstwobign

    if kind == "bridge":
        return kstwobign.sf, kstwobign.ppf
    if kind == "range":
        return _kuiper_sf, _kuiper_ppf
    draws = bridge_increment_sup(max(int(round(h * _STEPS)), 1))

    def sf(x: float) -> float:
        return float(1.0 - np.searchsorted(draws, x, side="left") / draws.size)

    def ppf(p: float) -> float:
        return float(np.quantile(draws, p))

    return sf, ppf


def _kuiper_sf(x: float) -> float:
    """``P(max B0 - min B0 > x)``, the limit law of Kuiper's statistic."""
    if x <= 0.3:
        return 1.0
    i = np.arange(1, 101, dtype=float)
    z = 4.0 * i**2 * x**2
    return float(np.clip(np.sum(2.0 * (z - 1.0) * np.exp(-0.5 * z)), 0.0, 1.0))


def _kuiper_ppf(p: float) -> float:
    from scipy.optimize import brentq

    return float(brentq(lambda x: 1.0 - _kuiper_sf(x) - p, 0.4, 10.0, xtol=1e-12))


def _growing(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``X_i'X_i`` and ``X_i'y_i`` of the first ``i`` rows."""
    xx = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    xy = np.cumsum(X * y[:, None], axis=0)
    return xx, xy


def _refuse_singular(cond: np.ndarray, what: str) -> None:
    if not np.all(np.isfinite(cond)) or np.max(cond) > 1e12:
        raise DataInsufficient(
            f"cusum_test: the regressors are collinear in {what}, so the "
            "coefficients cannot be estimated there.",
            recovery_hint="A dummy or a regressor that does not vary early in "
            "the sample does this. Use method='ols', a wider bandwidth=, or "
            "drop the regressor.",
        )


def fluctuation_process(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    bandwidth: float,
    rescale: bool,
    functional: str,
    alpha: float,
) -> Dict[str, Any]:
    """The process, its supremum and the asymptotic p-value."""
    n, k = X.shape
    norms = np.sqrt(np.mean(X**2, axis=0))
    if np.any(norms == 0):
        _refuse_singular(np.array([np.inf]), "the whole sample")
    beta = _lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    sigma = float(np.sqrt(e @ e / (n - k)))
    window = 0
    law = "bridge"
    if method != "recursive-estimates":
        if not 0.0 < float(bandwidth) < 1.0:
            raise MethodIncompatibility(
                f"cusum_test: bandwidth= must lie in (0, 1), got {bandwidth!r}.",
                recovery_hint="It is the window's share of the sample; 0.15 is "
                "the usual choice.",
            )
        window = int(np.floor(n * float(bandwidth)))
        law = "increment"
        least = k if method == "moving-estimates" else 1
        if window <= least or window >= n:
            raise DataInsufficient(
                f"cusum_test: a window of {window} observations is too short for "
                f"{k} coefficient(s).",
                recovery_hint="Raise bandwidth= or use a longer series.",
            )
    if method == "ols-mosum":
        c = np.concatenate([[0.0], np.cumsum(e)])
        process = ((c[window:] - c[:-window]) / (sigma * np.sqrt(n)))[:, None]
        index = np.arange(window, n + 1)
    else:
        xx, xy = _growing(X, y)
        if method == "recursive-estimates":
            index = np.arange(k, n + 1)
            A, c2, size = xx[k - 1 :], xy[k - 1 :], index.astype(float)
        else:
            index = np.arange(window, n + 1)
            pad_x = np.concatenate([np.zeros((1, k, k)), xx])
            pad_y = np.concatenate([np.zeros((1, k)), xy])
            A = pad_x[window:] - pad_x[: n + 1 - window]
            c2 = pad_y[window:] - pad_y[: n + 1 - window]
            size = np.full(index.size, float(window))
        scaled = A / np.outer(norms, norms)
        _refuse_singular(
            np.linalg.cond(scaled),
            (
                "the first observations"
                if method == "recursive-estimates"
                else "one of the windows"
            ),
        )
        # deviations directly, from the normal equations of the residuals
        shift = np.linalg.solve(scaled, ((c2 - A @ beta) / norms)[..., None])[..., 0]
        shift = shift / norms
        if rescale:
            roots = np.array([_root(M / m) for M, m in zip(A, size)])
            turned = np.einsum("tij,tj->ti", roots, shift)
        else:
            turned = shift @ _root(X.T @ X / n)
        process = turned * (size / (sigma * np.sqrt(n)))[:, None]
    if functional == "range":
        if method != "recursive-estimates":
            raise MethodIncompatibility(
                "cusum_test: functional='range' is for method="
                "'recursive-estimates'.",
                recovery_hint="Use functional='max'.",
            )
        low = np.minimum(process.min(axis=0), 0.0)
        high = np.maximum(process.max(axis=0), 0.0)
        stat, law = float(np.max(high - low)), "range"
    else:
        stat = float(np.max(np.abs(process)))
    sf, ppf = _sup_law(law, window / n if window else 0.0)
    dim = process.shape[1]
    p_one = float(sf(stat))
    crit = float(ppf((1.0 - alpha) ** (1.0 / dim)))
    return {
        "process": process,
        "index": index,
        "statistic": stat,
        "p_value": float(-np.expm1(dim * np.log1p(-min(p_one, 1.0 - 1e-16)))),
        "critical_value": crit,
        "reject": bool(stat > crit),
        "window": window or None,
    }
