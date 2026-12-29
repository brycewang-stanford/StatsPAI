"""Fluctuation tests of the equations of a VAR or a VECM: every type of R
``vars::stability``."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Tuple, cast

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["METHODS", "equation_stability"]

METHODS = (
    "recursive-estimates",
    "moving-estimates",
    "ols-cusum",
    "ols-mosum",
    "recursive-cusum",
    "recursive-mosum",
    "score-cusum",
    "score-mosum",
)
_REPS, _STEPS = 20_000, 1_000


@lru_cache(maxsize=16)
def _motion_increment_sup(window: int) -> np.ndarray:
    """Sorted draws of ``sup_t |W(t + h) - W(t)|``, ``W`` a Brownian motion
    and ``h = window / 1000``, from a fixed seed."""
    rng = np.random.default_rng(20251214)
    out = np.empty(_REPS)
    size = 2_000
    for start in range(0, _REPS, size):
        steps = rng.normal(size=(size, _STEPS)) / np.sqrt(_STEPS)
        path = np.concatenate([np.zeros((size, 1)), np.cumsum(steps, axis=1)], axis=1)
        out[start : start + size] = np.abs(path[:, window:] - path[:, :-window]).max(
            axis=1
        )
    out.sort()
    return out


@lru_cache(maxsize=32)
def _residual_sup(share: float, window: int) -> np.ndarray:
    """Sorted draws of the supremum of the OLS-CUSUM limit when the constant
    is not in the span of the regressors, ``B0(t) + t sqrt(share) Z`` with
    ``Z`` standard normal, ``share`` the part of the constant the regressors
    leave; for ``window > 0``, of its increments over ``window / 1000``."""
    rng = np.random.default_rng(20251214)
    grid = np.arange(_STEPS + 1) / _STEPS
    out = np.empty(_REPS)
    size = 2_000
    for start in range(0, _REPS, size):
        steps = rng.normal(size=(size, _STEPS)) / np.sqrt(_STEPS)
        path = np.concatenate([np.zeros((size, 1)), np.cumsum(steps, axis=1)], axis=1)
        path += grid * (np.sqrt(share) * rng.normal(size=(size, 1)) - path[:, -1:])
        if window:
            path = path[:, window:] - path[:, :-window]
        out[start : start + size] = np.abs(path).max(axis=1)
    out.sort()
    return out


def _unspanned_constant(X: np.ndarray) -> float:
    """One minus the uncentred R-squared of the constant on ``X``."""
    ones = np.ones(X.shape[0])
    fitted = X @ _lstsq(X, ones, rcond=None)[0]
    share = 1.0 - float(np.mean(fitted))
    return 0.0 if share < 1e-10 else min(round(share, 2), 1.0)


def _inverse_root(A: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(A)
    if w.min() <= 1e-14 * w.max():
        raise DataInsufficient(
            "fluctuation_test: the scores are collinear.",
            recovery_hint="Use method='ols-cusum', or fewer lags.",
        )
    return np.asarray((v / np.sqrt(w)) @ v.T)


def _recursive_residuals(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n, k = X.shape
    out = np.empty(n - k)
    R = np.linalg.qr(X[:k], mode="r")
    if np.linalg.cond(R) > 1e12:
        raise DataInsufficient(
            "fluctuation_test: the first observations do not identify the "
            "coefficients, so there are no recursive residuals.",
            recovery_hint="Use method='ols-cusum'.",
        )
    for t in range(k, n):
        b = _lstsq(X[:t], y[:t], rcond=None)[0]
        Rt = cast(np.ndarray, np.linalg.qr(X[:t], mode="r"))
        lever = np.linalg.solve(Rt.T, X[t])
        out[t - k] = (y[t] - X[t] @ b) / np.sqrt(1.0 + lever @ lever)
    return out


def _window(n: int, bandwidth: float) -> int:
    if not 0.0 < float(bandwidth) < 1.0:
        raise MethodIncompatibility(
            f"fluctuation_test: bandwidth must lie in (0, 1), got {bandwidth!r}.",
            recovery_hint="The window's share of the sample; 0.15 is usual.",
        )
    window = int(np.floor(n * float(bandwidth)))
    if window < 2:
        raise DataInsufficient(
            f"fluctuation_test: a window of {window} observation(s) is too short.",
            recovery_hint="Raise bandwidth.",
        )
    return window


def _steps(window: int, n: int) -> int:
    return max(int(round(window / n * _STEPS)), 1)


def _tail(draws: np.ndarray, stat: float) -> float:
    return float(1.0 - np.searchsorted(draws, stat, side="left") / draws.size)


def _moving(steps: np.ndarray, window: int) -> np.ndarray:
    c = np.concatenate([np.zeros((1, steps.shape[1])), np.cumsum(steps, axis=0)])
    return np.asarray(c[window:] - c[:-window])


def _one(
    X: np.ndarray, y: np.ndarray, method: str, bandwidth: float, alpha: float
) -> Tuple[np.ndarray, float, float, List[str]]:
    """Process, statistic, p-value and the names of extra coordinates."""
    from scipy.stats import kstwobign

    from ._fluctuation_process import bridge_increment_sup, fluctuation_process

    n, k = X.shape
    if method in ("recursive-estimates", "moving-estimates", "ols-mosum"):
        if method != "recursive-estimates":
            window = _window(n, bandwidth)
            if method == "moving-estimates" and window <= k:
                raise DataInsufficient(
                    f"fluctuation_test: a window of {window} observations cannot "
                    f"identify {k} coefficients.",
                    recovery_hint="Raise bandwidth, or use method='ols-mosum'.",
                )
        out = fluctuation_process(X, y, method, bandwidth, True, "max", alpha)
        stat, p = out["statistic"], out["p_value"]
        share = _unspanned_constant(X) if method == "ols-mosum" else 0.0
        if share:
            p = _tail(_residual_sup(share, _steps(window, n)), stat)
        return out["process"], stat, p, []
    if method.startswith("recursive-"):
        w = _recursive_residuals(X, y)
        m = w.size
        steps = (w / (np.std(w, ddof=1) * np.sqrt(m)))[:, None]
        if method == "recursive-cusum":
            from .structural_break import _bm_linear_crossing_pvalue

            path = np.cumsum(steps, axis=0)
            line = 1.0 + 2.0 * np.arange(1, m + 1) / m
            stat = float(np.max(np.abs(path[:, 0]) / line))
            return path, stat, float(_bm_linear_crossing_pvalue(stat)), []
        window = _window(m, bandwidth)
        path = _moving(steps, window)
        draws = _motion_increment_sup(_steps(window, m))
    else:
        b = _lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        if method == "ols-cusum":
            path = np.cumsum(e)[:, None] / np.sqrt(e @ e / (n - k) * n)
            stat = float(np.max(np.abs(path)))
            share = _unspanned_constant(X)
            p = _tail(_residual_sup(share, 0), stat) if share else kstwobign.sf(stat)
            return path, stat, float(p), []
        score = np.column_stack([X * e[:, None], e**2 - np.mean(e**2)])
        steps = score @ _inverse_root(score.T @ score / n) / np.sqrt(n)
        if method == "score-cusum":
            path = np.cumsum(steps, axis=0)
            stat = float(np.max(np.abs(path)))
            p1 = float(kstwobign.sf(stat))
            p = -np.expm1(path.shape[1] * np.log1p(-min(p1, 1 - 1e-16)))
            return path, stat, float(p), ["_variance"]
        window = _window(n, bandwidth)
        path = _moving(steps, window)
        draws = bridge_increment_sup(_steps(window, n))
    stat = float(np.max(np.abs(path)))
    p1 = _tail(draws, stat)
    p = -np.expm1(path.shape[1] * np.log1p(-min(p1, 1 - 1e-16)))
    return path, stat, float(p), ["_variance"] if method == "score-mosum" else []


def equation_stability(
    X: np.ndarray,
    Y: np.ndarray,
    equations: List[str],
    regressors: List[str],
    method: str,
    bandwidth: float,
    alpha: float,
) -> pd.DataFrame:
    """One row per equation: ``statistic``, ``pvalue``, ``reject``;
    ``attrs['process']`` maps each equation to its process."""
    if method not in METHODS:
        raise MethodIncompatibility(
            f"fluctuation_test: method must be one of {list(METHODS)}, got "
            f"{method!r}.",
            recovery_hint="'ols-cusum' is the usual first look.",
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"fluctuation_test: alpha must lie in (0, 1), got {alpha!r}.",
            recovery_hint="alpha=0.05.",
        )
    n, k = X.shape
    if n <= 2 * k + 2:
        raise DataInsufficient(
            f"fluctuation_test: {n} observations for {k} regressors.",
            recovery_hint="Use fewer lags.",
        )
    rows = []
    processes: Dict[str, Any] = {}
    for i, name in enumerate(equations):
        path, stat, p, extra = _one(X, Y[:, i], method, float(bandwidth), float(alpha))
        labels = regressors + extra
        if path.shape[1] == 1 and k != 1:
            labels = ["residuals"]
        processes[name] = pd.DataFrame(path, columns=labels[: path.shape[1]])
        rows.append(
            {"equation": name, "statistic": stat, "pvalue": p, "reject": p < alpha}
        )
    table = pd.DataFrame(rows).set_index("equation")
    table.attrs.update(process=processes, n_regressors=int(k), method=method)
    return table
