"""Maximisation and covariance estimation shared by the likelihood models
of :func:`statspai.mgarch`.

A model supplies ``terms(theta)`` (T log-likelihood terms, NaN where a
covariance matrix is not positive definite), ``feasible(theta)``,
``starts()``, ``bounds`` and ``scale`` (the natural size of every
parameter). The search is a bounded quasi-Newton run on scaled parameters
from the best starting values, then Newton steps on numerical
derivatives; the covariance uses the extrapolated Hessian of
:mod:`statspai.timeseries._smooth_derivs`.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from ..exceptions import ConvergenceFailure
from . import _garch_numerics as _gn
from . import _smooth_derivs as _sd

#: score statistic ``g' V g`` above which the estimate is reported as not
#: converged (twice the log likelihood still to be gained, to second order)
_DECREMENT = 1e-5


def maximize(model: Any, max_starts: int = 3) -> Dict[str, Any]:
    """Maximum likelihood estimates of ``model``; see the module
    docstring. Returns ``theta``, ``loglik``, ``converged`` and
    ``decrement``."""
    scale = np.asarray(model.scale, float)
    lo = np.array([-np.inf if b[0] is None else b[0] for b in model.bounds])
    hi = np.array([np.inf if b[1] is None else b[1] for b in model.bounds])

    def objective(theta: np.ndarray) -> float:
        theta = np.asarray(theta, float)
        if np.any(theta < lo) or np.any(theta > hi) or not model.feasible(theta):
            return 1e15
        v = float(np.sum(model.terms(theta)))
        return -v if np.isfinite(v) else 1e15

    def raw(theta: np.ndarray) -> float:
        v = float(np.sum(model.terms(np.asarray(theta, float))))
        return -v if np.isfinite(v) else np.nan

    def value_grad(r: np.ndarray) -> Tuple[float, np.ndarray]:
        theta = r * scale
        f = objective(theta)
        if f >= 1e15:
            return 1e15, np.zeros_like(r)
        g = -_gn.numeric_scores(model.terms, theta, scale).sum(axis=0) * scale
        # a difference step outside the region: no information there
        return f, np.where(np.isfinite(g), g, 0.0)

    ranked = sorted(
        ((objective(th), i, th) for i, th in enumerate(model.starts())),
        key=lambda item: item[:2],
    )
    ranked = [item for item in ranked if item[0] < 1e15]
    if not ranked:
        raise ConvergenceFailure(
            "mgarch: no starting value gives positive definite conditional "
            "covariance matrices at every date.",
            recovery_hint="Check for collinear series, rescale the returns "
            "(percent), or fit a simpler model ('ccc', or "
            "structure='diagonal').",
        )
    best_f, best = np.inf, ranked[0][2]
    r_bounds = [
        (None if b[0] is None else b[0] / s, None if b[1] is None else b[1] / s)
        for b, s in zip(model.bounds, scale)
    ]
    for _, _, th0 in ranked[:max_starts]:
        x0 = np.asarray(th0, float) / scale
        for _round in range(4):
            # a failed line search (a step into the infeasible region)
            # ends L-BFGS-B early; restarting drops the stale curvature
            res = minimize(
                value_grad,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=r_bounds,
                options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-7, "maxcor": 20},
            )
            gain = value_grad(x0)[0] - float(res.fun)
            x0 = np.asarray(res.x, float)
            if gain < 1e-7:
                break
        f = objective(x0 * scale)
        if f < best_f - 1e-9:
            best_f, best = f, x0 * scale
    theta = _gn.newton_polish(objective, raw, model.terms, best, scale)
    theta = _sd.polish(objective, raw, model.terms, theta, scale)
    theta = model.normalize(theta)
    return {"theta": theta, "loglik": -objective(theta), "raw": raw}


def covariance(
    model: Any, theta: np.ndarray, vce: str, fixed: Optional[List[int]] = None
) -> Dict[str, Any]:
    """Covariance of the estimates at ``theta`` (``'oim'``, ``'opg'`` or
    ``'robust'``) with the convergence measure ``g' H^{-1} g``.

    ``fixed``: positions held fixed (at a bound): their rows are NaN."""
    scale = np.asarray(model.scale, float)
    K = theta.size
    held = set(fixed or [])
    free = [i for i in range(K) if i not in held]
    V_full = np.full((K, K), np.nan)
    if not free:  # every parameter sits on a bound
        return {
            "vcov": V_full,
            "se": np.full(K, np.nan),
            "decrement": 0.0,
            "scores": np.empty((model.terms(theta).size, 0)),
        }

    def full(r: np.ndarray) -> np.ndarray:
        th = theta.copy()
        th[free] = r
        return th

    def terms(r: np.ndarray) -> np.ndarray:
        out: np.ndarray = model.terms(full(r))
        return out

    def raw(r: np.ndarray) -> float:
        return float(-np.sum(terms(r)))

    r0, s0 = theta[free], scale[free]
    scores = _sd.scores(raw, terms, r0, s0)
    H = _sd.information(raw, r0, s0)
    out: Dict[str, Any] = {
        "vcov": None,
        "se": np.full(K, np.nan),
        "decrement": np.nan,
        "scores": scores,
    }
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(scores))):
        return out
    # invert on the natural scale of the parameters (omega and the
    # correlations can differ by many orders of magnitude)
    Hs = H * np.outer(s0, s0)
    Ss = scores * s0
    try:
        np.linalg.cholesky((Hs + Hs.T) / 2.0)
        Hi = np.linalg.inv(Hs)
        if vce == "oim":
            V = Hi
        elif vce == "opg":
            V = np.linalg.inv(Ss.T @ Ss)
        else:
            V = Hi @ (Ss.T @ Ss) @ Hi
    except np.linalg.LinAlgError:
        return out
    g = Ss.sum(axis=0)
    out["decrement"] = float(g @ Hi @ g)
    V = (V + V.T) / 2.0 * np.outer(s0, s0)
    V_full[np.ix_(free, free)] = V
    out["vcov"] = V_full
    out["se"] = np.sqrt(np.diag(V_full))
    return out


def at_bounds(model: Any, theta: np.ndarray) -> List[int]:
    """Positions of the parameters that sit on a bound, and those a model
    reports itself (``edge``)."""
    own = getattr(model, "edge", None)
    out: List[int] = [] if own is None else list(own(theta))
    for i, (b, s) in enumerate(zip(model.bounds, model.scale)):
        for edge in b:
            if edge is not None and abs(theta[i] - edge) <= 1e-6 * s:
                out.append(i)
                break
    return sorted(set(out))


def warn_fit(fn: str, names: List[str], edge: List[int], cov: Dict[str, Any]) -> bool:
    """Warn about estimates on a bound and about non-convergence; returns
    whether the fit counts as converged."""
    if edge:
        warnings.warn(
            f"{fn}: the estimate of "
            + ", ".join(names[i] for i in edge)
            + " is on the edge of the parameter space; its standard error is "
            "NaN and those of the other parameters hold it fixed.",
            RuntimeWarning,
            stacklevel=4,
        )
    if cov["vcov"] is None:
        warnings.warn(
            f"{fn}: the information matrix is singular or not positive "
            "definite at the estimate; standard errors are NaN.",
            RuntimeWarning,
            stacklevel=4,
        )
        return False
    if not cov["decrement"] < _DECREMENT:
        warnings.warn(
            f"{fn}: the search did not converge (g' V g = "
            f"{cov['decrement']:.3g} at the estimate, zero at a maximum).",
            RuntimeWarning,
            stacklevel=4,
        )
        return False
    return True
