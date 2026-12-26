"""Multi-start search for the bandwidths of the product kernel estimators.

Bandwidths of continuous variables are searched on the log scale, the
smoothing parameters of categorical variables on ``[0, upper]``. A fixed
set of trial points (the rule of thumb and scaled copies of it, then
quasi-random points) is evaluated first; L-BFGS-B with the analytic
gradient is started from the ``nstart`` best of them and the lowest
minimum wins. The trial points do not depend on the state of any random
number generator. The variables and the criterion are measured in powers of
two near their own size, so the stopping rules do not depend on the units of
the data.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from ..core._units import binary_scale
from ..exceptions import ConvergenceWarning, MethodIncompatibility, NumericalInstability
from ._np_mixed import ProductKernel, spread

__all__ = ["reference_bandwidths", "search_bandwidths", "resolve_bandwidth"]

#: largest continuous bandwidth searched, in standard deviations: the
#: variable then enters a local linear fit linearly (and a local constant
#: fit not at all) to about 1e-8
_H_MAX_SD = 1e4

Criterion = Callable[[np.ndarray, bool], Tuple[float, np.ndarray]]


def reference_bandwidths(
    x: np.ndarray, n: int, order: int = 2, constant: float = 1.06
) -> np.ndarray:
    """``constant * min(sd, IQR/1.349) * n^(-1/(2 order + q))`` per column."""
    q = x.shape[1]
    return np.asarray(constant * spread(x) * n ** (-1.0 / (2.0 * order + q)))


def _trial_points(
    ref: np.ndarray, cap: np.ndarray, upper: np.ndarray, count: int
) -> List[np.ndarray]:
    q, r = ref.size, upper.size
    out = []
    for f in (1.0, 0.5, 2.0, 4.0):
        out.append(np.concatenate([np.log(f * ref), np.minimum(0.3 * f, 0.9) * upper]))
    # every variable (nearly) smoothed out: the linear / constant fit
    out.append(np.concatenate([np.log(0.5 * cap), 0.95 * upper]))
    # one variable smoothed out, the others at the rule of thumb
    for s in range(q + r if q + r > 1 else 0):
        p = out[0].copy()
        p[s] = np.log(0.5 * cap[s]) if s < q else 0.95 * upper[s - q]
        out.append(p)
    u = qmc.Halton(q + r, scramble=False).random(count + 1)[1:]
    lo = np.concatenate([np.log(0.15 * ref), np.zeros(r)])
    hi = np.concatenate([np.log(np.minimum(20.0 * ref, cap)), upper])
    out.extend(lo + u * (hi - lo))
    return out


def search_bandwidths(
    f: Criterion,
    kernel: ProductKernel,
    x: np.ndarray,
    what: str,
    nstart: int = 4,
    order: Optional[int] = None,
    size: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Minimise ``f(bw, grad) -> (value, gradient in (log h, lam))``.

    ``size`` is the order of magnitude of a criterion that is measured in
    units of the data (the variance of the outcome for a mean squared error).
    The stopping rules of the optimisers are absolute below one, so they are
    applied to the criterion divided by the nearest power of two.
    """
    q = kernel.q
    sd = np.std(x, axis=0, ddof=1) if q else np.zeros(0)
    if np.any(~(sd > 0)):
        raise NumericalInstability(
            f"{what}: a continuous variable does not vary.",
            recovery_hint="Drop the constant variable.",
        )
    unit, level = binary_scale(sd), float(binary_scale(size))
    raw, f = f, lambda b, grad: _divided(raw(b, grad), level)
    # bandwidths below are in units of ``unit``
    sd = sd / unit
    ref = reference_bandwidths(x / unit, x.shape[0], order or kernel.ck.order)
    cap = _H_MAX_SD * sd
    upper = kernel.upper
    lo = np.concatenate([np.log(0.02 * ref), np.zeros(upper.size)])
    hi = np.concatenate([np.log(cap), upper])

    def to_bw(t: np.ndarray) -> np.ndarray:
        return np.concatenate([unit * np.exp(t[:q]), np.clip(t[q:], 0.0, upper)])

    trials = _trial_points(ref, cap, upper, 8 + 6 * kernel.size)
    values = np.array([f(to_bw(t), False)[0] for t in trials])
    finite = np.isfinite(values)
    if not finite.any():
        raise NumericalInstability(
            f"{what}: the criterion is not finite at any trial bandwidth.",
            recovery_hint="Pass numeric bandwidths, use the gaussian kernel, or "
            "lower the degree: some local fits have too few neighbours.",
        )
    ranked = np.argsort(np.where(finite, values, np.inf), kind="stable")
    ranked = ranked[: max(1, min(nstart, int(finite.sum())))]
    worst = float(values[finite].max())
    wall = worst + 10.0 * (abs(worst) + 1.0)

    def obj(t: np.ndarray) -> Tuple[float, np.ndarray]:
        v, g = f(to_bw(t), True)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            return wall, np.zeros_like(t)
        return v, g

    best_t, best_v, converged = trials[int(ranked[0])], float(values[ranked[0]]), False
    smooth = kernel.ck.name != "uniform" or q == 0
    found = []
    for i in ranked:
        t0 = np.clip(trials[int(i)], lo, hi)
        if smooth:
            res = minimize(
                obj,
                t0,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(lo, hi)),
                # tight: along a bandwidth that tends to infinity the criterion
                # falls slowly, and 1e-8 stops on that plateau
                options={"maxiter": 300, "ftol": 1e-14, "gtol": 1e-9, "maxcor": 12},
            )
        else:
            res = _simplex(f, to_bw, t0, lo, hi, 0.3, wall)
        found.append(float(res.fun))
        if np.isfinite(res.fun) and res.fun < best_v:
            best_t, best_v = np.asarray(res.x), float(res.fun)
            # a line search that cannot improve further is a minimum to
            # rounding, not a failure
            converged = bool(res.success) or res.status == 2
    if kernel.ck.support is not None and q:
        # compact kernels: the criterion has kinks, finish without gradients
        res = _simplex(f, to_bw, best_t, lo, hi, 0.02, wall)
        if res.fun < best_v:
            best_t, best_v = np.asarray(res.x), float(res.fun)
            converged = converged or bool(res.success)
    for s in range(q):  # an infinite bandwidth is approached, not reached
        if best_t[s] > np.log(3.0 * sd[s]) and best_t[s] < hi[s]:
            t = best_t.copy()
            t[s] = hi[s]
            v = f(to_bw(t), False)[0]
            if v <= best_v + 1e-12 * abs(best_v):
                best_t, best_v = t, float(v)
    if smooth and kernel.ck.support is None and np.isfinite(best_v):
        # after the loop: a bandwidth sent to infinity moves the others
        best_t, best_v = _newton_finish(obj, best_t, best_v, lo, hi)
    if not converged and not np.isclose(min(found, default=np.inf), best_v, rtol=1e-8):
        warnings.warn(
            f"{what}: the bandwidth search did not converge; the best point "
            "found is used.",
            ConvergenceWarning,
            stacklevel=4,
        )
    at_lower = [bool(v) for v in best_t[:q] <= lo[:q] + 1e-6]
    info: Dict[str, Any] = {
        "criterion": best_v * level,
        "converged": bool(converged),
        "local_minima": sorted(v * level for v in found),
        "at_lower_bound": at_lower,
        "smoothed_out": [bool(v) for v in best_t >= hi - 1e-6],
    }
    if any(at_lower):
        warnings.warn(
            f"{what}: a bandwidth stopped at the lower end of the search range "
            "(2% of the rule of thumb). Ties or heaping in a regressor make "
            "the criterion fall towards zero bandwidth.",
            RuntimeWarning,
            stacklevel=4,
        )
    return to_bw(best_t), info


def _newton_finish(
    obj: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    t: np.ndarray,
    v: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Newton steps on the gradient, for the coordinates off the bounds.

    Around the minimum the criterion changes by less than its rounding error
    while a bandwidth still moves in the sixth digit, so where a search on
    its values stops differed between scipy releases (3.7e-6 in one
    bandwidth). The gradient still has the digits. A step is kept only if it
    makes the gradient smaller and the criterion no larger.
    """
    free = np.flatnonzero((t > lo + 1e-6) & (t < hi - 1e-6))
    if free.size == 0:
        return t, v
    g = obj(t)[1][free]
    for _ in range(6):
        size = float(np.max(np.abs(g)))
        if size == 0.0:
            break
        H = np.empty((free.size, free.size))
        for j, s in enumerate(free):
            step = np.zeros_like(t)
            step[s] = 1e-4
            H[:, j] = (obj(t + step)[1][free] - obj(t - step)[1][free]) / 2e-4
        H = 0.5 * (H + H.T)
        eig = np.linalg.eigvalsh(H) if np.all(np.isfinite(H)) else np.zeros(1)
        if not eig[0] > 1e-10 * abs(eig[-1]):
            break  # flat or not a minimum in some direction: leave the search's point
        move = np.linalg.solve(H, -g)
        if float(np.max(np.abs(move))) > 0.05:
            break
        new = t.copy()
        new[free] += move
        if np.any(new < lo) or np.any(new > hi):
            break
        v_new, g_all = obj(new)
        g_new = g_all[free]
        if not v_new <= v + 1e-12 * abs(v) or float(np.max(np.abs(g_new))) >= size:
            break
        t, v, g = new, float(v_new), g_new
        if float(np.max(np.abs(move))) < 1e-11:
            break
    return t, v


def _divided(value: Tuple[float, np.ndarray], level: float) -> Tuple[float, np.ndarray]:
    return value[0] / level, value[1] / level


def _simplex(
    f: Criterion,
    to_bw: Callable[[np.ndarray], np.ndarray],
    t0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    step: float,
    wall: float,
) -> Any:
    k = t0.size
    start = np.tile(t0, (k + 1, 1))
    for s in range(k):
        start[s + 1, s] = t0[s] + step if t0[s] + step <= hi[s] else t0[s] - step

    def g(t: np.ndarray) -> float:
        v = f(to_bw(np.clip(t, lo, hi)), False)[0]
        return float(v) if np.isfinite(v) else wall

    res = minimize(
        g,
        t0,
        method="Nelder-Mead",
        options={
            "initial_simplex": start,
            "xatol": 1e-6,
            "fatol": 1e-13,
            "maxfev": 150 * k,
        },
    )
    res.x = np.clip(res.x, lo, hi)
    return res


def resolve_bandwidth(
    value: Any,
    names_c: Sequence[str],
    names_d: Sequence[str],
    names: Sequence[str],
    upper: np.ndarray,
    function: str,
) -> np.ndarray:
    """A user's bandwidths (number, sequence in the order of the variables,
    or mapping by name) as the internal vector."""
    if isinstance(value, dict) or hasattr(value, "items"):
        given = {str(k): v for k, v in dict(value).items()}
        missing = [v for v in names if v not in given]
        extra = [v for v in given if v not in names]
        if missing or extra:
            raise MethodIncompatibility(
                f"{function}: bandwidth must name every variable once; "
                f"missing {missing}, unknown {extra}.",
                recovery_hint="Use {'x1': 0.5, ...} with all variables.",
            )
    else:
        arr = np.atleast_1d(np.asarray(value, dtype=float))
        if arr.ndim != 1 or arr.size != len(names):
            raise MethodIncompatibility(
                f"{function}: {arr.size} bandwidths for {len(names)} variables.",
                recovery_hint="Give one per variable, in the order of the "
                "variables, or a dict by name.",
            )
        given = dict(zip(names, arr.tolist()))
    bw = np.array([float(given[v]) for v in [*names_c, *names_d]])
    q = len(names_c)
    if not np.all(np.isfinite(bw)) or np.any(bw[:q] <= 0):
        raise MethodIncompatibility(
            f"{function}: bandwidths must be positive finite numbers.",
            recovery_hint="Bandwidths of continuous variables are in the units "
            "of the variable.",
        )
    if np.any(bw[q:] < 0) or np.any(bw[q:] > upper + 1e-12):
        raise MethodIncompatibility(
            f"{function}: the smoothing parameter of a categorical variable "
            f"must lie between 0 and {upper.tolist()}.",
            recovery_hint="0 keeps the categories apart, the upper bound "
            "smooths the variable out.",
        )
    return bw
