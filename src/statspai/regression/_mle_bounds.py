"""Box constraints for :func:`statspai.mle` (``lower=`` / ``upper=``).

The maximum over a box is found in two stages. A bounded quasi-Newton
search (L-BFGS-B) locates it and the parameters that end on a bound; the
others are then taken to the maximum with the Newton iteration of
``sp.mle``, the bounded ones held fixed. A parameter stays on its bound
only while the log-likelihood falls towards the inside of the box (the
Kuhn-Tucker condition); one that does not is released and the search
goes on.
"""

from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["BoundSpec", "read_bounds", "restrict", "maximise_in_box"]

BoundSpec = Union[None, float, Sequence[float], np.ndarray, Mapping[str, float]]


def _one_side(spec: BoundSpec, names: List[str], default: float, arg: str) -> Any:
    out = np.full(len(names), default)
    if spec is None:
        return out
    if isinstance(spec, Mapping):
        unknown = [str(k) for k in spec if str(k) not in names]
        if unknown:
            raise MethodIncompatibility(
                f"mle: {arg}= names {unknown}, which are not parameters ({names}).",
                recovery_hint="Use the names of start= (or param_names=).",
            )
        for key, value in spec.items():
            if value is not None:
                out[names.index(str(key))] = float(value)
    else:
        values = np.asarray(spec, dtype=float)
        if values.ndim == 0:
            out[:] = float(values)
        elif values.shape == out.shape:
            out[:] = values
        else:
            raise MethodIncompatibility(
                f"mle: {arg}= has {values.size} value(s) for {len(names)} "
                "parameters.",
                recovery_hint="Pass one number for all, one per parameter, or a "
                "dict for some of them.",
            )
    if np.any(np.isnan(out)):
        raise MethodIncompatibility(
            f"mle: {arg}= holds a missing value.",
            recovery_hint="Leave a parameter out of the dict (or use inf) for no "
            "bound.",
        )
    return out


def read_bounds(
    lower: BoundSpec, upper: BoundSpec, names: List[str], start: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The two bound vectors, or None when no parameter is bounded."""
    if lower is None and upper is None:
        return None
    lo = _one_side(lower, names, -np.inf, "lower")
    hi = _one_side(upper, names, np.inf, "upper")
    if np.any(lo > hi):
        j = int(np.argmax(lo > hi))
        raise MethodIncompatibility(
            f"mle: the lower bound of {names[j]!r} ({lo[j]:g}) is above its "
            f"upper bound ({hi[j]:g}).",
            recovery_hint="Swap the two bounds.",
        )
    if np.all(lo == hi):
        raise MethodIncompatibility(
            "mle: lower= equals upper= for every parameter, so nothing is left "
            "to estimate.",
            recovery_hint="Leave at least one parameter free.",
        )
    out = (start < lo) | (start > hi)
    if np.any(out):
        j = int(np.argmax(out))
        raise MethodIncompatibility(
            f"mle: start= puts {names[j]!r} at {start[j]:g}, outside its bounds "
            f"[{lo[j]:g}, {hi[j]:g}].",
            recovery_hint="Start every parameter inside the box.",
        )
    if not (np.any(np.isfinite(lo)) or np.any(np.isfinite(hi))):
        return None
    return lo, hi


def _embed(theta: np.ndarray, free: np.ndarray, full: np.ndarray) -> np.ndarray:
    out = full.astype(np.result_type(theta, float))
    out[free] = theta
    return out


def restrict(lik: Any, full: np.ndarray, free: np.ndarray) -> Any:
    """The likelihood of the free parameters, the others held at ``full``."""
    if np.all(free):
        return lik
    f, grad, data = lik._f, lik._gradient, lik._data
    full = np.asarray(full, dtype=float).copy()

    def loglik(theta: np.ndarray, *rest: Any) -> Any:
        return f(_embed(theta, free, full), *rest)

    def gradient(theta: np.ndarray, *rest: Any) -> Any:
        g = np.asarray(grad(_embed(theta, free, full), *rest), dtype=float)
        return (g.reshape(1, -1) if g.ndim == 1 else g)[:, free]

    out = type(lik)(loglik, data, None if grad is None else gradient)
    out.mode, out.per_obs = lik.mode, lik.per_obs
    return out


def _inward_slopes(
    lik: Any, theta: np.ndarray, lo: np.ndarray, hi: np.ndarray, at: np.ndarray
) -> np.ndarray:
    """Directional derivative of the total towards the inside of the box for
    each parameter in ``at`` (positive: it should leave its bound), in units
    of the log-likelihood per natural length of the parameter."""
    out = np.full(theta.size, -np.inf)
    f0, size = lik.total(theta), lik.magnitude(theta)
    exact = lik._gradient is not None or lik.mode == "complex"
    g = lik.scores(theta).sum(axis=0) if exact else None
    for j in np.flatnonzero(at):
        if lo[j] == hi[j]:
            continue
        sign = 1.0 if theta[j] <= lo[j] else -1.0
        unit = max(1.0, abs(float(theta[j])))
        if g is not None:
            out[j] = sign * g[j] * unit / size
            continue
        # second-order one-sided difference inside the box
        h = min(1e-5 * unit, 0.25 * float(hi[j] - lo[j]))
        f = []
        for step in (h, 2.0 * h):
            t = theta.copy()
            t[j] += sign * step
            f.append(lik.total(t))
        out[j] = (4.0 * f[0] - f[1] - 3.0 * f0) / (2.0 * h) * unit / size
    return out


def maximise_in_box(
    lik: Any,
    theta0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    maxiter: int,
    tol: float,
    newton: Callable[..., Tuple[np.ndarray, int]],
) -> Tuple[np.ndarray, int, np.ndarray, bool]:
    """Maximise ``lik`` over ``[lo, hi]``.

    Returns the estimate, the iterations, the mask of free parameters and
    whether the Kuhn-Tucker condition holds at every bound that binds.
    """
    from scipy.optimize import minimize

    exact = lik._gradient is not None or lik.mode == "complex"
    size = lik.magnitude(theta0)

    def objective(theta: np.ndarray) -> float:
        value = lik.total(np.clip(theta, lo, hi))
        return -value / size if np.isfinite(value) else 1e10

    def slope(theta: np.ndarray) -> np.ndarray:
        g = -lik.scores(np.clip(theta, lo, hi)).sum(axis=0) / size
        return np.where(np.isfinite(g), g, 0.0)

    box = list(
        zip(
            (None if not np.isfinite(v) else float(v) for v in lo),
            (None if not np.isfinite(v) else float(v) for v in hi),
        )
    )
    theta = np.asarray(theta0, dtype=float).copy()
    n_iter, optimal = 0, False
    free = np.ones(theta.size, dtype=bool)
    for _ in range(3 * theta.size + 3):
        search = minimize(
            objective,
            theta,
            method="L-BFGS-B",
            jac=slope if exact else None,
            bounds=box,
            options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-9},
        )
        found = np.clip(search.x, lo, hi)
        if lik.total(found) >= lik.total(theta):
            theta = found
        n_iter += int(search.nit)
        width = 1e-7 * np.maximum(1.0, np.abs(theta))
        at_lo, at_hi = theta - lo <= width, hi - theta <= width
        theta = np.where(at_lo, lo, np.where(at_hi, hi, theta))
        at = at_lo | at_hi
        release = at & (_inward_slopes(lik, theta, lo, hi, at) > 1e-7)
        if release.any():
            # nudge inside; the next search starts from there
            room = np.where(np.isfinite(hi - lo), 0.1 * (hi - lo), 0.1)
            step = np.minimum(1e-2 * np.maximum(1.0, np.abs(theta)), room)
            theta = np.where(
                release, np.where(at_lo, theta + step, theta - step), theta
            )
            continue
        free = ~at
        if free.any():
            part = restrict(lik, theta, free)

            def inside(t: np.ndarray) -> bool:
                return bool(np.all(t >= lo[free]) and np.all(t <= hi[free]))

            polished, steps = newton(part, theta[free], maxiter, tol, inside)
            theta = _embed(polished, free, theta)
            n_iter += steps
            now_at = free & ((theta - lo <= width) | (hi - theta <= width))
            if now_at.any():
                # the Newton finish ran into a bound: another round
                continue
        optimal = bool(np.all(_inward_slopes(lik, theta, lo, hi, at) <= 1e-6))
        break
    return theta, n_iter, free, optimal
