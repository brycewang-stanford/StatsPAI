"""
Posterior summaries without a Markov chain, for a user-written density:
quadrature on a grid for up to three parameters (``sp.bayes_quadrature``)
and importance sampling with its diagnostics (``sp.importance_sampling``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, interpolate, linalg, ndimage

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ..output._lineage import records_provenance
from ._core import check_conf_level
from ._userpost import UserPosterior, check_data, laplace

__all__ = [
    "bayes_quadrature",
    "BayesQuadratureResult",
]


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")


class _PosteriorTable(ResultProtocolMixin):
    """Accessors common to the two results."""

    table: pd.DataFrame
    level: float
    n_obs: int
    log_marginal_likelihood: Optional[float]
    prior: Dict[str, Any]
    _post: Any

    @property
    def params(self) -> pd.Series:
        """Posterior means."""
        return self.table["mean"]

    @property
    def std_errors(self) -> pd.Series:
        """Posterior standard deviations."""
        return self.table["sd"]

    def conf_int(self) -> pd.DataFrame:
        """Equal-tailed credible intervals at ``level``."""
        return self.table[["lower", "upper"]].copy()

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        check_conf_level(conf_level, self.level)
        out = self.table.reset_index().rename(columns={"index": "term"})
        return out.rename(columns={"mean": "estimate", "sd": "std_error"})

    def _values(self, fn: Callable[..., Any], theta: np.ndarray) -> np.ndarray:
        if not callable(fn):
            raise MethodIncompatibility("expect() needs a function of the parameters.")
        vals = np.array([np.asarray(fn(self._post.unpack(t)), float) for t in theta])
        return vals.reshape(theta.shape[0], -1)


# --------------------------------------------------------------------------
# Quadrature
# --------------------------------------------------------------------------


@dataclass
class BayesQuadratureResult(_PosteriorTable):
    """Posterior computed by quadrature (:func:`bayes_quadrature`).

    Attributes
    ----------
    table : pd.DataFrame
        Posterior mean, standard deviation, median, credible interval and
        mode of every parameter.
    log_integral : float
        Log of the integral of the density ``exp(logpost)``.
    log_marginal_likelihood : float or None
        The same number when every parameter has a proper prior in
        ``priors=``; None otherwise.
    error : float
        Largest change between the last two grids, in posterior standard
        deviations (for ``log_integral``, in absolute value); an upper bound
        in practice, see ``tol``.
    n_eval : int
        Number of evaluations of the density.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y, n = 7, 10
    >>> fit = sp.bayes_quadrature(
    ...     lambda p: y * np.log(p["q"]) + (n - y) * np.log1p(-p["q"]),
    ...     {"q": 0.5}, priors={"q": "beta(1, 1)"})
    >>> isinstance(fit, sp.BayesQuadratureResult)
    True
    >>> round(float(fit.params["q"]), 6)
    0.666667
    """

    table: pd.DataFrame
    log_integral: float
    log_marginal_likelihood: Optional[float]
    error: float
    n_eval: int
    level: float
    n_obs: int
    prior: Dict[str, Any]
    _post: Any = field(default=None, repr=False)
    _margins: Dict[str, Any] = field(default_factory=dict, repr=False)
    _nodes: Any = field(default=None, repr=False)

    def marginal(self, param: str, points: int = 201) -> pd.DataFrame:
        """Marginal posterior density and distribution function of one
        parameter, on ``points`` values that hold all but 1e-6 of its mass."""
        if param not in self._margins:
            raise MethodIncompatibility(
                f"Unknown parameter {param!r}; choose from {list(self._margins)}."
            )
        m = self._margins[param]
        u = np.linspace(m.quantile_u(5e-7), m.quantile_u(1.0 - 5e-7), int(points))
        x, dens, cdf = m.evaluate(u)
        out = pd.DataFrame({param: x, "density": dens, "cdf": cdf})
        return out.sort_values(param, ignore_index=True)

    def expect(self, fn: Callable[..., Any]) -> Any:
        """Posterior mean of ``fn(theta)``; ``theta`` as ``logpost`` gets it."""
        theta, w = self._nodes
        vals = w @ self._values(fn, theta)
        return float(vals[0]) if vals.size == 1 else vals

    def summary(self) -> str:
        pct = f"{100 * self.level:g}%"
        show = self.table.rename(columns={"lower": f"[{pct}", "upper": "interval]"})
        label = (
            "Log integral of the density"
            if self.log_marginal_likelihood is None
            else "Log marginal likelihood"
        )
        return "\n".join(
            [
                "Posterior by quadrature",
                f"Observations: {self.n_obs}    Evaluations: {self.n_eval}    "
                f"Grid error: {self.error:.1e}",
                f"{label}: {self.log_integral:.6f}",
                "",
                show.to_string(float_format=lambda v: f"{v:.6g}"),
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


class _Margin:
    """One marginal density of ``u``, from the values at the grid nodes."""

    def __init__(self, post: UserPosterior, j: int, u: np.ndarray, f: np.ndarray):
        self.post, self.j = post, j
        # a spline through log f: the density is smooth, its tails are not
        keep = f > f.max() * 1e-250
        self.spline = interpolate.CubicSpline(u[keep], np.log(f[keep]))
        self.fine = np.linspace(u[keep][0], u[keep][-1], 8 * int(keep.sum()) + 1)
        dens = np.exp(self.spline(self.fine))
        cum = integrate.cumulative_simpson(dens, x=self.fine, initial=0.0)
        self.total = cum[-1]
        self.cum = cum / cum[-1]

    def quantile_u(self, p: float) -> float:
        i = int(np.clip(np.searchsorted(self.cum, p), 1, self.fine.size - 1))
        lo = max(i - 4, 0)
        x, c = self.fine[lo : i + 4], self.cum[lo : i + 4]
        ok = np.append(True, np.diff(c) > 0)
        if ok.sum() < 3:
            return float(np.interp(p, self.cum, self.fine))
        return float(interpolate.PchipInterpolator(c[ok], x[ok])(p))

    def natural(self, u: Any) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=float))
        full = np.tile(self.post.u0, (u.size, 1))
        full[:, self.j] = u
        return np.asarray(self.post.from_u(full)[:, self.j])

    def evaluate(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        step = 1e-5
        log_dx = np.log(
            np.abs(self.natural(u + step) - self.natural(u - step)) / (2.0 * step)
        )
        dens = np.exp(self.spline(u) - log_dx) / self.total
        cdf = np.clip(interpolate.CubicSpline(self.fine, self.cum)(u), 0.0, 1.0)
        x = self.natural(u)
        if x[-1] < x[0]:
            cdf = 1.0 - cdf
        return x, dens, cdf


class _Grid:
    """Trapezoid rule on a lattice in whitened coordinates.

    For a smooth density that dies off in every direction the rule converges
    faster than any power of the step, so halving the step until nothing
    moves is both the method and its error estimate. Values are kept by
    lattice index, so a finer or wider grid only adds points.
    """

    def __init__(
        self, f: Callable[[np.ndarray], float], center: np.ndarray, chol: np.ndarray
    ) -> None:
        self.f, self.center, self.L = f, center, chol
        self.k = center.size
        self.n_eval = 0
        self.cache: Dict[Tuple[int, ...], float] = {}
        self.unit = 1.0 / 64.0  # lattice spacing of the index

    def points(
        self, h: float, lo: np.ndarray, hi: np.ndarray, coarse: Any = None
    ) -> Any:
        """Lattice of step ``h``; with the values ``coarse`` of step ``2 h``
        a new point is evaluated only next to one that carries mass."""
        m = int(round(h / self.unit))
        axes = [
            np.arange(int(np.floor(a / h)), int(np.ceil(b / h)) + 1) * m
            for a, b in zip(lo, hi)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        idx = np.column_stack([g.ravel() for g in mesh])
        u = self.center + (idx * self.unit) @ self.L.T
        val = np.empty(idx.shape[0])
        near = np.ones(idx.shape[0], dtype=bool)
        shape = mesh[0].shape
        if coarse is not None and all(
            a == 2 * b - 1 for a, b in zip(shape, coarse.shape)
        ):
            up = np.full(shape, -np.inf)
            up[(slice(None, None, 2),) * self.k] = coarse
            near = ndimage.maximum_filter(up, size=3).ravel() > coarse.max() - 28.0
        for i, key in enumerate(map(tuple, idx.tolist())):
            got = self.cache.get(key)
            if got is None and not near[i]:
                got = -np.inf
            elif got is None:
                got = self.cache[key] = self.f(u[i])
                self.n_eval += 1
            val[i] = got
        return axes, u, val.reshape(shape)


def _edge_mass(val: np.ndarray, top: float, axis: int, side: int) -> float:
    edge = np.take(val, 0 if side == 0 else -1, axis=axis)
    return float(edge.max()) - top


def _integrate(
    post: UserPosterior,
    center: np.ndarray,
    cov: np.ndarray,
    j: int,
    tol: float,
    max_eval: int,
) -> Dict[str, Any]:
    """Integrals over the grid whose first axis is parameter ``j``."""
    order = [j] + [i for i in range(post.k) if i != j]
    back = np.argsort(order)
    chol = linalg.cholesky(cov[np.ix_(order, order)], lower=True)

    def f(v: np.ndarray) -> float:
        return post.log_kernel(v[back])

    grid = _Grid(f, center[order], chol)
    lo, hi = np.full(post.k, -6.0), np.full(post.k, 6.0)
    h, prev, out = 0.5 if post.k == 1 else 1.0, None, None
    coarse = None
    while True:
        axes, u, val = grid.points(h, lo, hi, coarse)
        top = float(val.max())
        if not np.isfinite(top):
            raise ConvergenceFailure(
                "sp.bayes_quadrature: the density is zero.",
                recovery_hint="Start at a point with positive density.",
            )
        grown = False
        for ax in range(post.k):
            for side, lim in ((0, lo), (1, hi)):
                # mass at a face still matters: move the face out
                if _edge_mass(val, top, ax, side) > -23.0:
                    lim[ax] += (-1.0 if side == 0 else 1.0) * 2.0
                    grown = True
        if grid.n_eval > max_eval or np.max(np.abs([lo, hi])) > 400.0:
            raise ConvergenceFailure(
                "sp.bayes_quadrature: the posterior is too spread out or too "
                f"irregular for a grid ({grid.n_eval} evaluations so far).",
                recovery_hint="Check that the posterior is proper, raise max_eval, "
                "or use sp.bayes_custom.",
            )
        if grown:
            continue
        w = np.exp(val - top)
        theta = post.from_u(u[:, back])
        flat = w.ravel()
        total = float(flat.sum())
        mean = flat @ theta / total
        var = flat @ (theta - mean) ** 2 / total
        log_int = (
            top
            + np.log(total)
            + post.k * np.log(h)
            + float(np.log(np.diag(chol)).sum())
        )
        now = np.concatenate([[log_int], mean, np.sqrt(var)])
        margin = w.reshape(len(axes[0]), -1).sum(axis=1)
        u_j = center[j] + axes[0] * grid.unit * chol[0, 0]
        out = {
            "log_integral": float(log_int),
            "mean": mean,
            "sd": np.sqrt(var),
            "theta": theta,
            "w": flat / total,
            "u": u_j,
            "f": margin,
            "n_eval": grid.n_eval,
        }
        if prev is not None:
            scale = np.concatenate([[1.0], np.sqrt(var), np.sqrt(var)])
            err = float(np.max(np.abs(now - prev) / scale))
            out["error"] = err
            if err < tol:
                return out
            if h < 0.05:
                raise ConvergenceFailure(
                    "sp.bayes_quadrature: halving the grid still changes the answer "
                    f"by {err:.1e} posterior standard deviations.",
                    recovery_hint="The density has a kink or a second mode; use "
                    "sp.bayes_custom, or relax tol=.",
                )
        prev, coarse = now, val
        h *= 0.5


@records_provenance("sp.bayes_quadrature")
@accepts_frames
def bayes_quadrature(
    logpost: Callable[..., float],
    init: Any,
    data: Optional[pd.DataFrame] = None,
    *,
    priors: Optional[Mapping[str, Any]] = None,
    bounds: Optional[Mapping[str, Any]] = None,
    param_names: Optional[Any] = None,
    level: float = 0.95,
    tol: float = 1e-4,
    max_eval: int = 500_000,
) -> BayesQuadratureResult:
    """Posterior of up to three parameters by quadrature.

    Posterior moments, quantiles, marginal densities and the marginal
    likelihood of a user-written density, with no simulation error. The
    density is summed on a lattice in the coordinates that whiten the
    Laplace approximation; the range grows until the faces carry no mass
    and the step is halved until the results stop moving. For a smooth
    density the error of this rule falls faster than any power of the step
    (Trefethen and Weideman 2014).

    Parameters
    ----------
    logpost : callable
        Log posterior up to a constant, or the log likelihood when
        ``priors`` is given. Called as in :func:`statspai.bayes_custom`:
        ``logpost(theta)`` or ``logpost(theta, data)``, with ``theta`` a
        dict by name when ``priors`` or ``bounds`` is given.
    init : sequence of float or dict
        Starting values for the search of the mode.
    data : pd.DataFrame, optional
        Passed to ``logpost`` as its second argument.
    priors : dict, optional
        Priors by parameter name, as in :func:`statspai.bayes_custom`.
    bounds : dict, optional
        ``{"sigma": (0, None)}``; the integration runs on the log or logit
        scale of a bounded parameter.
    param_names : sequence of str, optional
        Names when ``init`` is a sequence.
    level : float, default 0.95
        Mass of the credible intervals.
    tol : float, default 1e-4
        Stop when halving the step changes every mean and standard
        deviation by less than ``tol`` posterior standard deviations and the
        log integral by less than ``tol``. The change is that of the coarser
        grid; the error of the finer one, which is reported, is of the order
        of its square.
    max_eval : int, default 500000
        Limit on the evaluations of ``logpost`` per parameter.

    Returns
    -------
    BayesQuadratureResult

    Notes
    -----
    The cost grows like the number of points per axis to the power of the
    number of parameters: some tens of evaluations for one, a few thousand
    for two, a few hundred thousand for three. The integration is repeated
    with each parameter on the first axis, which gives its marginal density
    at the grid nodes without interpolation.

    Examples
    --------
    The mean and standard deviation of a normal sample:

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.2, 0.4, 2.2, 1.9, 0.8, 1.4]})
    >>> def loglik(p, d):
    ...     z = (d["y"].to_numpy() - p["mu"]) / p["sigma"]
    ...     return float(-z.size * np.log(p["sigma"]) - 0.5 * z @ z)
    >>> fit = sp.bayes_quadrature(
    ...     loglik, {"mu": 1.0, "sigma": 1.0}, data=df,
    ...     priors={"mu": "normal(0, sd=5)", "sigma": "half_cauchy(0, 2)"},
    ...     tol=1e-3)
    >>> list(fit.table.index)
    ['mu', 'sigma']
    >>> fit.error < 1e-4
    True

    References
    ----------
    trefethen2014exponentially
    """
    _check_level(level)
    check_data("bayes_quadrature", data)
    post = UserPosterior(
        "bayes_quadrature",
        logpost,
        init,
        data,
        priors=priors,
        bounds=bounds,
        param_names=param_names,
    )
    if post.k > 3:
        raise MethodIncompatibility(
            f"sp.bayes_quadrature: {post.k} parameters; a grid is practical for up to "
            "three.",
            recovery_hint="Use sp.bayes_custom(sampler='nuts') or "
            "sp.importance_sampling.",
        )
    if not np.isfinite(post.log_kernel(post.u0)):
        raise MethodIncompatibility(
            "sp.bayes_quadrature: the log posterior at init= is not finite.",
            recovery_hint="Pass starting values inside the support.",
        )
    mode, cov = laplace(post, "bayes_quadrature")
    # a coarse pass re-centres the lattice on the posterior itself
    center, spread = mode, cov
    chol = linalg.cholesky(cov, lower=True)
    _, u, val = _Grid(post.log_kernel, mode, chol).points(
        0.75, np.full(post.k, -6.0), np.full(post.k, 6.0)
    )
    w = np.exp(val.ravel() - val.max())
    w /= w.sum()
    m = w @ u
    v = (u - m).T @ ((u - m) * w[:, None])
    if np.isfinite(v).all() and np.linalg.eigvalsh(v).min() > 0:
        center, spread = m, 0.5 * (v + v.T)
    parts = [
        _integrate(post, center, spread, j, tol, int(max_eval)) for j in range(post.k)
    ]
    lo_p = 0.5 * (1.0 - level)
    margins, rows = {}, []
    at_mode = post.from_u(mode)
    for j, (nm, part) in enumerate(zip(post.names, parts)):
        mg = margins[nm] = _Margin(post, j, part["u"], part["f"])
        qs = mg.natural([mg.quantile_u(p) for p in (lo_p, 0.5, 1.0 - lo_p)])
        rows.append(
            [
                part["mean"][j],
                part["sd"][j],
                min(qs[0], qs[2]),
                qs[1],
                max(qs[0], qs[2]),
            ]
            + [at_mode[j]]
        )
    table = pd.DataFrame(
        rows,
        index=post.names,
        columns=["mean", "sd", "lower", "median", "upper", "mode"],
    )
    log_int = parts[0]["log_integral"]
    spread_int = max(abs(p["log_integral"] - log_int) for p in parts)
    return BayesQuadratureResult(
        table=table,
        log_integral=log_int,
        log_marginal_likelihood=log_int if post.proper else None,
        error=float(max([spread_int] + [p["error"] for p in parts])),
        n_eval=int(sum(p["n_eval"] for p in parts)),
        level=level,
        n_obs=0 if data is None else len(data),
        prior=post.describe(),
        _post=post,
        _margins=margins,
        _nodes=(parts[0]["theta"], parts[0]["w"]),
    )


# --------------------------------------------------------------------------
# Importance sampling
# --------------------------------------------------------------------------
