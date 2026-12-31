"""Kernel regression under shape constraints (monotone, convex, concave,
bounded) by constraint weighting, and isotonic regression."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .._deferred import norm
from .._frame_input import accepts_frames
from .._input_validation import check_columns, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ._np_semi_common import (
    Regressors,
    Smoother,
    check_choice,
    check_count,
    complete_rows,
    name_list,
    need_identified,
    numeric_columns,
    upper_pvalue,
    wild_weights,
)

__all__ = ["npshape", "NPShapeResult", "isotonic", "IsotonicResult"]

#: order of the derivative and sign of each shape
_SHAPES = {
    "increasing": (1, 1.0),
    "decreasing": (1, -1.0),
    "convex": (2, 1.0),
    "concave": (2, -1.0),
}


def _least_change(G: np.ndarray, g: np.ndarray, fn: str, zero_sum: bool) -> np.ndarray:
    """``min |d|^2`` subject to ``G d >= g`` and, with ``zero_sum``,
    ``sum(d) = 0``.

    The least-distance problem is the dual of non-negative least squares
    (Lawson and Hanson); rows of ``G`` in deviation from their mean keep the
    solution in the space of vectors that sum to zero."""
    n = G.shape[1]
    if np.all(g <= 0):
        return np.zeros(n)
    H = G - G.mean(axis=1, keepdims=True) if zero_sum else G
    norm_ = np.linalg.norm(H, axis=1)
    keep = norm_ > 1e-12 * max(float(norm_.max(initial=0.0)), 1e-300)
    if np.any(g[~keep] > 1e-10 * max(float(np.abs(g).max()), 1e-300)):
        raise MethodIncompatibility(
            f"{fn}: the constraints cannot be met by this estimator.",
            recovery_hint="Use a larger bandwidth or adjust='response'.",
        )
    H, b = H[keep] / norm_[keep, None], g[keep] / norm_[keep]
    size = float(b.max())
    E = np.vstack([H.T, b[None] / size])
    f = np.zeros(n + 1)
    f[n] = 1.0
    try:
        u, _ = nnls(E, f, maxiter=50 * E.shape[1])
    except RuntimeError as exc:
        raise ConvergenceFailure(
            f"{fn}: the quadratic program did not converge.",
            recovery_hint="Use fewer constraint points.",
        ) from exc
    r = E @ u - f
    if not -r[n] > 1e-10:
        raise MethodIncompatibility(
            f"{fn}: the constraints are inconsistent or cannot be met.",
            recovery_hint="Check lower / upper and the shapes, or use a larger "
            "bandwidth.",
        )
    d = -size * r[:n] / r[n]
    # Polish: solve the active constraints as equations.
    act = u > 1e-12 * max(float(u.max()), 1e-300)
    if act.any():
        v = _lstsq(H[act], b[act] - H[act] @ d, rcond=None)[0]
        trial = d + v
        if np.min(H @ trial - b) >= min(np.min(H @ d - b), 0.0) - 1e-12 * size:
            d = trial
    return np.asarray(d)


class _Shape:
    """Constraint matrix ``C`` (points by observations) and bounds: the
    constrained estimate satisfies ``C (q y) >= c``."""

    def __init__(
        self,
        smoother: Smoother,
        bw: np.ndarray,
        shapes: Dict[str, List[str]],
        x0: np.ndarray,
        c0: np.ndarray,
        lower: Optional[float],
        upper: Optional[float],
    ):
        regs = smoother.regs
        rows, bounds, labels = [], [], []
        here = need_identified(smoother.at(x0, c0, bw)[0], regs.fn, "estimate")
        for v, kinds in shapes.items():
            j = regs.data.c_names.index(v)
            h = min(bw[j], float(np.ptp(regs.x[:, j])))
            for kind in kinds:
                order, sign = _SHAPES[kind]
                # five-point differences of the smoother weights in x_j
                step = h * (0.01 if order == 1 else 0.02)
                f = []
                for k in (-2, -1, 1, 2):
                    moved = x0.copy()
                    moved[:, j] += k * step
                    f.append(smoother.at(moved, c0, bw)[0])
                if order == 1:
                    D = (8.0 * (f[2] - f[1]) - (f[3] - f[0])) / (12.0 * step)
                else:
                    D = 16.0 * (f[1] + f[2]) - 30.0 * here - f[0] - f[3]
                    D = D / (12.0 * step**2)
                rows.append(sign * need_identified(D, regs.fn, "derivative"))
                bounds.append(np.zeros(len(x0)))
                labels += [f"{kind} in {v}"] * len(x0)
        if lower is not None:
            rows.append(here)
            bounds.append(np.full(len(x0), lower))
            labels += ["lower"] * len(x0)
        if upper is not None:
            rows.append(-here)
            bounds.append(np.full(len(x0), -upper))
            labels += ["upper"] * len(x0)
        self.C, self.c = np.vstack(rows), np.concatenate(bounds)
        self.labels = np.asarray(labels)

    def weights(self, y: np.ndarray, adjust: str, fn: str) -> np.ndarray:
        """``d`` such that ``C (y + d) >= c`` (``adjust='response'``) or
        ``C ((1 + d) y) >= c`` with ``sum(d) = 0`` (``'weights'``)."""
        g = self.c - self.C @ y
        G = self.C * y if adjust == "weights" else self.C
        # weights keep their sum; shifts of the outcome are free
        return _least_change(G, g, fn, zero_sum=adjust == "weights")


class NPShapeResult(ResultProtocolMixin):
    """Result of ``sp.npshape``.

    Attributes
    ----------
    fitted, unconstrained : Series
        Constrained and unconstrained estimates at the observations.
    weights : Series
        ``n p_i``: the weight of each observation, 1 without constraints
        (``adjust="weights"``), or the shift of its outcome
        (``adjust="response"``).
    distance : float
        ``sum((p_i - 1/n)^2)``, or the sum of squared shifts.
    pvalue : float
        Bootstrap p-value of the constraints (missing without bootstrap).
    n_violated : int
        Constraint points the unconstrained estimate violates.
    n_binding : int
        Constraint points at which the constrained estimate is at the
        bound.
    bandwidths : Series
        Bandwidths.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 1, 80)})
    >>> df["y"] = df.x + 0.3 * rng.normal(size=80)
    >>> r = sp.npshape(df, "y", "x", "increasing", bandwidth=0.05)
    >>> isinstance(r, sp.NPShapeResult), r.n_violated > 0
    (True, True)
    """

    _citation_keys = ("du2013nonparametric",)

    def __init__(self, **state: Any) -> None:
        self.fitted: pd.Series = state["fitted"]
        self.unconstrained: pd.Series = state["unconstrained"]
        self.weights: pd.Series = state["weights"]
        self.distance: float = state["distance"]
        self.pvalue: float = state["pvalue"]
        self.n_violated: int = state["n_violated"]
        self.n_binding: int = state["n_binding"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.bandwidth_rule: str = state["bandwidth_rule"]
        self.shapes: Dict[str, List[str]] = state["shapes"]
        self.adjust: str = state["adjust"]
        self.nobs: int = state["nobs"]
        self.n_boot: int = state["n_boot"]
        self.alpha: float = state["alpha"]
        self.boot_distances: np.ndarray = state["boot_distances"]
        self._boot: np.ndarray = state["boot"]
        self._smoother: Smoother = state["smoother"]
        self._bw: np.ndarray = state["bw"]
        self._y: np.ndarray = state["y"]
        self._ystar: np.ndarray = state["ystar"]
        self._x: List[str] = state["x"]
        self._frame: pd.DataFrame = state["frame"]

    def _rows(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        check_columns(data, {v: v for v in self._x}, function="npshape.predict")
        x0, c0, ok = self._smoother.regs.data.encode(data, "npshape.predict")
        L = np.full((len(data), self._y.size), np.nan)
        if ok.any():
            L[ok] = self._smoother.at(x0[ok], c0[ok], self._bw)[0]
        return L, ok

    @accepts_frames
    def predict(
        self, data: Optional[pd.DataFrame] = None, constrained: bool = True
    ) -> np.ndarray:
        """The estimate at rows with the columns of ``x``."""
        if data is None:
            return np.asarray(self.fitted if constrained else self.unconstrained)
        L, _ = self._rows(data)
        return np.asarray(L @ (self._ystar if constrained else self._y))

    def curve(
        self, newdata: Optional[pd.DataFrame] = None, points: int = 50
    ) -> pd.DataFrame:
        """Both estimates on a grid, with bootstrap intervals if drawn.

        Parameters
        ----------
        newdata : DataFrame, optional
            Evaluation points. Default: a grid over the range of the first
            regressor, the others at their median or most frequent value.
        points : int, default 50
            Size of that grid.

        Returns
        -------
        DataFrame
            Regressors, ``constrained``, ``unconstrained`` and, after a
            bootstrap, ``se``, ``ci_lower`` and ``ci_upper``.
        """
        if newdata is None:
            f, cont = self._frame[self._x], set(self._smoother.regs.data.c_names)
            newdata = pd.DataFrame(
                {
                    v: [f[v].median() if v in cont else f[v].mode().iloc[0]] * points
                    for v in self._x
                }
            )
            v = next(v for v in self._x if v in cont)
            newdata[v] = np.linspace(f[v].min(), f[v].max(), points)
        L, _ = self._rows(newdata)
        out = newdata[self._x].assign(
            constrained=L @ self._ystar, unconstrained=L @ self._y
        )
        if self._boot.size:
            se = np.std(L @ self._boot, axis=1, ddof=1)
            q = norm.ppf(1.0 - self.alpha / 2.0)
            out["se"] = se
            out["ci_lower"] = out["constrained"] - q * se
            out["ci_upper"] = out["constrained"] + q * se
        return out

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row with the distance and the test.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        return pd.DataFrame(
            {
                "distance": [self.distance],
                "pvalue": [self.pvalue],
                "n_violated": [self.n_violated],
                "n_binding": [self.n_binding],
                "nobs": [self.nobs],
            }
        )

    def summary(self) -> str:
        """Formatted report."""
        bw = ", ".join(f"{k} = {v:.5g}" for k, v in self.bandwidths.items())
        shape = "; ".join(f"{', '.join(k)} in {v}" for v, k in self.shapes.items())
        lines = [
            "Kernel regression under shape constraints",
            "=" * 72,
            f"  Observations      : {self.nobs}",
            f"  Shape             : {shape or 'bounds on the level'}",
            f"  Bandwidth         : {bw} ({self.bandwidth_rule})",
            f"  Points violated   : {self.n_violated} before, {self.n_binding} "
            "binding after",
            f"  Distance          : {self.distance:.6g}",
        ]
        if self.n_boot:
            lines.append(
                f"  Bootstrap p-value : {self.pvalue:.4f} (H0: the constraints "
                f"hold; {self.n_boot} draws)"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Plot both estimates against the first continuous regressor."""
        import matplotlib.pyplot as plt

        c = self.curve(points=100)
        v = next(v for v in self._x if v in self._smoother.regs.data.c_names)
        if ax is None:
            _, ax = plt.subplots()
        if len(self._x) == 1:
            ax.scatter(self._frame[v], self._y, s=10, alpha=0.3)
        ax.plot(c[v], c["unconstrained"], ls="--", label="unconstrained")
        ax.plot(c[v], c["constrained"], label="constrained")
        if "se" in c:
            ax.fill_between(c[v], c["ci_lower"], c["ci_upper"], alpha=0.2)
        ax.set_xlabel(v)
        ax.legend()
        return ax


def _parse_shapes(shape: Any, xs: List[str], cont: List[str]) -> Dict[str, List[str]]:
    fn = "npshape"
    if shape is None:
        return {}
    if not isinstance(shape, dict):
        if len(xs) > 1:
            raise MethodIncompatibility(
                f"{fn}: with several regressors shape= must say which one each "
                "constraint is on.",
                recovery_hint=f"Pass shape={{{xs[0]!r}: 'increasing'}}.",
            )
        shape = {xs[0]: shape}
    out: Dict[str, List[str]] = {}
    for v, kinds in shape.items():
        if v not in cont:
            raise MethodIncompatibility(
                f"{fn}: shape= names {v!r}, which is not a continuous regressor.",
                recovery_hint=f"The continuous regressors are {cont}.",
            )
        ks = [kinds] if isinstance(kinds, str) else list(kinds)
        for k in ks:
            check_choice(k, tuple(_SHAPES), "shape", fn)
        out[v] = ks
    return out


def npshape(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    shape: Union[str, Sequence[str], Dict[str, Any], None] = "increasing",
    lower: Optional[float] = None,
    upper: Optional[float] = None,
    bandwidth: Any = "cv",
    degree: int = 1,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    adjust: str = "weights",
    points: Any = None,
    n_boot: int = 0,
    boot: str = "rademacher",
    seed: int = 0,
    alpha: float = 0.05,
) -> NPShapeResult:
    """Kernel regression under shape constraints.

    The local polynomial estimate ``sum_i A_i(x) y_i`` is changed to
    ``sum_i n p_i A_i(x) y_i`` with the weights ``p`` closest to ``1/n`` at
    which the constraints hold (Hall and Huang 2001
    [@hall2001nonparametric]; Du, Parmeter and Racine 2013
    [@du2013nonparametric]). The estimate stays as smooth as the
    unconstrained one and equals it when that satisfies the constraints.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : str or sequence of str
        Regressors.
    shape : str, sequence or dict, default "increasing"
        ``"increasing"``, ``"decreasing"``, ``"convex"``, ``"concave"`` or a
        list of them; with several regressors a dict, such as
        ``{"k": ["increasing", "concave"], "l": "increasing"}``. Curvature
        is in each regressor with the others held fixed. ``None`` for
        bounds only.
    lower, upper : float, optional
        Bounds on the function.
    bandwidth : "cv", "aicc", "rot", number, sequence or dict, default "cv"
        Bandwidths of the unconstrained estimate, as in ``sp.npregress``.
    degree : {0, 1, 2}, default 1
        Degree of the local polynomial.
    kernel : str, default "gaussian"
        Kernel. Curvature constraints need a smooth one, and monotonicity
        a continuous one: ``"uniform"`` is for bounds only.
    unordered, ordered : sequence of str
        Categorical regressors.
    adjust : {"weights", "response"}, default "weights"
        ``"weights"``: as above. The result then depends on the origin of
        ``y``, since a weight moves a large outcome more.
        ``"response"``: the least change ``sum d_i^2`` of the outcomes ``y_i
        + d_i`` (data sharpening, Braun and Hall 2001
        [@braun2001data]), which does not.
    points : int or DataFrame, optional
        Where the constraints are imposed: the size of a grid over the
        range of a single regressor (default 100), the number of
        observations used with several (default 250), or the points.
    n_boot : int, default 0
        Replications of the bootstrap test of the constraints, which also
        gives standard errors of the constrained estimate.
    boot : {"rademacher", "mammen"}, default "rademacher"
        Wild bootstrap weights.
    seed : int, default 0
        Seed of the bootstrap and of the subset of points.
    alpha : float, default 0.05
        Significance level of the intervals.

    Returns
    -------
    NPShapeResult

    Notes
    -----
    The constraints hold at the chosen points; a fine grid leaves
    violations between them that are negligible relative to the
    bandwidth.

    .. versionchanged:: 1.67.0
        ``kernel="uniform"`` with a shape is refused. That estimate jumps
        where an observation enters the window; the constraint was put on the
        slope between the jumps, and the curve returned was not monotone.

    The bootstrap draws outcomes around the constrained estimate and
    compares the distance ``D(p) = sum (p_i - 1/n)^2`` with that of the
    draws. It is a test of the constraints at the given bandwidth.
    For a function on the boundary of the constraints it rejects too
    often: for ``"increasing"`` at a nominal 5% and ``n = 100``, 19% when
    the function is constant against 7% when it is linear.

    References
    ----------
    [@du2013nonparametric], [@hall2001nonparametric], [@braun2001data]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 1, 100)})
    >>> df["y"] = np.sqrt(df.x) + 0.2 * rng.normal(size=100)
    >>> r = sp.npshape(df, "y", "x", ["increasing", "concave"], bandwidth=0.08)
    >>> g = r.curve(points=20)["constrained"]
    >>> bool(g.diff().min() > -1e-6)
    True
    """
    fn = "npshape"
    if degree not in (0, 1, 2):
        check_choice(str(degree), ("0", "1", "2"), "degree", fn)
    check_choice(adjust, ("weights", "response"), "adjust", fn)
    check_choice(boot, ("rademacher", "mammen"), "boot", fn)
    check_count(n_boot, "n_boot", fn)
    xs = name_list(x, "x", fn)
    if y in xs:
        raise MethodIncompatibility(
            f"{fn}: the outcome {y!r} is among the regressors.",
            recovery_hint="Remove it from x.",
        )
    frame, rows = complete_rows(data, [y, *xs], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    n = yv.size
    regs = Regressors(frame, xs, fn, unordered, ordered, kernel=kernel)
    cont = regs.data.c_names
    shapes = _parse_shapes(shape, xs, cont)
    if not shapes and lower is None and upper is None:
        raise MethodIncompatibility(
            f"{fn}: no constraint was given.",
            recovery_hint="Set shape=, lower= or upper=.",
        )
    if lower is not None and upper is not None and not lower < upper:
        raise MethodIncompatibility(
            f"{fn}: lower must be below upper.", recovery_hint="Swap the bounds."
        )
    if shapes and kernel == "uniform":
        raise MethodIncompatibility(
            f"{fn}: the estimate with the uniform kernel is a step function of "
            "its evaluation point, so its slope says nothing about its shape.",
            recovery_hint="Use kernel='gaussian' (lower= and upper= work with "
            "every kernel).",
        )
    if any(_SHAPES[k][0] == 2 for ks in shapes.values() for k in ks) and kernel in (
        "uniform",
        "triangular",
        "epan",
        "epanechnikov",
    ):
        raise MethodIncompatibility(
            f"{fn}: the {kernel} kernel has no continuous derivative, so the "
            "curvature of the estimate is not defined.",
            recovery_hint="Use kernel='gaussian'.",
        )
    smoother = Smoother(regs, yv, degree)
    bw, rule = smoother.bandwidth(bandwidth, "regression")
    rng = np.random.default_rng(seed)
    if isinstance(points, pd.DataFrame):
        check_columns(points, {v: v for v in xs}, function=fn)
        x0, c0, ok = regs.data.encode(points, fn)
        x0, c0 = x0[ok], c0[ok]
    elif len(xs) == 1:
        size = check_count(100 if points is None else points, "points", fn, 2)
        x0 = np.linspace(regs.x.min(), regs.x.max(), size)[:, None]
        c0 = np.zeros((size, 0), dtype=regs.c.dtype)
    else:
        size = check_count(250 if points is None else points, "points", fn, 2)
        pick: np.ndarray = np.arange(n)
        if n > size:
            pick = np.sort(rng.choice(n, size, replace=False))
        x0, c0 = regs.x[pick], regs.c[pick]
    S = _Shape(smoother, bw, shapes, x0, c0, lower, upper)
    L = need_identified(smoother.matrix(bw)[0], fn, "regression")
    g0 = L @ yv
    unit = np.abs(S.C) @ np.abs(yv - yv.mean()) + 1e-300
    slack = S.C @ yv - S.c

    def constrained(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        d = S.weights(v, adjust, fn)
        star = v + d if adjust == "response" else (1.0 + d) * v
        return d, star, float(d @ d) / (1.0 if adjust == "response" else n * n)

    d, ystar, dist = constrained(yv)
    g = L @ ystar
    bound = S.C @ ystar - S.c
    pvalue, draws, stars = float("nan"), np.empty(0), np.empty((0, 0))
    if n_boot:
        u = yv - g0
        u = u - u.mean()
        Y = g[:, None] + u[:, None] * wild_weights(rng, n, n_boot, boot, None)
        draws, stars = np.empty(n_boot), np.empty((n, n_boot))
        for b in range(n_boot):
            _, stars[:, b], draws[b] = constrained(Y[:, b])
        # the test is of the constraints: no violation, no evidence
        pvalue = upper_pvalue(dist, draws) if dist > 0 else 1.0
    index = pd.Index(data.index[rows])
    return NPShapeResult(
        fitted=pd.Series(g, index=index, name="fitted"),
        unconstrained=pd.Series(g0, index=index, name="unconstrained"),
        weights=pd.Series(d if adjust == "response" else 1.0 + d, index=index),
        distance=dist,
        pvalue=pvalue,
        n_violated=int(np.sum(slack < -1e-9 * unit)),
        n_binding=int(np.sum(np.abs(bound) <= 1e-8 * unit)) if dist > 0 else 0,
        bandwidths=pd.Series(regs.named(bw)),
        bandwidth_rule=rule,
        shapes=shapes,
        adjust=adjust,
        nobs=n,
        n_boot=n_boot,
        alpha=alpha,
        boot_distances=draws,
        boot=stars,
        smoother=smoother,
        bw=bw,
        y=yv,
        ystar=ystar,
        x=xs,
        frame=frame,
    )


class IsotonicResult(ResultProtocolMixin):
    """Result of ``sp.isotonic``: a monotone step function.

    Attributes
    ----------
    fitted : Series
        Fitted values at the observations.
    steps : DataFrame
        Blocks: first and last value of ``x``, ``g`` and the number of
        observations.
    sse : float
        Weighted sum of squared residuals.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    >>> r = sp.isotonic(df, "y", "x")
    >>> isinstance(r, sp.IsotonicResult), len(r.steps)
    (True, 3)
    """

    _citation_keys = ("barlow1972isotonic",)

    def __init__(self, **state: Any) -> None:
        self.fitted: pd.Series = state["fitted"]
        self.steps: pd.DataFrame = state["steps"]
        self.sse: float = state["sse"]
        self.nobs: int = state["nobs"]
        self.increasing: bool = state["increasing"]
        self._x: str = state["x"]

    def predict(self, x: Any = None) -> np.ndarray:
        """Step function at ``x`` (values or a frame with the column);
        constant outside the sample range and, between two blocks, linear
        interpolation."""
        if x is None:
            return np.asarray(self.fitted)
        v = x[self._x] if isinstance(x, pd.DataFrame) else x
        s = self.steps
        knots = np.column_stack([s["x_first"], s["x_last"]]).ravel()
        return cast(
            np.ndarray,
            np.interp(np.asarray(v, dtype=float), knots, np.repeat(s["g"], 2)),
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The blocks.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        return self.steps.copy()

    def summary(self) -> str:
        """Formatted report."""
        way = "increasing" if self.increasing else "decreasing"
        head = [
            f"Isotonic regression ({way})",
            "=" * 60,
            f"  Observations : {self.nobs}",
            f"  Blocks       : {len(self.steps)}",
            f"  SSE          : {self.sse:.6g}",
        ]
        return "\n".join(head)

    def __repr__(self) -> str:
        return self.summary()


@weight_rule("isotonic")
def isotonic(
    data: pd.DataFrame,
    y: str,
    x: str,
    increasing: bool = True,
    weights: Optional[str] = None,
) -> IsotonicResult:
    """Isotonic regression: the least squares monotone function of ``x``.

    Pool-adjacent-violators on the means of ``y`` at the distinct values of
    ``x``. R ``stats::isoreg``. It has no bandwidth and is a step function;
    ``sp.npshape`` gives a smooth monotone estimate.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y, x : str
        Outcome and regressor.
    increasing : bool, default True
        Direction.
    weights : str, optional
        Column of weights; rows with a missing or zero weight are dropped
        with a warning, as in R ``lm``.

    Returns
    -------
    IsotonicResult

    References
    ----------
    [@barlow1972isotonic]

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    >>> sp.isotonic(df, "y", "x").fitted.tolist()
    [1.0, 2.5, 2.5, 4.0]
    """
    fn = "isotonic"
    cols = [y, x] + ([weights] if weights is not None else [])
    frame, rows = complete_rows(data, list(dict.fromkeys(cols)), fn, needed=2)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    xv = numeric_columns(frame, [x], fn)[:, 0]
    w: np.ndarray = np.ones(yv.size)
    if weights is not None:
        w = numeric_columns(frame, [weights], fn)[:, 0]
        if not np.all(w > 0):
            raise MethodIncompatibility(
                f"{fn}: weights must be positive.",
                recovery_hint="Drop the rows with zero weight.",
            )
    values, code = np.unique(xv, return_inverse=True)
    code = code.reshape(-1)
    W = np.bincount(code, weights=w)
    sign = 1.0 if increasing else -1.0
    m = sign * np.bincount(code, weights=w * yv) / W
    blocks: List[List[float]] = []  # mean, weight, first, last
    for k in range(values.size):
        blocks.append([m[k], W[k], k, k])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            b = blocks.pop()
            a = blocks[-1]
            total = a[1] + b[1]
            blocks[-1] = [(a[0] * a[1] + b[0] * b[1]) / total, total, a[2], b[3]]
    level = np.empty(values.size)
    for g, _, a0, b0 in blocks:
        level[int(a0) : int(b0) + 1] = sign * g
    fit = level[code]
    count = np.bincount(code)
    steps = pd.DataFrame(
        {
            "x_first": [values[int(b[2])] for b in blocks],
            "x_last": [values[int(b[3])] for b in blocks],
            "g": [sign * b[0] for b in blocks],
            "n": [int(count[int(b[2]) : int(b[3]) + 1].sum()) for b in blocks],
        }
    )
    return IsotonicResult(
        fitted=pd.Series(fit, index=data.index[rows], name="fitted"),
        steps=steps,
        sse=float(w @ (yv - fit) ** 2),
        nobs=yv.size,
        increasing=bool(increasing),
        x=x,
    )
