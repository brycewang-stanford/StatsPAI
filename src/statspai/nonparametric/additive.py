"""Additive nonparametric regression ``y = c + f1(x1) + ... + fq(xq) + e``
by backfitting, marginal integration or the two-step oracle estimator."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .._deferred import norm
from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._np_semi_common import (
    RefitSpec,
    Regressors,
    Smoother,
    check_choice,
    complete_rows,
    name_list,
    need_identified,
    numeric_columns,
)

__all__ = ["npadditive", "NPAdditiveResult"]

_METHODS = ("backfitting", "two-step", "integration")


class NPAdditiveResult(ResultProtocolMixin):
    """Result of ``sp.npadditive``.

    Attributes
    ----------
    intercept : float
        Sample mean of the outcome.
    components : DataFrame
        Component functions at the observations, each with mean zero.
    component_se : DataFrame
        Pointwise standard errors, robust to heteroskedasticity, for given
        bandwidths and without the smoothing bias.
    fitted, residuals : ndarray
        ``intercept + sum of the components`` and the rest.
    bandwidths : Series
        Bandwidth of each component.
    edf : Series
        Degrees of freedom ``tr(S_j) - 1`` of each component's smoother.
    nobs : int
        Number of observations.
    r_squared : float
        Squared correlation of the outcome and the fitted values.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.uniform(-1, 1, (100, 2)), columns=["a", "b"])
    >>> df["y"] = df.a**2 + df.b + 0.1 * rng.normal(size=100)
    >>> r = sp.npadditive(df, "y", ["a", "b"], bandwidth="rot")
    >>> r.components.columns.tolist()
    ['a', 'b']
    """

    _citation_keys = ("buja1989linear",)

    def __init__(self, **state: Any) -> None:
        self.method: str = state["method"]
        self.intercept: float = state["intercept"]
        self.components: pd.DataFrame = state["components"]
        self.component_se: pd.DataFrame = state["component_se"]
        self.fitted: np.ndarray = state["fitted"]
        self.residuals: np.ndarray = state["residuals"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.bandwidths_first: Optional[pd.Series] = state["bandwidths_first"]
        self.edf: pd.Series = state["edf"]
        self.nobs: int = state["nobs"]
        self.r_squared: float = state["r_squared"]
        self.converged: bool = state["converged"]
        self.alpha: float = state["alpha"]
        self.degree: int = state["degree"]
        self._x: List[str] = state["x"]
        self._frame: pd.DataFrame = state["frame"]
        self._evaluate = state["evaluate"]
        self._refit_spec: RefitSpec = state["refit_spec"]
        if self.method == "integration":
            self._citation_keys = ("linton1995kernel",)  # type: ignore[misc]
        elif self.method == "two-step":
            keys = ("kim1999computationally",)
            self._citation_keys = keys  # type: ignore[misc]

    def curve(
        self, variable: str, newdata: Optional[Sequence[Any]] = None
    ) -> pd.DataFrame:
        """One component function with pointwise confidence limits.

        Parameters
        ----------
        variable : str
            One of the regressors.
        newdata : sequence, optional
            Values of the variable. Default: the observed values, sorted.

        Returns
        -------
        DataFrame
            The variable, ``f``, ``se``, ``ci_lower`` and ``ci_upper``.
        """
        check_choice(variable, self._x, "variable", "npadditive")
        if newdata is None:
            out = pd.DataFrame(
                {
                    variable: self._frame[variable],
                    "f": self.components[variable],
                    "se": self.component_se[variable],
                }
            ).sort_values(variable, kind="stable")
            out = out.drop_duplicates(variable).reset_index(drop=True)
        else:
            at = pd.DataFrame({variable: np.asarray(newdata)})
            f, se = self._evaluate(variable, at)
            out = at.assign(f=f, se=se)
        z = norm.ppf(1.0 - self.alpha / 2.0)
        return out.assign(
            ci_lower=out["f"] - z * out["se"], ci_upper=out["f"] + z * out["se"]
        )

    @accepts_frames
    def predict(self, data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Predicted outcome at the rows of ``data`` (default: the sample)."""
        if data is None:
            return self.fitted
        out = np.full(len(data), self.intercept)
        for v in self._x:
            out = out + self._evaluate(v, data)[0]
        return np.asarray(out)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per component: bandwidth, degrees of freedom, range.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        return pd.DataFrame(
            {
                "term": self._x,
                "bandwidth": self.bandwidths.to_numpy(),
                "edf": self.edf.to_numpy(),
                "min": self.components.min().to_numpy(),
                "max": self.components.max().to_numpy(),
            }
        )

    def summary(self) -> str:
        """Formatted report."""
        lines = [
            "Additive nonparametric regression",
            "=" * 62,
            f"  Method        : {self.method} (local degree {self.degree})",
            f"  Observations  : {self.nobs}",
            f"  Intercept     : {self.intercept:.5f}",
            f"  R-squared     : {self.r_squared:.4f}",
            "",
            f"  {'component':<16}{'bandwidth':>11}{'edf':>9}{'min':>11}{'max':>11}",
        ]
        for row in self.tidy().itertuples(index=False):
            lines.append(
                f"  {str(row[0]):<16}{row[1]:>11.4g}{row[2]:>9.2f}"
                f"{row[3]:>11.4f}{row[4]:>11.4f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, axes: Any = None) -> Any:
        """Plot every component with its pointwise band."""
        import matplotlib.pyplot as plt

        if axes is None:
            _, axes = plt.subplots(
                1, len(self._x), figsize=(4 * len(self._x), 3.2), squeeze=False
            )
        for ax, v in zip(np.ravel(axes), self._x):
            c = self.curve(v)
            ax.plot(c[v], c["f"])
            ax.fill_between(c[v], c["ci_lower"], c["ci_upper"], alpha=0.2)
            ax.set_xlabel(v)
            ax.set_ylabel(f"f({v})")
        return axes


# -- pieces --------------------------------------------------------------
def _centre(M: np.ndarray) -> np.ndarray:
    return np.asarray(M - M.mean(axis=0, keepdims=True))


def backfit(
    S: List[np.ndarray], Y: np.ndarray, tol: float = 1e-11, maxit: int = 1000
) -> Tuple[List[np.ndarray], bool]:
    """Gauss-Seidel solution of ``f_j = C S_j (Y - sum_{k != j} f_k)`` with
    ``C`` the centring projection; ``Y`` centred, ``(n, B)``."""
    f = [np.zeros_like(Y) for _ in S]
    total = np.zeros_like(Y)
    scale = max(float(np.abs(Y).max()), 1e-300)
    for _ in range(maxit):
        change = 0.0
        for j, Sj in enumerate(S):
            new = _centre(Sj @ (Y - total + f[j]))
            step = new - f[j]
            change = max(change, float(np.abs(step).max()))
            total += step
            f[j] = new
        if change <= tol * scale:
            return f, True
    return f, False


def _gcv_bandwidths(
    terms: List[Regressors], y: np.ndarray, degree: int, start: List[np.ndarray]
) -> List[np.ndarray]:
    """Coordinate search of ``n SSR / (n - 1 - sum_j (tr S_j - 1))^2`` over
    the bandwidths of the continuous terms."""
    n = y.size
    yc = y - y.mean()
    bws = [b.copy() for b in start]
    S = [Smoother(t, y, degree).matrix(b)[0] for t, b in zip(terms, bws)]
    if not all(np.isfinite(M).all() for M in S):
        raise DataInsufficient(
            "npadditive: a smoother is not identified at the rule-of-thumb "
            "bandwidth.",
            recovery_hint="Pass bandwidth= as numbers or use the gaussian kernel.",
        )
    df = [float(np.trace(M)) - 1.0 for M in S]

    def score(j: int, lh: float) -> float:
        M = Smoother(terms[j], y, degree).matrix(np.array([np.exp(lh)]))[0]
        if not np.isfinite(M).all():
            return float("inf")
        trial = [M if k == j else S[k] for k in range(len(S))]
        left = n - 2.0 - float(np.trace(M)) - sum(d for k, d in enumerate(df) if k != j)
        left += 1.0
        if left <= 1.0:
            return float("inf")
        f, _ = backfit(trial, yc[:, None], tol=1e-7, maxit=200)
        e = yc - sum(v[:, 0] for v in f)
        return float(np.log(n * (e @ e)) - 2.0 * np.log(left))

    active = [j for j, t in enumerate(terms) if t.q]
    for _ in range(12):
        moved = 0.0
        for j in active:
            c = float(np.log(start[j][0]))
            # multimodal criteria are common: scan, then refine
            grid = np.linspace(c - np.log(8.0), c + np.log(20.0), 12)
            vals = np.array([score(j, g) for g in grid])
            if not np.isfinite(vals).any():
                continue
            i = int(np.argmin(np.where(np.isfinite(vals), vals, np.inf)))
            lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, 11)]
            r = minimize_scalar(
                lambda g, j=j: score(j, g),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-4},
            )
            best = float(r.x) if r.fun <= vals[i] else float(grid[i])
            moved = max(moved, abs(best - float(np.log(bws[j][0]))))
            bws[j] = np.array([np.exp(best)])
            S[j] = Smoother(terms[j], y, degree).matrix(bws[j])[0]
            df[j] = float(np.trace(S[j])) - 1.0
        if moved < 1e-3 or len(active) == 1:
            break
    return bws


def npadditive(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    method: str = "backfitting",
    bandwidth: Any = "gcv",
    bandwidth_first: Any = "rot",
    degree: int = 1,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    alpha: float = 0.05,
) -> NPAdditiveResult:
    """Additive nonparametric regression ``y = c + f1(x1) + ... + fq(xq)``.

    The components are one-dimensional, so their precision does not fall
    with the number of regressors.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : sequence of str
        Two or more regressors.
    method : str, default "backfitting"
        ``"backfitting"``: solution of the normal equations of the additive
        model with local polynomial smoothers, found by Gauss-Seidel
        iteration (Buja, Hastie and Tibshirani 1989 [@buja1989linear]).
        ``"integration"``: marginal integration, the average of the full
        ``q``-dimensional regression over the other regressors (Linton and
        Nielsen 1995 [@linton1995kernel]); without additivity it still
        estimates that average, but it needs a sample large enough for the
        ``q``-dimensional fit. ``"two-step"``: a pilot by density-weighted
        marginal averages, then one smoother per regressor on ``y`` minus
        the other pilots, as precise as if the others were known (Kim,
        Linton and Hengartner 1999 [@kim1999computationally]).
    bandwidth : "gcv", "rot", number, sequence or dict, default "gcv"
        Bandwidth of each component. ``"gcv"`` minimises
        ``n SSR / (n - 1 - sum_j (tr S_j - 1))^2`` of the backfitting fit;
        ``"rot"`` is ``1.06 sd n^(-1/5)``.
    bandwidth_first : "rot", number, sequence or dict, default "rot"
        Bandwidths of the first stage of ``"integration"`` (of the other
        regressors) and ``"two-step"``; refused where the method has no
        first stage.
    degree : {0, 1, 2}, default 1
        Degree of the smoothers.
    kernel : str, default "gaussian"
        Kernel of the continuous regressors.
    unordered, ordered : sequence of str
        Categorical regressors; their component is the vector of cell
        means (``"backfitting"`` only).
    alpha : float, default 0.05
        Significance level of the intervals.

    Returns
    -------
    NPAdditiveResult

    Notes
    -----
    Every component is centred at its sample mean and the intercept is the
    mean of ``y``. The estimates are linear in ``y`` for given bandwidths;
    the standard errors use that and the squared leave-one-out residuals.
    In small samples the bias of the pilot of ``"two-step"`` remains in the
    estimate: compare it with ``"backfitting"``. For penalised splines and
    other link functions see ``sp.gam``.

    References
    ----------
    [@buja1989linear], [@linton1995kernel], [@kim1999computationally]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame(rng.uniform(-2, 2, (150, 2)), columns=["a", "b"])
    >>> df["y"] = 1 + np.sin(df.a) + df.b**2 + 0.2 * rng.normal(size=150)
    >>> r = sp.npadditive(df, "y", ["a", "b"], bandwidth=0.4)
    >>> truth = np.sin(df.a) - np.sin(df.a).mean()
    >>> bool(np.corrcoef(r.components["a"], truth)[0, 1] > 0.98)
    True
    """
    fn = "npadditive"
    check_choice(method, _METHODS, "method", fn)
    if degree not in (0, 1, 2):
        check_choice(str(degree), ("0", "1", "2"), "degree", fn)
    xs = name_list(x, "x", fn)
    if len(xs) < 2 or y in xs:
        raise MethodIncompatibility(
            f"{fn}: x needs two or more regressors other than y, got {xs}.",
            recovery_hint="With one regressor use sp.npregress.",
        )
    frame, rows = complete_rows(data, [y, *xs], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    n = yv.size
    joint = Regressors(frame, xs, fn, unordered, ordered, kernel=kernel)
    kinds = dict(zip(joint.data.names, joint.data.kinds))
    terms = [Regressors(frame, [v], fn, kernel=kernel, kinds=[kinds[v]]) for v in xs]
    if method != "backfitting" and joint.c.shape[1]:
        raise MethodIncompatibility(
            f"{fn}: method={method!r} needs continuous regressors.",
            recovery_hint="Use method='backfitting' for categorical ones.",
        )
    rule = [t.rule() for t in terms]
    if isinstance(bandwidth, str):
        check_choice(bandwidth, ("gcv", "rot"), "bandwidth", fn)
        bws = rule if bandwidth == "rot" else _gcv_bandwidths(terms, yv, degree, rule)
    else:
        bws = _split(joint, bandwidth, xs)
    S = [
        need_identified(Smoother(t, yv, degree).matrix(b)[0], fn, f"smoother of {v}")
        for t, b, v in zip(terms, bws, xs)
    ]
    first = None
    if method != "backfitting":
        if isinstance(bandwidth_first, str):
            check_choice(bandwidth_first, ("rot",), "bandwidth_first", fn)
            first = joint.rule()
        else:
            first = joint.given(bandwidth_first)
    elif not (isinstance(bandwidth_first, str) and bandwidth_first == "rot"):
        raise MethodIncompatibility(
            f"{fn}: method='backfitting' has no first stage, so bandwidth_first= "
            "has no use.",
            recovery_hint="Use bandwidth=, or method='integration' or 'two-step'.",
        )
    ok = True
    ops: List[np.ndarray]  # f_j = ops[j] y, centred
    others: List[np.ndarray]  # partial residuals P_j y that S_j smooths
    if method == "backfitting":
        ops, ok = backfit(S, _centre(np.eye(n)))
        if not ok:
            warnings.warn(
                f"{fn}: backfitting did not converge; the regressors are close to "
                "a nonlinear collinearity and the components are not separately "
                "identified.",
                ConvergenceWarning,
                stacklevel=2,
            )
        eye = _centre(np.eye(n))
        total = np.sum(ops, axis=0)
        others = [eye - total + R for R in ops]
    elif method == "two-step":
        assert first is not None
        pilot = _pilot(terms, joint, first)
        total = np.sum(pilot, axis=0)
        eye = _centre(np.eye(n))
        others = [eye - total + P for P in pilot]
        ops = [_centre(Sj @ Pj) for Sj, Pj in zip(S, others)]
    else:
        assert first is not None
        others = []
        ops = []
        for j, v in enumerate(xs):
            full = first.copy()
            full[j] = bws[j][0]
            ops.append(_centre(_integrate(joint, yv, degree, full, j, joint.x[:, j])))
    comps = np.column_stack([R @ yv for R in ops])
    mean = float(yv.mean())
    fitted = mean + comps.sum(axis=1)
    resid = yv - fitted
    # Leave-one-out residuals: those of the fit are too small.
    own = 1.0 / n + sum(np.diag(R) for R in ops)
    loo = resid / (1.0 - np.clip(own, 0.0, 0.9))
    se = np.column_stack([np.sqrt((R * R) @ loo**2) for R in ops])

    def evaluate(v: str, newdata: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        j = xs.index(v)
        x0, c0, good = terms[j].data.encode(newdata, fn)
        f = np.full(len(newdata), np.nan)
        s = np.full(len(newdata), np.nan)
        if method == "integration":
            assert first is not None
            full = first.copy()
            full[j] = bws[j][0]
            L = _integrate(joint, yv, degree, full, j, x0[good, 0])
            base = _integrate(joint, yv, degree, full, j, joint.x[:, j]).mean(axis=0)
        else:
            sm = Smoother(terms[j], yv, degree)
            L = sm.at(x0[good], c0[good], bws[j])[0] @ others[j]
            base = (S[j] @ others[j]).mean(axis=0)
        L = L - base
        f[good], s[good] = L @ yv, np.sqrt((L * L) @ loo**2)
        return f, s

    H = np.full((n, n), 1.0 / n) + np.sum(ops, axis=0)
    spec = RefitSpec(
        y=yv,
        fitted=fitted,
        refit=lambda Y: np.asarray(H @ Y),
        frame=frame[xs],
        names=xs,
        rows=rows,
        label="additive model",
    )
    index = pd.Index(data.index[rows])
    return NPAdditiveResult(
        method=method,
        intercept=mean,
        components=pd.DataFrame(comps, columns=xs, index=index),
        component_se=pd.DataFrame(se, columns=xs, index=index),
        fitted=fitted,
        residuals=resid,
        bandwidths=pd.Series([float(b[0]) for b in bws], index=xs),
        bandwidths_first=(None if first is None else pd.Series(joint.named(first))[xs]),
        edf=pd.Series([float(np.trace(M)) - 1.0 for M in S], index=xs),
        nobs=n,
        r_squared=float(np.corrcoef(yv, fitted)[0, 1] ** 2),
        converged=ok,
        alpha=alpha,
        degree=degree,
        x=xs,
        frame=frame[xs].set_axis(index),
        evaluate=evaluate,
        refit_spec=spec,
    )


def _split(joint: Regressors, value: Any, xs: List[str]) -> List[np.ndarray]:
    named: Dict[str, float] = joint.named(joint.given(value))
    return [np.array([named[v]]) for v in xs]


def _pilot(
    terms: List[Regressors], joint: Regressors, bw: np.ndarray
) -> List[np.ndarray]:
    """Centred operators of the density-weighted marginal averages
    ``g_j(x) = (n h_j)^-1 sum_i K((x - x_ij) / h_j) p_{-j}(x_i) / p(x_i) y_i``
    with kernel densities ``p`` of all and ``p_{-j}`` of the other
    regressors, the weights divided by their sum over ``i``. The sum is 1 in
    the limit; without the division the estimate changes with the origin of
    ``y``."""
    K = [t.weights(np.array([b])) / b for t, b in zip(terms, bw)]
    p = np.prod(K, axis=0).mean(axis=1)
    out = []
    for j, Kj in enumerate(K):
        rest = np.prod([M for k, M in enumerate(K) if k != j], axis=0).mean(axis=1)
        G = Kj * (rest / p)[None, :]
        out.append(_centre(G / G.sum(axis=1, keepdims=True)))
    return out


def _integrate(
    joint: Regressors,
    y: np.ndarray,
    degree: int,
    bw: np.ndarray,
    j: int,
    at: np.ndarray,
) -> np.ndarray:
    """Rows ``L`` with ``L y = mean_i m(at, x_{-j, i})`` for the local
    polynomial regression ``m`` on all regressors. Beyond 200 distinct
    values the rows are interpolated between 200 of them."""
    n = joint.n
    sm = Smoother(joint, y, degree)
    pts = np.unique(at)
    if pts.size > 200:
        pts = np.unique(np.quantile(pts, np.linspace(0.0, 1.0, 200)))
    rows = np.empty((pts.size, n))
    empty = np.zeros((n, 0), dtype=np.intp)
    for i, v in enumerate(pts):
        x0 = joint.x.copy()
        x0[:, j] = v
        L = need_identified(sm.at(x0, empty, bw)[0], joint.fn, "full regression")
        rows[i] = L.mean(axis=0)
    k = np.clip(np.searchsorted(pts, at, side="right") - 1, 0, max(pts.size - 2, 0))
    if pts.size == 1:
        return np.repeat(rows, at.size, axis=0)
    w = (at - pts[k]) / (pts[k + 1] - pts[k])
    inside = (at >= pts[0]) & (at <= pts[-1])
    w = np.where(inside, w, np.nan)
    return np.asarray(rows[k] * (1.0 - w)[:, None] + rows[k + 1] * w[:, None])
