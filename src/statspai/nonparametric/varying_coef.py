"""Smooth (varying) coefficient regression ``y = a(z) + x'b(z) + e``."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._binary_scale import binary_scale
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_locfit import LocalPolynomial
from ._np_mixed import spread
from ._np_search import search_bandwidths
from ._np_semi_common import (
    RefitSpec,
    Regressors,
    check_choice,
    complete_rows,
    name_list,
    numeric_columns,
)

__all__ = ["smooth_coef", "SmoothCoefResult"]

_CHUNK = 6_000_000


class _Local:
    """Weighted least squares of ``y`` on ``[X, X * (z - z0)]`` at each z0."""

    def __init__(self, regs: Regressors, X: np.ndarray, y: np.ndarray, degree: int):
        self.regs, self.X, self.y, self.degree = regs, X, y, degree
        self.n, self.k = X.shape
        self.p = self.k * (1 + (regs.q if degree else 0))
        scale = spread(regs.x)
        self.scale = np.where(scale > 0, scale, 1.0)
        # the local normal equations are solved for X of order one
        self.unit = binary_scale(np.sqrt(np.mean(X * X, axis=0)))
        self.Xs = X / self.unit

    def _design(self, x0: np.ndarray, bw: np.ndarray) -> np.ndarray:
        """``(m, n, p)`` with the local slopes in units of the bandwidth."""
        m = x0.shape[0]
        Z = np.empty((m, self.n, self.p))
        Z[:, :, : self.k] = self.Xs[None]
        if self.degree:
            unit = np.minimum(bw[: self.regs.q], self.scale)
            for s in range(self.regs.q):
                d = (self.regs.x[None, :, s] - x0[:, None, s]) / unit[s]
                a = self.k * (1 + s)
                Z[:, :, a : a + self.k] = d[:, :, None] * self.Xs[None]
        return Z

    def rows(self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray) -> np.ndarray:
        """``(m, k, n)`` with ``b(z0) = rows @ y``; missing where the local
        design is singular."""
        W = self.regs.weights(bw, x0, c0)
        Z = self._design(x0, bw)
        WZ = W[:, :, None] * Z
        inv = LocalPolynomial._invert(np.matmul(WZ.transpose(0, 2, 1), Z))
        R = np.einsum("mkp,mnp->mkn", inv[:, : self.k, :], WZ)
        return np.asarray(R / self.unit[None, :, None])

    def chunks(self, m: int) -> List[slice]:
        step = max(1, _CHUNK // (self.n * (2 * self.p + 2)))
        return [slice(a, min(m, a + step)) for a in range(0, m, step)]

    def fit(self, bw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coefficients, hat matrix diagonal and fitted values at the data."""
        B = np.empty((self.n, self.k))
        lev, g = np.empty(self.n), np.empty(self.n)
        for sl in self.chunks(self.n):
            R = self.rows(self.regs.x[sl], self.regs.c[sl], bw)
            B[sl] = R @ self.y
            own = np.arange(sl.start, sl.stop)
            lev[sl] = np.einsum("mk,mk->m", self.X[sl], R[np.arange(own.size), :, own])
            g[sl] = np.einsum("mk,mk->m", self.X[sl], B[sl])
        return B, lev, g

    def criterion(self, bw: np.ndarray, how: str) -> float:
        """Leave-one-out mean squared error or the corrected AIC. Leaving
        out observation ``i`` changes its own fitted value to
        ``(g_i - H_ii y_i) / (1 - H_ii)`` exactly."""
        _, lev, g = self.fit(bw)
        if not np.all(np.isfinite(g)) or np.any(lev >= 1.0 - 1e-10):
            return float("inf")
        e = self.y - g
        if how == "cv":
            return float(np.mean((e / (1.0 - lev)) ** 2))
        tr, n = float(lev.sum()), self.n
        if tr + 2.0 >= n:
            return float("inf")
        return float(np.log(np.mean(e * e)) + (1 + tr / n) / (1 - (tr + 2) / n))


class SmoothCoefResult(ResultProtocolMixin):
    """Result of ``sp.smooth_coef``.

    Attributes
    ----------
    coefficients : DataFrame
        Coefficient functions at the observations, one column per
        regressor, ``Intercept`` first.
    coefficient_se : DataFrame
        Pointwise standard errors, robust to heteroskedasticity, for the
        given bandwidth and without the smoothing bias.
    fitted, residuals : ndarray
        Fitted values and residuals.
    bandwidths : Series
        Bandwidths of the variables ``z``.
    criterion : float
        Value of the bandwidth criterion (missing for given bandwidths).
    nobs : int
        Number of observations.
    edf : float
        Trace of the hat matrix.
    r_squared : float
        Squared correlation of the outcome and the fitted values.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=100), "z": rng.uniform(0, 3, 100)})
    >>> df["y"] = np.sin(df.z) * df.x + 0.2 * rng.normal(size=100)
    >>> r = sp.smooth_coef(df, "y", "x", "z", bandwidth=0.4)
    >>> r.coefficients.columns.tolist()
    ['Intercept', 'x']
    """

    _citation_keys = ("li2002semiparametric",)

    def __init__(self, **state: Any) -> None:
        self.coefficients: pd.DataFrame = state["coefficients"]
        self.coefficient_se: pd.DataFrame = state["coefficient_se"]
        self.fitted: np.ndarray = state["fitted"]
        self.residuals: np.ndarray = state["residuals"]
        self.bandwidths: pd.Series = state["bandwidths"]
        self.criterion: float = state["criterion"]
        self.bandwidth_rule: str = state["bandwidth_rule"]
        self.nobs: int = state["nobs"]
        self.edf: float = state["edf"]
        self.r_squared: float = state["r_squared"]
        self.degree: int = state["degree"]
        self.alpha: float = state["alpha"]
        self._loo: np.ndarray = state["loo"]
        self._local: _Local = state["local"]
        self._bw: np.ndarray = state["bw"]
        self._x: List[str] = state["x"]
        self._z: List[str] = state["z"]
        self._refit_spec: RefitSpec = state["refit_spec"]

    def _rows_at(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        regs = self._local.regs
        x0, c0, ok = regs.data.encode(data, "smooth_coef")
        b = np.full((len(data), self._local.k), np.nan)
        se = np.full_like(b, np.nan)
        good = np.flatnonzero(ok)
        for sl in self._local.chunks(good.size):
            idx = good[sl]
            R = self._local.rows(x0[idx], c0[idx], self._bw)
            b[idx] = R @ self._local.y
            se[idx] = np.sqrt((R * R) @ self._loo**2)
        return b, se, ok

    def curve(
        self, variable: str = "Intercept", newdata: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """One coefficient function with pointwise confidence limits.

        Parameters
        ----------
        variable : str, default "Intercept"
            Regressor whose coefficient is returned.
        newdata : DataFrame, optional
            Values of ``z``. Default: the observations sorted by the first
            variable of ``z``.

        Returns
        -------
        DataFrame
            ``z``, ``b``, ``se``, ``ci_lower`` and ``ci_upper``.
        """
        names = self.coefficients.columns.tolist()
        check_choice(variable, names, "variable", "smooth_coef")
        j = names.index(variable)
        if newdata is None:
            out = self._refit_spec.frame[self._z].copy()
            b = self.coefficients.iloc[:, j].to_numpy()
            se = self.coefficient_se.iloc[:, j].to_numpy()
        else:
            out = newdata[self._z].copy()
            B, SE, _ = self._rows_at(newdata)
            b, se = B[:, j], SE[:, j]
        q = norm.ppf(1.0 - self.alpha / 2.0)
        out = out.assign(b=b, se=se, ci_lower=b - q * se, ci_upper=b + q * se)
        if newdata is None:
            out = out.sort_values(self._z[0], kind="stable").reset_index(drop=True)
        return out

    @accepts_frames
    def predict(self, data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Predicted outcome at rows with the columns of ``x`` and ``z``."""
        if data is None:
            return self.fitted
        check_columns(data, {v: v for v in self._x}, function="smooth_coef")
        X0 = np.column_stack([np.ones(len(data)), data[self._x].to_numpy(dtype=float)])[
            :, -self._local.k :
        ]
        b, _, _ = self._rows_at(data)
        return np.asarray(np.sum(X0 * b, axis=1))

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Quartiles and mean of each coefficient function.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        c = self.coefficients
        return pd.DataFrame(
            {
                "term": c.columns,
                "mean": c.mean().to_numpy(),
                "q25": c.quantile(0.25).to_numpy(),
                "median": c.median().to_numpy(),
                "q75": c.quantile(0.75).to_numpy(),
                "median_se": self.coefficient_se.median().to_numpy(),
            }
        )

    def summary(self) -> str:
        """Formatted report."""
        bw = ", ".join(f"{k} = {v:.5g}" for k, v in self.bandwidths.items())
        lines = [
            "Smooth coefficient regression",
            "=" * 72,
            f"  Observations  : {self.nobs}",
            f"  Local degree  : {self.degree}",
            f"  Bandwidth     : {bw} ({self.bandwidth_rule})",
            f"  Trace of hat  : {self.edf:.2f}",
            f"  R-squared     : {self.r_squared:.4f}",
            "",
            f"  {'coefficient':<14}{'mean':>10}{'q25':>10}{'median':>10}"
            f"{'q75':>10}{'med. se':>10}",
        ]
        for row in self.tidy().itertuples(index=False):
            lines.append(
                f"  {str(row[0]):<14}" + "".join(f"{v:>10.4f}" for v in row[1:])
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, axes: Any = None) -> Any:
        """Plot every coefficient function against the first ``z``."""
        import matplotlib.pyplot as plt

        names = self.coefficients.columns.tolist()
        if axes is None:
            _, axes = plt.subplots(
                1, len(names), figsize=(4 * len(names), 3.2), squeeze=False
            )
        z = self._z[0]
        for ax, v in zip(np.ravel(axes), names):
            c = self.curve(v)
            ax.plot(c[z], c["b"])
            ax.fill_between(c[z], c["ci_lower"], c["ci_upper"], alpha=0.2)
            ax.set_xlabel(z)
            ax.set_ylabel(v)
        return axes


def smooth_coef(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    z: Union[str, Sequence[str]],
    bandwidth: Any = "cv",
    degree: int = 0,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    intercept: bool = True,
    alpha: float = 0.05,
) -> SmoothCoefResult:
    """Smooth (varying) coefficient regression ``y = a(z) + x'b(z) + e``.

    Linear in ``x`` with coefficients that are unknown functions of ``z``:
    at each point weighted least squares with the kernel weights of ``z``
    (Li, Huang, Li and Fu 2002 [@li2002semiparametric]; Cai, Fan and Yao
    2000 [@cai2000functional] for the local linear version). R
    ``np::npscoef``.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : str or sequence of str
        Regressors with varying coefficients (numeric).
    z : str or sequence of str
        Variables the coefficients depend on, continuous or categorical.
    bandwidth : "cv", "aicc", "rot", number, sequence or dict, default "cv"
        Bandwidths of ``z``: least-squares cross-validation (the choice of
        ``npscoef``), the corrected AIC, ``1.06 sd n^(-1/(4 + q))`` or
        numbers.
    degree : {0, 1}, default 0
        Local constant (as ``npscoef``) or local linear coefficients. The
        latter have a smaller bias at the ends of the range of ``z``.
    kernel : str, default "gaussian"
        Kernel of the continuous variables of ``z``.
    unordered, ordered : sequence of str
        Categorical variables of ``z``.
    intercept : bool, default True
        Include the varying intercept ``a(z)``.
    alpha : float, default 0.05
        Significance level of the intervals.

    Returns
    -------
    SmoothCoefResult

    Notes
    -----
    Standard errors are the sandwich of the local regressions,
    ``(sum_i l_ki(z)^2 u_i^2)^(1/2)`` with the weights ``l`` of the
    estimate and the leave-one-out residuals ``u``, for a given
    bandwidth. Test constant coefficients with
    ``sp.npspec_test(null="y ~ x + z", alternative=result,
    method="ullah")``.

    .. versionchanged:: 1.61.0
        The bandwidth search runs in rescaled units. It stopped on absolute
        tolerances, so that with an outcome or a regressor in very large or
        very small units it could end away from the minimum.

    References
    ----------
    [@li2002semiparametric], [@cai2000functional]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"x": rng.normal(size=150), "z": rng.uniform(0, 3, 150)})
    >>> df["y"] = 1 + np.sin(df.z) * df.x + 0.2 * rng.normal(size=150)
    >>> r = sp.smooth_coef(df, "y", "x", "z", degree=1)
    >>> b = r.curve("x", pd.DataFrame({"z": [1.5]}))["b"].iloc[0]
    >>> bool(abs(b - np.sin(1.5)) < 0.15)
    True
    """
    fn = "smooth_coef"
    if degree not in (0, 1):
        check_choice(str(degree), ("0", "1"), "degree", fn)
    xs, zs = name_list(x, "x", fn), name_list(z, "z", fn)
    if y in xs or y in zs:
        raise MethodIncompatibility(
            f"{fn}: the outcome {y!r} is among x or z.",
            recovery_hint="Remove it from the regressors.",
        )
    frame, rows = complete_rows(data, [y, *xs, *zs], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    X = numeric_columns(frame, xs, fn)
    names = [*(["Intercept"] if intercept else []), *xs]
    if intercept:
        X = np.column_stack([np.ones(len(yv)), X])
    regs = Regressors(frame, zs, fn, unordered, ordered, kernel=kernel)
    local = _Local(regs, X, yv, degree if regs.q else 0)
    value = float("nan")
    if isinstance(bandwidth, str):
        check_choice(bandwidth, ("cv", "aicc", "rot"), "bandwidth", fn)
        rule = bandwidth
        if rule == "rot":
            bw = regs.rule()
        else:
            bw, info = search_bandwidths(
                lambda b, g: _with_slopes(local, b, rule, g),
                regs.kernel,
                regs.x,
                fn,
                size=float(np.var(yv)) if rule == "cv" else 1.0,
            )
            value = float(info["criterion"])
    else:
        bw, rule = regs.given(bandwidth), "user"
    B, lev, g = local.fit(bw)
    bad = ~np.isfinite(g)
    if bad.any():
        raise DataInsufficient(
            f"{fn}: the local regression is not identified at {int(bad.sum())} "
            "observations: too few neighbours, or x does not vary there.",
            recovery_hint="Use a larger bandwidth or the gaussian kernel.",
            diagnostics={"points": int(bad.sum())},
        )
    u = yv - g
    # Leave-one-out residuals: those of the fit are too small.
    loo = u / (1.0 - np.clip(lev, 0.0, 0.9))
    se = np.empty_like(B)
    H = np.empty((yv.size, yv.size))
    for sl in local.chunks(yv.size):
        R = local.rows(regs.x[sl], regs.c[sl], bw)
        se[sl] = np.sqrt((R * R) @ loo**2)
        H[sl] = np.einsum("mk,mkn->mn", X[sl], R)
    index = pd.Index(data.index[rows])
    both = list(dict.fromkeys([*xs, *zs]))
    spec = RefitSpec(
        y=yv,
        fitted=g,
        refit=lambda Y: np.asarray(H @ Y),
        frame=frame[both],
        names=both,
        rows=rows,
        label="smooth coefficient model",
    )
    return SmoothCoefResult(
        coefficients=pd.DataFrame(B, columns=names, index=index),
        coefficient_se=pd.DataFrame(se, columns=names, index=index),
        fitted=g,
        residuals=u,
        bandwidths=pd.Series(regs.named(bw))[zs],
        criterion=value,
        bandwidth_rule=rule,
        nobs=yv.size,
        edf=float(lev.sum()),
        r_squared=float(np.corrcoef(yv, g)[0, 1] ** 2),
        degree=degree,
        alpha=alpha,
        local=local,
        loo=loo,
        bw=bw,
        x=xs,
        z=zs,
        refit_spec=spec,
    )


def _with_slopes(
    local: _Local, bw: np.ndarray, how: str, grad: bool
) -> Tuple[float, np.ndarray]:
    """Criterion with central differences in ``(log h, lam)``."""
    value = local.criterion(bw, how)
    g = np.zeros(bw.size)
    if not grad or not np.isfinite(value):
        return value, g
    q = local.regs.q
    upper = np.concatenate([np.full(q, np.inf), local.regs.kernel.upper])
    for j in range(bw.size):
        lo, hi = bw.copy(), bw.copy()
        if j < q:
            lo[j], hi[j] = bw[j] * np.exp(-1e-5), bw[j] * np.exp(1e-5)
            width = 2e-5
        else:
            lo[j], hi[j] = max(bw[j] - 1e-6, 0.0), min(bw[j] + 1e-6, upper[j])
            width = hi[j] - lo[j]
        a, b = local.criterion(lo, how), local.criterion(hi, how)
        g[j] = (b - a) / width if np.isfinite(a) and np.isfinite(b) and width else 0.0
    return value, g
