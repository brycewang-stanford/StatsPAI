"""Local regression by nearest neighbours in one or several variables (R
``loess``).

References
----------
[@cleveland1988locally], [@cleveland1991computational]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns, require_finite, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._loess_fit import Loess, tree_vertices, trimmed_scale
from ._np_mixed import as_name_list

__all__ = ["loess", "LoessResult"]

_MAX_EXACT_N = 5_000


class LoessResult(ResultProtocolMixin):
    """Result of :func:`statspai.loess`.

    Attributes
    ----------
    fitted, residuals : pandas.Series
        Indexed like the rows used.
    span, degree, family, surface
        The options used.
    nobs : int
    sigma : float
        Residual standard error, ``sqrt(sum w e^2 / delta1)`` (Gaussian
        family; computed when first asked for).
    enp : float
        Equivalent number of parameters, ``tr(L L')`` (R ``$enp``).
    df_residual : float
        ``delta1^2 / delta2``, the degrees of freedom of the t intervals.
    model_info : dict

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": np.linspace(0, 1, 50)})
    >>> df["y"] = 1 + df["x"] - 3 * df["x"] ** 2
    >>> fit = sp.loess(df, y="y", x="x")
    >>> bool(np.allclose(fit.fitted, df["y"]))
    True
    """

    _citation_keys = ("cleveland1988locally",)
    method = "Local regression (loess)"

    def __init__(self, **state: Any) -> None:
        self.fitted: pd.Series = state["fitted"]
        self.residuals: pd.Series = state["residuals"]
        self.span: float = state["span"]
        self.degree: int = state["degree"]
        self.family: str = state["family"]
        self.surface: str = state["surface"]
        self.nobs: int = state["nobs"]
        self.alpha: float = state["alpha"]
        self.dependent: str = state["dependent"]
        self.regressors: List[str] = state["regressors"]
        self.model_info: Dict[str, Any] = state["model_info"]
        self._engine: Loess = state["engine"]
        self._robust: Optional[np.ndarray] = state["robust"]
        self._y: np.ndarray = state["y"]
        self._scale: np.ndarray = state["scale"]
        self._exact: Optional[Dict[str, float]] = None

    # -- exact statistics ------------------------------------------------
    def _statistics(self) -> Dict[str, float]:
        """Traces of the operator ``L``: ``delta1 = tr(R R')`` and ``delta2 =
        tr((R R')^2)`` with ``R = I - L``, and ``tr(L L')``."""
        if self._exact is None:
            fn = "sp.loess"
            if self.family != "gaussian":
                raise MethodIncompatibility(
                    f"{fn}: standard errors are for family='gaussian'; the robust "
                    "fit is not linear in the outcome.",
                    recovery_hint="Bootstrap the fit with sp.bootstrap.",
                )
            if self.nobs > _MAX_EXACT_N:
                raise MethodIncompatibility(
                    f"{fn}: the exact statistics need a {self.nobs} x {self.nobs} "
                    f"matrix; they are limited to n <= {_MAX_EXACT_N}.",
                    recovery_hint="Use sp.lpoly, sp.lprobust or sp.smooth_spline "
                    "for intervals in large samples.",
                )
            L = self._engine.operator(self._engine.x, None)
            D = np.eye(self.nobs) - L
            enp, trace = float(np.sum(L * L)), float(np.trace(L))
            D = D @ D.T
            one, two = float(np.trace(D)), float(np.sum(D * D))
            rss = float(np.sum(self._engine.prior * self.residuals.to_numpy() ** 2))
            self._exact = {
                "enp": enp,
                "trace": trace,
                "delta1": one,
                "delta2": two,
                "sigma": float(np.sqrt(rss / one)) if one > 1e-8 else float("nan"),
                "df": one**2 / two if two > 0 else float("nan"),
            }
        return self._exact

    @property
    def sigma(self) -> float:
        return self._statistics()["sigma"]

    @property
    def enp(self) -> float:
        return self._statistics()["enp"]

    @property
    def df_residual(self) -> float:
        return self._statistics()["df"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row: the smooth term and its equivalent number of parameters
        (``conf_level`` has no effect)."""
        enp = np.nan
        if self.family == "gaussian" and self.nobs <= _MAX_EXACT_N:
            enp = self.enp
        return pd.DataFrame(
            {
                "term": [f"loess({', '.join(self.regressors)})"],
                "estimate": [enp],
                "span": [self.span],
                "degree": [self.degree],
            }
        )

    def summary(self) -> str:
        lines = [
            f"{self.method}: {self.dependent} on {', '.join(self.regressors)}",
            f"N = {self.nobs:,}    span = {self.span:g}    degree = {self.degree}    "
            f"family = {self.family}    surface = {self.surface}",
        ]
        if self.family == "gaussian" and self.nobs <= 1_000:
            lines.append(
                f"Equivalent number of parameters = {self.enp:.4g}    residual "
                f"standard error = {self.sigma:.6g}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @accepts_frames
    def predict(
        self,
        newdata: Union[
            None, pd.DataFrame, pd.Series, np.ndarray, Sequence[float]
        ] = None,
        se: bool = False,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Surface at new points.

        Parameters
        ----------
        newdata : pandas.DataFrame or array-like, optional
            A frame with the regressors (or, for one regressor, its values);
            default: the sample.
        se : bool, default False
            Add the standard error ``sigma sqrt(sum_j l_j^2 / w_j)`` and the
            interval from the t distribution with ``delta1^2 / delta2``
            degrees of freedom. The smoothing bias is not part of it.

        Returns
        -------
        pandas.Series or pandas.DataFrame
            Missing where a regressor is missing and, with
            ``surface='interpolate'``, more than 0.5% of the range outside
            the data (R gives NA there too).
        """
        names = self.regressors
        if newdata is None:
            pts, index = self._engine.x * self._scale, self.fitted.index
        elif isinstance(newdata, pd.DataFrame):
            check_columns(newdata, {v: v for v in names}, function="sp.loess")
            pts = newdata[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            index = newdata.index
        else:
            pts = np.atleast_1d(np.asarray(newdata, dtype=float)).reshape(-1, 1)
            if len(names) != 1:
                raise MethodIncompatibility(
                    "sp.loess: newdata must be a DataFrame with the columns "
                    f"{names}.",
                    recovery_hint="Values alone are accepted for one regressor.",
                )
            index = (
                newdata.index
                if isinstance(newdata, pd.Series)
                else pd.RangeIndex(len(pts))
            )
        ok = np.isfinite(pts).all(axis=1)
        x0 = pts[ok] / self._scale
        out = np.full(len(pts), np.nan)
        if not se:
            out[ok] = self._engine.surface(x0, self._y, self._robust)
            return pd.Series(out, index=index, name="fit")
        sigma, df = self.sigma, self.df_residual
        L = self._engine.operator(x0, None)
        out[ok] = L @ self._y
        prior = self._engine.prior
        safe = np.where(prior > 0, prior, np.inf)
        err = np.full(len(pts), np.nan)
        err[ok] = sigma * np.sqrt(np.sum(L * L / safe, axis=1))
        crit = float(stats.t.ppf(1.0 - self.alpha / 2.0, df))
        return pd.DataFrame(
            {
                "fit": out,
                "se": err,
                "ci_lower": out - crit * err,
                "ci_upper": out + crit * err,
            },
            index=index,
        )

    def plot(self, ax: Any = None, scatter: bool = True, n_grid: int = 200) -> Any:
        """The curve of one regressor over the data."""
        import matplotlib.pyplot as plt

        if len(self.regressors) != 1:
            raise MethodIncompatibility(
                "sp.loess: plot() draws one regressor.",
                recovery_hint="Evaluate predict(newdata) on the slice wanted.",
            )
        x = self._engine.x[:, 0] * self._scale[0]
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if scatter:
            ax.scatter(x, self._y, s=10, alpha=0.4, color="gray")
        grid = np.linspace(x.min(), x.max(), n_grid)
        with_se = self.family == "gaussian" and self.nobs <= 1_000
        band = self.predict(grid, se=with_se)
        ax.plot(grid, band["fit"] if with_se else band, lw=2)
        if with_se:
            ax.fill_between(grid, band["ci_lower"], band["ci_upper"], alpha=0.2)
        ax.set_xlabel(self.regressors[0])
        ax.set_ylabel(self.dependent)
        ax.set_title(f"loess, span = {self.span:g}")
        return ax


@weight_rule("loess", zero="keep")
def loess(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    span: float = 0.75,
    degree: int = 2,
    family: str = "gaussian",
    weights: Optional[str] = None,
    normalize: bool = True,
    surface: Optional[str] = None,
    cell: float = 0.2,
    iterations: int = 4,
    alpha: float = 0.05,
) -> LoessResult:
    """Local polynomial regression on nearest neighbours (R ``loess``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in a variable used are dropped.
    y : str
        Outcome.
    x : str or list of str
        Numeric regressors. R allows up to four; more are accepted here but
        neighbours are far apart then.
    span : float, default 0.75
        Share of the observations in each local fit. Above 1 all of them are
        used and the bandwidth is the largest distance times ``sqrt(span)``
        (what R computes for any number of regressors; its help page says
        ``span^(1/p)``).
    degree : {0, 1, 2}, default 2
        Degree of the local polynomial, cross products included.
    family : {'gaussian', 'symmetric'}, default 'gaussian'
        ``'symmetric'``: the robust fit, ``iterations`` passes with bisquare
        weights of the residuals over six times their median absolute value.
    weights : str, optional
        Prior weights. A row of weight zero counts in the span, as in R
        ``loess``; one with a missing weight is dropped with a warning.
    normalize : bool, default True
        With several regressors, divide each by its standard deviation
        without the 10% smallest and largest values.
    surface : {'interpolate', 'direct'}, optional
        ``'interpolate'`` (R's default): local fits at the vertices of a k-d
        tree, cubic blending in between; for one regressor only.
        ``'direct'``: a local fit at every point. Default: 'interpolate' for
        one regressor and 'direct' for several.
    cell : float, default 0.2
        Cells of the tree hold at most ``n * span * cell`` observations.
    iterations : int, default 4
        Passes of the robust fit, the first one unweighted.
    alpha : float, default 0.05
        Level of the intervals of ``predict(se=True)``.

    Returns
    -------
    LoessResult
        ``fitted``, ``residuals``, ``sigma``, ``enp``, ``predict()``,
        ``plot()``.

    Notes
    -----
    Fits, ``enp``, residual standard error and standard errors equal R's
    ``loess(..., control = loess.control(statistics = "exact"))``; R's
    default statistics approximate ``delta1`` and ``delta2`` by an
    interpolation formula. For several regressors R's default interpolates
    in a k-d tree of rectangles, so compare with ``surface = "direct"``.
    ``sp.lowess`` is the older program: local lines with iterations, one
    regressor.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 6, 200)})
    >>> df["y"] = np.sin(df["x"]) + rng.normal(0, 0.2, 200)
    >>> fit = sp.loess(df, y="y", x="x", span=0.4)
    >>> bool(abs(fit.predict([1.5]).iloc[0] - np.sin(1.5)) < 0.1)
    True
    >>> fit.predict([1.5], se=True).columns.tolist()
    ['fit', 'se', 'ci_lower', 'ci_upper']

    References
    ----------
    [@cleveland1988locally], [@cleveland1991computational]
    """
    fn = "sp.loess"
    names = as_name_list(x, "x", fn)
    how = surface or ("interpolate" if len(names) == 1 else "direct")
    _check_choices(names, span, degree, family, how, cell, iterations, alpha)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    check_columns(
        data, {"y": y, "weights": weights, **{v: v for v in names}}, function=fn
    )
    cols = list(dict.fromkeys([y, *names] + ([weights] if weights else [])))
    frame = data[cols].dropna()
    text = [v for v in cols if not pd.api.types.is_numeric_dtype(frame[v])]
    if text:
        raise MethodIncompatibility(
            f"{fn}: {text} are not numeric.", recovery_hint="Code them as numbers."
        )
    require_finite(frame, cols, function=fn)
    n = len(frame)
    X = frame[names].to_numpy(dtype=float)
    yv = frame[y].to_numpy(dtype=float)
    w = np.ones(n) if weights is None else frame[weights].to_numpy(dtype=float)
    if np.any(w < 0) or (n and not np.any(w > 0)):
        raise MethodIncompatibility(
            f"{fn}: {weights!r} must be zero or positive, and positive somewhere.",
            recovery_hint="Check the weights.",
        )
    flat = [v for v, s in zip(names, np.ptp(X, axis=0) if n else []) if not s > 0]
    if n < 3 or flat:
        raise DataInsufficient(
            f"{fn}: {n} complete observations; constant regressors: {flat}.",
            recovery_hint="Drop constant regressors; check the missing values.",
        )
    scale = np.ones(len(names))
    if normalize and len(names) > 1:
        scale = trimmed_scale(X)
        if np.any(~(scale > 0)):
            raise MethodIncompatibility(
                f"{fn}: a regressor is constant between its 10th and 90th "
                "percentile and cannot be normalised.",
                recovery_hint="Use normalize=False and scale the regressors.",
            )
        X = X / scale
    vertices = None
    if how == "interpolate":
        vertices = tree_vertices(X[:, 0], int(np.floor(n * span * cell)))
    engine = Loess(X, w, float(span), int(degree), vertices)
    if engine.q < engine.cols:
        raise DataInsufficient(
            f"{fn}: span={span:g} gives local fits of {engine.q} observations for "
            f"{engine.cols} coefficients.",
            recovery_hint="Increase span or lower degree.",
            diagnostics={"n": n, "neighbours": engine.q},
        )
    fitted, robust = _fit(engine, yv, w, family, int(iterations))
    lost = int(np.sum(~np.isfinite(fitted)))
    if lost:
        warnings.warn(
            f"{fn}: the local fit is not identified at {lost} of {n} observations.",
            RuntimeWarning,
            stacklevel=2,
        )
    return LoessResult(
        fitted=pd.Series(fitted, index=frame.index, name="fitted"),
        residuals=pd.Series(yv - fitted, index=frame.index, name="residual"),
        span=float(span),
        degree=int(degree),
        family=family,
        surface=how,
        nobs=n,
        alpha=float(alpha),
        dependent=y,
        regressors=names,
        model_info={
            "neighbours": engine.q,
            "cell": cell,
            "vertices": None if vertices is None else vertices.tolist(),
            "divisor": dict(zip(names, scale.tolist())),
            "weights": weights,
            "iterations": int(iterations) if family == "symmetric" else 1,
        },
        engine=engine,
        robust=robust,
        y=yv,
        scale=scale,
    )


def _fit(
    engine: Loess, y: np.ndarray, w: np.ndarray, family: str, iterations: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fitted values and the robustness weights behind them."""
    robust: Optional[np.ndarray] = None
    fitted = engine.surface(engine.x, y, None)
    if family == "gaussian":
        return fitted, None
    for _ in range(iterations - 1):
        size = np.abs(y - fitted)
        cut = 6.0 * float(np.median(size))
        if not cut > 1e-12 * float(np.max(np.abs(y))):
            break  # more than half of the residuals are zero
        u = size / cut
        robust = np.where(u <= 0.999, (1.0 - u**2) ** 2, 0.0)
        robust = np.where(u <= 0.001, 1.0, robust)
        fitted = engine.surface(engine.x, y, robust)
    return fitted, robust


def _check_choices(
    names: List[str],
    span: Any,
    degree: Any,
    family: str,
    surface: str,
    cell: Any,
    iterations: Any,
    alpha: Any,
) -> None:
    fn = "sp.loess"
    if not names:
        raise MethodIncompatibility(
            f"{fn}: x is empty.", recovery_hint="Name at least one regressor."
        )
    if isinstance(span, str) or not (np.isfinite(span) and span > 0):
        raise MethodIncompatibility(
            f"{fn}: span must be positive; got {span!r}.",
            recovery_hint="span=0.75 uses three quarters of the data in each fit.",
        )
    if isinstance(degree, bool) or degree not in (0, 1, 2):
        raise MethodIncompatibility(
            f"{fn}: degree must be 0, 1 or 2; got {degree!r}.",
            recovery_hint="sp.lpoly and sp.npregress fit higher degrees.",
        )
    if family not in ("gaussian", "symmetric"):
        raise MethodIncompatibility(
            f"{fn}: family={family!r} is not available.",
            recovery_hint="Use 'gaussian' or 'symmetric' (robust).",
        )
    if surface not in ("interpolate", "direct"):
        raise MethodIncompatibility(
            f"{fn}: surface={surface!r} is not available.",
            recovery_hint="Use 'interpolate' or 'direct'.",
        )
    if surface == "interpolate" and len(names) > 1:
        raise MethodIncompatibility(
            f"{fn}: surface='interpolate' is for one regressor.",
            recovery_hint="Use surface='direct', R's loess.control(surface = "
            "'direct').",
        )
    if isinstance(cell, str) or not (np.isfinite(cell) and cell > 0):
        raise MethodIncompatibility(
            f"{fn}: cell must be positive; got {cell!r}.",
            recovery_hint="R's default is 0.2.",
        )
    if isinstance(iterations, bool) or int(iterations) != iterations or iterations < 1:
        raise MethodIncompatibility(
            f"{fn}: iterations must be a whole number of at least 1; got "
            f"{iterations!r}.",
            recovery_hint="R's default is 4.",
        )
    if not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise MethodIncompatibility(
            f"{fn}: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% intervals.",
        )
