"""Cubic smoothing spline (R ``smooth.spline``).

References
----------
[@craven1978smoothing], [@wahba1983bayesian], [@hastie2009elements],
[@deboor1978practical]
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._input_validation import check_columns, require_finite, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._npregress_result import with_interval
from ._spline_fit import PenalisedSpline, default_knot_count

__all__ = ["smooth_spline", "SmoothSplineResult"]

#: R searches ``spar`` over (-1.5, 1.5); ``lam = r 256^(3 spar - 1)``
_SPAR = (-1.5, 1.5)
_MAX_KNOTS = 1_500


class SmoothSplineResult(ResultProtocolMixin):
    """Result of :func:`statspai.smooth_spline`.

    Attributes
    ----------
    fitted, residuals : pandas.Series
        Indexed like the rows used.
    df : float
        Effective degrees of freedom, the trace of the smoother matrix.
    lam : float
        Smoothing parameter for ``x`` rescaled to [0, 1] (R ``$lambda``).
    spar : float
        The same on R's ``spar`` scale.
    gcv, cv : float
        Generalised and leave-one-out cross-validation scores.
    sigma2 : float
        Residual variance, ``sum w e^2 / (n - df)``.
    nobs : int
    model_info : dict

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": np.linspace(0, 1, 60)})
    >>> df["y"] = 1.0 + 2.0 * df["x"]
    >>> fit = sp.smooth_spline(df, y="y", x="x", df=4)
    >>> bool(np.allclose(fit.fitted, df["y"]))
    True
    >>> bool(np.allclose(fit.predict([0.2, 1.5], deriv=1), 2.0))
    True
    """

    _citation_keys = ("craven1978smoothing",)
    method = "Cubic smoothing spline"

    def __init__(self, **state: Any) -> None:
        self.fitted: pd.Series = state["fitted"]
        self.residuals: pd.Series = state["residuals"]
        self.df: float = state["df"]
        self.lam: float = state["lam"]
        self.spar: float = state["spar"]
        self.gcv: float = state["gcv"]
        self.cv: float = state["cv"]
        self.sigma2: float = state["sigma2"]
        self.nobs: int = state["nobs"]
        self.alpha: float = state["alpha"]
        self.dependent: str = state["dependent"]
        self.regressor: str = state["regressor"]
        self.model_info: Dict[str, Any] = state["model_info"]
        self._spline: PenalisedSpline = state["spline"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row for the smooth term: its effective degrees of freedom and
        smoothing parameter (``conf_level`` has no effect)."""
        return pd.DataFrame(
            {
                "term": [f"s({self.regressor})"],
                "estimate": [self.df],
                "lambda": [self.lam],
                "gcv": [self.gcv],
            }
        )

    def summary(self) -> str:
        info = self.model_info
        return "\n".join(
            [
                f"{self.method}: {self.dependent} on {self.regressor}",
                f"N = {self.nobs:,}    distinct x = {info['n_distinct']:,}    "
                f"knots = {info['nknots']}",
                f"Smoothing parameter ({info['selection']}): lambda = {self.lam:.6g}"
                f"  (spar = {self.spar:.5f})",
                f"Effective degrees of freedom = {self.df:.4f}",
                f"GCV = {self.gcv:.6g}    LOO-CV = {self.cv:.6g}    "
                f"residual variance = {self.sigma2:.6g}",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()

    @accepts_frames
    def predict(
        self,
        newdata: Union[
            None, pd.DataFrame, pd.Series, np.ndarray, Sequence[float]
        ] = None,
        deriv: int = 0,
        se: bool = False,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Spline, or its derivative of order ``deriv`` (0 to 3), at new
        values of ``x``.

        Parameters
        ----------
        newdata : pandas.DataFrame or array-like, optional
            A frame with the column ``x``, or the values; default: the
            sample. Beyond the data the spline is linear.
        deriv : {0, 1, 2, 3}, default 0
        se : bool, default False
            Add the standard error and interval of Wahba's Bayesian
            posterior ([@wahba1983bayesian]), whose intervals cover the
            function at the nominal rate on average over ``x``; they take
            the smoothing parameter as given.
        """
        name = self.regressor
        if newdata is None:
            values, index = self.model_info["x"], self.fitted.index
        elif isinstance(newdata, pd.DataFrame):
            check_columns(newdata, {name: name}, function="sp.smooth_spline")
            values = pd.to_numeric(newdata[name], errors="coerce").to_numpy(float)
            index = newdata.index
        else:
            values = np.atleast_1d(np.asarray(newdata, dtype=float)).reshape(-1)
            index = (
                newdata.index
                if isinstance(newdata, pd.Series)
                else pd.RangeIndex(values.size)
            )
        if isinstance(deriv, bool) or deriv not in (0, 1, 2, 3):
            raise MethodIncompatibility(
                f"sp.smooth_spline: deriv must be 0, 1, 2 or 3; got {deriv!r}.",
                recovery_hint="A cubic spline has three nonzero derivatives.",
            )
        ok = np.isfinite(values)
        out = np.full(values.size, np.nan)
        var = np.full(values.size, np.nan)
        if ok.any():
            out[ok], rows = self._spline.evaluate(values[ok], self.lam, int(deriv))
            if se:
                var[ok] = self.sigma2 * (rows**2 @ self._spline.inverse(self.lam))
        if not se:
            return pd.Series(out, index=index, name="fit")
        return with_interval(pd.DataFrame({"fit": out}, index=index), var, self.alpha)

    def plot(self, ax: Any = None, scatter: bool = True, n_grid: int = 200) -> Any:
        """The spline with its pointwise band over the data."""
        import matplotlib.pyplot as plt

        x = self.model_info["x"]
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if scatter:
            y = (self.fitted + self.residuals).to_numpy()
            ax.scatter(x, y, s=10, alpha=0.4, color="gray")
        grid = np.linspace(x.min(), x.max(), n_grid)
        band = self.predict(grid, se=True)
        ax.plot(grid, band["fit"], lw=2)
        ax.fill_between(grid, band["ci_lower"], band["ci_upper"], alpha=0.2)
        ax.set_xlabel(self.regressor)
        ax.set_ylabel(self.dependent)
        ax.set_title(f"Smoothing spline, df = {self.df:.2f}")
        return ax


@weight_rule("smooth_spline")
def smooth_spline(
    data: pd.DataFrame,
    y: str,
    x: str,
    *,
    df: Optional[float] = None,
    lam: Optional[float] = None,
    spar: Optional[float] = None,
    criterion: str = "gcv",
    weights: Optional[str] = None,
    nknots: Union[None, int, str] = None,
    convention: str = "exact",
    alpha: float = 0.05,
) -> SmoothSplineResult:
    """Cubic smoothing spline of ``y`` on ``x`` (R ``smooth.spline``).

    Minimises ``sum_i w_i (y_i - f(x_i))^2 + lam int f''(u)^2 du`` with ``u``
    the regressor rescaled to [0, 1].

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in a variable used are dropped.
    y, x : str
        Outcome and regressor.
    df : float, optional
        Effective degrees of freedom wanted (2 is a straight line); the
        smoothing parameter that gives it is solved for.
    lam : float, optional
        Smoothing parameter ``lambda``, 0 or more.
    spar : float, optional
        Smoothing parameter on R's scale, ``lam = r 256^(3 spar - 1)`` with
        ``r = tr(B'WB) / tr(Omega)``. At most one of ``df``, ``lam`` and
        ``spar`` may be given.
    criterion : {'gcv', 'cv'}, default 'gcv'
        What chooses the smoothing parameter when none is given:
        generalised cross-validation or the leave-one-out sum of squares (R
        ``cv = TRUE``).
    weights : str, optional
        Precision weights; only their ratios matter, because they are
        rescaled to add up to the number of observations, as in R.
    nknots : int or 'all', optional
        Number of knots, at equally spaced order statistics of the distinct
        ``x``. Default: R's rule, all of them below 50 distinct values and
        fewer beyond (100 for 200, 140 for 800, 200 for 3200). ``'all'``:
        the smoothing spline proper, R ``all.knots = TRUE``.
    convention : {'exact', 'r'}, default 'exact'
        ``'r'`` computes the penalty with the constant 0.333 in place of 1/3
        that R's compiled code has, and so reproduces R's ``lambda``, ``df``
        and fit to rounding. The exact penalty gives a slightly different
        ``lam`` for the same ``spar`` and ``df`` for the same ``lam`` (about
        1e-4 relative in the test data).
    alpha : float, default 0.05
        Level of the pointwise intervals of ``predict(se=True)``.

    Returns
    -------
    SmoothSplineResult
        ``fitted``, ``residuals``, ``df``, ``lam``, ``spar``, ``gcv``,
        ``cv``, ``predict()`` (with derivatives and intervals), ``plot()``.

    Notes
    -----
    *Selection.* The criterion is scanned over R's range of ``spar``, from
    -1.5 to 1.5 (further up if a straight line is not reached there), and
    refined at its lowest local minima; R runs one golden
    section search with a tolerance of 1e-4, so its selected ``df`` agrees to
    a few digits and can be another local minimum. Generalised
    cross-validation undersmooths when the errors are positively correlated
    (time series): fix ``df`` then.

    *Ties.* Observations with the same ``x`` (to 1e-6 of the interquartile
    range) are averaged for the fit; both criteria and the residual variance
    are over the observations.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.uniform(0, 6, 200)})
    >>> d["y"] = np.sin(d["x"]) + rng.normal(0, 0.2, 200)
    >>> fit = sp.smooth_spline(d, y="y", x="x")
    >>> bool(abs(fit.predict([1.5]).iloc[0] - np.sin(1.5)) < 0.1)
    True
    >>> bool(abs(fit.predict([1.5], deriv=2).iloc[0] + np.sin(1.5)) < 0.5)
    True

    References
    ----------
    [@craven1978smoothing], [@wahba1983bayesian], [@hastie2009elements],
    [@deboor1978practical]
    """
    fn = "sp.smooth_spline"
    _check_choices(df, lam, spar, criterion, convention, alpha)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    check_columns(data, {"y": y, "x": x, "weights": weights}, function=fn)
    cols = list(dict.fromkeys([y, x] + ([weights] if weights else [])))
    frame = data[cols].dropna()
    text = [v for v in cols if not pd.api.types.is_numeric_dtype(frame[v])]
    if text:
        raise MethodIncompatibility(
            f"{fn}: {text} are not numeric.", recovery_hint="Code them as numbers."
        )
    require_finite(frame, cols, function=fn)
    if weights is not None:
        if (frame[weights] < 0).any():
            raise MethodIncompatibility(
                f"{fn}: {weights!r} has negative weights.",
                recovery_hint="Weights must be zero or positive.",
            )
        frame = frame[frame[weights] > 0]
    n = len(frame)
    xv, yv = frame[x].to_numpy(float), frame[y].to_numpy(float)
    w = np.ones(n) if weights is None else frame[weights].to_numpy(float)
    w = w * (n / w.sum()) if n else w
    ux, group = _distinct(xv) if n else (xv, np.zeros(0, int))
    if ux.size < 4:
        raise DataInsufficient(
            f"{fn}: {ux.size} distinct values of {x!r}; at least four are needed.",
            recovery_hint="Fit a polynomial or group means instead.",
            diagnostics={"n": n, "n_distinct": int(ux.size)},
        )
    sw = np.bincount(group, weights=w)
    ybar = np.bincount(group, weights=w * yv) / sw
    k = _knot_count(nknots, ux.size)
    third = 1.0 / 3.0 if convention == "exact" else 0.333
    spline = PenalisedSpline(ux, ybar, sw, k, third)

    low, high = (float(np.log(spline.ratio * 256.0 ** (3.0 * s - 1.0))) for s in _SPAR)
    if lam is not None:
        value, how = float(lam), "given"
    elif spar is not None:
        value, how = spline.ratio * 256.0 ** (3.0 * float(spar) - 1.0), "spar given"
    elif df is not None:
        value, how = _solve_df(spline, float(df), low, high), "from df"
    else:
        # R's range can end before the line is reached when gaps are tiny
        while spline.df(float(np.exp(high))) > 2.001:
            high += 1.0
        value = _minimise(
            lambda t: spline.scores(float(np.exp(t)), yv, w, group)[criterion],
            low,
            high,
            criterion,
        )
        how = {"gcv": "generalised CV", "cv": "leave-one-out CV"}[criterion]
    f, lev = spline.fit(value)
    edf = float(lev.sum())
    e = yv - f[group]
    score = spline.scores(value, yv, w, group)
    rss = float(np.sum(w * e * e))
    with np.errstate(divide="ignore"):
        on_spar = float((np.log(value / spline.ratio) / np.log(256.0) + 1.0) / 3.0)
    return SmoothSplineResult(
        fitted=pd.Series(f[group], index=frame.index, name="fitted"),
        residuals=pd.Series(e, index=frame.index, name="residual"),
        df=edf,
        lam=value,
        spar=on_spar,
        gcv=score["gcv"],
        cv=score["cv"],
        sigma2=rss / (n - edf) if n - edf > 1e-8 * n else float("nan"),
        nobs=n,
        alpha=float(alpha),
        dependent=y,
        regressor=x,
        model_info={
            "x": xv,
            "n_distinct": int(ux.size),
            "nknots": k,
            "selection": how,
            "convention": convention,
            # the penalty on f''(x)^2 in the units of x
            "penalty": value * spline.range**3,
            "weights": weights,
            "rss": rss,
        },
        spline=spline,
    )


def _check_choices(
    df: Any, lam: Any, spar: Any, criterion: str, convention: str, alpha: Any
) -> None:
    fn = "sp.smooth_spline"
    given = [k for k, v in (("df", df), ("lam", lam), ("spar", spar)) if v is not None]
    if len(given) > 1:
        raise MethodIncompatibility(
            f"{fn}: {given} all fix the amount of smoothing.",
            recovery_hint="Give one of them.",
        )
    for name, value in (("df", df), ("lam", lam), ("spar", spar)):
        bad = value is not None and (
            isinstance(value, (bool, str)) or not np.isfinite(float(value))
        )
        if bad or (name == "lam" and value is not None and float(value) < 0):
            raise MethodIncompatibility(
                f"{fn}: {name}={value!r} is not a valid number.",
                recovery_hint="lam is 0 or more; df lies above 2.",
            )
    if criterion not in ("gcv", "cv"):
        raise MethodIncompatibility(
            f"{fn}: criterion={criterion!r} is not available.",
            recovery_hint="Use 'gcv' or 'cv'.",
        )
    if convention not in ("exact", "r"):
        raise MethodIncompatibility(
            f"{fn}: convention={convention!r} is not available.",
            recovery_hint="Use 'exact', or 'r' to reproduce smooth.spline.",
        )
    if not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise MethodIncompatibility(
            f"{fn}: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% intervals.",
        )


def _distinct(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distinct values (to 1e-6 of the interquartile range) and the position
    of each observation among them."""
    q75, q25 = np.percentile(x, [75, 25])
    tol = 1e-6 * float(q75 - q25)
    if not tol > 0:
        ux, group = np.unique(x, return_inverse=True)
        return ux, np.asarray(group).reshape(-1)
    key = np.round((x - x.mean()) / tol)
    _, first, group = np.unique(key, return_index=True, return_inverse=True)
    return x[first], np.asarray(group).reshape(-1)


def _knot_count(nknots: Union[None, int, str], distinct: int) -> int:
    fn = "sp.smooth_spline"
    if nknots is None:
        k = default_knot_count(distinct)
    elif isinstance(nknots, str):
        if nknots != "all":
            raise MethodIncompatibility(
                f"{fn}: nknots={nknots!r} is not available.",
                recovery_hint="Use 'all', a whole number, or None for R's rule.",
            )
        k = distinct
    elif isinstance(nknots, bool) or int(nknots) != nknots:
        raise MethodIncompatibility(
            f"{fn}: nknots must be a whole number; got {nknots!r}.",
            recovery_hint="Use None for R's rule.",
        )
    else:
        k = int(nknots)
    if not 2 <= k <= min(distinct, _MAX_KNOTS):
        raise MethodIncompatibility(
            f"{fn}: {k} knots; between 2 and {min(distinct, _MAX_KNOTS)} are "
            f"possible with {distinct} distinct values.",
            recovery_hint="The default number is enough for any smooth curve.",
        )
    return k


def _solve_df(spline: PenalisedSpline, df: float, low: float, high: float) -> float:
    from scipy.optimize import brentq

    fn = "sp.smooth_spline"
    # beyond the range searched by the criteria, so that any df is reachable
    low = low - 10.0
    while spline.df(float(np.exp(high))) > min(df, 2.01) and high < 100.0:
        high += 1.0
    most, least = spline.df(float(np.exp(low))), spline.df(float(np.exp(high)))
    if not least < df < most:
        raise MethodIncompatibility(
            f"{fn}: df={df:g} is not attainable; it must lie between 2 (a straight "
            f"line) and {most:.4g} with these knots.",
            recovery_hint="For a straight line use sp.regress.",
        )
    root = brentq(
        lambda t: spline.df(float(np.exp(t))) - df, low, high, xtol=1e-13, rtol=1e-14
    )
    return float(np.exp(root))


def _minimise(f: Callable[[float], float], low: float, high: float, name: str) -> float:
    """Global minimum over a grid refined at its three lowest local minima."""
    from scipy.optimize import minimize_scalar

    grid = np.linspace(low, high, 91)
    v = np.array([f(t) for t in grid])
    v = np.where(np.isfinite(v), v, np.inf)
    padded = np.concatenate([[np.inf], v, [np.inf]])
    local = np.flatnonzero((v <= padded[:-2]) & (v <= padded[2:]) & np.isfinite(v))
    if local.size == 0:
        raise DataInsufficient(
            f"sp.smooth_spline: the {name} criterion is not finite at any smoothing "
            "parameter.",
            recovery_hint="Give df= or lam=.",
        )
    best_t, best_v = float(grid[local[0]]), float(v[local[0]])
    for i in local[np.argsort(v[local])][:3]:
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        res = minimize_scalar(
            f, bounds=(a, b), method="bounded", options={"xatol": 1e-9}
        )
        for t, value in ((float(res.x), float(res.fun)), (float(grid[i]), float(v[i]))):
            if value < best_v:
                best_t, best_v = t, value
    if best_t <= low + 1e-6 or best_t >= high - 1e-6:
        warnings.warn(
            f"sp.smooth_spline: the {name} criterion is smallest at the end of the "
            "range searched"
            + (
                " (close to interpolation)."
                if best_t <= low + 1e-6
                else " (close to a straight line)."
            ),
            ConvergenceWarning,
            stacklevel=3,
        )
    return float(np.exp(best_t))
