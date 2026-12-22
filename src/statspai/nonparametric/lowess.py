"""Lowess scatterplot smoothing, with Stata's and R's conventions.

Two different algorithms go by the name *lowess*:

- Stata's ``lowess`` fits, for each observation, a (tricube-weighted)
  line or mean on a *centred window of observations* in the order of
  ``x``: ``k = floor((N * bwidth - 0.5) / 2)`` neighbours on each side.
  It has no robustness iterations. With ``mean`` and ``noweight`` it is
  the centred k-nearest-neighbour running mean.
- R's ``lowess`` (Cleveland's LOWESS program) uses the ``floor(f * n)``
  nearest points by distance, robustness iterations with bisquare
  weights, and linear interpolation between points closer than
  ``delta``.

:func:`lowess` computes either one; ``convention`` picks which.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["lowess", "LowessResult"]

_CONVENTIONS = ("stata", "r")


class LowessResult(ResultProtocolMixin):
    """Outcome of :func:`lowess`.

    Attributes
    ----------
    fitted : pandas.Series
        Smoothed value of every row used, indexed like the input rows
        (rows with a missing ``y`` or ``x`` are not used and not listed).
    table : pandas.DataFrame
        Columns ``x``, ``y``, ``fitted`` in the order of ``x`` (ties in
        the order of the data).
    convention : {'stata', 'r'}
    bwidth : float
        Share of the sample in each local fit (Stata ``bwidth()``, R ``f``).
    n_obs : int
    options : dict
        The other options used.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": np.arange(10.0), "y": 2.0 * np.arange(10.0)})
    >>> res = sp.lowess(df, "y", "x")
    >>> bool(np.allclose(res.fitted, df["y"]))
    True
    """

    _citation_keys = ()

    def __init__(
        self,
        *,
        fitted: pd.Series,
        table: pd.DataFrame,
        convention: str,
        bwidth: float,
        options: Dict[str, Any],
        y_name: str,
        x_name: str,
        robustness: Optional[np.ndarray] = None,
        order: Optional[np.ndarray] = None,
    ) -> None:
        self.method = f"Lowess ({convention} convention)"
        self.fitted = fitted
        self.table = table
        self.convention = convention
        self.bwidth = bwidth
        self.n_obs = int(len(fitted))
        self.options = options
        self.y_name = y_name
        self.x_name = x_name
        # robustness weights of the last pass, in the order of ``table``
        self._robustness = robustness
        n = len(table)
        self._order = np.arange(n) if order is None else np.asarray(order)

    @accepts_frames
    def predict(
        self,
        newdata: Union[pd.DataFrame, pd.Series, np.ndarray, Sequence[float]],
        method: Optional[str] = None,
    ) -> pd.Series:
        """Smoothed value at other values of ``x``.

        Parameters
        ----------
        newdata : pandas.DataFrame, or array-like of float
            A frame with the column ``x``, or the values themselves.
        method : {'fit', 'interpolate'}, optional
            ``'fit'``: a local line at each point, on its nearest
            observations with the robustness weights of the last iteration
            (R convention only, and its default; statsmodels
            ``lowess(xvals=)``). ``'interpolate'``: straight lines between
            the smoothed values at the data, tied values averaged (the only
            choice for the Stata convention, whose windows are defined by
            the rank of an observation).

        Returns
        -------
        pandas.Series
            Missing where ``x`` is missing or outside the range of the data.
        """
        if isinstance(newdata, pd.DataFrame):
            if self.x_name not in newdata.columns:
                raise MethodIncompatibility(
                    f"sp.lowess: newdata has no column {self.x_name!r}.",
                    recovery_hint="Pass a frame with the smoothing variable or "
                    "an array of its values.",
                )
            values = pd.to_numeric(newdata[self.x_name], errors="coerce")
            at, index = values.to_numpy(dtype=float), newdata.index
        else:
            at = np.atleast_1d(np.asarray(newdata, dtype=float))
            if at.ndim != 1:
                raise MethodIncompatibility(
                    "sp.lowess: newdata must be one-dimensional.",
                    recovery_hint="Pass the values of x to evaluate at.",
                )
            index = (
                newdata.index
                if isinstance(newdata, pd.Series)
                else pd.RangeIndex(at.size)
            )
        how = method or ("fit" if self.convention == "r" else "interpolate")
        if how not in ("fit", "interpolate") or (
            how == "fit" and self.convention == "stata"
        ):
            raise MethodIncompatibility(
                f"sp.lowess: predict(method={method!r}) is not available with "
                f"convention={self.convention!r}.",
                recovery_hint="Use 'interpolate', or smooth with convention='r' "
                "for method='fit'.",
            )
        xs = self.table["x"].to_numpy()
        ys = self.table["y"].to_numpy()
        out = np.full(at.size, np.nan)
        inside = np.flatnonzero((at >= xs[0]) & (at <= xs[-1]))
        if how == "interpolate":
            knots = self.table.groupby("x", sort=True)["fitted"].mean()
            out[inside] = np.interp(
                at[inside], knots.index.to_numpy(dtype=float), knots.to_numpy()
            )
        else:
            n = xs.size
            ns = max(2, min(n, int(self.bwidth * n + 1e-7)))
            for i in inside:
                left = _nearest_window(xs, float(at[i]), ns)
                value, ok = _r_local(
                    xs,
                    ys,
                    float(at[i]),
                    left,
                    left + ns - 1,
                    self._robustness,
                    float(xs[-1] - xs[0]),
                )
                if ok:
                    out[i] = value
        return pd.Series(out, index=index, name="lowess")

    def residuals(self) -> pd.Series:
        """``y`` minus the smoothed value, indexed like ``fitted``."""
        resid = np.empty(len(self.table))
        resid[self._order] = (self.table["y"] - self.table["fitted"]).to_numpy()
        return pd.Series(resid, index=self.fitted.index)

    def summary(self) -> str:
        opts = ", ".join(f"{k}={v}" for k, v in self.options.items())
        return "\n".join(
            [
                f"{self.method}: {self.y_name} on {self.x_name}",
                f"Number of obs = {self.n_obs:,}    bandwidth = {self.bwidth:g}",
                f"Options: {opts}" if opts else "Options: none",
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "convention": self.convention,
            "bwidth": self.bwidth,
            "n_obs": self.n_obs,
            "options": dict(self.options),
            "fitted": self.fitted.tolist(),
        }

    def plot(self, ax: Any = None, scatter: bool = True) -> Any:
        """Scatter of the data with the smoothed curve."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        if scatter:
            ax.scatter(self.table["x"], self.table["y"], s=10, alpha=0.4, color="gray")
        ax.plot(self.table["x"], self.table["fitted"], lw=2)
        ax.set_xlabel(self.x_name)
        ax.set_ylabel(self.y_name)
        ax.set_title(f"Lowess smoother, bandwidth = {self.bwidth:g}")
        return ax

    def __repr__(self) -> str:
        return self.summary()


def _stata_smooth(
    xs: np.ndarray, ys: np.ndarray, bwidth: float, mean: bool, weight: bool
) -> Tuple[np.ndarray, int]:
    """Stata's ``lowess`` on data sorted by ``x``. Returns the smoothed
    values and the number of windows whose ``x`` values are all equal."""
    n = xs.size
    k = int(np.floor((n * bwidth - 0.5) / 2.0))
    out = np.empty(n)
    flat = 0
    for i in range(n):
        lo, hi = max(0, i - k), min(i + k, n - 1)
        xx, yy = xs[lo : hi + 1], ys[lo : hi + 1]
        span = 1.0001 * max(xs[hi] - xs[i], xs[i] - xs[lo])
        if span <= 0.0:
            # every x in the window equals x_i: the weights are 0/0 and the
            # slope is not identified; the fit at x_i is the window mean
            flat += 1
            out[i] = yy.mean()
            continue
        if weight:
            w = (1.0 - (np.abs(xx - xs[i]) / span) ** 3) ** 3
        else:
            w = np.ones_like(xx)
        sw = w.sum()
        ym = np.dot(w, yy) / sw
        if mean:
            out[i] = ym
            continue
        xm = np.dot(w, xx) / sw
        sxx = np.dot(w, (xx - xm) ** 2)
        slope = np.dot(w, (xx - xm) * (yy - ym)) / sxx
        out[i] = ym + slope * (xs[i] - xm)
    return out, flat


def _nearest_window(x: np.ndarray, at: float, size: int) -> int:
    """First index of the ``size`` consecutive sorted points nearest to
    ``at`` (the leftmost such window, as in LOWESS)."""
    left = 0
    while left + size < x.size and at - x[left] > x[left + size] - at:
        left += 1
    return left


def _r_local(
    x: np.ndarray,
    y: np.ndarray,
    at: float,
    nleft: int,
    nright: int,
    rw: Optional[np.ndarray],
    xrange: float,
) -> Tuple[float, bool]:
    """One local fit of Cleveland's LOWESS at ``x = at`` on the points
    from ``nleft`` on (sorted ``x``); ``(value, ok)``."""
    h = max(at - x[nleft], x[nright] - at)
    h9, h1 = 0.999 * h, 0.001 * h
    stop = int(np.searchsorted(x, at + h9, side="right"))
    stop = max(stop, nright + 1)
    stop = min(stop + 1, x.size)
    xx = x[nleft:stop]
    r = np.abs(xx - at)
    inside = r <= h9
    w = np.where(r <= h1, 1.0, (1.0 - (r / h) ** 3) ** 3) if h > 0 else np.ones_like(r)
    w = np.where(inside, w, 0.0)
    if rw is not None:
        w = w * rw[nleft:stop]
    total = w.sum()
    if total <= 0.0:
        return float("nan"), False
    w = w / total
    if h > 0.0:
        a = np.dot(w, xx)
        c = np.dot(w, (xx - a) ** 2)
        if np.sqrt(c) > 0.001 * xrange:
            b = (at - a) / c
            w = w * (b * (xx - a) + 1.0)
    return float(np.dot(w, y[nleft:stop])), True


def _r_smooth(
    x: np.ndarray, y: np.ndarray, f: float, nsteps: int, delta: float
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Cleveland's LOWESS (R's ``lowess``) on data sorted by ``x``: the
    smoothed values and the robustness weights they were computed with."""
    n = x.size
    if n < 2:
        return y.copy(), None
    ns = max(2, min(n, int(f * n + 1e-7)))
    xrange = float(x[-1] - x[0])
    fit = np.empty(n)
    rw: Optional[np.ndarray] = None
    for step in range(nsteps + 1):
        nleft, nright, last, i = 0, ns - 1, -1, 0
        while True:
            if nright < n - 1:
                if x[i] - x[nleft] > x[nright + 1] - x[i]:
                    nleft += 1
                    nright += 1
                    continue
            value, ok = _r_local(x, y, x[i], nleft, nright, rw, xrange)
            fit[i] = value if ok else y[i]
            if last < i - 1:
                denom = x[i] - x[last]
                alpha = (x[last + 1 : i] - x[last]) / denom
                fit[last + 1 : i] = alpha * fit[i] + (1.0 - alpha) * fit[last]
            last = i
            cut = x[last] + delta
            i = last + 1
            while i < n:
                if x[i] > cut:
                    break
                if x[i] == x[last]:
                    fit[i] = fit[last]
                    last = i
                i += 1
            i = max(last + 1, i - 1)
            if last >= n - 1:
                break
        if step == nsteps:
            break
        res = np.abs(y - fit)
        cmad = 6.0 * float(np.median(res))
        if cmad < 1e-7 * float(res.mean()):
            break
        rw = np.where(
            res <= 0.001 * cmad,
            1.0,
            np.where(res <= 0.999 * cmad, (1.0 - (res / cmad) ** 2) ** 2, 0.0),
        )
    return fit, rw


def lowess(
    data: pd.DataFrame,
    y: str,
    x: str,
    *,
    bwidth: Optional[float] = None,
    convention: str = "stata",
    mean: bool = False,
    noweight: bool = False,
    logit: bool = False,
    adjust: bool = False,
    iter: Optional[int] = None,
    delta: Optional[float] = None,
) -> LowessResult:
    """Lowess smoothing of ``y`` on ``x`` (Stata ``lowess`` / R ``lowess``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing ``y`` or ``x`` are dropped.
    y, x : str
        Outcome and smoothing variable.
    bwidth : float, optional
        Share of the sample in each local fit, in (0, 1]. Default 0.8
        (Stata) or 2/3 (R's ``f``).
    convention : {'stata', 'r'}, default 'stata'
        ``'stata'``: Stata's ``lowess`` (centred windows of observations,
        no robustness iterations). ``'r'``: R's ``lowess`` (nearest
        neighbours by distance, robustness iterations, ``delta``
        interpolation).
    mean : bool, default False
        Stata ``mean``: running-mean instead of running-line smoothing.
    noweight : bool, default False
        Stata ``noweight``: equal weights instead of tricube weights.
        With ``mean=True`` this is the centred k-nearest-neighbour running
        mean (``bwidth = (2k + 1) / N`` uses ``k`` neighbours a side).
    logit : bool, default False
        Stata ``logit``: return the logit of the smoothed values; values
        below 0.0001 or above 0.9999 are first set to ``1/N`` and
        ``1 - 1/N``.
    adjust : bool, default False
        Stata ``adjust``: rescale the smoothed values so that their mean
        equals the mean of ``y``.
    iter : int, optional
        R convention only: number of robustness iterations (R ``iter``,
        default 3).
    delta : float, optional
        R convention only: points within ``delta`` of the last fitted
        point are interpolated (R ``delta``, default 1% of the range of
        ``x``).

    Returns
    -------
    LowessResult
        ``fitted`` (indexed like the rows used), ``table`` (sorted by
        ``x``), ``predict()`` (the smoother at other values of ``x``),
        ``residuals()``, ``plot()``.

    Notes
    -----
    Stata convention: with the data in the order of ``x`` (ties in the
    order of the data), the fit for row ``i`` uses rows
    ``max(1, i - k)`` to ``min(i + k, N)``, ``k = floor((N bwidth -
    0.5) / 2)``, with tricube weights ``(1 - (|x_j - x_i| / D)^3)^3``,
    ``D = 1.0001 max(x_{i+} - x_i, x_i - x_{i-})``. When every ``x`` in a
    window equals ``x_i`` the weights are undefined; the fit there is the
    window mean (Stata's running-line smoother leaves such rows missing),
    and a warning gives their number. Rows tied in ``x`` can get
    different smoothed values, as in Stata.

    R convention: the published LOWESS algorithm of Cleveland, as run by
    R's ``lowess(x, y, f, iter, delta)``; the result is R's ``$y`` put
    back in the order of the rows.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 10, 200)})
    >>> df["y"] = np.sin(df["x"]) + rng.normal(0, 0.3, 200)
    >>> res = sp.lowess(df, "y", "x", bwidth=0.3)
    >>> res.n_obs
    200
    >>> knn = sp.lowess(df, "y", "x", bwidth=21 / 200, mean=True, noweight=True)
    >>> r = sp.lowess(df, "y", "x", convention="r")
    >>> r.bwidth == 2 / 3
    True
    >>> r.predict([2.0, 5.0, 8.0]).round(1).tolist()
    [0.4, -0.4, 0.4]
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.lowess: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    for role, name in (("y", y), ("x", x)):
        if not isinstance(name, str) or name not in data.columns:
            raise MethodIncompatibility(
                f"sp.lowess: {role}={name!r} is not a column of the data.",
                recovery_hint="Name one numeric column for y and one for x.",
            )
    if convention not in _CONVENTIONS:
        raise MethodIncompatibility(
            f"sp.lowess: unknown convention {convention!r}.",
            recovery_hint="Use convention='stata' or convention='r'.",
        )
    if convention == "r":
        stata_only = [
            k
            for k, v in (
                ("mean", mean),
                ("noweight", noweight),
                ("logit", logit),
                ("adjust", adjust),
            )
            if v
        ]
        if stata_only:
            raise MethodIncompatibility(
                f"sp.lowess: {stata_only} are options of Stata's lowess, "
                "not of R's lowess.",
                recovery_hint="Drop them or use convention='stata'.",
            )
    elif iter is not None or delta is not None:
        raise MethodIncompatibility(
            "sp.lowess: iter= and delta= belong to R's lowess; Stata's "
            "lowess has neither.",
            recovery_hint="Drop them or use convention='r'.",
        )
    if bwidth is None:
        bwidth = 0.8 if convention == "stata" else 2.0 / 3.0
    if isinstance(bwidth, bool) or not 0.0 < float(bwidth) <= 1.0:
        raise MethodIncompatibility(
            f"sp.lowess: bwidth={bwidth!r} must lie in (0, 1].",
            recovery_hint="Pass the share of the sample used in each local fit.",
        )
    bwidth = float(bwidth)

    frame = data[[y, x]].apply(pd.to_numeric, errors="coerce").dropna()
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise MethodIncompatibility(
            "sp.lowess: y or x holds infinite values.",
            recovery_hint="Set them to missing or drop those rows.",
        )
    if len(frame) < 2:
        raise DataInsufficient(
            f"sp.lowess: {len(frame)} complete rows; smoothing needs two.",
            recovery_hint="Check the missing values of y and x.",
        )
    order = np.argsort(values[:, 1], kind="mergesort")  # ties keep data order
    ys, xs = values[order, 0], values[order, 1]

    options: Dict[str, Any] = {}
    robustness: Optional[np.ndarray] = None
    if convention == "stata":
        smooth, flat = _stata_smooth(xs, ys, bwidth, mean, not noweight)
        if flat and not mean:
            warnings.warn(
                f"sp.lowess: in {flat} local fits every x equals the point's "
                "own x, so no line can be fitted; those fits are the window "
                "mean (Stata's lowess leaves them missing).",
                UserWarning,
                stacklevel=2,
            )
        if adjust:
            denom = smooth.mean()
            if denom == 0.0:
                raise MethodIncompatibility(
                    "sp.lowess: adjust needs smoothed values with a nonzero " "mean.",
                    recovery_hint="Drop adjust=True.",
                )
            smooth = smooth * ys.mean() / denom
        if logit:
            n = smooth.size
            p = np.where(
                smooth < 1e-4, 1.0 / n, np.where(smooth > 0.9999, 1.0 - 1.0 / n, smooth)
            )
            smooth = np.log(p / (1.0 - p))
        options = {
            k: True
            for k, v in (
                ("mean", mean),
                ("noweight", noweight),
                ("adjust", adjust),
                ("logit", logit),
            )
            if v
        }
    else:
        nsteps = 3 if iter is None else iter
        if isinstance(nsteps, bool) or int(nsteps) != nsteps or nsteps < 0:
            raise MethodIncompatibility(
                f"sp.lowess: iter={iter!r} must be a nonnegative whole number.",
                recovery_hint="R's default is iter=3.",
            )
        step = 0.01 * (xs[-1] - xs[0]) if delta is None else float(delta)
        if step < 0:
            raise MethodIncompatibility(
                f"sp.lowess: delta={delta!r} must be nonnegative.",
                recovery_hint="R's default is 1% of the range of x.",
            )
        smooth, robustness = _r_smooth(xs, ys, bwidth, int(nsteps), step)
        options = {"iter": int(nsteps), "delta": step}

    index = frame.index[order]
    table = pd.DataFrame({"x": xs, "y": ys, "fitted": smooth}, index=index)
    in_order = np.empty(len(order))  # by position: labels may repeat
    in_order[order] = smooth
    fitted = pd.Series(in_order, index=frame.index, name="lowess")
    return LowessResult(
        fitted=fitted,
        table=table,
        convention=convention,
        bwidth=bwidth,
        options=options,
        y_name=y,
        x_name=x,
        robustness=robustness,
        order=order,
    )
