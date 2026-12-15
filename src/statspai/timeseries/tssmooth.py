"""Stata-style smoothers and simple forecasters: ``sp.tssmooth``.

The counterpart of Stata's ``tssmooth``: moving averages, Tukey's nonlinear
smoothers, single and double exponential smoothing, and nonseasonal and
seasonal Holt-Winters, with Stata's rules for the initial values and, when
the smoothing parameters are not given, the parameters that minimise the
in-sample sum of squared one-step forecast errors.

This is not :func:`statspai.ets`: ETS is a state-space model whose initial
states are estimated by maximum likelihood together with the parameters;
here the initial values are fixed by a rule before the parameters are
chosen, which is what Stata (and Holt-Winters in many textbooks) does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _tssmooth_core as core
from ._forecast_common import check_period, future_index, read_series

__all__ = ["tssmooth", "TSSmoothResult"]

_METHODS = ("ma", "nl", "exponential", "dexponential", "hwinters", "shwinters")


@dataclass
class TSSmoothResult(ResultProtocolMixin):
    """Outcome of :func:`tssmooth`.

    Attributes
    ----------
    method : str
        The smoother.
    smoothed : pandas.Series
        What Stata stores in the new variable. ``exponential``,
        ``hwinters`` and ``shwinters``: the one-step forecast of each
        observation; ``dexponential``: the doubly smoothed series ``S2[t]``,
        or, when ``forecast > 0``, the one-step forecasts (Stata switches
        the same way); ``ma`` and ``nl``: the smoothed value. The
        ``forecast`` periods after the sample follow.
    params : dict
        Smoothing parameters used (``alpha``, ``beta``, ``gamma``), given or
        chosen.
    estimated : bool
        Whether the parameters were chosen by least squares.
    rss, rmse : float or None
        The sum of squared differences between the series and
        ``smoothed`` in the sample, and ``sqrt(rss / n)`` (``None`` for
        ``ma`` and ``nl``). That is the sum of squared one-step forecast
        errors except for ``dexponential`` without ``forecast``, where it
        measures the smoothed series. ``rss`` is summed in double
        precision, which is Stata's ``r(prss)`` (see :attr:`prss`). Stata's
        ``r(rss)`` rounds each squared error to single (float) precision
        before summing (as ``generate float e2 = (y - s)^2`` would), so it
        differs from ``rss`` in about the ninth significant digit;
        ``detail['rss_float']`` reproduces it. ``rmse`` is
        ``sqrt(rss / n)``; Stata's ``r(rmse)`` uses its ``r(rss)``.
    initial : dict
        Starting values: ``s1_0`` (and ``s2_0``) as Stata reports them,
        and for ``shwinters`` the seasonal terms ``seasonal_0``.
    final : dict
        State at the end of the sample: ``level`` (Stata ``r(constant)``),
        ``slope`` (``r(linear)``), ``seasonal`` for ``shwinters``.
    n_obs : int
        Observations smoothed.
    n_pre : int or None
        Observations (years for ``shwinters``) used for the starting
        values (Stata ``r(N_pre)``).
    detail : dict
        For the recursive methods ``one_step`` (the in-sample one-step
        forecasts), ``sse_one_step`` (their sum of squared errors, the
        criterion the least-squares parameters minimise) and
        ``rss_float`` (Stata's ``r(rss)``: the squared differences behind
        ``rss`` rounded to float precision, then summed).

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> y = pd.Series([1.0, 3, 2, 5, 4, 6, 8, 7, 9, 10])
    >>> res = sp.tssmooth(y, method="ma", window=(1, 1, 1))
    >>> res.method
    'ma'
    """

    method: str
    smoothed: pd.Series
    params: Dict[str, float]
    estimated: bool
    rss: Optional[float]
    rmse: Optional[float]
    initial: Dict[str, Any]
    final: Dict[str, Any]
    n_obs: int
    n_pre: Optional[int]
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def prss(self) -> Optional[float]:
        """Stata's ``r(prss)``, the penalised sum of squared errors.

        Stata reports it for ``hwinters`` and ``shwinters`` when it
        chooses the parameters, and penalises parameters outside
        ``[0, 1]`` in the criterion. StatsPAI searches inside ``[0, 1]``
        with no penalty, so the value equals :attr:`rss` at the chosen
        parameters. ``None`` for the other methods and when the
        parameters are given, as in Stata.
        """
        if self.estimated and self.method in ("hwinters", "shwinters"):
            return self.rss
        return None

    def summary(self) -> str:
        lines = [f"tssmooth {self.method}", "=" * (9 + len(self.method))]
        lines.append(f"Observations        : {self.n_obs}")
        for k, v in self.params.items():
            lines.append(
                f"{k:<20}: {v:.6g}" + (" (least squares)" if self.estimated else "")
            )
        for k, v in self.initial.items():
            if np.ndim(v) == 0:
                lines.append(f"initial {k:<12}: {float(v):.6g}")
        if self.rss is not None:
            lines.append(f"Sum of squared errors: {self.rss:.6g}")
            lines.append(f"Root mean squared error: {self.rmse:.6g}")
        for k in ("level", "slope"):
            if k in self.final:
                lines.append(f"final {k:<14}: {float(self.final[k]):.6g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"TSSmoothResult(method={self.method!r}, n_obs={self.n_obs})"


def _unit(name: str, value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    if not 0.0 <= v <= 1.0:
        raise MethodIncompatibility(
            f"tssmooth: {name} must be in [0, 1], got {value!r}.",
            recovery_hint=f"Pass {name}= between 0 and 1, or leave it out to "
            "choose it by least squares.",
        )
    return v


def _pair(name: str, value: Any) -> Tuple[float, float]:
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"tssmooth: {name} must be a pair of numbers, got {value!r}.",
            recovery_hint=f"{name}=(first, second)",
        ) from exc
    return a, b


def _parse_nl(smoother: Any) -> Tuple[List[str], bool]:
    """Steps of a compound smoother, and whether ``,twice`` was asked for."""
    if not isinstance(smoother, str) or not smoother.strip():
        raise MethodIncompatibility(
            "tssmooth: method='nl' needs smoother=, e.g. '4253eh' or '3rssh'.",
            recovery_hint="sp.tssmooth(df, 'y', method='nl', smoother='4253eh')",
        )
    text, _, suffix = smoother.lower().replace(" ", "").partition(",")
    if suffix not in ("", "twice") or (suffix == "" and "," in smoother):
        raise MethodIncompatibility(
            f"tssmooth: smoother {smoother!r}: only ',twice' may follow the comma.",
            recovery_hint="e.g. '4253eh,twice'",
        )
    steps = list(text)
    bad = [c for c in steps if not re.fullmatch(r"[1-9rseh]", c)]
    if bad or not steps:
        raise MethodIncompatibility(
            f"tssmooth: smoother {smoother!r} uses {sorted(set(bad))}; "
            "supported are running-median spans 1-9, 'r' (repeat the preceding "
            "median or splitting until nothing changes), 's' (splitting), 'h' "
            "(hanning) and 'e' (end-point rule), with ',twice' at the end.",
            recovery_hint="e.g. '3rh', '4253eh', '3rssh,twice'",
        )
    for i, c in enumerate(steps):
        prev = steps[i - 1] if i else ""
        if c == "r" and not (prev == "s" or (prev.isdigit() and int(prev) % 2)):
            raise MethodIncompatibility(
                f"tssmooth: in smoother {smoother!r}, 'r' must follow a "
                "running median of odd span or 's'.",
                recovery_hint="A repeated even-span median need not settle down; "
                "use e.g. '3r' or '43r2'.",
            )
        if c == "s":
            j = i - 1
            while j >= 0 and steps[j] in ("s", "r"):
                j -= 1
            if j < 0 or steps[j] != "3":
                raise MethodIncompatibility(
                    f"tssmooth: in smoother {smoother!r}, 's' must follow '3', "
                    "'3r' or another 's'.",
                    recovery_hint="Splitting repairs the two-point flats that "
                    "medians of three leave, e.g. '3rssh'.",
                )
    if sum(c.isdigit() and int(c) % 2 == 0 for c in steps) % 2:
        raise MethodIncompatibility(
            f"tssmooth: smoother {smoother!r} has an odd number of even spans.",
            recovery_hint="An even-span median sits half-way between "
            "observations; a second one puts the series back on them, as in "
            "'42' or '4253eh'.",
        )
    return steps, bool(suffix)


def _ma_weights(window: Any, weights: Any, center: Any) -> Tuple[np.ndarray, int]:
    if (window is None) == (weights is None):
        raise MethodIncompatibility(
            "tssmooth: method='ma' needs exactly one of window= or weights=.",
            recovery_hint="window=(2, 1, 2) (Stata window(2 1 2)) or "
            "weights=[1, 2, 3, 2, 1], center=2 (Stata weights(1 2 <3> 2 1)).",
        )
    if window is not None:
        parts = [window] if np.ndim(window) == 0 else list(window)
        if not 1 <= len(parts) <= 3:
            raise MethodIncompatibility(
                f"tssmooth: window must have one to three entries, got {window!r}.",
                recovery_hint="window=(lags, current, leads)",
            )
        parts = [int(p) for p in parts] + [0] * (3 - len(parts))
        lags, cur, leads = parts
        if lags < 0 or leads < 0 or cur not in (0, 1):
            raise MethodIncompatibility(
                f"tssmooth: window={window!r}: lags and leads must be "
                "non-negative and the current term 0 or 1.",
                recovery_hint="window=(2, 1, 2)",
            )
        w = np.array([1.0] * lags + [float(cur)] + [1.0] * leads)
        return w, lags
    w = np.asarray(weights, dtype=float).ravel()
    if center is None or not 0 <= int(center) < w.size:
        raise MethodIncompatibility(
            "tssmooth: weights= needs center=, the position of the current "
            "term in the list.",
            recovery_hint="weights=[1, 2, 3, 2, 1], center=2",
        )
    if np.any(w < 0) or not np.any(w > 0):
        raise MethodIncompatibility(
            "tssmooth: the weights must be non-negative and not all zero.",
            recovery_hint="Check weights=.",
        )
    return w, int(center)


def tssmooth(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Any],
    y: Optional[str] = None,
    method: str = "exponential",
    *,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    s0: Any = None,
    samp0: Optional[int] = None,
    forecast: int = 0,
    period: Optional[int] = None,
    seasonal: str = "multiplicative",
    window: Any = None,
    weights: Optional[Sequence[float]] = None,
    center: Optional[int] = None,
    smoother: Optional[str] = None,
    seasonal0: Optional[Sequence[float]] = None,
    altstarts: bool = False,
    normalize: bool = False,
) -> TSSmoothResult:
    """Smooth or forecast one series the way Stata's ``tssmooth`` does.

    Parameters
    ----------
    data : pandas.DataFrame, pandas.Series or array
        The series in time order (its index is kept). Leading and trailing
        missing values are trimmed; a gap inside the series is an error.
    y : str, optional
        Column when ``data`` is a DataFrame.
    method : {"exponential", "dexponential", "hwinters", "shwinters", "ma", "nl"}
        ``"exponential"``: ``S[t] = a x[t] + (1 - a) S[t-1]``.
        ``"dexponential"``: the same filter applied twice (Brown's double
        exponential smoothing). ``"hwinters"``: Holt's linear trend method
        (level and slope). ``"shwinters"``: Holt-Winters with a seasonal
        component of ``period`` seasons. ``"ma"``: a weighted moving
        average. ``"nl"``: Tukey's running-median smoothers.
    alpha, beta, gamma : float in [0, 1], optional
        Smoothing parameters (Stata ``parms()``): ``alpha`` for every
        recursive method, ``beta`` (trend) for ``hwinters`` and
        ``shwinters``, ``gamma`` (season) for ``shwinters``. Leave them all
        out to choose them by minimising the in-sample sum of squared
        one-step forecast errors; give all or none.
    s0 : float or pair, optional
        Starting values (Stata ``s0()``): ``S[0]`` for ``exponential``;
        ``(S1[0], S2[0])`` for ``dexponential``; ``(a[0], b[0])``, level
        and slope, for ``hwinters`` and ``shwinters``. For ``shwinters`` the
        seasonal starting values are still estimated from the first half of
        the sample (the multiplicative ones with the slope given here), unless
        ``seasonal0`` gives them too. Not together with ``samp0``.
    samp0 : int, optional
        Observations used for the starting values (Stata ``samp0()``),
        default half the sample (``n // 2``). For ``shwinters`` it counts
        years of ``period`` observations, default half the number of years
        (incomplete years counted, rounded down). Stata's ``shwinters,
        samp0()`` counts years too.
    forecast : int, default 0
        Periods to forecast after the sample (Stata ``forecast()``).
    period : int, optional
        Seasons per year, required for ``shwinters``.
    seasonal : {"multiplicative", "additive"}, default "multiplicative"
        ``shwinters`` only (Stata's default is multiplicative; ``additive``
        is its ``additive`` option).
    window : int or tuple, optional
        ``ma``: ``(lags, current, leads)`` as Stata's ``window(#l #c #f)``;
        ``current`` is 0 or 1, missing entries are 0.
    weights : sequence of float, optional
        ``ma``: the weights of Stata's ``weights()``, with ``center`` the
        position of the current term (``weights(1 2 <3> 2 1)`` is
        ``weights=[1, 2, 3, 2, 1], center=2``).
    center : int, optional
        See ``weights``.
    smoother : str, optional
        ``nl``: the smoother, applied left to right, in Stata's (and
        Tukey's) notation. Digits 1-9 are running medians of that span; even
        spans give values half-way between the observations and must come in
        pairs, which need not be adjacent (``"42"``, ``"4253eh"``). ``r``
        repeats the preceding odd-span median, or splitting, until nothing
        changes. ``s`` splits two-point flat tops and valleys, after ``3``,
        ``3r`` or ``s`` (``"3rssh"``). ``h`` is hanning ``(1, 2, 1) / 4`` and
        ``e`` Tukey's end-point rule. ``",twice"`` at the end smooths the rough
        with the same smoother and adds the result back (``"4253eh,twice"``).
    seasonal0 : sequence of float, optional
        ``shwinters``: the ``period`` seasonal starting values (Stata
        ``sn0_0()``), factors or additive terms, the first for the season of
        the first observation. Level and slope still start from ``s0`` or
        the first years of the sample.
    altstarts : bool, default False
        ``shwinters``: Stata's alternative starting values: level and slope
        from the regression on time alone, seasonal terms from the season
        means relative to the overall mean.
    normalize : bool, default False
        ``shwinters``: report seasonal terms that average one
        (multiplicative) or zero (additive), with the level and slope adjusted
        so that every forecast is unchanged.

    Returns
    -------
    TSSmoothResult

    Raises
    ------
    MethodIncompatibility
        Unknown method or option, an option that does not apply to the
        method, a parameter outside [0, 1], a gap in the series, or a
        multiplicative seasonal model on a series that is not positive.
    DataInsufficient
        Too few observations for the starting values.

    Notes
    -----
    Initial values (Stata's rules): ``exponential`` starts from the mean of
    the first ``samp0`` observations; ``dexponential`` and ``hwinters``
    from the regression of the first ``samp0`` observations on time
    ``1, 2, ...`` (``dexponential`` converts intercept and slope into
    ``S1[0] = a - (1 - alpha) / alpha * b`` and ``S2[0] = a - 2 (1 -
    alpha) / alpha * b``, so they change with ``alpha``); ``shwinters``
    from the first ``samp0`` years as in Methods and formulas of
    ``[TS] tssmooth shwinters``, seasons counted from the first
    observation.

    Parameters chosen by least squares minimise the plain sum of squared
    one-step forecast errors over ``[0, 1]``. Stata minimises a penalised
    sum on the logit scale that differs only within about 1e-5 of the
    boundary, and its optimiser often stops early where the sum is flat
    (an ``alpha`` near 1, a ``beta`` near 0); there this function's sum
    of squares is never larger, but the parameters can differ in the third
    decimal. Give the parameters to reproduce a Stata run exactly.

    ``normalize=True`` equals Stata's ``normalize`` in the multiplicative
    model. In the additive model Stata 18 re-centres the seasonal terms once a
    year without moving the level into the forecast of the next observation, so
    its fitted value for the first season of every year and all its
    out-of-sample forecasts change with the option (they are off by that
    year's drift in the mean seasonal term); here the forecasts are the
    same with and without it.

    The nonlinear smoothers reproduce Stata's ``smooth`` and ``tssmooth nl``.
    Splitting compares neighbouring values for equality; on data that are not
    exactly representable Stata's extrapolation of a flat stretch can miss its
    level by a rounding error and leave a value unsplit (or split it again)
    where this function does not.

    R's ``HoltWinters`` gives different numbers for the same model
    because its starting values differ (its help page): ``x[1]`` for the
    level of simple exponential smoothing, ``x[2]`` and ``x[2] - x[1]``
    for level and trend, and a moving-average decomposition of the first
    ``start.periods = 2`` years for the seasonal model; its optimiser
    starts from ``(0.3, 0.1, 0.1)``. The recursions are the same: R's
    ``l.start`` and ``b.start`` are the state at observation 2, so
    ``HoltWinters(x, alpha, beta, gamma = FALSE, l.start = L, b.start =
    B)`` equals ``sp.tssmooth(x[2:], method="hwinters", alpha=alpha,
    beta=beta, s0=(L, B))``.

    References
    ----------
    hyndman2008forecasting

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> x = pd.Series([3.0, 4.0, 3.5, 5.0, 4.5, 6.0, 5.5, 7.0])
    >>> res = sp.tssmooth(x, method="exponential", alpha=0.5, forecast=2)
    >>> round(res.initial["s1_0"], 4)
    3.875
    >>> len(res.smoothed)
    10
    """
    key = str(method).lower()
    if key not in _METHODS:
        raise MethodIncompatibility(
            f"tssmooth: unknown method {method!r}.",
            recovery_hint="Use one of " + ", ".join(repr(m) for m in _METHODS) + ".",
        )
    if isinstance(data, pd.DataFrame):
        if y is None:
            raise MethodIncompatibility(
                "tssmooth: pass y=<column> when data is a DataFrame.",
                recovery_hint="sp.tssmooth(df, 'sales', method='hwinters')",
            )
        x, index, name = read_series(y, data, fn="tssmooth")
    else:
        x, index, name = read_series(data, None, fn="tssmooth")
    n = int(x.size)
    try:
        horizon = int(forecast)
    except (TypeError, ValueError):
        horizon = -1
    if horizon < 0 or horizon != forecast:
        raise MethodIncompatibility(
            f"tssmooth: forecast must be a non-negative integer, got {forecast!r}.",
            recovery_hint="forecast=0 (none) or the number of periods.",
        )

    _refuse_foreign(
        key,
        alpha,
        beta,
        gamma,
        s0,
        samp0,
        period,
        seasonal,
        window,
        weights,
        smoother,
        seasonal0,
        altstarts,
        normalize,
    )
    if key in ("ma", "nl") and horizon:
        raise MethodIncompatibility(
            f"tssmooth: method={key!r} smooths; it does not forecast.",
            recovery_hint="Drop forecast=.",
        )

    in_index = index if index is not None else pd.RangeIndex(n)
    full_index = (
        in_index.append(future_index(index, n, horizon)) if horizon else in_index
    )

    def wrap(values: np.ndarray) -> pd.Series:
        return pd.Series(values, index=full_index, name=f"{name}_{key}")

    if key == "ma":
        w, c = _ma_weights(window, weights, center)
        sm = core.moving_average(x, w, c)
        return TSSmoothResult(
            method=key,
            smoothed=wrap(sm),
            params={},
            estimated=False,
            rss=None,
            rmse=None,
            initial={},
            final={},
            n_obs=n,
            n_pre=None,
            detail={"weights": w.tolist(), "center": c},
        )
    if key == "nl":
        steps, twice = _parse_nl(smoother)
        if n < 3:
            raise DataInsufficient(
                f"tssmooth: {n} observations are too few for a nonlinear smoother.",
                recovery_hint="Use a longer series.",
            )
        smooth = core.nonlinear(x, steps)
        if twice:
            smooth = smooth + core.nonlinear(x - smooth, steps)
        return TSSmoothResult(
            method=key,
            smoothed=wrap(smooth),
            params={},
            estimated=False,
            rss=None,
            rmse=None,
            initial={},
            final={},
            n_obs=n,
            n_pre=None,
            detail={"smoother": smoother},
        )

    names = {
        "exponential": ["alpha"],
        "dexponential": ["alpha"],
        "hwinters": ["alpha", "beta"],
        "shwinters": ["alpha", "beta", "gamma"],
    }[key]
    given = {"alpha": alpha, "beta": beta, "gamma": gamma}
    supplied = [k for k in names if given[k] is not None]
    if supplied and len(supplied) != len(names):
        raise MethodIncompatibility(
            f"tssmooth: method={key!r} takes {', '.join(names)}; give all of "
            f"them or none (got {', '.join(supplied)}).",
            recovery_hint="Leave them all out to choose them by least squares.",
        )
    fixed = [_unit(k, given[k]) for k in names] if supplied else None
    if key == "shwinters":
        return _shwinters(
            x,
            n,
            horizon,
            period,
            seasonal,
            samp0,
            fixed,
            wrap,
            s0,
            seasonal0,
            bool(altstarts),
            bool(normalize),
        )

    m = core.half_sample(n) if samp0 is None else _samp0(samp0, n, 2)
    if key == "exponential":
        if s0 is not None:
            start = float(s0)
        else:
            if m < 1:
                raise DataInsufficient(
                    "tssmooth: no observations for the starting value.",
                    recovery_hint="Use a longer series or pass s0=.",
                )
            start = float(x[:m].mean())

        def run(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
            return core.run_exponential(x, p[0], start, horizon)

        initial: Dict[str, Any] = {"s1_0": start}
    else:
        if s0 is not None:
            a0, b0 = _pair("s0", s0)
        else:
            if m < 2:
                raise DataInsufficient(
                    f"tssmooth: {m} observation(s) cannot fix a line for the "
                    "starting values.",
                    recovery_hint="Use a longer series, samp0 >= 2, or s0=.",
                )
            a0, b0 = core.line_on_time(x[:m])
        if key == "dexponential":
            from_line = s0 is None

            def run(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
                if not from_line:
                    return core.run_dexponential(x, p[0], a0, b0, horizon)
                if p[0] <= 0.0 or p[0] >= 1.0:
                    raise MethodIncompatibility(
                        "tssmooth: dexponential with starting values from the "
                        "regression on time needs 0 < alpha < 1.",
                        recovery_hint="Pass an alpha strictly inside (0, 1).",
                    )
                r = (1.0 - p[0]) / p[0]
                return core.run_dexponential(
                    x, p[0], a0 - r * b0, a0 - 2 * r * b0, horizon
                )

        else:

            def run(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
                return core.run_hwinters(x, p[0], p[1], a0, b0, horizon)

        initial = {"s1_0": a0, "s2_0": b0}
    return _finish(key, x, n, names, fixed, run, initial, m, wrap)


def _float_sum_of_squares(e: np.ndarray) -> float:
    """Stata's ``r(rss)``: each squared error stored as a float, summed in
    double precision."""
    return float(np.sum((e * e).astype(np.float32).astype(np.float64)))


def _samp0(samp0: Any, limit: int, least: int) -> int:
    try:
        m = int(samp0)
    except (TypeError, ValueError):
        m = -1
    if m != samp0 or not least <= m <= limit:
        raise MethodIncompatibility(
            f"tssmooth: samp0 must be an integer between {least} and {limit}, "
            f"got {samp0!r}.",
            recovery_hint="Leave samp0 out for half the sample.",
        )
    return m


def _refuse_foreign(
    key: str,
    alpha: Any,
    beta: Any,
    gamma: Any,
    s0: Any,
    samp0: Any,
    period: Any,
    seasonal: str,
    window: Any,
    weights: Any,
    smoother: Any,
    seasonal0: Any,
    altstarts: Any,
    normalize: Any,
) -> None:
    """Refuse options that belong to another method instead of ignoring them."""
    allowed = {
        "ma": {"window", "weights"},
        "nl": {"smoother"},
        "exponential": {"alpha", "s0", "samp0"},
        "dexponential": {"alpha", "s0", "samp0"},
        "hwinters": {"alpha", "beta", "s0", "samp0"},
        "shwinters": {
            "alpha",
            "beta",
            "gamma",
            "s0",
            "samp0",
            "period",
            "seasonal",
            "seasonal0",
            "altstarts",
            "normalize",
        },
    }[key]
    passed = {
        "alpha": alpha is not None,
        "beta": beta is not None,
        "gamma": gamma is not None,
        "s0": s0 is not None,
        "samp0": samp0 is not None,
        "period": period is not None,
        "seasonal": seasonal != "multiplicative",
        "window": window is not None,
        "weights": weights is not None,
        "smoother": smoother is not None,
        "seasonal0": seasonal0 is not None,
        "altstarts": bool(altstarts),
        "normalize": bool(normalize),
    }
    foreign = sorted(k for k, v in passed.items() if v and k not in allowed)
    if foreign:
        raise MethodIncompatibility(
            f"tssmooth: {', '.join(foreign)} do(es) not apply to method={key!r}.",
            recovery_hint=f"method={key!r} takes {', '.join(sorted(allowed))}.",
        )


def _finish(
    key: str,
    x: np.ndarray,
    n: int,
    names: List[str],
    fixed: Optional[List[float]],
    run: Any,
    initial: Dict[str, Any],
    n_pre: Optional[int],
    wrap: Any,
) -> TSSmoothResult:
    def sse(p: np.ndarray) -> float:
        fc = run(p)[0]
        return float(np.sum((x - fc) ** 2))

    if fixed is None:
        lo = 1e-8 if key == "dexponential" else 0.0
        best, _ = core.minimise_sse(
            (lambda p: sse(np.clip(p, lo, 1.0 - lo))) if lo else sse, len(names)
        )
        params = np.clip(best, lo, 1.0 - lo) if lo else best
        estimated = True
    else:
        params, estimated = np.array(fixed), False
    fc, out, final = run(params)
    if "s1_0" in final:  # dexponential: the starting values depend on alpha
        initial = {"s1_0": float(final["s1_0"]), "s2_0": float(final["s2_0"])}
        if out.size > n:
            # Stata: with forecast() the new variable holds the forecasts
            # in the sample too, not the doubly smoothed series
            out[:n] = fc
    rss = float(np.sum((x - out[:n]) ** 2))
    one_step = pd.Series(fc, index=wrap(out).index[:n], name="one_step")
    return TSSmoothResult(
        method=key,
        smoothed=wrap(out),
        params={k: float(v) for k, v in zip(names, params)},
        estimated=estimated,
        rss=rss,
        rmse=float(np.sqrt(rss / n)),
        initial=initial,
        final={
            k: (float(v) if np.ndim(v) == 0 else v)
            for k, v in final.items()
            if k in ("level", "slope", "seasonal")
        },
        n_obs=n,
        n_pre=n_pre,
        detail={
            "one_step": one_step,
            "sse_one_step": float(np.sum((x - fc) ** 2)),
            "rss_float": _float_sum_of_squares(x - out[:n]),
        },
    )


def _shwinters(
    x: np.ndarray,
    n: int,
    horizon: int,
    period: Any,
    seasonal: str,
    samp0: Any,
    fixed: Optional[List[float]],
    wrap: Any,
    s0: Any,
    seasonal0: Any,
    altstarts: bool,
    normalize: bool,
) -> TSSmoothResult:
    if period is None:
        raise MethodIncompatibility(
            "tssmooth: method='shwinters' needs period=, the seasons per year.",
            recovery_hint="period=4 for quarterly data, 12 for monthly.",
        )
    L = check_period(period, fn="tssmooth")
    if L < 2:
        raise MethodIncompatibility(
            "tssmooth: shwinters needs period >= 2.",
            recovery_hint="Use method='hwinters' for a series without seasons.",
        )
    if seasonal not in ("multiplicative", "additive"):
        raise MethodIncompatibility(
            f"tssmooth: unknown seasonal {seasonal!r}.",
            recovery_hint="Use 'multiplicative' or 'additive'.",
        )
    mult = seasonal == "multiplicative"
    clashes = [
        (s0 is not None and samp0 is not None, "s0", "samp0"),
        (altstarts and s0 is not None, "altstarts", "s0"),
        (altstarts and seasonal0 is not None, "altstarts", "seasonal0"),
    ]
    for both, one, other in clashes:
        if both:
            raise MethodIncompatibility(
                f"tssmooth: {one}= and {other}= both set the starting values.",
                recovery_hint=f"Give {one}= or {other}=, not both.",
            )
    line = None if s0 is None else _pair("s0", s0)
    years_avail = n // L
    years = core.half_years(n, L) if samp0 is None else _samp0(samp0, years_avail, 2)
    given_starts = line is not None and seasonal0 is not None
    if not given_starts and (years < 2 or years > years_avail):
        raise DataInsufficient(
            f"tssmooth: {n} observations give {years} year(s) of {L} seasons "
            "for the starting values; at least two complete years are needed.",
            recovery_hint="Use a longer series or pass samp0=.",
            diagnostics={"n_obs": n, "period": L},
        )
    if mult and not np.all(x > 0):
        raise MethodIncompatibility(
            "tssmooth: the multiplicative seasonal model divides by the series "
            "and its seasonal factors; the series must be positive.",
            recovery_hint="Use seasonal='additive', or model a positive series.",
        )
    if altstarts:
        a0, b0, s_init = core.alternative_starts(x, L, years, mult)
    elif line is not None and seasonal0 is not None:
        a0, b0 = line
        s_init = np.empty(0)
    else:
        a0, b0, s_init = core.seasonal_starts(x, L, years, mult, line)
    if seasonal0 is not None:
        s_init = np.asarray(seasonal0, dtype=float).ravel()
        if s_init.size != L or not np.all(np.isfinite(s_init)):
            raise MethodIncompatibility(
                f"tssmooth: seasonal0 needs {L} finite numbers, one per season, "
                f"got {seasonal0!r}.",
                recovery_hint="The first is for the season of the first observation.",
            )
        if mult and np.any(s_init <= 0):
            raise MethodIncompatibility(
                "tssmooth: multiplicative seasonal factors must be positive.",
                recovery_hint="seasonal0 holds factors around 1; use "
                "seasonal='additive' for additive terms.",
            )

    def run(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        return core.run_shwinters(x, p[0], p[1], p[2], a0, b0, s_init, mult, horizon)

    res = _finish(
        "shwinters",
        x,
        n,
        ["alpha", "beta", "gamma"],
        fixed,
        run,
        {"s1_0": a0, "s2_0": b0, "seasonal_0": s_init.copy()},
        years,
        wrap,
    )
    if normalize:
        level, slope, terms = core.normalise_seasonal(
            res.final["level"], res.final["slope"], res.final["seasonal"], mult
        )
        res.final.update({"level": level, "slope": slope, "seasonal": terms})
    res.detail.update({"period": L, "seasonal": seasonal, "normalize": normalize})
    return res
