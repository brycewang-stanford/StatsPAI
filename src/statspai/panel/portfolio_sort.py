"""
Portfolio sorts.

Every period the units are sorted on a characteristic and split at
breakpoints of its cross-section; the average return of each portfolio is a
time series, and the question is whether the series of the top portfolio
minus that of the bottom one has a mean different from zero. It is the
nonparametric companion of the Fama-MacBeth regression
(:func:`statspai.fama_macbeth`) in empirical asset pricing
[@fama1992cross].

``sp.assign_portfolios`` forms the groups. ``sp.portfolio_sort`` forms them,
averages the returns and tests the means, one-way or two-way.

Conventions, each of which moves the numbers:

* *Ties.* A value equal to a breakpoint goes to the portfolio below it
  (``ties='lower'``), as Stata ``xtile`` and R ``cut``. R ``tidyfinance``
  puts it above (``ties='upper'``) and [@bali2016empirical] in both
  (``ties='both'``).
* *Quantiles.* ``method='linear'`` is R's default (type 7); ``'stata'`` is
  ``_pctile``, the definition behind ``xtile``.
* *Breakpoint sample.* All units by default; ``breakpoint_sample`` limits it,
  for instance to NYSE stocks, while every unit is still assigned.
* *Missing returns* never change the breakpoints. The portfolio is formed
  before the return is known, so a unit whose return is missing counts in
  the breakpoints and is left out of the average only.

Reference implementations: R ``tidyfinance``, Stata ``portfolio``
[@zhu2022portfolio] and ``xtile``; standard errors as Stata ``newey`` and
R ``sandwich::NeweyWest``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import returns_input_frame
from .._input_validation import check_columns, require_finite
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..exceptions import warn as _warn
from ._portfolio_core import (
    check_rules,
    expand,
    label_range,
    period_codes,
    row_mask,
    split_points,
)
from ._portfolio_result import AVERAGE, SPREAD, PortfolioSortResult

RowSpec = Union[str, pd.Series, np.ndarray, Sequence[bool], None]


def _assign_columns(arguments: Dict[str, Any]) -> Optional[List[str]]:
    """Columns one ``assign_portfolios`` call reads (None: cannot tell)."""
    if isinstance(arguments.get("breakpoint_sample"), str):
        return None
    if arguments.get("ties") == "both":  # the rows change, not a column
        return None
    within = arguments.get("within")
    keys = [] if within is None else [within] if isinstance(within, str) else [*within]
    time = arguments.get("time")
    return [arguments["var"], *([] if time is None else [time]), *keys]


def _numeric(data: pd.DataFrame, column: str, *, function: str) -> np.ndarray:
    values = data[column]
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        numbers = pd.to_numeric(values, errors="coerce")
        if pd.api.types.is_bool_dtype(values) or numbers.notna().sum() < (
            values.notna().sum()
        ):
            raise MethodIncompatibility(
                f"{function}: column {column!r} is not numeric.",
                recovery_hint="Convert it to numbers first.",
                diagnostics={"column": column, "dtype": str(values.dtype)},
            )
        values = numbers
    return np.asarray(values.to_numpy(dtype=float, na_value=np.nan))


def _warn_empty(
    cuts: np.ndarray, labels: np.ndarray, groups: np.ndarray, *, what: str
) -> int:
    """Warn about groups without breakpoints or with an empty portfolio."""
    n_groups, k = cuts.shape
    present = np.zeros(n_groups, dtype=bool)
    present[np.unique(groups[groups >= 0])] = True
    no_base = int((present & np.isnan(cuts[:, 0])).sum())
    if no_base:
        _warn(
            AssumptionWarning,
            f"{what}: {no_base} cross-section(s) have no unit in the "
            "breakpoint sample; their units are not assigned.",
            stacklevel=4,
            recovery_hint="Check breakpoint_sample= in those periods.",
            diagnostics={"n_cross_sections": no_base},
        )
    filled = np.zeros((n_groups, k + 1), dtype=bool)
    used = labels > 0
    filled[groups[used], labels[used] - 1] = True
    short = int((~np.isnan(cuts[:, 0]) & ~filled.all(axis=1)).sum())
    if short:
        _warn(
            AssumptionWarning,
            f"{what}: {short} of {int((~np.isnan(cuts[:, 0])).sum())} "
            "cross-section(s) have an empty portfolio, because units are few "
            "or many share one value and breakpoints coincide.",
            stacklevel=4,
            recovery_hint="Use fewer portfolios, cuts= at percentiles where "
            "the sort variable does not bunch, or ties='both', which puts a "
            "value on a breakpoint in every portfolio it touches.",
            diagnostics={"n_cross_sections": short},
        )
    return short


@returns_input_frame(needs=_assign_columns)
def assign_portfolios(
    data: pd.DataFrame,
    var: str,
    *,
    time: Optional[str],
    n: Optional[int] = None,
    cuts: Optional[Sequence[float]] = None,
    breakpoint_sample: RowSpec = None,
    within: Union[str, Sequence[str], None] = None,
    method: str = "linear",
    ties: Literal["lower", "upper", "both"] = "lower",
    name: str = "portfolio",
) -> pd.DataFrame:
    """Sort units into portfolios at breakpoints of each cross-section.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel, one row per unit and period.
    var : str
        The characteristic to sort on. Rows where it is missing are not
        assigned.
    time : str or None
        The period column; breakpoints are computed separately in each
        period. ``None`` treats ``data`` as one cross-section.
    n : int, optional
        Number of equal-sized portfolios. Default 10.
    cuts : sequence of float, optional
        Percentiles of the breakpoints instead of ``n``: ``(30, 70)`` makes a
        30/40/30 split.
    breakpoint_sample : str, boolean Series or array, optional
        Rows the breakpoints are computed from: a
        :meth:`pandas.DataFrame.query` string such as ``"exchcd == 1"``
        (NYSE breakpoints), the name of a boolean column, or a mask. All
        rows are assigned either way.
    within : str or list of str, optional
        Compute the breakpoints within the groups of these columns too, for
        a dependent (conditional) sort.
    method : str, default 'linear'
        Quantile definition. ``'linear'`` is R's type 7. ``'stata'`` (or
        ``'sas'``) is the type 2 behind Stata's ``xtile``. Any other name is
        passed to :func:`numpy.percentile`.
    ties : {'lower', 'upper', 'both'}, default 'lower'
        Portfolio of a value equal to a breakpoint: the one below it, as
        Stata ``xtile`` and R ``cut``, the one above, as R ``tidyfinance``,
        or both, the rule of [@bali2016empirical]. With ``'both'`` the row
        is repeated, once per portfolio it belongs to.
    name : str, default 'portfolio'
        Name of the new column.

    Returns
    -------
    pd.DataFrame
        ``data`` with the column ``name``: 1 for the lowest values, missing
        where a row is not assigned. A polars frame comes back as one. There
        is one row per input row, except with ``ties='both'``.

    Notes
    -----
    Breakpoint positions are computed in exact arithmetic, so a breakpoint
    that falls on an observation equals it and ``ties`` decides. An
    implementation in floating point can miss it by one unit in the last
    place, which moves that unit to the neighbouring portfolio.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"month": [1] * 6, "size": [5, 1, 3, 2, 6, 4]})
    >>> sp.assign_portfolios(df, "size", time="month", n=3)["portfolio"].tolist()
    [3, 1, 2, 1, 3, 2]
    >>> nyse = [True, True, True, True, False, False]
    >>> sp.assign_portfolios(df, "size", time="month", n=2,
    ...                      breakpoint_sample=nyse)["portfolio"].tolist()
    [2, 1, 2, 1, 2, 2]

    References
    ----------
    bali2016empirical, fama1992cross
    """
    function = "assign_portfolios"
    probs = split_points(n, cuts, default=10, function=function)
    check_rules(method, ties, function=function)
    keys = [] if within is None else [within] if isinstance(within, str) else [*within]
    check_columns(data, {"var": var, "time": time, "within": keys}, function=function)
    if name in data.columns:
        raise MethodIncompatibility(
            f"{function}: data already has a column {name!r}.",
            recovery_hint="Choose another name= or drop the column first.",
        )
    require_finite(data, [var], function=function)
    values = _numeric(data, var, function=function)
    by = [*([] if time is None else [time]), *keys]
    if by:
        grouped = data.groupby(by, dropna=True, sort=True, observed=True)
        groups = grouped.ngroup().fillna(-1).to_numpy().astype(np.int64)
        groups = np.where(data[by].isna().any(axis=1).to_numpy(), -1, groups)
    else:
        groups = np.zeros(len(data), dtype=np.int64)
    groups = np.where(np.isnan(values), -1, groups)
    base = row_mask(
        breakpoint_sample, data, function=function, name="breakpoint_sample"
    )
    size = int(groups.max()) + 1 if len(groups) else 0
    if size == 0:
        raise DataInsufficient(
            f"{function}: no row has both {var!r} and a period.",
            recovery_hint="Check var= and time= for missing values.",
        )
    first, last, points = label_range(values, groups, size, base, probs, method, ties)
    rows, labels = expand(first, last)
    _warn_empty(points, labels, groups[rows], what=f"sp.{function}")
    out = data.copy() if ties != "both" else data.iloc[rows].copy()
    column = pd.array(labels, dtype="Int64")
    column[labels == 0] = pd.NA
    out[name] = column
    return out


def _mean_test(
    series: np.ndarray, factors: Optional[np.ndarray], lags: int, level: float
) -> Optional[Dict[str, Any]]:
    """Mean (or intercept on ``factors``) of a series, Newey-West errors.

    ``series`` is in time order. None when it is too short for the model.
    """
    from ..regression.ols import regress

    keep = ~np.isnan(series)
    if factors is not None:
        keep &= ~np.isnan(factors).any(axis=1)
    k = 1 + (0 if factors is None else factors.shape[1])
    if keep.sum() <= max(k, lags):
        return None
    frame = pd.DataFrame({"r": series[keep]})
    formula = "r ~ 1"
    if factors is not None:
        names = [f"f{j}" for j in range(factors.shape[1])]
        frame[names] = factors[keep]
        formula = "r ~ " + " + ".join(names)
    fit = regress(formula, data=frame, robust="hac", hac_lags=lags, hac_small=True)
    bounds = np.asarray(fit.conf_int(alpha=level), dtype=float)[0]
    return {
        "value": float(fit.params.iloc[0]),
        "se": float(fit.std_errors.iloc[0]),
        "tstat": float(fit.tvalues.iloc[0]),
        "pvalue": float(np.asarray(fit.pvalues).ravel()[0]),
        "bounds": (float(bounds[0]), float(bounds[1])),
        "slopes": fit.params.to_numpy(dtype=float)[1:],
    }


def _factor_frame(
    data: pd.DataFrame, factors: List[str], codes: np.ndarray, size: int
) -> np.ndarray:
    """One row of factor values per period; they must not vary within it."""
    out = np.full((size, len(factors)), np.nan)
    for j, name in enumerate(factors):
        values = _numeric(data, name, function="portfolio_sort")
        seen = pd.Series(values).groupby(codes)
        low, high = seen.min(), seen.max()
        varies = high - low > 1e-12 * np.maximum(low.abs(), high.abs())
        if varies[varies.index >= 0].any():
            raise MethodIncompatibility(
                f"portfolio_sort: factor {name!r} takes several values within "
                "a period.",
                recovery_hint="A factor is one number per period, such as the "
                "market excess return. Pass a unit-level column in by= or "
                "characteristics= instead.",
            )
        low = low[low.index >= 0]
        out[low.index.to_numpy(), j] = low.to_numpy()
    return out


def portfolio_sort(
    data: pd.DataFrame,
    ret: str,
    by: str,
    *,
    time: str,
    control: Optional[str] = None,
    control_sort: Literal["independent", "dependent"] = "independent",
    n: Optional[int] = None,
    control_n: Optional[int] = None,
    cuts: Optional[Sequence[float]] = None,
    control_cuts: Optional[Sequence[float]] = None,
    breakpoint_sample: RowSpec = None,
    method: str = "linear",
    ties: Literal["lower", "upper", "both"] = "lower",
    weights: Optional[str] = None,
    factors: Union[str, Sequence[str], None] = None,
    lags: Optional[int] = None,
    characteristics: Union[str, Sequence[str], None] = None,
    id: Optional[str] = None,
    alpha: float = 0.05,
) -> PortfolioSortResult:
    """Portfolio sort: returns by group and the high-minus-low spread.

    Each period the units are split into portfolios at breakpoints of
    ``by``, the returns are averaged within each portfolio, and the mean of
    every series, and of the top minus the bottom portfolio, is tested with
    Newey-West standard errors. With ``control`` the sort is two-way.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel, one row per unit and period.
    ret : str
        Return earned by the unit **after** ``by`` is known. No lag is
        taken: the row of June holds the characteristic at the end of June
        and the return of July (or the characteristic already lagged).
    by : str
        The characteristic of interest.
    time : str
        The period column.
    control : str, optional
        A second characteristic to hold fixed.
    control_sort : {'independent', 'dependent'}, default 'independent'
        With ``control``: ``'independent'`` computes the breakpoints of
        ``by`` over the whole period, ``'dependent'`` within each control
        group and period (a conditional sort).
    n, control_n : int, optional
        Number of portfolios of ``by`` (default 10, or 5 in a two-way sort)
        and of ``control`` (default 5).
    cuts, control_cuts : sequence of float, optional
        Percentiles of the breakpoints instead: ``(30, 70)``.
    breakpoint_sample : str, boolean Series or array, optional
        Rows the breakpoints are computed from, as in
        :func:`assign_portfolios`; ``"exchcd == 1"`` gives NYSE breakpoints.
    method, ties : str
        Quantile definition and tie rule, see :func:`assign_portfolios`.
    weights : str, optional
        Column with the weight of each unit, usually market value at
        formation, for value-weighted returns. Equal weights by default. A
        unit without a weight counts in the breakpoints but not in the
        average.
    factors : str or list of str, optional
        Columns with one value per period, such as the market excess return.
        Adds the intercept (alpha) and loadings of the time-series
        regression of each portfolio's return on them; ``ret`` should then
        be an excess return.
    lags : int, optional
        Newey-West lags. Default ``floor(4 (T / 100)^(2/9))`` for ``T``
        periods, the fixed rule of :func:`statspai.regress`; 0 ignores
        autocorrelation. Standard errors carry the ``T / (T - k)`` factor of
        Stata ``newey``.
    characteristics : str or list of str, optional
        Columns to average by portfolio.
    id : str, optional
        Unit column. When given, a unit that appears twice in a period is
        refused; a merge often creates such rows, and they count double.
    alpha : float, default 0.05
        Significance level of the confidence intervals.

    Returns
    -------
    PortfolioSortResult
        ``table`` holds the tests, ``returns`` the series, ``breakpoints``
        the breakpoints.

    Notes
    -----
    Units with a missing ``by`` (or ``control``) take no part. Units with a
    missing ``ret`` are sorted and then left out of the average, so the
    breakpoints do not depend on later survival; the number is in
    ``diagnostics['n_missing_return']``.

    In a two-way sort the ``'average'`` portfolio of a period is the equal
    average over the control groups that hold a unit. A period in which a
    portfolio is empty has no return for it, and its ``'high-low'`` return
    is missing when one of its ends is.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"month": np.repeat(np.arange(60), 100),
    ...                    "signal": rng.normal(size=6000),
    ...                    "size": rng.lognormal(size=6000)})
    >>> df["ret"] = 0.3 * df["signal"] + rng.normal(size=6000)
    >>> res = sp.portfolio_sort(df, "ret", "signal", time="month", n=5)
    >>> bool(res.estimate > 0 and res.pvalue < 0.01)
    True
    >>> two = sp.portfolio_sort(df, "ret", "signal", time="month",
    ...                         control="size", control_sort="dependent",
    ...                         weights="size")
    >>> two.grid("mean").shape
    (6, 6)

    References
    ----------
    bali2016empirical, fama1992cross, fama1993common, newey1987simple, zhu2022portfolio
    """
    function = "portfolio_sort"
    check_rules(method, ties, function=function)
    two_way = control is not None
    if control_sort not in ("independent", "dependent"):
        raise MethodIncompatibility(
            f"{function}: control_sort must be 'independent' or 'dependent', "
            f"got {control_sort!r}.",
            recovery_hint="'dependent' computes the breakpoints of by within "
            "each group of control=.",
        )
    dependent = control_sort == "dependent"
    if not two_way and (dependent or control_n is not None or control_cuts is not None):
        raise MethodIncompatibility(
            f"{function}: control_sort=, control_n= and control_cuts= need control=.",
            recovery_hint="Name the second sort variable in control=.",
        )
    probs = split_points(n, cuts, default=5 if two_way else 10, function=function)
    control_probs = split_points(
        control_n,
        control_cuts,
        default=5,
        function=function,
        names=("control_n", "control_cuts"),
    )
    if lags is not None and (isinstance(lags, bool) or int(lags) != lags or lags < 0):
        raise MethodIncompatibility(
            f"{function}: lags must be a non-negative integer, got {lags!r}.",
            recovery_hint="lags=0 ignores autocorrelation.",
        )
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"{function}: alpha must lie between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% confidence intervals.",
        )
    factor_names = _names(factors)
    traits = _names(characteristics)
    check_columns(
        data,
        {
            "ret": ret,
            "by": by,
            "time": time,
            "control": control,
            "weights": weights,
            "factors": factor_names,
            "characteristics": traits,
            "id": id,
        },
        function=function,
    )
    used = [ret, by, *factor_names, *traits]
    used += [c for c in (control, weights) if c is not None]
    require_finite(data, list(dict.fromkeys(used)), function=function)

    signal = _numeric(data, by, function=function)
    outcome = _numeric(data, ret, function=function)
    codes, periods = period_codes(data, time)
    sortable = (codes >= 0) & ~np.isnan(signal)
    second = None
    if control is not None:
        second = _numeric(data, control, function=function)
        sortable &= ~np.isnan(second)
    if not sortable.any():
        raise DataInsufficient(
            f"{function}: no row has a period and the sort variable(s).",
            recovery_hint="Check by=, control= and time= for missing values.",
        )
    if id is not None:
        twice = data.loc[sortable, [time, id]].duplicated().sum()
        if twice:
            raise DataInsufficient(
                f"{function}: {int(twice)} row(s) repeat a unit within a period.",
                recovery_hint="Keep one row per unit and period; a merge on a "
                "non-unique key is the usual cause.",
                diagnostics={"n_duplicates": int(twice)},
            )
    weight = np.ones(len(data))
    if weights is not None:
        weight = _numeric(data, weights, function=function)
        if (weight[sortable] < 0).any():
            raise DataInsufficient(
                f"{function}: weights={weights!r} has negative values.",
                recovery_hint="Market value is price times shares; some files "
                "store a bid-ask average as a negative price.",
            )
    base = row_mask(
        breakpoint_sample, data, function=function, name="breakpoint_sample"
    )
    size = len(periods)
    groups = np.where(sortable, codes, -1)

    # ``take`` maps a membership to its row; a row has several only with
    # ties='both'.
    take = np.arange(len(data))
    k, m = len(probs) + 1, 1
    control_labels = np.ones(len(data), dtype=np.int64)
    control_points = None
    if second is not None:
        m = len(control_probs) + 1
        first, last, control_points = label_range(
            second, groups, size, base, control_probs, method, ties
        )
        take, control_labels = expand(first, last)
        _warn_empty(
            control_points, control_labels, groups[take], what=f"{control} sort"
        )
        groups = np.where(first > 0, groups, -1)
    if dependent:
        groups = groups[take]
        groups = np.where(groups >= 0, groups * m + control_labels - 1, -1)
        first, last, points = label_range(
            signal[take], groups, size * m, base[take], probs, method, ties
        )
    else:
        first, last, points = label_range(
            signal, groups, size, base, probs, method, ties
        )
        groups, first, last = groups[take], first[take], last[take]
    again, labels = expand(first, last)
    groups, control_labels, take = groups[again], control_labels[again], take[again]
    empty = _warn_empty(points, labels, groups, what=f"{by} sort")

    # --- returns ---------------------------------------------------------
    market = None
    if factor_names:
        market = _factor_frame(data, factor_names, codes, size)
    codes, outcome, weight = codes[take], outcome[take], weight[take]
    placed = labels > 0
    has_return = placed & ~np.isnan(outcome)
    counted = has_return & ~np.isnan(weight)
    cell = (codes * m + control_labels - 1) * k + labels - 1
    n_cells = size * m * k
    total = np.bincount(cell[counted], weights=weight[counted], minlength=n_cells)
    gain = np.bincount(
        cell[counted], weights=(weight * outcome)[counted], minlength=n_cells
    )
    held = np.bincount(cell[counted], minlength=n_cells).reshape(size, m, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(total > 0, gain / total, np.nan).reshape(size, m, k)

    rows: List[Any] = [*range(1, m + 1)]
    if control is not None:
        hollow = int(((held == 0) & (held.sum(axis=(1, 2)) > 0)[:, None, None]).sum())
        if hollow:
            _warn(
                AssumptionWarning,
                f"sp.portfolio_sort: {hollow} of {held.size} period-cells hold "
                "no unit. The 'average' row uses the control groups that do.",
                stacklevel=2,
                recovery_hint="control_sort='dependent' fills the cells evenly; fewer "
                "groups also help.",
                diagnostics={"n_empty_cells": hollow},
            )
        occupied = ~np.isnan(mean)
        share = np.where(occupied, mean, 0.0).sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            average = share / occupied.sum(axis=1, keepdims=True)
        blocks = [mean, average]
        tallies = [held, held.sum(axis=1, keepdims=True)]
        rows.append(AVERAGE)
        if not dependent:
            blocks.append(mean[:, [m - 1], :] - mean[:, [0], :])
            tallies.append(held[:, [m - 1], :] + held[:, [0], :])
            rows.append(SPREAD)
        mean, held = np.concatenate(blocks, axis=1), np.concatenate(tallies, axis=1)
    else:
        hollow = int(((held == 0) & (held.sum(axis=(1, 2)) > 0)[:, None, None]).sum())
    mean = np.concatenate([mean, mean[:, :, [k - 1]] - mean[:, :, [0]]], axis=2)
    held = np.concatenate([held, held[:, :, [k - 1]] + held[:, :, [0]]], axis=2)
    ports: List[Any] = [*range(1, k + 1), SPREAD]
    columns: Any = pd.Index(ports, name="portfolio")
    if control is not None:
        columns = pd.MultiIndex.from_product(
            [rows, ports], names=["control", "portfolio"]
        )
    returns = pd.DataFrame(mean.reshape(size, -1), index=periods, columns=columns)
    counts = pd.DataFrame(held.reshape(size, -1), index=periods, columns=columns)

    # --- tests -----------------------------------------------------------
    live = int((~returns.isna().all(axis=1)).sum())
    n_lags = int(np.floor(4 * (live / 100) ** (2 / 9))) if lags is None else int(lags)
    records, betas, gaps = [], [], 0
    for column in returns.columns:
        series = returns[column].to_numpy(dtype=float)
        seen = np.flatnonzero(~np.isnan(series))
        gaps += bool(len(seen) and seen[-1] - seen[0] + 1 != len(seen))
        record: Dict[str, Any] = dict.fromkeys(
            ("mean", "se", "tstat", "pvalue", "ci_lower", "ci_upper"), np.nan
        )
        fit = _mean_test(series, None, n_lags, alpha)
        if fit is not None:
            record.update({key: fit[key] for key in ("se", "tstat", "pvalue")})
            record["mean"] = fit["value"]
            record["ci_lower"], record["ci_upper"] = fit["bounds"]
        elif len(seen):
            record["mean"] = float(series[seen].mean())
        if market is not None:
            fit = _mean_test(series, market, n_lags, alpha)
            keys = ("alpha", "alpha_se", "alpha_tstat", "alpha_pvalue")
            record.update(dict.fromkeys(keys, np.nan))
            beta = np.full(len(factor_names), np.nan)
            if fit is not None:
                record["alpha"] = fit["value"]
                for key in ("se", "tstat", "pvalue"):
                    record[f"alpha_{key}"] = fit[key]
                beta = fit["slopes"]
            betas.append(beta)
        record["n_periods"] = len(seen)
        full = counts[column].to_numpy(dtype=float)[seen]
        record["n_units"] = float(full.mean()) if len(seen) else 0.0
        records.append(record)
    table = pd.DataFrame(records, index=returns.columns)
    head = table.loc[(AVERAGE, SPREAD) if two_way else SPREAD]
    if not np.isfinite(head["se"]):
        raise DataInsufficient(
            f"{function}: the high-low return exists in {int(head['n_periods'])} "
            f"period(s), too few for a standard error with {n_lags} lag(s).",
            recovery_hint="Use fewer portfolios, more periods, or fewer lags.",
            diagnostics={"n_periods": int(head["n_periods"]), "lags": n_lags},
        )
    if gaps and n_lags:
        _warn(
            AssumptionWarning,
            f"sp.portfolio_sort: {gaps} return series have a missing period in "
            "the middle; the Newey-West lags count the periods they have.",
            stacklevel=2,
            recovery_hint="Use fewer portfolios so that none is empty.",
            diagnostics={"n_series": gaps},
        )

    profile = None
    if traits:
        plain = np.arange(1, m + 1) if control is None else rows[:m]
        profile = _profile(
            data, traits, take, cell, placed, (size, m, k), plain, control
        )
    loadings = None
    if betas:
        loadings = pd.DataFrame(betas, index=returns.columns, columns=factor_names)
    percent = [float(p * 100) for p in probs]
    levels: Any = periods
    if dependent:
        levels = pd.MultiIndex.from_product(
            [periods, range(1, m + 1)], names=[time, "control"]
        )
    break_table = pd.DataFrame(points, index=levels, columns=percent)
    control_table = None
    if control_points is not None:
        control_percent = [float(p * 100) for p in control_probs]
        control_table = pd.DataFrame(
            control_points, index=periods, columns=control_percent
        )
    return PortfolioSortResult(
        table=table,
        returns=returns,
        counts=counts,
        breakpoints=break_table,
        control_breakpoints=control_table,
        characteristics=profile,
        loadings=loadings,
        lags=n_lags,
        alpha=alpha,
        spec={
            "ret": ret,
            "by": by,
            "control": control,
            "control_sort": control_sort if two_way else None,
            "weights": weights,
            "factors": factor_names,
            "method": method,
            "ties": ties,
        },
        diagnostics={
            "n_rows_used": int(len(np.unique(take[counted]))),
            "n_extra_memberships": int(counted.sum() - len(np.unique(take[counted]))),
            "n_missing_sort": int(len(data) - sortable.sum()),
            "n_missing_return": int(len(np.unique(take[placed & np.isnan(outcome)]))),
            "n_missing_weight": int(
                len(np.unique(take[has_return & np.isnan(weight)]))
            ),
            "n_cross_sections_with_empty_portfolio": empty,
            "n_empty_cells": hollow,
        },
    )


def _names(columns: Union[str, Sequence[str], None]) -> List[str]:
    if columns is None:
        return []
    return [columns] if isinstance(columns, str) else list(columns)


def _profile(
    data: pd.DataFrame,
    traits: List[str],
    take: np.ndarray,
    cell: np.ndarray,
    placed: np.ndarray,
    shape: Tuple[int, int, int],
    groups: Any,
    control: Optional[str],
) -> pd.DataFrame:
    """Time-series mean of the cross-sectional mean of each trait by cell."""
    n_cells = int(np.prod(shape))
    out = {}
    for name in traits:
        values = _numeric(data, name, function="portfolio_sort")[take]
        ok = placed & ~np.isnan(values)
        total = np.bincount(cell[ok], weights=values[ok], minlength=n_cells)
        number = np.bincount(cell[ok], minlength=n_cells)
        with np.errstate(divide="ignore", invalid="ignore"):
            means = pd.DataFrame(
                np.where(number > 0, total / number, np.nan).reshape(shape[0], -1)
            )
        out[name] = means.mean(axis=0).to_numpy()
    ports = range(1, shape[2] + 1)
    index: Any = pd.Index(ports, name="portfolio")
    if control is not None:
        index = pd.MultiIndex.from_product(
            [groups, ports], names=["control", "portfolio"]
        )
    return pd.DataFrame(out, index=index)


__all__ = ["assign_portfolios", "portfolio_sort", "PortfolioSortResult"]
