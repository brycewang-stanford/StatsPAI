"""Wald-Wolfowitz runs test of randomness about a threshold (Stata
``runtest``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["runtest", "RunsTestResult"]


@dataclass
class RunsTestResult(ResultProtocolMixin):
    """Outcome of :func:`runtest`.

    Attributes
    ----------
    statistic : float
        The z statistic ``(runs - mean (+ 0.5)) / sqrt(var)``.
    pvalue : float
        Two-sided normal p-value.
    n_obs : int
        Observations used (after ``ties="drop"``).
    n_runs : int
        Number of runs above / not above the threshold.
    n_below, n_above : int
        Observations at or below (``n_below``) and above the threshold.
    threshold : float
        The threshold used.
    expected_runs, variance : float
        Mean and variance of the number of runs under randomness,
        ``1 + 2 n0 n1 / N`` and ``2 n0 n1 (2 n0 n1 - N) / (N^2 (N - 1))``.
    continuity : bool
        Whether 0.5 was added to the numerator.
    ties : str
        How values equal to the threshold were treated.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> res = sp.runtest(pd.Series([1.0, 3, 2, 5, 4, 6, 8, 7, 9, 10]))
    >>> res.n_runs
    2
    """

    statistic: float
    pvalue: float
    n_obs: int
    n_runs: int
    n_below: int
    n_above: int
    threshold: float
    expected_runs: float
    variance: float
    continuity: bool
    ties: str

    def summary(self) -> str:
        lines = [
            "Runs test of randomness",
            "=======================",
            f"N(<= {self.threshold:.6g}) : {self.n_below}",
            f"N(>  {self.threshold:.6g}) : {self.n_above}",
            f"Observations     : {self.n_obs}",
            f"Number of runs   : {self.n_runs}",
            f"Expected runs    : {self.expected_runs:.4f}",
            f"z                : {self.statistic:.4f}",
            f"Prob > |z|       : {self.pvalue:.4f}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"RunsTestResult(n_runs={self.n_runs}, z={self.statistic:.4f}, "
            f"pvalue={self.pvalue:.4f})"
        )


def _values(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Any], y: Optional[str]
) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        if y is None:
            raise MethodIncompatibility(
                "runtest: pass y=<column> when data is a DataFrame.",
                recovery_hint="sp.runtest(df, 'resid')",
            )
        check_columns(data, {"y": y}, message=f"runtest: column {y!r} is not in data.")
        values: np.ndarray = data[y].to_numpy(dtype=float)
    else:
        values = np.asarray(data, dtype=float).ravel()
    keep = np.flatnonzero(~np.isnan(values))
    if keep.size == 0:
        raise DataInsufficient(
            "runtest: the series has no non-missing values.",
            recovery_hint="Check the column.",
        )
    values = values[keep[0] : keep[-1] + 1]
    if np.isnan(values).any():
        raise MethodIncompatibility(
            "runtest: the series has missing values between its first and "
            "last observation; runs are not defined across a gap.",
            recovery_hint="Fill or drop the gap deliberately.",
            diagnostics={"n_missing": int(np.isnan(values).sum())},
        )
    if not np.isfinite(values).all():
        raise MethodIncompatibility(
            "runtest: the series has infinite values.",
            recovery_hint="Remove or correct them.",
        )
    return values


def runtest(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Any],
    y: Optional[str] = None,
    *,
    threshold: Union[str, float] = "median",
    ties: str = "below",
    continuity: bool = False,
) -> RunsTestResult:
    """Runs test that a series is random about a threshold.

    Equivalent to Stata's ``runtest``. Each observation is classed as above
    the threshold or not; a run is a maximal stretch of one class. Too few
    runs means positive serial dependence (or a trend), too many negative
    dependence. The statistic is the number of runs standardised by its
    mean and variance under randomness, compared with the standard normal.

    Parameters
    ----------
    data : pandas.DataFrame, pandas.Series or array
        The series in time order. Leading and trailing missing values are
        trimmed; a gap inside the series is an error.
    y : str, optional
        Column to test when ``data`` is a DataFrame.
    threshold : {"median", "mean"} or float, default "median"
        The cut-off: the sample median (Stata's default), the sample mean
        (``runtest, mean``) or a number (``runtest, threshold(#)``).
    ties : {"below", "drop"}, default "below"
        Values exactly equal to the threshold count as below it (Stata's
        default) or are removed before the runs are counted
        (``runtest, drop``; the threshold is still computed on all the
        values). Stata's random ``split`` option is not provided.
    continuity : bool, default False
        Add 0.5 to the numerator of z, as Stata's ``runtest, continuity``
        does (it adds 0.5 whatever the sign of ``runs - mean``).

    Returns
    -------
    RunsTestResult

    Raises
    ------
    MethodIncompatibility
        Unknown ``threshold`` / ``ties``, a gap or an infinite value.
    DataInsufficient
        Fewer than two observations, or every observation on one side of
        the threshold (the variance of the number of runs is zero).

    Notes
    -----
    ``mean = 1 + 2 n0 n1 / N`` and ``var = 2 n0 n1 (2 n0 n1 - N) /
    (N^2 (N - 1))`` with ``n0`` observations at or below the threshold
    and ``n1`` above it. The normal approximation is poor in short series.

    References
    ----------
    wald1940test

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.runtest(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    >>> res.n_runs
    2
    """
    values = _values(data, y)
    if isinstance(threshold, str):
        rule = threshold.lower()
        if rule == "median":
            cut = float(np.median(values))
        elif rule == "mean":
            cut = float(np.mean(values))
        else:
            raise MethodIncompatibility(
                f"runtest: unknown threshold {threshold!r}.",
                recovery_hint="Use 'median', 'mean' or a number.",
            )
    else:
        cut = float(threshold)
        if not np.isfinite(cut):
            raise MethodIncompatibility(
                f"runtest: threshold must be finite, got {threshold!r}.",
                recovery_hint="Use 'median', 'mean' or a finite number.",
            )
    if ties not in ("below", "drop"):
        raise MethodIncompatibility(
            f"runtest: unknown ties rule {ties!r}.",
            recovery_hint="Use ties='below' (Stata default) or 'drop'.",
        )
    if ties == "drop":
        values = values[values != cut]
    N = int(values.size)
    if N < 2:
        raise DataInsufficient(
            f"runtest: {N} observation(s) left; at least two are needed.",
            recovery_hint="Use a longer series.",
            diagnostics={"n_obs": N},
        )
    above = values > cut
    n_runs = 1 + int(np.count_nonzero(above[1:] != above[:-1]))
    n1 = int(above.sum())
    n0 = N - n1
    x = 2.0 * n0 * n1
    mean = 1.0 + x / N
    var = x * (x - N) / (N**2 * (N - 1.0))
    if var <= 0:
        raise DataInsufficient(
            f"runtest: {n0} observation(s) at or below and {n1} above the "
            f"threshold {cut:.6g}; the number of runs has no variance.",
            recovery_hint="Choose a threshold inside the range of the data.",
            diagnostics={"n_below": n0, "n_above": n1},
        )
    z = (n_runs - mean + (0.5 if continuity else 0.0)) / np.sqrt(var)
    return RunsTestResult(
        statistic=float(z),
        pvalue=float(2.0 * stats.norm.sf(abs(z))),
        n_obs=N,
        n_runs=n_runs,
        n_below=n0,
        n_above=n1,
        threshold=cut,
        expected_runs=float(mean),
        variance=float(var),
        continuity=bool(continuity),
        ties=ties,
    )
