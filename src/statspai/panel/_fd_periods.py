"""Which observations form a first difference.

Stata's ``D.`` operator reads the time variable: ``D.x`` at ``t`` is ``x``
at ``t`` minus ``x`` at ``t - delta`` of the same panel, and is missing when
that period is absent or incomplete. The estimation sample of a
first-difference regression is therefore decided *before* listwise deletion
removes anything: a period that drops out of the sample (a regressor
missing in 1980 for every unit) is still a period, and 1981 is not
differenced against 1979.

This module is the one place that turns a time variable into such a clock
for ``sp.panel(method='fd')`` and its Stata-convention covariance
(``_ssc``). The step is

- the ``delta`` of ``sp.xtset`` when the data carry a declaration that
  names the same time variable (the clock of ``sp.lag`` / ``sp.diff`` and of
  ``L.`` / ``D.`` in formulas): a difference needs the observation exactly
  ``delta`` earlier;
- otherwise one position on the grid of the distinct time values of the
  data *as passed in*, rows with missing regressors included. A panel
  observed every five years, or with a date for a time variable, differences
  adjacent periods as before.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ..utils.tsops import get_xtset

__all__ = [
    "FD_CLOCK_COLUMN",
    "FDClock",
    "difference_on_clock",
    "fd_clock",
    "fd_pairs_on_clock",
]

#: working column that carries the clock beside the data of an fd fit
FD_CLOCK_COLUMN = "__statspai_fd_clock__"


@dataclass(frozen=True)
class FDClock:
    """A reading of the time variable in which two observations of a unit
    form a first difference when their ``values`` differ by one.

    ``values`` has one entry per row of the data the clock was built from
    (``nan`` where the time variable is missing). ``rule`` is ``'xtset'``
    (the declared ``delta``) or ``'grid'`` (adjacent distinct values of the
    data); ``delta`` is the declared step under ``'xtset'``.
    """

    values: np.ndarray
    rule: str
    delta: Optional[float] = None
    unequal_steps: Optional[Tuple[float, float]] = None


def _numeric_time(col: pd.Series) -> Optional[np.ndarray]:
    """The time variable as numbers of periods, or ``None`` when it has no
    unit step (a datetime, text)."""
    if isinstance(col.dtype, pd.PeriodDtype):
        return np.array(
            [np.nan if p is pd.NaT else float(p.ordinal) for p in col], dtype=float
        )
    if pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(col):
        return None
    return np.asarray(col.to_numpy(dtype=float, na_value=np.nan), dtype=float)


def fd_clock(data: pd.DataFrame, time: str, entity: Optional[str] = None) -> FDClock:
    """The first-difference clock of ``data[time]`` (see the module notes).

    ``data`` must be the frame the caller was given, before rows with
    missing values are dropped.
    """
    col = data[time]
    declared = get_xtset(data)
    if (
        declared is not None
        and declared.get("time") == time
        and declared.get("id") in (None, entity)
    ):
        t = _numeric_time(col)
        delta = float(declared.get("delta") or 1.0)
        if t is not None and delta > 0:
            return FDClock(values=t / delta, rule="xtset", delta=delta)
    present = col.notna().to_numpy()
    values = np.full(len(col), np.nan)
    levels = np.sort(pd.unique(col[present]))
    values[present] = np.searchsorted(levels, col[present].to_numpy())
    unequal = None
    t = _numeric_time(col)
    if t is not None and levels.size > 2:
        steps = np.diff(np.sort(np.unique(t[present])))
        lo, hi = float(steps.min()), float(steps.max())
        if hi > lo * (1 + 1e-12):
            unequal = (lo, hi)
    return FDClock(values=values, rule="grid", unequal_steps=unequal)


def fd_pairs_on_clock(
    codes: np.ndarray, clock: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Rows ``(cur, prev)`` that form a first difference, and the number of
    within-unit gaps.

    ``codes`` are the unit codes and ``clock`` the :class:`FDClock` values
    of the rows of the estimation sample (complete rows only). ``cur`` is
    increasing. A gap is a pair of successive observations of a unit that
    are not one step apart; no difference is formed across it.
    """
    codes = np.asarray(codes)
    clock = np.asarray(clock, dtype=float)
    if np.isnan(clock).any():
        raise MethodIncompatibility(
            "first differences: the time variable is missing in the sample.",
            recovery_hint="Drop the rows with a missing time value.",
        )
    order = np.lexsort((clock, codes))
    a, b = order[:-1], order[1:]
    same = codes[a] == codes[b]
    step = clock[b] - clock[a]
    if np.any(same & (step == 0)):
        raise MethodIncompatibility(
            "first differences need one row per unit and period; the time "
            "variable repeats within a unit.",
            recovery_hint="Aggregate or drop the duplicated (unit, time) rows.",
        )
    # one step apart, up to the rounding of t / delta
    ok = same & (np.abs(step - 1.0) <= 1e-9)
    cur, prev = b[ok], a[ok]
    by_row = np.argsort(cur, kind="stable")
    return cur[by_row], prev[by_row], int(np.sum(same & ~ok))


def warn_fd_gaps(n_gap: int, clock: FDClock, stacklevel: int = 2) -> None:
    """The warnings of a first-difference fit about its clock."""
    if n_gap:
        how = (
            f"an observation exactly delta = {clock.delta:g} earlier (the "
            "sp.xtset declaration of the data)"
            if clock.rule == "xtset"
            else "the period just before it among the periods of the data"
        )
        warnings.warn(
            f"sp.panel(method='fd'): {n_gap} within-unit gap(s) in the "
            "time variable. First differences are taken between "
            "consecutive periods only (Stata's D. operator): a difference "
            f"needs {how}, observed with every variable of the model, so the "
            "observations on either side of a gap (a missing period, or a "
            "period dropped for a missing value) do not form a difference; "
            "R plm(model='fd') differences adjacent rows across the gap and "
            "gives different estimates.",
            UserWarning,
            stacklevel=stacklevel,
        )
    if clock.unequal_steps is not None:
        lo, hi = clock.unequal_steps
        warnings.warn(
            "sp.panel(method='fd'): the periods of the data are not equally "
            f"spaced (steps from {lo:g} to {hi:g}). Differences are taken "
            "between adjacent periods of the data whatever their distance; "
            "Stata's D. operator differences at one fixed step. Declare the "
            "step with sp.xtset(data, id=..., time=..., delta=...) to do the "
            "same.",
            UserWarning,
            stacklevel=stacklevel,
        )


def difference_on_clock(
    lm_model: Any, clock_values: pd.Series, clock: FDClock, stacklevel: int = 2
) -> int:
    """Make a linearmodels ``FirstDifferenceOLS`` difference on ``clock``.

    linearmodels differences along the periods left in its estimation
    sample, so two observations on either side of a period that dropped out
    entirely would form a difference. Its two ``first_difference`` methods
    are replaced, on this model only, by the differences over the pairs of
    :func:`fd_pairs_on_clock`; the arithmetic and the row order are the
    ones linearmodels uses, so where the pairs coincide the fit is the same
    to the last bit. ``clock_values`` holds the clock of every row of the
    data, indexed like the model's inputs. Returns the number of
    differences.
    """
    from linearmodels.panel.data import PanelData

    dep, exog = lm_model.dependent, lm_model.exog
    index = dep.index
    if not index.equals(exog.index):  # pragma: no cover - linearmodels invariant
        raise RuntimeError("sp.panel(method='fd'): outcome and regressors misaligned.")
    if clock_values.index.is_unique:
        on_clock = clock_values.reindex(index).to_numpy(dtype=float)
    else:
        # repeated (unit, time) rows: the clock depends on the period only
        by_time = clock_values.groupby(level=1).first()
        on_clock = by_time.reindex(index.get_level_values(1)).to_numpy(dtype=float)
    codes = pd.factorize(index.get_level_values(0))[0]
    cur, prev, n_gap = fd_pairs_on_clock(codes, on_clock)
    warn_fd_gaps(n_gap, clock, stacklevel=stacklevel + 1)
    if cur.size == 0:
        raise DataInsufficient(
            "sp.panel(method='fd'): no unit is observed, with every variable "
            "of the model, at two consecutive periods.",
            recovery_hint="Check time= (and the delta of sp.xtset, if the "
            "data carry a declaration); each unit needs two adjacent "
            "complete periods.",
            diagnostics={"n_gaps": n_gap, "clock_rule": clock.rule},
        )

    def differenced(panel: Any) -> Any:
        values = panel.values2d
        frame = pd.DataFrame(
            values[cur] - values[prev],
            index=panel.index[cur],
            columns=panel.dataframe.columns,
        )
        return lambda: PanelData(frame)

    dep.first_difference = differenced(dep)
    exog.first_difference = differenced(exog)
    return int(cur.size)
