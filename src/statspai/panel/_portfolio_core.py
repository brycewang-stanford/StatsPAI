"""Breakpoints and group assignment shared by the portfolio-sort functions.

Quantile positions are computed in exact rational arithmetic. With 101
stocks the 3rd decile breakpoint *is* the 31st smallest value; formed in
floating point, ``(101 - 1) * 0.3`` or the interpolation step can miss it by
one unit in the last place, and that stock then changes portfolio.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

#: ``method=`` names for Hyndman and Fan's type 2, as in ``sp.winsor``.
TYPE2 = frozenset({"stata", "sas"})


def split_points(
    n: Optional[int],
    cuts: Optional[Sequence[float]],
    *,
    default: int,
    function: str,
    names: Tuple[str, str] = ("n", "cuts"),
) -> List[Fraction]:
    """The interior probabilities of a sort, as exact fractions."""
    n_name, cuts_name = names
    if cuts is None:
        size = default if n is None else n
        if isinstance(size, bool) or int(size) != size or size < 2:
            raise MethodIncompatibility(
                f"{function}: {n_name} must be an integer of at least 2, got "
                f"{size!r}.",
                recovery_hint=f"{n_name}=10 makes deciles.",
            )
        size = int(size)
        return [Fraction(i, size) for i in range(1, size)]
    if n is not None:
        raise MethodIncompatibility(
            f"{function}: give {n_name}= or {cuts_name}=, not both.",
            recovery_hint=f"{n_name}=3 makes terciles; {cuts_name}=(30, 70) "
            "makes a 30/40/30 split.",
        )
    values = [float(c) for c in np.atleast_1d(np.asarray(cuts, dtype=float))]
    inside = bool(values) and all(0.0 < c < 100.0 for c in values)
    if not inside or any(a >= b for a, b in zip(values, values[1:])):
        raise MethodIncompatibility(
            f"{function}: {cuts_name} must be increasing percentiles between "
            f"0 and 100, got {cuts!r}.",
            recovery_hint=f"{cuts_name}=(30, 70) makes a 30/40/30 split.",
        )
    if values[-1] < 1.0:
        raise MethodIncompatibility(
            f"{function}: {cuts_name}={cuts!r} reads as percentiles below 1.",
            recovery_hint="Write percentiles, as in sp.winsor: (30, 70), not "
            "(0.3, 0.7).",
        )
    return [Fraction(repr(c)) / 100 for c in values]


def check_rules(method: str, ties: str, *, function: str) -> None:
    """Refuse an unknown quantile definition or tie rule before any work."""
    if ties not in ("lower", "upper", "both"):
        raise MethodIncompatibility(
            f"{function}: ties must be 'lower', 'upper' or 'both', got {ties!r}.",
            recovery_hint="'lower' puts a value equal to a breakpoint in the "
            "portfolio below it, 'upper' in the one above, 'both' in each.",
        )
    if method in TYPE2 or method == "linear":
        return
    try:
        np.percentile(np.array([0.0, 1.0]), 50.0, method=method)  # type: ignore
    except (ValueError, TypeError) as exc:
        raise MethodIncompatibility(
            f"{function}: unknown quantile method {method!r}.",
            recovery_hint="Use 'linear', 'stata' (or 'sas'), or a method name "
            "of numpy.percentile.",
        ) from exc


def cut_points(values: np.ndarray, probs: List[Fraction], method: str) -> np.ndarray:
    """Quantiles of ``values`` (finite, any order) at ``probs``."""
    if method not in TYPE2 and method != "linear":
        pct = [float(p * 100) for p in probs]
        out = np.percentile(values, pct, method=method)  # type: ignore
        return np.asarray(out, dtype=float)
    v = np.sort(values)
    size = len(v)
    cuts = np.empty(len(probs))
    for j, p in enumerate(probs):
        if method == "linear":
            at = (size - 1) * p
            k = at.numerator // at.denominator
            step = at - k
            if step == 0:
                cuts[j] = v[k]
            else:
                lo, hi = v[k], v[k + 1]
                cuts[j] = min(lo + (hi - lo) * float(step), hi)
        else:
            at = size * p
            k = at.numerator // at.denominator
            if at == k and k > 0:
                cuts[j] = (v[k - 1] + v[k]) / 2
            else:
                cuts[j] = v[k]
    return cuts


def assign(
    values: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    reference: np.ndarray,
    probs: List[Fraction],
    method: str,
    ties: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Portfolio number of every row and the breakpoints of every group.

    ``groups`` holds codes ``0 .. n_groups - 1``, negative for a row that is
    not sorted. ``reference`` marks the rows the breakpoints are computed
    from. Returns labels from 1 (0: not assigned) and an ``n_groups`` by
    ``len(probs)`` array, NaN where a group has no reference row.
    """
    labels = np.zeros(len(values), dtype=np.int64)
    cuts = np.full((n_groups, len(probs)), np.nan)
    side: Any = "left" if ties == "lower" else "right"
    rows = np.flatnonzero((groups >= 0) & ~np.isnan(values))
    if not len(rows):
        return labels, cuts
    rows = rows[np.argsort(groups[rows], kind="stable")]
    codes = groups[rows]
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    for start, stop in zip(starts, np.r_[starts[1:], len(rows)]):
        members = rows[start:stop]
        base = values[members[reference[members]]]
        if not len(base):
            continue
        points = cut_points(base, probs, method)
        cuts[codes[start]] = points
        labels[members] = 1 + np.searchsorted(points, values[members], side=side)
    return labels, cuts


def label_range(
    values: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    reference: np.ndarray,
    probs: List[Fraction],
    method: str,
    ties: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First and last portfolio of every row, and the breakpoints.

    They differ only with ``ties='both'``, where portfolio ``k`` is
    ``B[k-1] <= x <= B[k]``: a value on a breakpoint, or on several that
    coincide, belongs to every portfolio it touches.
    """
    args = (values, groups, n_groups, reference, probs, method)
    first, cuts = assign(*args, "upper" if ties == "upper" else "lower")
    last = assign(*args, "upper")[0] if ties == "both" else first
    return first, last, cuts


def expand(first: np.ndarray, last: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One entry per membership: the row it comes from and its portfolio."""
    times = last - first + 1
    rows = np.repeat(np.arange(len(first)), times)
    step = np.arange(len(rows)) - np.repeat(np.cumsum(times) - times, times)
    return rows, first[rows] + step


def row_mask(spec: Any, data: pd.DataFrame, *, function: str, name: str) -> np.ndarray:
    """``spec`` (query string, boolean column name or mask) as a row mask."""
    if spec is None:
        return np.ones(len(data), dtype=bool)
    if isinstance(spec, str):
        if spec in data.columns:
            spec = data[spec]
        else:
            keep = np.zeros(len(data), dtype=bool)
            rows = data.reset_index(drop=True).query(spec).index
            keep[rows.to_numpy()] = True
            return keep
    values = pd.Series(np.asarray(spec, dtype=object).ravel())
    if len(values) != len(data):
        raise MethodIncompatibility(
            f"{function}: {name} has {len(values)} entries for {len(data)} rows.",
            recovery_hint="Pass one True/False per row of data, or a query "
            "string such as 'exchcd == 1'.",
        )
    values = values.where(values.notna(), False)
    if not values.isin([True, False]).all():
        raise MethodIncompatibility(
            f"{function}: {name} must be True/False for each row.",
            recovery_hint="Pass a boolean column, a boolean mask, or a query "
            "string such as 'exchcd == 1'.",
        )
    return np.asarray(values.astype(bool))


def period_codes(data: pd.DataFrame, time: Optional[str]) -> Tuple[np.ndarray, Any]:
    """Codes of the cross-sections in time order, and their labels."""
    if time is None:
        return np.zeros(len(data), dtype=np.int64), pd.Index([0])
    codes, labels = pd.factorize(data[time], sort=True)
    return np.asarray(codes, dtype=np.int64), pd.Index(labels, name=time)
