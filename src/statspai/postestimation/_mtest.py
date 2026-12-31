"""Each restriction of a Wald test on its own (Stata ``test, mtest()``)."""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats

__all__ = ["MTEST", "separate_tests"]

MTEST = ("bonferroni", "holm", "sidak", "noadjust")


def _restriction_label(row: np.ndarray, value: float, names: List[Any]) -> str:
    """``x1 - 2*x2 = 0`` for a row of R and its right-hand side."""
    text = ""
    for j in np.flatnonzero(row):
        c = float(row[j])
        size = "" if abs(c) == 1.0 else f"{abs(c):g}*"
        sign = ("-" if c < 0 else "") if not text else (" - " if c < 0 else " + ")
        text += f"{sign}{size}{names[j]}"
    return f"{text} = {value + 0.0:g}"


def separate_tests(
    R: np.ndarray,
    r: np.ndarray,
    diff: np.ndarray,
    variance: np.ndarray,
    df: float,
    names: List[Any],
    adjust: str,
) -> pd.DataFrame:
    """Each restriction tested alone (Stata ``test, mtest()``)."""
    from ..mht.romano_wolf import bonferroni, holm

    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(variance > 0, diff**2 / variance, np.nan)
    if np.isfinite(df):
        p = sp_stats.f.sf(stat, 1, df)
    else:
        p = sp_stats.chi2.sf(stat, 1)
    if adjust == "bonferroni":
        adjusted = bonferroni(p)
    elif adjust == "holm":
        adjusted = holm(p)
    elif adjust == "sidak":
        # 1 - (1 - p)^m without losing a small p
        adjusted = -np.expm1(len(p) * np.log1p(-np.minimum(p, 1.0 - 1e-16)))
    else:
        adjusted = p
    return pd.DataFrame(
        {
            "hypothesis": [_restriction_label(a, b, names) for a, b in zip(R, r)],
            "statistic": stat,
            "df": 1,
            "p_value": p,
            "p_adjusted": adjusted,
        }
    )
