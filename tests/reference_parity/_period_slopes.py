"""The model ``sp.panel(method='chamberlain')`` fitted up to StatsPAI 1.67.

Random effects with the unit means and, for each period after the first, the
deviation of each regressor from its mean: a slope for every period. It was
not Chamberlain's projection. The columns below with ``method='re'`` give the
same numbers (MIGRATION.md), which the Stata fixtures of that time check.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd


def period_slope_design(
    data: pd.DataFrame, xs: List[str], entity: str, time: str
) -> Tuple[pd.DataFrame, str]:
    """``data`` with the added columns, and the right-hand side."""
    out, terms = data.copy(), list(xs)
    for x in xs:
        mean = out.groupby(entity)[x].transform("mean")
        out[f"_mean_{x}"] = mean
        terms.append(f"_mean_{x}")
        for p in sorted(out[time].unique())[1:]:
            out[f"_cham_{x}_t{p}"] = (out[x] - mean).where(out[time] == p, 0.0)
            terms.append(f"_cham_{x}_t{p}")
    return out, " + ".join(terms)
