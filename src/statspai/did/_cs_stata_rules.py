"""Sample rules of Stata ``csdid`` / ``csdid2`` behind ``parity=``.

Three rules decide which units compare with which, and which ATT(g, t)
exist. They were read off the output of ``csdid`` 1.81 and ``csdid2`` 1.3 on
panels with a gap in the periods and a cohort treated after the last period
(``tests/reference_parity/test_csdid2_Stata_parity.py``); neither program's
source was read.

* **Cohorts first treated after the last period** are not never-treated
  units. They are comparisons only under ``notyet``. ``csdid`` also reports
  their pre-treatment cells; ``csdid2`` reports none. R ``did``, and
  StatsPAI without ``parity=``, count them as never treated.
* **The base period is exactly one step before.** With ``d`` the smallest
  distance between two observed periods, the periods used are those a
  multiple of ``d`` after the first, a cohort is compared with ``g - d`` and a
  short-gap pre-treatment cell with ``t - d``. A cell whose base period is
  not observed does not exist; R ``did`` and StatsPAI use the last period
  that is.
* **Without any never-treated unit** the not-yet-treated ones are used, with
  a message.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["apply_cohort_rules", "cells_on_grid"]


def apply_cohort_rules(
    data: pd.DataFrame, *, parity: str, g: str, t: str, control_group: str
) -> Tuple[pd.DataFrame, str]:
    """The rows and the comparison group the Stata program uses."""
    cohort = (
        pd.to_numeric(data[g], errors="coerce").fillna(0).replace([np.inf, -np.inf], 0)
    )
    late = (cohort > data[t].max()).to_numpy()
    never = (cohort == 0).to_numpy()
    if control_group == "nevertreated" and not never.any():
        warnings.warn(
            "callaway_santanna: no never-treated observations, so the "
            f"not-yet-treated ones are the comparison group, as Stata "
            f"{'csdid2' if parity == 'csdid2' else 'csdid'} does.",
            UserWarning,
            stacklevel=3,
        )
        control_group = "notyettreated"
    if not late.any() or parity == "stata":
        return data, control_group
    # csdid2 reports no cell of a late cohort: it is a comparison or nothing
    if control_group == "nevertreated":
        return data[~late], control_group
    data = data.copy()
    data.loc[late, g] = 0
    return data, control_group


def cells_on_grid(
    cells: Sequence[Tuple[Any, Any, Any]],
    periods: Sequence[Any],
    *,
    base_period: str,
    anticipation: int,
) -> List[Tuple[Any, Any, Any]]:
    """The ``(g, t, base)`` triples whose base period is one step before."""
    ordered = [float(p) for p in sorted(periods)]
    if len(ordered) < 2:
        return list(cells)
    step = float(np.min(np.diff(ordered)))
    kept = []
    for g, t, base in cells:
        ahead = (float(t) - ordered[0]) / step
        if abs(ahead - round(ahead)) > 1e-9:
            continue
        short = base_period == "varying" and t < g
        wanted = float(t) - step if short else float(g) - step - anticipation
        if abs(float(base) - wanted) <= 1e-9 * max(1.0, abs(wanted)):
            kept.append((g, t, base))
    return kept
