"""Time-varying weights in ``callaway_santanna(weights_period='base')``.

Stata ``csdid [iw=w]`` accepts a weight that changes within unit. Run as a
black box on a balanced panel it weights every ATT(g, t) by each unit's
weight in that cell's **base period** (the 2x2 is built from the base-period
row), and it weights the cohorts in every aggregate by their weight mass
summed over all rows, i.e. by each unit's mean weight over the periods.
``weights_period='base'`` reproduces both (ATT(g, t), standard errors and
aggregates against csdid 1.81 in ``tests/test_book_dec05_causal.py``).
"""

from __future__ import annotations

from typing import Any, Literal, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

WEIGHTS_PERIODS = ("constant", "base")
WeightsPeriod = Literal["constant", "base"]


def check_weights_period(
    weights_period: Any,
    *,
    weights: Any,
    panel: bool,
    design: Any,
) -> WeightsPeriod:
    """Validate ``weights_period`` against the other arguments."""
    if weights_period not in WEIGHTS_PERIODS:
        raise MethodIncompatibility(
            f"callaway_santanna: weights_period must be one of "
            f"{WEIGHTS_PERIODS}, got {weights_period!r}.",
            diagnostics={"weights_period": weights_period},
        )
    if weights_period == "constant":
        return cast(WeightsPeriod, weights_period)
    if weights is None:
        raise MethodIncompatibility(
            "callaway_santanna: weights_period='base' needs weights=.",
            recovery_hint="Pass the weight column as weights=.",
        )
    if design is not None or not panel:
        raise MethodIncompatibility(
            "callaway_santanna: weights_period='base' is implemented for the "
            "balanced panel estimator (panel=True, no design=).",
            recovery_hint="Use weights_period='constant' with a unit-level " "weight.",
            diagnostics={"panel": panel, "design": design is not None},
        )
    return cast(WeightsPeriod, weights_period)


def unit_period_weights(
    data: pd.DataFrame,
    i: str,
    t: str,
    weights_col: str,
    unit_index: pd.Index,
    periods: Sequence[Any],
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Per-unit mean weight (for cohort shares) and the unit x period table.

    Both are normalised to mean 1 over the units (each period's column on
    its own), the convention of ``_prepare_unit_weights``; the ATT(g, t)
    engine renormalises within the cell anyway.
    """
    if weights_col not in data.columns:
        raise MethodIncompatibility(
            f"weights column {weights_col!r} is not in the data.",
            recovery_hint="Pass the name of an existing numeric column.",
            diagnostics={"weights": weights_col},
        )
    wide = data.pivot_table(
        index=i, columns=t, values=weights_col, aggfunc="first", dropna=False
    ).reindex(index=unit_index, columns=list(periods))
    values = wide.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise MethodIncompatibility(
            f"callaway_santanna(weights_period='base'): weights column "
            f"{weights_col!r} is missing or non-finite in "
            f"{int((~np.isfinite(values)).sum())} unit-period cells; every "
            "unit needs a weight in every period.",
            recovery_hint="Use a balanced panel with a weight on every row.",
            diagnostics={"weights": weights_col},
        )
    if np.any(values < 0):
        raise MethodIncompatibility(
            f"weights column {weights_col!r} contains negative values.",
            recovery_hint="Sampling/population weights must be >= 0.",
            diagnostics={"weights": weights_col, "min": float(values.min())},
        )
    col_sums = values.sum(axis=0)
    if np.any(col_sums <= 0):
        raise MethodIncompatibility(
            f"weights column {weights_col!r} sums to zero in some period.",
            diagnostics={"weights": weights_col},
        )
    n = values.shape[0]
    per_period = pd.DataFrame(
        values * (n / col_sums), index=wide.index, columns=wide.columns
    )
    mean_w = values.mean(axis=1)
    return mean_w * (n / mean_w.sum()), per_period
