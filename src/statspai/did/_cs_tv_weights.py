"""Time-varying weights in ``callaway_santanna(weights_period=)``.

Stata ``csdid [iw=w]`` accepts a weight that changes within unit. Run as a
black box on a balanced panel it weights every ATT(g, t) by each unit's
weight in the **earlier** of that cell's two periods, and it weights the
cohorts in every aggregate by their weight mass summed over all rows, i.e. by
each unit's mean weight over the periods. ``weights_period='earlier'``
reproduces both. ``'base'`` takes the base period's weight instead: the same
row except in the pre-treatment cells of a universal base period, where the
base period is the later one.

On an unbalanced panel csdid drops the rows without an outcome or a weight,
forms every ATT(g, t) on the units seen in both periods, and weights that
cell in the aggregates by the summed mean weights of the cohort's units in
it, a unit's mean running over its remaining rows. The last rule is
``agg_weights='csdid'`` of :func:`statspai.aggte` (``parity='stata'``).

Evidence against csdid 1.81: ``tests/test_book_dec05_causal.py`` (balanced)
and ``tests/reference_parity/test_cs_row_weights_unbalanced_parity.py``.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

WEIGHTS_PERIODS = ("constant", "base", "earlier")
WeightsPeriod = Literal["constant", "base", "earlier"]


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
            f"callaway_santanna: weights_period={weights_period!r} needs weights=.",
            recovery_hint="Pass the weight column as weights=.",
        )
    if design is not None or not panel:
        raise MethodIncompatibility(
            f"callaway_santanna: weights_period={weights_period!r} is for the "
            "panel estimator (panel=True, no design=).",
            recovery_hint="Use weights_period='constant' with a unit-level weight.",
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

    The mean is over the periods in which the unit is observed; a period in
    which it is not stays NaN in the table.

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
    # Rows without a weight left the sample before this point, so a missing
    # entry is a unit-period that is not in the panel; the 2x2 of a cell
    # only reads units seen in both of its periods.
    values = wide.to_numpy(dtype=float)
    if np.any(np.isinf(values)) or not np.all(np.isfinite(values).any(axis=1)):
        raise MethodIncompatibility(
            f"callaway_santanna: weights column {weights_col!r} is infinite, or "
            "missing in every period of a unit.",
            recovery_hint="Give each unit a finite weight on the rows to use.",
            diagnostics={"weights": weights_col},
        )
    if np.any(values < 0):
        raise MethodIncompatibility(
            f"weights column {weights_col!r} contains negative values.",
            recovery_hint="Sampling/population weights must be >= 0.",
            diagnostics={"weights": weights_col, "min": float(values.min())},
        )
    col_sums = np.nansum(values, axis=0)
    if np.any(col_sums <= 0):
        raise MethodIncompatibility(
            f"weights column {weights_col!r} sums to zero in some period.",
            diagnostics={"weights": weights_col},
        )
    n = values.shape[0]
    per_period = pd.DataFrame(
        values * (n / col_sums), index=wide.index, columns=wide.columns
    )
    mean_w = np.nanmean(values, axis=1)
    return mean_w * (n / mean_w.sum()), per_period
