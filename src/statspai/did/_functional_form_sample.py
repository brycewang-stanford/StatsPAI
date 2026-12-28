"""The rows that the bin-by-bin DiD functions cut into bins.

``sp.functional_form_test`` and ``sp.distributional_did`` cut the outcome into
bins and hand each bin's indicator to :func:`statspai.callaway_santanna`. That
estimator leaves rows out before it computes anything: rows with a missing
value, units treated from the first period on, the periods after the last
cohort's treatment when nobody is never treated, and incomplete units under
``balance='full'``. The edges have to come from the rows that are left. R
``didFF`` does the same: it calls ``did::pre_process_did`` first and cuts the
outcome of what that returns.
"""

from __future__ import annotations

import warnings
from typing import List, NamedTuple, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._core import covariates_from_formula, drop_unusable_rows, never_treated_coded


class BinSample(NamedTuple):
    """Rows for the estimator, and which of them it uses."""

    frame: pd.DataFrame
    x: Optional[List[str]]
    #: Rows that survive the estimator's own sample rules.
    used: np.ndarray
    #: Rows left out because a value is missing.
    n_missing: int
    #: Units that ``balance='full'`` leaves out.
    n_unbalanced: int


def bin_sample(
    data: pd.DataFrame,
    *,
    y: str,
    g: str,
    t: str,
    i: str,
    x: Union[str, Sequence[str], None],
    weights: Optional[str],
    control_group: str,
    anticipation: int,
    panel: bool,
    balance: Optional[str],
    context: str,
) -> BinSample:
    """Drop incomplete rows and mark the rows the estimator will use.

    The marked rows follow ``callaway_santanna`` step by step. The others stay
    in the frame, because the estimator applies (and checks) its rules itself.
    """
    df = never_treated_coded(data, g)
    infinite = int(np.isinf(np.asarray(df[y], dtype=float)).sum())
    if infinite:
        raise MethodIncompatibility(
            f"{context}: the outcome contains non-finite values.",
            recovery_hint="Repair or drop the rows with an infinite outcome.",
            diagnostics={"context": context, "n_nonfinite": infinite},
        )
    if isinstance(x, str):
        if "~" in x:
            df, names = covariates_from_formula(df, x, function=context)
        else:
            names = [x]
    else:
        names = list(x) if x is not None else []
    optional = names if weights is None else [*names, weights]
    n_given = len(df)
    df = drop_unusable_rows(
        df,
        columns=[y, t, i, *(c for c in optional if c in df)],
        function=context,
        stacklevel=4,
    ).copy()

    gv = np.asarray(df[g], dtype=float)
    tv = np.asarray(df[t], dtype=float)
    used = np.ones(len(df), dtype=bool)
    # A cohort treated after the last period is untreated throughout.
    gv = np.where(gv > tv.max(), 0.0, gv)
    # Units treated in every period are neither treated nor comparison units.
    used &= ~((gv > 0) & (gv <= tv.min() + anticipation))
    notyet = control_group == "notyettreated"
    if notyet:
        used = _before_last_cohort(used, gv, tv, anticipation)
    n_unbalanced = 0
    if balance == "full" and panel and used.any():
        # Complete in the periods that are used, so after the cut above.
        periods = np.unique(tv[used]).size
        units = df[i].to_numpy()
        seen = pd.Series(tv[used]).groupby(units[used]).nunique()
        complete = seen.index[seen == periods]
        used &= df[i].isin(complete).to_numpy()
        n_unbalanced = len(seen) - len(complete)
        if notyet:
            # The never-treated units may all have been incomplete.
            used = _before_last_cohort(used, gv, tv, anticipation)
    if not used.any():
        raise DataInsufficient(
            f"{context}: no rows are left to bin: every unit is treated from "
            "the first period on, or none is observed in every period.",
            recovery_hint="Add untreated periods or units, or drop balance='full'.",
            diagnostics={"context": context, "n_rows": int(len(df))},
        )
    if n_unbalanced:
        # The estimator says so too, but once per bin, and there it is muted.
        warnings.warn(
            f"{context}: balance='full' dropped {n_unbalanced} of {len(seen)} "
            f"units that are not observed in all {periods} periods.",
            UserWarning,
            stacklevel=4,
        )
    return BinSample(df, names or None, used, n_given - len(df), n_unbalanced)


def _before_last_cohort(
    used: np.ndarray, gv: np.ndarray, tv: np.ndarray, anticipation: int
) -> np.ndarray:
    """Drop the periods without untreated units when nobody is never treated."""
    if not used.any() or not (gv[used] > 0).all():
        return used
    return np.asarray(used & (tv < gv[used].max() - anticipation))
