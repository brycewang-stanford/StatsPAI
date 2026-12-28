"""The rows that the bin-by-bin DiD functions cut into bins.

``sp.functional_form_test`` and ``sp.distributional_did`` cut the outcome into
bins and hand each bin's indicator to :func:`statspai.callaway_santanna`. That
estimator leaves rows out before it computes anything: rows with a missing
value, units treated from the first period on, incomplete units under
``balance='full'``, and the periods after the last cohort's treatment when
nobody is never treated. The edges have to come from the rows that are left. R ``didFF`` does the same: it calls
``did::pre_process_did`` first and cuts the outcome of what that returns.
"""

from __future__ import annotations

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
    n_given = len(df)
    df = drop_unusable_rows(
        df,
        columns=[y, t, i, *(c for c in names if c in df)],
        function=context,
        stacklevel=4,
    ).copy()

    gv = np.asarray(df[g], dtype=float)
    tv = np.asarray(df[t], dtype=float)
    used = np.ones(len(df), dtype=bool)
    if weights is not None and weights in df:
        used &= df[weights].notna().to_numpy()
    # A cohort treated after the last period is untreated throughout.
    gv = np.where(gv > tv.max(), 0.0, gv)
    # Units treated in every period are neither treated nor comparison units.
    used &= ~((gv > 0) & (gv <= tv.min() + anticipation))
    if balance == "full" and panel and used.any():
        periods = np.unique(tv[used]).size
        seen = pd.Series(tv[used]).groupby(df[i].to_numpy()[used]).nunique()
        used &= df[i].isin(seen.index[seen == periods]).to_numpy()
    if control_group == "notyettreated" and used.any() and (gv[used] > 0).all():
        # Nobody is untreated from the last cohort's treatment on.
        used &= tv < gv[used].max() - anticipation
    if not used.any():
        raise DataInsufficient(
            f"{context}: no rows are left to bin: every unit is treated from "
            "the first period on, or none is observed in every period.",
            recovery_hint="Add untreated periods or units, or drop balance='full'.",
            diagnostics={"context": context, "n_rows": int(len(df))},
        )
    return BinSample(df, names or None, used, n_given - len(df))
