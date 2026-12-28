"""Groups that ``did_multiplegt_dyn`` (Stata / R) leaves out of its sample.

The reference drops, for each period-one treatment, the periods at which no
group with that treatment is still unswitched, and then the groups whose
remaining post-switch treatments average to their period-one treatment. On a
panel without holes the second rule removes nobody that the estimator uses: a
period without controls is then followed by none with controls. On a panel
with holes a group can lose its switch period that way, be back at its
starting treatment when controls reappear, and leave the sample altogether,
including the periods before its switch in which it was a control for others.
A group not observed in the period just before its first changed treatment has
no dated switch; the reference only uses it up to its last unchanged period,
and the rule does not apply to it.
:func:`reference_dropped_groups` lists those groups.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def reference_dropped_groups(
    df: pd.DataFrame,
    *,
    group: str,
    time: str,
    treatment: str,
    cells: Optional[str] = None,
) -> List[object]:
    """Groups the reference discards; ``df`` is sorted by group and time.

    ``cells`` is the column of the ``trends_nonparam`` cells: a control must
    then share the cell as well as the period-one treatment.
    """
    d = df[treatment].astype(float)
    g = df[group]
    base = d.groupby(g).transform("first")
    switched = (d != base).groupby(g).cummax()
    keys = [base, df[time]] + ([df[cells]] if cells else [])
    has_control = (~switched).groupby(keys).transform("any")
    # dated switch: the first changed row follows the row of the period before
    first = switched & ~switched.groupby(g).shift(fill_value=False)
    gap = df[time].groupby(g).diff()
    dated = (first & (gap == 1)).groupby(g).transform("any")
    use = switched & has_control & dated
    post = df.loc[use, [group]].assign(_d=d[use], _b=base[use])
    if post.empty:
        return []
    mean = post.groupby(group)[["_d", "_b"]].mean()
    back = np.isclose(mean["_d"], mean["_b"], rtol=1e-12, atol=1e-12)
    return list(mean.index[back])


def fill_missing_treatment(
    df: pd.DataFrame, *, group: str, time: str, treatment: str
) -> Tuple[pd.DataFrame, int, int]:
    """Rows whose treatment is missing, as ``did_multiplegt_dyn`` uses them.

    Let ``L`` be the group's last period observed at its starting treatment
    before its first observed change, ``F``. A missing treatment between the
    first observed one and ``L`` is the starting treatment, and one after ``F``
    is the treatment of ``F``: when the group first changed is known in both
    cases. Before the first observed treatment, between ``L`` and ``F``, and
    after ``L`` for a group never seen to change it is not known, and the row
    is left out. Read off the output of the Stata and R programs, which agree
    (``tests/reference_parity/test_opt27_dcdh_missing_parity.py``).

    ``df`` is sorted by group and time. Returns the frame, the number of
    treatments filled in and the number of rows left out.
    """
    d = df[treatment].astype(float)
    unknown = d.isna()
    if not unknown.any():
        return df, 0, 0
    g, t = df[group], df[time].astype(float)
    base = d.groupby(g).transform("first")
    changed = d.notna() & (d != base)
    start = t.where(~unknown).groupby(g).transform("min")
    switch = t.where(changed).groupby(g).transform("min").fillna(np.inf)
    last = t.where((d == base) & (t < switch)).groupby(g).transform("max")
    at_switch = d.where(changed & (t == switch)).groupby(g).transform("first")
    before = unknown & (t >= start) & (t <= last)
    after = unknown & (t >= switch)
    filled = d.where(~before, base).where(~after, at_switch)
    keep = filled.notna().to_numpy()
    out = df.assign(**{treatment: filled}).loc[keep].reset_index(drop=True)
    return out, int((before | after).sum()), int((~keep).sum())


def cut_undated_switchers(
    df: pd.DataFrame, *, group: str, time: str, treatment: str
) -> Tuple[pd.DataFrame, int]:
    """End the groups whose first change is not dated before that change.

    When the row of the period before the first changed treatment is absent,
    the change may have come earlier. The group has no effect to contribute.
    The reference keeps it up to the last period at its starting treatment, as
    a group not seen to switch: with ``only_never_switchers`` too, it is a
    control until then. ``df`` is sorted by group and time, with the treatments
    known (:func:`fill_missing_treatment`). Returns the frame and the number
    of such groups.
    """
    d, g, t = df[treatment].astype(float), df[group], df[time]
    changed = d != d.groupby(g).transform("first")
    switch = t.where(changed).groupby(g).transform("min")
    seen_before = (t == switch - 1).groupby(g).transform("any")
    undated = switch.notna() & ~seen_before
    if not undated.any():
        return df, 0
    keep = ~(undated & (t >= switch))
    return df.loc[keep].reset_index(drop=True), int(g[undated].nunique())
