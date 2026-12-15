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

from typing import List, Optional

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
