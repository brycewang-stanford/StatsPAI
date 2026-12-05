"""Matched-set ids for nearest-neighbour matching without replacement.

Without replacement every control serves at most one treated unit, so the
matched sample splits into disjoint sets (a treated unit and its controls).
``_subclass`` numbers them 1, 2, ... over the matched treated units in data
order and gives each control the number of its treated unit; units outside
the matched sample are missing. This is R ``MatchIt``'s ``subclass`` from
``match.data()`` (checked against MatchIt 4.7.2), the cluster variable of
the matched-set standard errors its documentation recommends
(``sandwich::vcovCL(fit, cluster = ~subclass)``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

COL_SUBCLASS = "_subclass"

__all__ = ["COL_SUBCLASS", "matched_set_ids"]


def matched_set_ids(
    n: int,
    idx_t: np.ndarray,
    idx_c: np.ndarray,
    matches: Sequence[np.ndarray],
) -> np.ndarray:
    """Matched-set number of each of the ``n`` estimation rows.

    ``matches[i]`` holds positions into ``idx_c`` of the controls matched
    to ``idx_t[i]`` (positions into ``0..n-1``). Sets are numbered by the
    data position of their treated unit; rows in no set get ``NaN``.
    """
    out = np.full(n, np.nan, dtype=float)
    idx_t = np.asarray(idx_t, dtype=int)
    idx_c = np.asarray(idx_c, dtype=int)
    set_no = 0
    for i in np.argsort(idx_t, kind="stable"):
        m = np.asarray(matches[i], dtype=int)
        if m.size == 0:
            continue
        set_no += 1
        out[idx_t[i]] = set_no
        ctrl = idx_c[m]
        if np.any(np.isfinite(out[ctrl])):
            raise RuntimeError(  # pragma: no cover - guarded by replace=False
                "matched_set_ids: a control belongs to two matched sets; "
                "matched-set ids are defined only without replacement."
            )
        out[ctrl] = set_no
    return out
