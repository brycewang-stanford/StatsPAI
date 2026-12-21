"""The Rambachan-Roth path of :func:`statspai.sensitivity_rr`.

``sp.sensitivity_rr`` returns the Rambachan-Roth (2023) confidence sets by
default. They are computed by the native HonestDiD implementation behind
:func:`sp.honest_did` (the Andrews-Roth-Pakes conditional test and its hybrids
over ``Delta^RM`` / ``Delta^SDRM``, the fixed-length interval and the
conditional sets over ``Delta^SD``); this module only lays out the grid and
the target, calls that implementation once and reads its table back. The
legacy linear-extrapolation band (``method='C-LF'``) stays in
``pretrends.py``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._honest_common import (
    _RESTRICTION_LABEL,
    _coerce_l_vec,
    _extract_event_study,
    _resolve_restriction,
)


def _target_moments(result: Any, e: Optional[int], l_vec: Any) -> tuple:
    """``(theta_hat, se_hat)`` of the target ``l' beta_post`` (or period ``e``).

    The same quantities :func:`sp.honest_did` builds its set around: from the
    joint event-study covariance when it is recoverable, otherwise from the
    event-study table (and then ``honest_did`` falls back and warns).
    """
    from ._flci import event_study_moments

    moments = event_study_moments(result)
    if moments is not None:
        b, S, t = moments
        pm = t >= 0
        post_t = t[pm]
        lv = (
            _coerce_l_vec(l_vec, post_t)
            if l_vec is not None
            else (post_t == e).astype(float)
        )
        return float(lv @ b[pm]), float(np.sqrt(lv @ S[np.ix_(pm, pm)] @ lv))
    es = _extract_event_study(result)
    post = es[es["relative_time"] >= 0].sort_values("relative_time")
    if l_vec is not None:
        lv = _coerce_l_vec(l_vec, post["relative_time"].to_numpy(dtype=int))
        theta = float(lv @ post["att"].to_numpy(dtype=float))
        return theta, float(np.sqrt(lv**2 @ post["se"].to_numpy(dtype=float) ** 2))
    row = post[post["relative_time"] == e]
    if row.empty:
        return float("nan"), float("nan")
    return float(row["att"].iloc[0]), float(row["se"].iloc[0])


def rr_sensitivity_table(
    result: Any,
    *,
    mbar: Optional[np.ndarray],
    method: str,
    honestdid_method: Optional[str],
    alpha: float,
    n_grid: int,
    e: Optional[int],
    l_vec: Any,
    seed: int,
) -> Dict[str, Any]:
    """Run the native Rambachan-Roth set over a grid and return its pieces.

    Returns a dict with ``grid``, ``lower``, ``upper``, ``att``, ``att_se``,
    ``restriction``, ``honestdid_method``, ``interval`` and ``table`` (the
    :func:`sp.honest_did` frame, attrs included).
    """
    from .honest_did import honest_did

    family, hm, _, _ = _resolve_restriction(method, honestdid_method, None, None)
    target_lv = "average" if (l_vec is None and e is None) else l_vec
    e_target = 0 if e is None else int(e)
    att, att_se = _target_moments(
        result, e_target if target_lv is None else None, target_lv
    )
    if mbar is None:
        if family == "smoothness":
            # sp.honest_did's range for Delta^SD (M in outcome units per
            # period squared): 0 to three standard errors of the target.
            if not np.isfinite(att_se) or att_se <= 0:
                raise MethodIncompatibility(
                    "sensitivity_rr: cannot lay out the default M grid, the "
                    "target's standard error is not positive.",
                    recovery_hint="Pass Mbar=[...] explicitly.",
                    diagnostics={"att_se": att_se},
                )
            grid = np.linspace(0.0, 3.0 * att_se, n_grid)
        else:
            # HonestDiD's Mbarvec spans 0 to 2 (a ratio to the largest
            # pre-period violation).
            grid = np.linspace(0.0, 2.0, n_grid)
    else:
        grid = np.asarray(mbar, dtype=float)
    table: pd.DataFrame = honest_did(
        result,
        e=e_target,
        m_grid=[float(m) for m in grid],
        method=method,
        alpha=alpha,
        honestdid_method=hm,
        l_vec=target_lv,
        seed=seed,
        breakdown=False,
    )
    return {
        "grid": table["M"].to_numpy(dtype=float),
        "lower": table["ci_lower"].to_numpy(dtype=float),
        "upper": table["ci_upper"].to_numpy(dtype=float),
        "att": att,
        "att_se": att_se,
        "restriction": _RESTRICTION_LABEL[family],
        "honestdid_method": hm,
        "interval": table.attrs.get("interval"),
        "table": table,
    }
