"""Stata ``psmatch2 ..., noreplacement [descending]``: the sequential sweep.

``psmatch2`` matches without replacement by one pass over the data sorted
on ``(_support desc, _treated, _pscore, data order)`` (``descending`` sorts
on ``-_pscore`` instead). The on-support controls come first, then the
on-support treated. Each treated unit, in that order, searches the
controls from a running position ``jmatch`` in one direction only
(forward, i.e. towards larger positions, until the running position
reaches the last control), skipping controls already used, and stops as
soon as the distance grows. Equal distances keep the first one met. After
a match the running position moves to the next unused control in the
search direction; when it leaves the control block the sweep ends and the
remaining treated units are unmatched (off support).

This is not the greedy "nearest unused control" rule: because the search
never turns back, a treated unit can miss a closer unused control behind
the running position, and the treated units at the end of the sweep go
unmatched once the controls ahead of the position are used up.

Ported from ``match_pscore`` / ``next_unmatched`` in ``psmatch2.ado``
4.0.12 (Leuven and Sianesi) and pinned to Stata 18 output
(``tests/test_book_dec08_matching_a.py``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from . import _matched_frame as _mf


def _sweep(ps: np.ndarray, n0: int, caliper: float) -> np.ndarray:
    """Run the sweep on scores laid out as ``[controls..., treated...]``.

    ``ps`` holds the on-support controls (positions ``0..n0-1``) followed
    by the on-support treated, each block already in psmatch2's sort
    order. Returns, for each treated position ``n0 + k``, the position of
    its control or ``-1``.
    """
    n = ps.size
    j0, j1 = 0, n0 - 1
    used = np.zeros(n, dtype=bool)
    match = np.full(n - n0, -1, dtype=np.int64)
    if n0 == 0:
        return match

    def next_unused(j: int, forward: bool) -> int:
        while True:
            j = j + 1 if forward else j - 1
            if j < j0 or j > j1 or not used[j]:
                return j

    forward = True
    jmatch = j0
    i = n0
    while i <= n - 1 and j0 <= jmatch <= j1:
        j = jmatch
        dif1 = abs(ps[i] - ps[j])
        while j0 <= j < j1:
            j = next_unused(j, forward)
            if j < j0 or j > j1:
                break
            dif0 = dif1
            dif1 = abs(ps[i] - ps[j])
            if dif1 > dif0:
                break
            if dif1 < dif0:
                jmatch = j
        matched = abs(ps[i] - ps[jmatch]) < caliper
        if matched:
            used[jmatch] = True
            match[i - n0] = jmatch
        if jmatch == j1 and i < n - 1:
            forward = False
        if matched:
            jmatch = next_unused(jmatch, forward)
        i += 1
    return match


def psmatch2_noreplace(
    pscore: np.ndarray,
    treated: np.ndarray,
    y: Optional[np.ndarray],
    *,
    support: np.ndarray,
    descending: bool = False,
    caliper: Optional[float] = None,
) -> Dict[str, object]:
    """psmatch2 ``neighbor(1) noreplacement`` on the estimation sample.

    Parameters
    ----------
    pscore, treated : ndarray
        Score and 0/1 treatment, positional over the estimation sample in
        data order (the order breaks ties in the score, as in psmatch2).
    y : ndarray or None
        Outcome; ``None`` builds the matched frame only.
    support : ndarray of bool
        Common support before matching (``common`` / ``trim()``). Treated
        units left without a match are taken off support, as psmatch2 does.
    descending : bool
        psmatch2 ``descending``: sort on the score from largest to smallest.
    caliper : float, optional
        A match needs a score distance strictly below it.

    Returns
    -------
    dict
        ``support``, ``weight``, ``n1``, ``nn``, ``pdif``, ``matched_y``
        (positional), and with ``y`` the ``att`` / ``se_att`` (psmatch2's
        analytic SE) / ``n_treated_on_support``.
    """
    p = np.asarray(pscore, dtype=float)
    t = np.asarray(treated).astype(int)
    support = np.asarray(support, dtype=bool).copy()
    n = p.size
    cal = np.inf if caliper is None else float(caliper)
    key = -p if descending else p
    pos = np.arange(n)
    ctl = pos[(t == 0) & support]
    trt = pos[(t == 1) & support]
    ctl = ctl[np.lexsort((ctl, key[ctl]))]
    trt = trt[np.lexsort((trt, key[trt]))]
    layout = np.concatenate([ctl, trt])
    found = _sweep(p[layout], ctl.size, cal)

    weight = np.full(n, np.nan)
    n1 = np.full(n, -1, dtype=np.int64)
    nn = np.zeros(n)
    matched_y = np.full(n, np.nan)
    yv = None if y is None else np.asarray(y, dtype=float)
    for k, row in enumerate(trt):
        if found[k] < 0:
            support[row] = False
            continue
        c = int(ctl[found[k]])
        n1[row] = c
        nn[row] = 1.0
        weight[row] = 1.0
        weight[c] = 1.0
        if yv is not None:
            matched_y[row] = yv[c]

    obs_id = np.arange(1, n + 1, dtype=float)
    has = n1 >= 0
    safe = np.clip(n1, 0, None)
    out: Dict[str, object] = {
        "support": support,
        "weight": weight,
        "n1": np.where(t == 1, np.where(has, obs_id[safe], np.nan), np.nan),
        "nn": np.where(t == 1, nn, 0.0),
        "pdif": np.where(has, np.abs(p - p[safe]), np.nan),
        "matched_y": np.where((t == 1) & support, matched_y, np.nan),
        "n_matched_treated": int(has.sum()),
    }
    if yv is not None:
        tr_on = (t == 1) & support
        if not tr_on.any():
            out["att"] = float("nan")
            out["se_att"] = float("nan")
        else:
            out["att"] = float(np.mean(yv[tr_on] - matched_y[tr_on]))
            out["se_att"] = _mf.psmatch2_se(yv, t, support, weight)
        out["n_treated_on_support"] = int(tr_on.sum())
    return out


def apply_noreplace(
    result: Any,
    matched: pd.DataFrame,
    model_info: Dict[str, Any],
    *,
    y: Optional[np.ndarray],
    support: np.ndarray,
    descending: bool,
    caliper: Optional[float],
    alpha: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replace a with-replacement assignment by psmatch2's noreplacement one.

    ``matched`` is the psmatch2 matched frame of an ``sp.match`` run on the
    same sample; its matching columns and ``result``'s estimate, standard
    error, p-value and interval are overwritten (psmatch2's analytic SE).
    """
    pscore = matched[_mf.COL_PSCORE].to_numpy(dtype=float)
    treated = matched[_mf.COL_TREATED].to_numpy(dtype=float).astype(int)
    res = psmatch2_noreplace(
        pscore,
        treated,
        y,
        support=support,
        descending=descending,
        caliper=caliper,
    )
    matched = matched.copy()
    extra = [c for c in matched.columns if c.startswith("_n") and c[2:].isdigit()]
    matched = matched.drop(columns=[c for c in extra if c != _mf.neighbor_col(1)])
    matched[_mf.COL_SUPPORT] = np.asarray(res["support"], dtype=float)
    matched[_mf.COL_WEIGHT] = res["weight"]
    matched[_mf.neighbor_col(1)] = res["n1"]
    matched[_mf.COL_NN] = res["nn"]
    matched[_mf.COL_PDIF] = res["pdif"]
    if y is not None:
        matched[_mf.COL_Y] = res["matched_y"]
    info = {
        k: v
        for k, v in model_info.items()
        if k not in ("n_units_with_tied_matches", "n_tied_matches_left_out")
    }
    on = np.asarray(res["support"], dtype=bool)
    info.update(
        {
            "replace": False,
            "noreplacement_rule": "psmatch2 sequential sweep",
            "descending": bool(descending),
            "n_matched_treated": res["n_matched_treated"],
            "n_treated_on_support": int(np.sum(on & (treated == 1))),
            "n_on_support": int(np.sum(on)),
        }
    )
    if y is not None:
        att = float(res["att"])  # type: ignore[arg-type]
        se = float(res["se_att"])  # type: ignore[arg-type]
        crit = float(stats.norm.ppf(1 - alpha / 2))
        result.estimate = att
        result.se = se
        if np.isfinite(se) and se > 0:
            result.pvalue = float(2 * stats.norm.sf(abs(att / se)))
            result.ci = (att - crit * se, att + crit * se)
        else:
            result.pvalue = float("nan")
            result.ci = (float("nan"), float("nan"))
    return matched, info
