"""Stata ``psmatch2 ..., noreplacement``: one-to-one matching without replacement.

``sp.psmatch2(replace=False)`` reaches this module when Stata's rule applies
(one neighbour, the propensity-score distance, the default standard error;
see ``_psmatch2_options.check_noreplace_trim``).

The rule
--------
Only units on common support take part. The treated are visited once, in
order of their score (ascending, or descending with ``descending=True``),
ties in data order. The controls are lined up the same way. A cursor starts
at the first control in line and afterwards sits on the control matched
last. Each treated unit takes the closest free control at or after the
cursor. Of two equally close controls it takes the one earlier in line.
Only when every control from the cursor on is taken does it look back, at
the free controls before the cursor, and take the closest of those (of two
equally close, the one nearer the cursor). The pair is kept when the score
distance is strictly smaller than ``caliper``. Otherwise the treated unit
is set off support, the control stays free and the cursor stays where it
was. A treated unit that finds no free control is off support as well. A
missing score matches nothing.

This is not "the nearest free control". A free control behind the cursor
can be closer than the one taken. In the black-box runs below the two rules
pair the units differently in 151 of 480 runs, and Stata follows this one.

The ATT is the mean of ``y_i - y_j(i)`` over the matched treated. Its
standard error is psmatch2's default one (``_matched_frame.psmatch2_se``)
with every used control weighted once.

Provenance
----------
Written clean-room on 2026-12-17. The sources were:

* the ``psmatch2`` help file (version 4.0.12, as ``which psmatch2``
  reports it): the options ``noreplacement``, ``descending`` and
  ``caliper()``; what ``_support``, ``_weight``, ``_n1`` and ``_pdif``
  hold; the remark that the sort order matters when scores tie;
* ``psmatch2`` 4.0.12 under Stata 18 MP run as a black box, reading only
  ``r()`` and the variables it creates. 60 datasets of 8 to 79 units with
  untied scores, each under 8 option sets (``descending``, ``caliper()``
  of 0.02 / 0.05 / 0.1, ``common``): 480 runs, identical pairs and support
  flags, ``r(att)`` to 7e-16. A caliper equal to the distance is no match
  (0.25 against 0.25);
* the previous StatsPAI module, called as a black box on 12,872 probes
  (every function, sizes up to 60,000, ties, missing scores, empty arms,
  more treated than controls). This module returns the same values on
  every probe.

Neither ``psmatch2.ado`` nor the body of the previous module was read.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from . import _matched_frame as _mf

_RULE = "psmatch2 sequential sweep"
# Bookkeeping of the with-replacement fit; it does not describe this one.
_TIE_KEYS = ("n_units_with_tied_matches", "n_tied_matches_left_out")


class _FreeSlots:
    """Positions ``0 .. n-1``; find the nearest free one in either direction.

    Two forests with path halving, so a run of taken positions is skipped in
    near-constant time.
    """

    def __init__(self, n: int) -> None:
        self._n = n
        self._up = list(range(n + 1))  # n means "none"
        self._down = list(range(n + 1))  # slot k stands for position k - 1

    def first_from(self, j: int) -> int:
        """Smallest free position ``>= j``, or ``n``."""
        up = self._up
        while up[j] != j:
            up[j] = up[up[j]]
            j = up[j]
        return j

    def last_upto(self, j: int) -> int:
        """Largest free position ``<= j``, or ``-1``."""
        down = self._down
        k = j + 1
        while down[k] != k:
            down[k] = down[down[k]]
            k = down[k]
        return k - 1

    def take(self, j: int) -> None:
        self._up[j] = j + 1
        self._down[j + 1] = j


def _edge_of_ties(c: List[float], p: float, lo: int, hi: int, *, first: bool) -> int:
    """End of the run of controls as close to ``p`` as the one at the far end.

    On ``[lo, hi]`` the distance to ``p`` is monotone. With ``first=True`` it
    falls along the run (controls below ``p``) and the answer is the smallest
    index as close as ``c[hi]``. With ``first=False`` it rises (controls at or
    above ``p``) and the answer is the largest index as close as ``c[lo]``.
    Distinct scores can be equally far once the difference is rounded.
    """
    target = abs(c[hi] - p) if first else abs(c[lo] - p)
    if first:
        while lo < hi:
            mid = (lo + hi) // 2
            if abs(c[mid] - p) <= target:
                hi = mid
            else:
                lo = mid + 1
        return lo
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if abs(c[mid] - p) <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _ahead(
    c: List[float], m: int, p: float, q: int, cursor: int, free: _FreeSlots
) -> int:
    """Closest free control in ``[cursor, m)``; the earliest of equals."""
    above = free.first_from(max(q, cursor))
    if above >= m:
        above = -1
    below = free.last_upto(q - 1) if q > cursor else -1
    if below >= cursor:
        start = _edge_of_ties(c, p, cursor, below, first=True)
        below = free.first_from(start)
    else:
        below = -1
    if below < 0:
        return above
    if above < 0 or abs(c[below] - p) <= abs(c[above] - p):
        return below
    return above


def _behind(c: List[float], p: float, q: int, cursor: int, free: _FreeSlots) -> int:
    """Closest free control in ``[0, cursor)``; of equals, the latest."""
    split = min(q, cursor)
    below = free.last_upto(split - 1) if split > 0 else -1
    above = free.first_from(split)
    if above >= cursor:
        above = -1
    if above >= 0:
        end = _edge_of_ties(c, p, above, cursor - 1, first=False)
        above = free.last_upto(end)
    if above < 0:
        return below
    if below < 0 or abs(c[above] - p) <= abs(c[below] - p):
        return above
    return below


def _sweep(ps: np.ndarray, n0: int, caliper: float) -> np.ndarray:
    """Run the matching pass.

    ``ps`` holds the ``n0`` control scores followed by the treated scores,
    each block in sweep order: sorted, ascending or descending, with missing
    scores at the end (what :func:`psmatch2_noreplace` passes). Returns, for
    each treated score in block order, the position of its control within
    the control block, or ``-1`` when it has none.
    """
    scores = np.asarray(ps, dtype=float)
    controls = scores[:n0]
    treated = scores[n0:]
    pick = np.full(treated.size, -1, dtype=np.int64)
    if n0 == 0 or treated.size == 0:
        return pick
    m = int(np.count_nonzero(~np.isnan(controls)))
    if m > 1 and controls[0] > controls[m - 1]:
        # A descending line: flip the sign so it ascends. Distances and
        # positions stay exactly as they were.
        controls = -controls
        treated = -treated
    c = controls.tolist()
    free = _FreeSlots(n0)
    cursor = 0
    for i, p in enumerate(treated.tolist()):
        if p != p:  # missing score
            continue
        q = bisect_left(c, p, 0, m)
        if free.first_from(cursor) < n0:
            j = _ahead(c, m, p, q, cursor, free)
        else:
            j = _behind(c, p, q, cursor, free)
        if j < 0 or not abs(c[j] - p) < caliper:
            continue
        free.take(j)
        pick[i] = j
        cursor = j
    return pick


def psmatch2_noreplace(
    pscore: np.ndarray,
    treated: np.ndarray,
    y: Optional[np.ndarray],
    *,
    support: np.ndarray,
    descending: bool = False,
    caliper: Optional[float] = None,
) -> Dict[str, object]:
    """psmatch2's ``noreplacement`` matching on positional arrays.

    Parameters
    ----------
    pscore : ndarray
        Score of each unit.
    treated : ndarray
        1 for treated units, 0 for controls (any other value takes no part).
    y : ndarray or None
        Outcome. Without it no ATT is formed.
    support : ndarray
        Units allowed to match (common support before matching).
    descending : bool, default False
        Visit the treated and line up the controls from the highest score.
    caliper : float, optional
        Largest score distance (exclusive) of a pair.

    Returns
    -------
    dict
        ``support`` (bool; matched treated, and the controls that were on
        support), ``weight`` (1 for matched treated and used controls, NaN
        otherwise), ``n1`` (1-based row of the control, matched treated
        only), ``nn`` (1 for matched treated, else 0), ``pdif`` (score
        distance), ``matched_y``, ``n_matched_treated``; with an outcome also
        ``att``, ``se_att`` and ``n_treated_on_support``.
    """
    score = np.asarray(pscore, dtype=float)
    arm = np.asarray(treated, dtype=float)
    on = np.asarray(support).astype(bool)
    key = -score if descending else score

    def in_line(rows: np.ndarray) -> np.ndarray:
        return rows[np.argsort(key[rows], kind="stable")]

    controls = in_line(np.flatnonzero(on & (arm == 0)))
    treated_rows = in_line(np.flatnonzero(on & (arm == 1)))
    limit = np.inf if caliper is None else float(caliper)
    pick = _sweep(
        np.concatenate([score[controls], score[treated_rows]]), controls.size, limit
    )

    hit = pick >= 0
    rows_t = treated_rows[hit]
    rows_c = controls[pick[hit]]
    on[treated_rows[~hit]] = False

    n = score.size
    weight = np.full(n, np.nan)
    weight[rows_t] = 1.0
    weight[rows_c] = 1.0
    n1 = np.full(n, np.nan)
    n1[rows_t] = rows_c + 1
    nn = np.zeros(n)
    nn[rows_t] = 1.0
    pdif = np.full(n, np.nan)
    pdif[rows_t] = np.abs(score[rows_t] - score[rows_c])
    matched_y = np.full(n, np.nan)
    out: Dict[str, object] = {
        "support": on,
        "weight": weight,
        "n1": n1,
        "nn": nn,
        "pdif": pdif,
        "matched_y": matched_y,
        "n_matched_treated": int(rows_t.size),
    }
    if y is None:
        return out
    outcome = np.asarray(y, dtype=float)
    matched_y[rows_t] = outcome[rows_c]
    matched_t = np.zeros(n, dtype=bool)
    matched_t[rows_t] = True
    effect = outcome[matched_t] - matched_y[matched_t]
    out["att"] = float(np.mean(effect)) if effect.size else float("nan")
    out["se_att"] = _mf.psmatch2_se(outcome, arm, on, weight)
    out["n_treated_on_support"] = int(rows_t.size)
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
    """Replace a with-replacement psmatch2 fit by the ``noreplacement`` one.

    Rewrites the matched-frame columns (``_support`` ``_weight`` ``_n1``
    ``_nn`` ``_pdif``, and ``_y`` when there is an outcome) and the
    counts in ``model_info``. With an outcome it also sets ``estimate``,
    ``se``, ``pvalue`` and ``ci`` (normal, level ``1 - alpha``) on
    ``result``; they are NaN when the standard error is not positive.
    ``matched`` and ``model_info`` are not modified.
    """
    res = psmatch2_noreplace(
        matched[_mf.COL_PSCORE].to_numpy(dtype=float),
        matched[_mf.COL_TREATED].to_numpy(dtype=float),
        y,
        support=support,
        descending=descending,
        caliper=caliper,
    )
    on = np.asarray(res["support"])
    frame = matched.copy()
    frame[_mf.COL_SUPPORT] = on.astype(float)
    frame[_mf.COL_WEIGHT] = res["weight"]
    frame[_mf.neighbor_col(1)] = res["n1"]
    frame[_mf.COL_NN] = res["nn"]
    frame[_mf.COL_PDIF] = res["pdif"]
    if y is not None:
        frame[_mf.COL_Y] = res["matched_y"]

    info = dict(model_info)
    for key in _TIE_KEYS:
        info.pop(key, None)
    info.update(
        {
            "replace": False,
            "noreplacement_rule": _RULE,
            "descending": bool(descending),
            "n_matched_treated": res["n_matched_treated"],
            "n_treated_on_support": res["n_matched_treated"],
            "n_on_support": int(on.sum()),
        }
    )
    if y is None:
        return frame, info

    att = float(res["att"])  # type: ignore[arg-type]
    se = float(res["se_att"])  # type: ignore[arg-type]
    result.estimate = att
    result.se = se
    if np.isfinite(se) and se > 0:
        crit = float(stats.norm.ppf(1 - alpha / 2))
        result.pvalue = float(2 * stats.norm.sf(abs(att / se)))
        result.ci = (att - crit * se, att + crit * se)
    else:
        result.pvalue = float("nan")
        result.ci = (float("nan"), float("nan"))
    return frame, info
