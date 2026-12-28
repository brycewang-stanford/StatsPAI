"""Assemble Stata ``psmatch2``-style post-matching variables.

After propensity-score matching, Stata's ``psmatch2`` writes a handful of
per-observation variables back into the dataset so the analyst can run
post-matching balance tests, plot the matched propensity score distribution,
and estimate frequency-weighted PSM-DID regressions.  The discrete-neighbour
columns (``_n1`` … ``_nk``, ``_nn``, ``_pdif``) are nearest-neighbour only;
kernel and radius matching emit ``_weight`` / ``_y`` without those columns:

================  ====================================================
Variable          Meaning
================  ====================================================
``_id``           Running observation id over the estimation sample.
``_treated``      Treatment indicator (1 treated, 0 control).
``_pscore``       Estimated propensity score.
``_support``      Common-support indicator (1 on support, 0 off).
``_weight``       Frequency weight of the observation in the matched
                  sample.  Treated-on-support = 1; a control used as a
                  match accumulates the share(s) assigned to it; rows
                  outside the matched sample are missing (``NaN``).
``_n1`` … ``_nK`` ``_id`` of the matched controls, nearest first and
                  ties by ``_id`` (treated rows only).  Every member of
                  the match set is listed: ``K`` is the largest match
                  set, which exceeds ``k`` when ``ties='all'`` meets
                  equally close controls; shorter sets are padded with
                  ``NaN`` (Stata ``teffects psmatch, generate()``).
``_nn``           Number of matched controls (0 on control rows, like
                  psmatch2).
``_pdif``         |Δ propensity score| between a treated unit and its
                  *nearest* matched control (treated rows only).
``_y``            Mean outcome of the matched control(s) (treated rows
                  only); emitted only when an outcome is supplied.
================  ====================================================

The per-row semantics were verified against Stata 18 ``psmatch2`` (Leuven &
Sianesi 2003): treated rows carry ``_weight = 1``; a control's ``_weight``
is the sum of the ``1/k`` shares it receives across the treated units that
matched it; ``_pdif`` is the propensity-score gap to the *nearest* match
only (it is identical under ``neighbor(1)`` and ``neighbor(2)``); and the
ATT equals the weighted mean of ``y - _y`` over treated rows.  Stata's
``_id`` is an internal sort key, so absolute ``_id`` / ``_n{j}`` *labels*
need not coincide with psmatch2's — but they reference the same physical
observations and every ``_weight`` / ``_pscore`` / ``_pdif`` value matches
row-for-row.

This module is intentionally *pure bookkeeping*: it takes the match
assignments that the estimator already computed for its point estimate and
turns them into the columns above.  It never re-runs matching and never
touches the ATT, so attaching a matched frame to an existing estimator is
numerically inert.

References
----------
Leuven, E. and Sianesi, B. (2003). PSMATCH2: Stata module to perform full
    Mahalanobis and propensity score matching, common support graphing, and
    covariate imbalance testing.  Statistical Software Components S432001,
    Boston College Department of Economics.
Rosenbaum, P.R. and Rubin, D.B. (1983). Biometrika, 70(1), 41-55.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar, cast

import numpy as np
import pandas as pd

from ._neighbor_order import nearest_first, neighbor_width

_Fn = TypeVar("_Fn", bound=Callable[..., Any])

# Stata-faithful column names (psmatch2).  Kept in one place so the public
# functions, the result object and the tests all agree on the spelling.
COL_ID = "_id"
COL_TREATED = "_treated"
COL_PSCORE = "_pscore"
COL_SUPPORT = "_support"
COL_WEIGHT = "_weight"
COL_NN = "_nn"
COL_PDIF = "_pdif"
COL_Y = "_y"
#: Cell label for stratification / CEM frames (no psmatch2 analogue; Stata's
#: ``pscore``/``cem`` packages call it ``block`` and ``cem_strata``).
COL_STRATUM = "_stratum"


def neighbor_col(j: int) -> str:
    """Name of the ``_n{j}`` neighbour column (1-based)."""
    return f"_n{j}"


def common_support_mask(
    pscore: np.ndarray,
    treated: np.ndarray,
    *,
    rule: str = "minmax",
) -> np.ndarray:
    """Common-support indicator over a propensity-score vector.

    Parameters
    ----------
    pscore : ndarray
        Estimated propensity scores (positional, length ``n``).
    treated : ndarray
        0/1 treatment indicator aligned with ``pscore``.
    rule : {'minmax', 'none'}, default 'minmax'
        ``'minmax'`` follows psmatch2's ``comsup``: a *treated* unit is on
        support iff its propensity score lies within the [min, max] range of
        the *control* scores; controls are always on support.  ``'none'``
        marks every observation on support.

    Returns
    -------
    ndarray of bool
    """
    pscore = np.asarray(pscore, dtype=float)
    treated = np.asarray(treated)
    if rule == "none":
        return np.ones(len(pscore), dtype=bool)
    if rule != "minmax":
        raise ValueError(f"rule must be 'minmax' or 'none', got {rule!r}")

    ctrl = treated == 0
    if not np.any(ctrl):
        return np.ones(len(pscore), dtype=bool)
    lo = float(np.min(pscore[ctrl]))
    hi = float(np.max(pscore[ctrl]))
    on = np.ones(len(pscore), dtype=bool)
    trt = treated == 1
    on[trt] = (pscore[trt] >= lo) & (pscore[trt] <= hi)
    return on


def psmatch2_se(
    outcome: np.ndarray,
    treated: np.ndarray,
    support: np.ndarray,
    weight: np.ndarray,
) -> float:
    """Stata ``psmatch2`` default analytic ATT standard error.

    The formula is the one the ``psmatch2`` help file states for its
    default standard error (independent observations, fixed matching
    weights, homoskedastic outcomes within each arm; Lechner 2001)::

        se = sqrt( Var(Y | matched treated) / N1
                   + sum_j w_j^2 / N1^2 * Var(Y | matched controls) )

    Clean-room implementation; the reading of each term below was pinned
    by running ``psmatch2`` as a black box and rebuilding ``r(seatt)``
    from the variables it leaves behind (``docs/dev/cleanroom/psmatch2.md``):

    * the matched treated are the treated units on common support, and
      ``N1`` is their number;
    * the matched controls are the controls with a non-missing matching
      weight (a weight of zero still counts), whatever their support flag;
    * both variances are the unweighted sample variances (divisor
      ``n - 1``), and ``w_j`` is the control's total matching weight.

    It conditions on the matching weights and on the propensity score, so
    it ignores the estimation of either.  Nearest-neighbour, kernel and
    radius matching all reach it through the same weight column.

    Parameters
    ----------
    outcome : ndarray
        Outcome values (positional, length ``n``).
    treated : ndarray
        0/1 treatment indicator.
    support : ndarray
        Common-support flag (1/0 or bool).
    weight : ndarray
        The ``_weight`` column (``NaN`` outside the matched sample).

    Returns
    -------
    float
        The analytic SE, or ``nan`` when it cannot be formed: fewer than
        two matched treated or fewer than two matched controls, or a
        missing outcome among them.

    References
    ----------
    [@lechner2001identification]
    """
    y = np.asarray(outcome, dtype=float)
    arm = np.asarray(treated, dtype=float)
    on_support = np.asarray(support).astype(bool)
    w = np.asarray(weight, dtype=float)

    matched_treated = (arm == 1) & on_support
    matched_controls = (arm == 0) & np.isfinite(w)
    n1 = int(np.sum(matched_treated))
    if n1 < 2 or int(np.sum(matched_controls)) < 2:
        return float("nan")
    var_treated = np.var(y[matched_treated], ddof=1)
    var_controls = np.var(y[matched_controls], ddof=1)
    sum_sq_weights = np.sum(w[matched_controls] ** 2)
    return float(np.sqrt(var_treated / n1 + var_controls * sum_sq_weights / n1**2))


def _within_group_self_outcome_reference(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    n_ai_matches: int,
) -> np.ndarray:
    """Literal O(n^2 log n) definition of ``_self_y``, kept as a test oracle.

    :func:`_within_group_self_outcome` is the fast implementation actually
    used.  This one states the rule directly -- for every unit, stably sort
    the same-arm units by propensity distance and average the first ``J``
    outcomes -- so the equivalence test has something to compare against
    that is obviously correct rather than merely fast.
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    ps = np.asarray(pscore, dtype=float)
    n = len(y)
    self_y = np.full(n, np.nan)
    j = max(int(n_ai_matches), 1)
    for g in (0, 1):
        idx = np.where(t == g)[0]
        if len(idx) < 2:
            continue
        for i in idx:
            others = idx[idx != i]
            order = np.argsort(np.abs(ps[i] - ps[others]), kind="stable")
            knn = others[order[: min(j, len(others))]]
            self_y[i] = float(np.mean(y[knn]))
    return self_y


def _within_group_self_outcome(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    n_ai_matches: int,
) -> np.ndarray:
    """psmatch2's ``_self_y``: mean outcome of the J nearest *same-group* units.

    For every unit, the ``n_ai_matches`` nearest neighbours **within its own
    treatment arm** (by propensity-score distance) are found and their
    outcomes averaged.  This is the conditional-mean estimate used by the
    Abadie-Imbens (2006) variance to gauge the within-cell outcome noise
    :math:`\\sigma^2(X)`.

    The selection rule is ``(distance ascending, original index ascending)``
    -- a stable sort of the same-arm units by ``|p_i - p_k|``, ties broken by
    position in the arm, which is ascending original index.

    Implementation.  Sorting each arm by propensity score once turns the
    neighbour search into an outward walk from each unit's own rank, because
    in one dimension sorted order *is* distance order.  The walk proceeds
    over **groups of equal propensity score**, not individual units: within
    one distance the rule takes units in ascending original index, and the
    units tied at a given distance can sit on *both* sides of the origin, so
    a left/right frontier comparison is not enough.  (Walking outward visits
    the left-hand ties in *descending* index order, which is what an earlier
    version of this function got wrong.)  Only the *set* of ``J`` neighbours
    matters, since their outcomes are averaged.

    This is roughly ``O(m log m + m·J)`` per arm rather than the
    ``O(m² log m)`` of the literal definition in
    :func:`_within_group_self_outcome_reference`, against which it is
    verified bit-identical (``tests/test_matching_self_outcome_equivalence.py``).
    That matters because it runs on every default ``sp.match`` call: at
    n = 16,000 the literal version took 12.5 s.
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    ps = np.asarray(pscore, dtype=float)
    n = len(y)
    self_y = np.full(n, np.nan)
    j = max(int(n_ai_matches), 1)

    for g in (0, 1):
        idx = np.where(t == g)[0]
        m = len(idx)
        if m < 2:
            continue
        # Stable sort keeps equal propensity scores in ascending original
        # index order -- the tie-break the rule needs, for free.
        order = np.argsort(ps[idx], kind="stable")
        s_idx = idx[order]
        s_ps = ps[s_idx]
        s_y = y[s_idx]

        # Collapse to groups of identical propensity score.
        is_new = np.empty(m, dtype=bool)
        is_new[0] = True
        np.not_equal(s_ps[1:], s_ps[:-1], out=is_new[1:])
        starts = np.flatnonzero(is_new)
        ends = np.append(starts[1:], m)
        vals = s_ps[starts]
        grp_of = np.cumsum(is_new) - 1
        n_grp = len(starts)
        take = min(j, m - 1)

        if take == 1 and bool(np.all(np.isfinite(s_ps))):
            # One neighbour needs no walk: it is the first other unit of the
            # unit's own score group or, for a unit alone at its score, the
            # first unit of the nearer adjacent group -- of the two, the one
            # earlier in the data when they are equally far.
            g_of = grp_of
            own = starts[g_of]
            rank = np.arange(m)
            in_group = np.where(rank != own, own, np.minimum(own + 1, m - 1))
            g_left = np.maximum(g_of - 1, 0)
            g_right = np.minimum(g_of + 1, n_grp - 1)
            gap_l = np.where(g_of > 0, vals[g_of] - vals[g_left], np.inf)
            gap_r = np.where(g_of < n_grp - 1, vals[g_right] - vals[g_of], np.inf)
            first_l, first_r = starts[g_left], starts[g_right]
            beside = np.where(
                gap_l < gap_r,
                first_l,
                np.where(
                    gap_r < gap_l,
                    first_r,
                    np.where(s_idx[first_l] < s_idx[first_r], first_l, first_r),
                ),
            )
            pick = np.where((ends - starts)[g_of] > 1, in_group, beside)
            self_y[s_idx] = s_y[pick]
            continue

        for r in range(m):
            gi = int(grp_of[r])
            need = take
            # Collected in (distance ascending, original index ascending)
            # order -- the reference's order -- so that the final np.mean
            # sums in the same sequence and agrees bit for bit.
            picked: List[np.ndarray] = []

            # Distance 0: the unit's own group, minus itself, already in
            # ascending original index order.
            lo_g, hi_g = int(starts[gi]), int(ends[gi])
            if hi_g - lo_g > 1:
                own = np.concatenate([s_y[lo_g:r], s_y[r + 1 : hi_g]])
                use = min(need, own.size)
                if use:
                    picked.append(own[:use])
                    need -= use

            left, right = gi - 1, gi + 1
            while need > 0:
                d_left = (vals[gi] - vals[left]) if left >= 0 else np.inf
                d_right = (vals[right] - vals[gi]) if right < n_grp else np.inf
                if d_left < d_right:
                    blocks = [(starts[left], ends[left])]
                    left -= 1
                elif d_right < d_left:
                    blocks = [(starts[right], ends[right])]
                    right += 1
                else:
                    # Tied distance on both sides: the two blocks are ranked
                    # together by original index, not by side.
                    blocks = [
                        (starts[left], ends[left]),
                        (starts[right], ends[right]),
                    ]
                    left -= 1
                    right += 1
                if len(blocks) == 1:
                    a0, b0 = blocks[0]
                    chunk = slice(int(a0), int(b0))
                    cand_y = s_y[chunk]
                else:
                    (a0, b0), (a1, b1) = blocks
                    cand_i = np.concatenate(
                        [s_idx[int(a0) : int(b0)], s_idx[int(a1) : int(b1)]]
                    )
                    cand_y = np.concatenate(
                        [s_y[int(a0) : int(b0)], s_y[int(a1) : int(b1)]]
                    )
                    cand_y = cand_y[np.argsort(cand_i, kind="stable")]
                use = min(need, cand_y.size)
                picked.append(cand_y[:use])
                need -= use
            chosen = picked[0] if len(picked) == 1 else np.concatenate(picked)
            self_y[s_idx[r]] = float(np.mean(chosen))
    return self_y


def _within_group_self_outcome_all_ties(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    n_ai_matches: int,
) -> np.ndarray:
    """``_self_y`` keeping every same-arm unit tied with the ``J``-th nearest.

    The neighbours of a unit are all other units of its arm whose distance
    is at most that of its ``J``-th nearest, so no unit is left out by its
    position in the data and the result does not depend on row order. With
    ``J = 1`` this is ``psmatch2 , ai(1) ties``: on ``MatchIt::lalonde`` the
    per-unit means equal its ``_self_re78`` to 2e-16
    (``tests/reference_parity/test_psm_ties_se_parity.py``). For ``J > 1``
    psmatch2 counts the ``J``-th neighbour twice when it is tied; this keeps
    each tied unit once.

    Units with the same score share every neighbour outside their own score
    group, so the outward walk runs once per group.
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    ps = np.asarray(pscore, dtype=float)
    self_y = np.full(len(y), np.nan)
    j = max(int(n_ai_matches), 1)
    for g in (0, 1):
        idx = np.where(t == g)[0]
        m = len(idx)
        if m < 2:
            continue
        order = np.argsort(ps[idx], kind="stable")
        s_idx = idx[order]
        s_ps = ps[s_idx]
        s_y = y[s_idx]
        is_new = np.empty(m, dtype=bool)
        is_new[0] = True
        np.not_equal(s_ps[1:], s_ps[:-1], out=is_new[1:])
        starts = np.flatnonzero(is_new)
        ends = np.append(starts[1:], m)
        vals = s_ps[starts]
        sizes = ends - starts
        sums = np.add.reduceat(s_y, starts)
        n_grp = len(starts)
        for gi in range(n_grp):
            own = int(sizes[gi]) - 1
            need = min(j, m - 1) - own
            ext_sum, ext_n = 0.0, 0
            left, right = gi - 1, gi + 1
            while need > 0:
                d_left = (vals[gi] - vals[left]) if left >= 0 else np.inf
                d_right = (vals[right] - vals[gi]) if right < n_grp else np.inf
                if d_left <= d_right:
                    ext_sum += sums[left]
                    ext_n += int(sizes[left])
                    need -= int(sizes[left])
                    left -= 1
                if d_right <= d_left:
                    ext_sum += sums[right]
                    ext_n += int(sizes[right])
                    need -= int(sizes[right])
                    right += 1
            rows = slice(int(starts[gi]), int(ends[gi]))
            self_y[s_idx[rows]] = (sums[gi] - s_y[rows] + ext_sum) / (own + ext_n)
    return self_y


def _self_outcome_distinct_origin(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    n_ai_matches: int,
    origin: np.ndarray,
    ties: str = "first",
) -> np.ndarray:
    """``_self_y`` when rows are replicas of fewer original observations.

    Frequency weights are computed by repeating rows. A replica of a row
    has the same score and the same outcome, so the nearest same-arm
    "neighbour" of every row would be its own copy and the squared gap that
    estimates :math:`\\sigma^2(X)` would be zero. The neighbours are
    therefore taken among the rows that stem from a *different* original
    observation (``origin`` labels the observation each row is a copy of),
    in the order of :func:`_within_group_self_outcome`: distance ascending,
    then position ascending, a replica counting as one neighbour. With one
    row per observation the two functions select the same neighbours.
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    ps = np.asarray(pscore, dtype=float)
    origin = np.asarray(origin)
    self_y = np.full(len(y), np.nan)
    j = max(int(n_ai_matches), 1)

    for g in (0, 1):
        idx = np.where(t == g)[0]
        if len(idx) == 0:
            continue
        # one entry per original observation, in order of first appearance
        _, first, inverse, freq = np.unique(
            origin[idx], return_index=True, return_inverse=True, return_counts=True
        )
        order = np.argsort(first, kind="stable")
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(len(order))
        u_ps, u_y = ps[idx[first[order]]], y[idx[first[order]]]
        u_freq = freq[order].astype(float)
        m = len(order)
        if m < 2:
            continue
        u_self = np.full(m, np.nan)
        for r in range(m):
            d = np.abs(u_ps - u_ps[r])
            d[r] = np.inf
            take = min(j, m - 1)
            kth = np.partition(d, take - 1)[take - 1]
            cand = np.flatnonzero(d <= kth)
            cand = cand[np.argsort(d[cand], kind="stable")]
            need = float(min(j, u_freq.sum() - u_freq[r]))
            if ties == "all":
                # every observation within the distance at which the
                # replicas reach J, each with all its replicas
                reach = int(np.searchsorted(np.cumsum(u_freq[cand]), need))
                keep = cand[d[cand] <= d[cand[min(reach, len(cand) - 1)]]]
                u_self[r] = float(
                    np.sum(u_freq[keep] * u_y[keep]) / np.sum(u_freq[keep])
                )
                continue
            got = np.minimum(
                u_freq[cand],
                np.maximum(need - np.cumsum(u_freq[cand]) + u_freq[cand], 0.0),
            )
            u_self[r] = float(np.sum(got * u_y[cand]) / need)
        self_y[idx] = u_self[rank[np.ravel(inverse)]]
    return self_y


def abadie_imbens_se(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    support: np.ndarray,
    weight: np.ndarray,
    n_ai_matches: int = 1,
    origin: Optional[np.ndarray] = None,
    self_outcome: Optional[np.ndarray] = None,
    ties: str = "first",
) -> float:
    """Abadie-Imbens (2006) heteroskedasticity-robust ATT standard error.

    The variance of the sample ATT in Abadie and Imbens (2006, eq. 14;
    ``abadie2006large``), with the conditional variance estimated from the
    ``J`` nearest same-arm units::

        sigma2_i = (J / (J+1)) · (Y_i − Ȳ_self_i)²          # σ²(X_i) estimate
        term_i   = sigma2_i · (D_i − (1 − D_i)·w_i)²        # on support
        se       = sqrt(Σ_i term_i) / N1

    Its output matches Stata ``psmatch2 , ai(J)`` digit for digit, with
    psmatch2 used as a black box (reference parity tests).

    where ``Ȳ_self_i`` is the mean outcome of the ``J`` nearest *same-arm*
    neighbours (:func:`_within_group_self_outcome`), ``w_i = max(_weight_i,
    0)`` is the matching weight, ``D_i`` the treatment indicator and ``N1``
    the number of treated on support.  Unlike :func:`psmatch2_se` (which
    assumes homoskedastic outcomes within arm), this allows ``σ²(X)`` to vary
    with the covariates.

    Parameters
    ----------
    outcome, treated, pscore, support, weight : ndarray
        Positional arrays over the estimation sample.  ``pscore`` drives the
        within-arm neighbour search; ``weight`` is the matched-sample
        ``_weight`` column (``NaN`` outside the matched sample).
    n_ai_matches : int, default 1
        Number of within-arm matches ``J`` (Stata's ``ai(J)``).
    origin : ndarray, optional
        The original observation each row is a replica of (frequency
        weights computed by repeating rows). The within-arm neighbours are
        then rows of other observations; see
        :func:`_self_outcome_distinct_origin`.
    self_outcome : ndarray, optional
        The mean outcome of each unit's ``J`` nearest same-arm units, found
        by the caller in the metric the matching ran on (a Mahalanobis or
        Euclidean distance). Omitted, they are found on ``pscore``, which
        is the matching metric of ``psmatch2 , ai(J)``.
    ties : {'first', 'all'}, default 'first'
        Same-arm units tied with the ``J``-th nearest: ``'first'`` keeps
        the earliest rows, as ``psmatch2 , ai(J)`` does, so the result
        depends on row order when there are ties; ``'all'`` keeps every
        tied unit (``psmatch2 , ai(J) ties``; see
        :func:`_within_group_self_outcome_all_ties`).

    Returns
    -------
    float
        The robust SE, or ``nan`` if it cannot be formed: no treated unit
        on support, or a unit that enters the estimate has no other unit in
        its arm to estimate its outcome variance from.

    References
    ----------
    Abadie, A. and Imbens, G.W. (2006). Large Sample Properties of Matching
        Estimators for Average Treatment Effects. *Econometrica*, 74(1),
        235-267.
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    s = np.asarray(support).astype(bool)
    w = np.asarray(weight, dtype=float)
    j = max(int(n_ai_matches), 1)

    treated_on = (t == 1) & s
    n1 = int(np.sum(treated_on))
    if n1 < 1:
        return float("nan")

    if self_outcome is None:
        shat = _conditional_variance(y, t, pscore, j, origin, ties)
    else:
        shat = (j / (j + 1.0)) * (y - np.asarray(self_outcome, dtype=float)) ** 2
    w_pos = np.where(np.isfinite(w), np.maximum(w, 0.0), 0.0)
    coef = t - (1 - t) * w_pos
    # A unit that enters the estimate but is alone in its arm has no
    # same-arm neighbour, so its sigma^2(X) is not estimable; summing the
    # other terms would report the variance without it.
    if np.any(~np.isfinite(shat[s]) & (coef[s] != 0)):
        return float("nan")
    vhat = shat * coef**2
    total = float(np.nansum(vhat[s]))
    if not np.isfinite(total) or total < 0:
        return float("nan")
    return float(np.sqrt(total) / n1)


def _conditional_variance(
    y: np.ndarray,
    t: np.ndarray,
    pscore: np.ndarray,
    j: int,
    origin: Optional[np.ndarray],
    ties: str = "first",
) -> np.ndarray:
    """``J/(J+1) (Y_i - mean of the J nearest same-arm outcomes)^2``.

    The Abadie-Imbens (2006, eq. 14) estimate of :math:`\\sigma^2(X_i)`.
    """
    if origin is not None:
        self_y = _self_outcome_distinct_origin(y, t, pscore, j, origin, ties)
    elif ties == "all":
        self_y = _within_group_self_outcome_all_ties(y, t, pscore, j)
    else:
        self_y = _within_group_self_outcome(y, t, pscore, j)
    return np.asarray((j / (j + 1.0)) * (y - self_y) ** 2, dtype=float)


def abadie_imbens_linear_se(
    outcome: np.ndarray,
    treated: np.ndarray,
    pscore: np.ndarray,
    coef: np.ndarray,
    n_ai_matches: int = 1,
    origin: Optional[np.ndarray] = None,
    self_outcome: Optional[np.ndarray] = None,
    ties: str = "first",
) -> float:
    """Abadie-Imbens (2006) conditional standard error of ``sum_i c_i Y_i``.

    A matching estimator is linear in the outcomes given the matches,
    ``tau = sum_i c_i Y_i``, and its variance given the covariates and the
    treatment is ``sum_i c_i^2 sigma^2(X_i, W_i)`` (Abadie & Imbens 2006,
    Theorem 6 and eq. 14, where ``c_i = (2 W_i - 1)(1 + K_M(i)) / N`` for
    the average treatment effect). ``sigma^2`` is estimated from the ``J``
    nearest same-arm units as in :func:`abadie_imbens_se`, which is this
    function with the ATT's ``c_i``. The two arms enter symmetrically, so
    the result does not depend on which arm is labelled treated.

    ``self_outcome``, when given, is the mean outcome of each unit's ``J``
    nearest same-arm units found by the caller (in the metric the matching
    ran on); otherwise they are found on ``pscore``.

    Returns ``nan`` when a unit with ``c_i != 0`` is alone in its arm.

    References
    ----------
    abadie2006large
    """
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treated)
    c = np.asarray(coef, dtype=float)
    j = max(int(n_ai_matches), 1)
    if self_outcome is None:
        shat = _conditional_variance(y, t, pscore, j, origin, ties)
    else:
        shat = (j / (j + 1.0)) * (y - np.asarray(self_outcome, dtype=float)) ** 2
    used = c != 0
    if not np.any(used) or np.any(~np.isfinite(shat[used])):
        return float("nan")
    return float(np.sqrt(np.sum(shat[used] * c[used] ** 2)))


def build_matched_frame(
    *,
    index: pd.Index,
    treated: np.ndarray,
    pscore: np.ndarray,
    idx_t: np.ndarray,
    idx_c: np.ndarray,
    matches: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    n_matches: int,
    support: Optional[np.ndarray] = None,
    outcome: Optional[np.ndarray] = None,
    neighbors: bool = True,
    distances: Optional[Sequence[np.ndarray]] = None,
) -> pd.DataFrame:
    """Build the psmatch2-style per-observation frame.

    All array arguments are *positional* over the estimation sample (the
    complete-case rows), with ``index`` giving the corresponding labels from
    the source ``DataFrame``.

    Parameters
    ----------
    index : pd.Index
        Row labels of the estimation sample (length ``n``).
    treated : ndarray
        0/1 treatment indicator (length ``n``).
    pscore : ndarray
        Estimated propensity scores (length ``n``).
    idx_t, idx_c : ndarray
        Positions (into ``0..n-1``) of treated and control units.
    matches : sequence of ndarray
        ``matches[i]`` holds positions *into ``idx_c``* of the controls
        matched to the i-th treated unit (``idx_t[i]``), nearest first.
    weights : sequence of ndarray
        ``weights[i]`` holds the share each matched control receives; each
        array sums to 1 (or is empty when the treated unit found no match).
    n_matches : int
        Requested number of neighbours ``k``. At least ``k`` ``_n{j}``
        columns are emitted, and as many as the largest match set holds
        (ties can make a set larger than ``k``).
    support : ndarray of bool, optional
        Common-support flag (length ``n``).  Defaults to all-on-support.
        This only fills the ``_support`` column; it does **not** gate the
        weights — the caller is responsible for having excluded off-support
        treated units from ``matches`` when it wants them trimmed.
    outcome : ndarray, optional
        Outcome values (length ``n``).  When supplied, the matched-control
        mean outcome is written to the ``_y`` column on treated rows
        (psmatch2's ``_y``).
    neighbors : bool, default True
        Emit the discrete-neighbour columns ``_n1`` … ``_nk`` / ``_nn`` /
        ``_pdif``.  Set ``False`` for kernel / radius matching, where every
        treated unit matches many controls with fractional weights and
        Stata's ``psmatch2`` does not create those columns.
    distances : sequence of ndarray, optional
        ``distances[i]`` holds the distance from the i-th treated unit to
        each of ``matches[i]``. With it the ``_n{j}`` columns list the
        matches nearest first (ties by ``_id``) and ``_pdif`` is the score
        gap to the nearest one; without it they keep the order of
        ``matches``. Nothing else depends on it.

    Returns
    -------
    pd.DataFrame
        Indexed like ``index`` with the columns documented at module level.
    """
    n = len(treated)
    treated = np.asarray(treated)
    pscore = np.asarray(pscore, dtype=float)
    if support is None:
        support = np.ones(n, dtype=bool)
    support = np.asarray(support, dtype=bool)
    outcome_arr: Optional[np.ndarray] = None
    if outcome is not None:
        outcome_arr = np.asarray(outcome, dtype=float)
    has_outcome = outcome_arr is not None

    obs_id = np.arange(1, n + 1, dtype=float)  # _id = 1..n (estimation order)

    weight = np.full(n, np.nan, dtype=float)
    # psmatch2 reports _nn = 0 on control rows (not missing).
    nn = np.zeros(n, dtype=float)
    pdif = np.full(n, np.nan, dtype=float)
    matched_y = np.full(n, np.nan, dtype=float)
    k = max(int(n_matches), 1)
    if neighbors:
        k = neighbor_width(n_matches, matches, n_rows=n)
    neighbor = np.full((n, k), np.nan, dtype=float)

    # Targets with a single match, and the weight every pool unit collects,
    # need no per-target work when no position is both a target and a
    # match: the loop then visits only the targets with several matches.
    n_rows = min(len(matches), len(weights))
    size = np.fromiter((len(matches[i]) for i in range(n_rows)), dtype=np.intp)
    idx_t = np.asarray(idx_t)
    idx_c = np.asarray(idx_c)
    flat_pos = np.zeros(0, dtype=np.intp)
    flat_w = np.zeros(0, dtype=float)
    batched = len(matches) == len(weights) == len(idx_t) and bool(np.any(size > 0))
    if batched:
        flat_pos = idx_c[np.concatenate([np.asarray(m, dtype=int) for m in matches])]
        flat_w = np.concatenate([np.asarray(w, dtype=float) for w in weights])
        is_target = np.zeros(n, dtype=bool)
        is_target[idx_t] = True
        batched = (
            len(flat_w) == len(flat_pos)
            and len(np.unique(idx_t)) == len(idx_t)
            and bool(np.all(np.isfinite(flat_w)))
            and not bool(np.any(is_target[flat_pos]))
        )
    if batched:
        share_sum = np.zeros(n, dtype=float)
        # unbuffered, so each unit's shares are added in the order met
        np.add.at(share_sum, flat_pos, flat_w)
        batched = not bool(np.any(np.isnan(share_sum)))
    if batched:
        got = np.zeros(n, dtype=bool)
        got[flat_pos] = True
        weight[got] = share_sum[got]
        weight[idx_t[size > 0]] = 1.0
        one = np.flatnonzero(size == 1)
        at = (np.cumsum(size) - size)[one]
        t_one, c_one, w_one = idx_t[one], flat_pos[at], flat_w[at]
        if neighbors:
            nn[t_one] = 1.0
            neighbor[t_one, 0] = obs_id[c_one]
            pdif[t_one] = np.abs(pscore[t_one] - pscore[c_one])
        if outcome_arr is not None:
            ok = np.abs(w_one) > 1e-12 * np.maximum(1.0, np.abs(w_one))
            matched_y[t_one[ok]] = (outcome_arr[c_one[ok]] * w_one[ok]) / w_one[ok]
        rows: Any = np.flatnonzero(size > 1).tolist()
    else:
        rows = range(n_rows)

    for i in rows:
        m, w = matches[i], weights[i]
        t_pos = int(idx_t[i])
        if len(m) == 0:
            # Treated unit found no match (caliper bound, or trimmed off
            # support by the caller): leave _weight missing so it drops out
            # of the matched sample.
            continue
        # Treated unit enters the matched sample with frequency weight 1.
        weight[t_pos] = 1.0

        ctrl_pos = idx_c[np.asarray(m, dtype=int)]
        w_arr = np.asarray(w, dtype=float)

        if neighbors:
            nn[t_pos] = float(len(m))
            # Neighbour ids, nearest first (ties by id), every member of
            # the match set listed. Only these columns and _pdif read the
            # order; the weights and _y below use the set as given.
            ids = obs_id[ctrl_pos]
            order = nearest_first(ids, None if distances is None else distances[i])
            neighbor[t_pos, : min(len(ids), k)] = ids[order][:k]
            # _pdif: propensity-score gap to the *nearest* match, matching
            # Stata's definition.
            pdif[t_pos] = float(abs(pscore[t_pos] - pscore[ctrl_pos[order[0]]]))

        if outcome_arr is not None:
            # Local linear weights can be negative and, on a thin
            # neighbourhood, cancel to zero: the matched outcome is then
            # undefined for this unit. np.average raises ZeroDivisionError
            # there, which took down every bootstrap replicate that hit it.
            total = float(w_arr.sum())
            if abs(total) > 1e-12 * max(1.0, float(np.abs(w_arr).sum())):
                matched_y[t_pos] = float(np.dot(outcome_arr[ctrl_pos], w_arr) / total)

        if batched:
            continue
        # Accumulate each matched control's frequency weight.
        for pos, share in zip(ctrl_pos, w_arr):
            pos = int(pos)
            weight[pos] = (0.0 if np.isnan(weight[pos]) else weight[pos]) + share

    data: Dict[str, np.ndarray] = {
        COL_ID: obs_id,
        COL_TREATED: treated.astype(float),
        COL_PSCORE: pscore,
        COL_SUPPORT: support.astype(float),
        COL_WEIGHT: weight,
    }
    if neighbors:
        for j in range(k):
            data[neighbor_col(j + 1)] = neighbor[:, j]
        data[COL_NN] = nn
        data[COL_PDIF] = pdif
    if has_outcome:
        data[COL_Y] = matched_y

    return pd.DataFrame(data, index=index)


def matched_columns(
    n_matches: int,
    *,
    with_outcome: bool = False,
    neighbors: bool = True,
    stratum: bool = False,
) -> List[str]:
    """Ordered list of the psmatch2 columns for ``k = n_matches`` neighbour
    columns (pass :func:`neighbor_columns_in` of a frame for the number it
    carries, which ties can make larger than the number requested).

    ``stratum=True`` describes a :func:`build_stratum_matched_frame` result,
    which carries ``_stratum`` and ``_nn`` but none of the ordered
    nearest-neighbour columns.
    """
    k = max(int(n_matches), 1)
    cols = [COL_ID, COL_TREATED, COL_PSCORE, COL_SUPPORT, COL_WEIGHT]
    if stratum:
        cols += [COL_STRATUM, COL_NN]
        if with_outcome:
            cols.append(COL_Y)
        return cols
    if neighbors:
        cols += [neighbor_col(j + 1) for j in range(k)]
        cols += [COL_NN, COL_PDIF]
    if with_outcome:
        cols.append(COL_Y)
    return cols


def neighbor_columns_in(frame: pd.DataFrame) -> int:
    """Number of ``_n{j}`` columns ``frame`` carries."""
    j = 0
    while neighbor_col(j + 1) in frame.columns:
        j += 1
    return j


def build_ate_matched_frame(
    *,
    index: pd.Index,
    treated: np.ndarray,
    pscore: np.ndarray,
    idx_t: np.ndarray,
    idx_c: np.ndarray,
    matches_tc: Sequence[np.ndarray],
    weights_tc: Sequence[np.ndarray],
    matches_ct: Sequence[np.ndarray],
    weights_ct: Sequence[np.ndarray],
    n_matches: int,
    support: Optional[np.ndarray] = None,
    outcome: Optional[np.ndarray] = None,
    distances_tc: Optional[Sequence[np.ndarray]] = None,
    distances_ct: Optional[Sequence[np.ndarray]] = None,
) -> pd.DataFrame:
    """Matched frame for ``estimand='ATE'`` (both arms matched).

    The ATT frame's ``_weight`` is a *frequency*: how many times a control
    stands in for a treated unit.  The ATE estimator has no such asymmetry —
    every unit both contributes its own outcome and serves as a counterfactual
    for the other arm — so the natural per-unit weight is the Abadie-Imbens
    (2006) matching weight

    .. math:: w_i = 1 + K_M(i)

    where :math:`K_M(i)` is the total share unit *i* receives across the
    opposite-arm units matched to it.  The estimator is then the signed sum

    .. math:: \\widehat{ATE} = \\frac{1}{N} \\sum_i (2 D_i - 1)\\, w_i\\, Y_i

    which this function's output reproduces exactly — the same "pure
    bookkeeping" contract the ATT frame satisfies.

    Because the sign matters, ``_weight`` here is **not** a frequency weight
    and must not be fed to ``[fweight=]``.  Callers record the distinction in
    ``model_info['matched_frame_weight_kind']``.

    ``_n{j}`` / ``_nn`` / ``_pdif`` are filled for *both* arms: for a treated
    row they point at the matched controls, for a control row at the matched
    treated units.  ``_y`` is the matched counterfactual mean outcome, again
    for both arms.

    Parameters
    ----------
    matches_tc, weights_tc : sequence of ndarray
        Treated-to-control assignment: ``matches_tc[i]`` holds positions into
        ``idx_c`` for the i-th treated unit.
    matches_ct, weights_ct : sequence of ndarray
        Control-to-treated assignment: ``matches_ct[j]`` holds positions into
        ``idx_t`` for the j-th control unit.
    distances_tc, distances_ct : sequence of ndarray, optional
        Distances aligned with ``matches_tc`` / ``matches_ct``; they order
        the ``_n{j}`` columns nearest first (see
        :func:`build_matched_frame`).

    Other parameters are as in :func:`build_matched_frame`.

    References
    ----------
    Abadie, A. and Imbens, G.W. (2006). Large Sample Properties of Matching
        Estimators for Average Treatment Effects. *Econometrica*, 74(1),
        235-267.
    """
    n = len(treated)
    treated = np.asarray(treated)
    pscore = np.asarray(pscore, dtype=float)
    if support is None:
        support = np.ones(n, dtype=bool)
    support = np.asarray(support, dtype=bool)
    outcome_arr = None if outcome is None else np.asarray(outcome, dtype=float)

    obs_id = np.arange(1, n + 1, dtype=float)
    k = neighbor_width(n_matches, matches_tc, matches_ct, n_rows=n)

    # K_M(i): the share unit i receives as somebody else's match.
    k_share = np.zeros(n, dtype=float)
    nn = np.zeros(n, dtype=float)
    pdif = np.full(n, np.nan, dtype=float)
    matched_y = np.full(n, np.nan, dtype=float)
    neighbor = np.full((n, k), np.nan, dtype=float)

    for target_idx, pool_idx, matches, weights, distances in (
        (idx_t, idx_c, matches_tc, weights_tc, distances_tc),
        (idx_c, idx_t, matches_ct, weights_ct, distances_ct),
    ):
        for i, (m, w) in enumerate(zip(matches, weights)):
            pos = int(target_idx[i])
            if len(m) == 0:
                continue
            partner_pos = pool_idx[np.asarray(m, dtype=int)]
            w_arr = np.asarray(w, dtype=float)

            nn[pos] = float(len(m))
            ids = obs_id[partner_pos]
            order = nearest_first(ids, None if distances is None else distances[i])
            neighbor[pos, : min(len(ids), k)] = ids[order][:k]
            pdif[pos] = float(abs(pscore[pos] - pscore[partner_pos[order[0]]]))
            if outcome_arr is not None:
                matched_y[pos] = float(
                    np.average(outcome_arr[partner_pos], weights=w_arr)
                )
            for p, share in zip(partner_pos, w_arr):
                k_share[int(p)] += share

    weight = 1.0 + k_share
    # A unit that never matched and was never matched to contributes nothing.
    unmatched = (nn == 0) & (k_share == 0)
    weight[unmatched] = np.nan

    data: Dict[str, np.ndarray] = {
        COL_ID: obs_id,
        COL_TREATED: treated.astype(float),
        COL_PSCORE: pscore,
        COL_SUPPORT: support.astype(float),
        COL_WEIGHT: weight,
    }
    for j in range(k):
        data[neighbor_col(j + 1)] = neighbor[:, j]
    data[COL_NN] = nn
    data[COL_PDIF] = pdif
    if outcome_arr is not None:
        data[COL_Y] = matched_y

    return pd.DataFrame(data, index=index)


def build_stratum_matched_frame(
    *,
    index: pd.Index,
    treated: np.ndarray,
    pscore: np.ndarray,
    stratum: np.ndarray,
    keep: np.ndarray,
    outcome: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Matched frame for stratification / coarsened exact matching.

    Both estimators partition the sample into cells and compare arm means
    within each retained cell.  With :math:`n^s_1` treated and :math:`n^s_0`
    controls in cell *s*, the ATT is

    .. math::

        \\widehat{ATT} = \\sum_s \\frac{n^s_1}{N_1}
            \\left( \\bar{Y}^s_1 - \\bar{Y}^s_0 \\right)

    which is exactly the psmatch2 weighting scheme written cell-wise: give
    every retained treated unit ``_weight = 1`` and every retained control
    ``_weight = n^s_1 / n^s_0``.  The control weights then sum to the number
    of matched treated units, just as they do after nearest-neighbour
    matching, and the weighted difference of arm means reproduces the
    estimator's own point estimate.

    Units in a cell that lacks one of the two arms fall out of the matched
    sample: ``_weight`` is missing and ``_support`` is 0.

    Parameters
    ----------
    stratum : ndarray
        Cell label per unit (any hashable dtype).
    keep : ndarray of bool
        Whether the unit's cell contains both arms, i.e. whether the unit
        entered the estimator's comparison.

    Returns
    -------
    pd.DataFrame
        ``_id``, ``_treated``, ``_pscore``, ``_support``, ``_weight``,
        ``_stratum``, ``_nn`` and (when an outcome is supplied) ``_y``.  The
        discrete-neighbour columns ``_n{j}`` / ``_pdif`` are omitted: a cell
        comparison has no ordered nearest neighbour to name, exactly as
        kernel matching has none.
    """
    n = len(treated)
    treated = np.asarray(treated)
    pscore = np.asarray(pscore, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    outcome_arr = None if outcome is None else np.asarray(outcome, dtype=float)

    obs_id = np.arange(1, n + 1, dtype=float)
    weight = np.full(n, np.nan, dtype=float)
    nn = np.zeros(n, dtype=float)
    matched_y = np.full(n, np.nan, dtype=float)

    for s in pd.unique(stratum[keep]) if keep.any() else []:
        in_s = keep & (stratum == s)
        t_in = in_s & (treated == 1)
        c_in = in_s & (treated == 0)
        n_t = int(t_in.sum())
        n_c = int(c_in.sum())
        if n_t == 0 or n_c == 0:  # pragma: no cover - keep already excludes
            continue
        weight[t_in] = 1.0
        weight[c_in] = n_t / n_c
        # _nn: how many opposite-arm units the row is compared against.
        nn[t_in] = float(n_c)
        nn[c_in] = float(n_t)
        if outcome_arr is not None:
            matched_y[t_in] = float(np.mean(outcome_arr[c_in]))
            matched_y[c_in] = float(np.mean(outcome_arr[t_in]))

    data: Dict[str, np.ndarray] = {
        COL_ID: obs_id,
        COL_TREATED: treated.astype(float),
        COL_PSCORE: pscore,
        COL_SUPPORT: keep.astype(float),
        COL_WEIGHT: weight,
        COL_STRATUM: np.asarray(stratum, dtype=object),
        COL_NN: nn,
    }
    if outcome_arr is not None:
        data[COL_Y] = matched_y

    return pd.DataFrame(data, index=index)


def attach_matched_frame(
    data: pd.DataFrame,
    frame: pd.DataFrame,
    kept: np.ndarray,
) -> pd.DataFrame:
    """Return a copy of ``data`` with the psmatch2 columns merged in.

    ``kept`` marks the rows of ``data`` that ``frame`` holds, in order. They
    are matched by position, because the labels of ``data`` may repeat.

    Rows of ``data`` that were dropped from the estimation sample (missing
    covariates / outcome) receive ``NaN`` in every appended column, mirroring
    how Stata leaves ``psmatch2`` variables missing outside ``e(sample)``.
    """
    out = data.copy()
    row = np.full(len(out), -1)
    row[np.flatnonzero(kept)] = np.arange(len(frame))
    aligned = frame.reset_index(drop=True).reindex(row)
    for col in frame.columns:
        out[col] = aligned[col].values
    return out


def every_row_in_matched_data(fn: _Fn) -> _Fn:
    """Decorator, above ``weight_rule``: ``matched_data`` keeps every row.

    A row that left with its missing or zero weight comes back with ``NaN`` in
    the columns of the match, like one with a missing covariate, so the table
    still lines up with the data that was passed in.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        try:
            given = dict(sig.bind_partial(*args, **kwargs).arguments)
        except TypeError:  # pragma: no cover - fn has raised it
            return out
        given = {**given, **given.get("kwargs", {})}
        data = given.get("data")
        name = given.get("sampling_weights") or given.get("weights")
        info = getattr(out, "model_info", None)
        short = getattr(out, "matched_data", None)
        if short is None and isinstance(info, dict):
            short = info.get("matched_data")
        if not isinstance(name, str) or not isinstance(data, pd.DataFrame):
            return out
        if not isinstance(short, pd.DataFrame) or name not in data.columns:
            return out
        kept = (data[name].notna() & (data[name] != 0)).to_numpy(dtype=bool)
        if kept.all() or len(short) != int(kept.sum()):
            return out
        new = [c for c in short.columns if c not in data.columns]
        full = attach_matched_frame(data, short[new], kept)
        for holder in (out, getattr(out, "result", None)):
            info = getattr(holder, "model_info", None)
            if isinstance(info, dict) and "matched_data" in info:
                info["matched_data"] = full
            for attribute in ("matched_data", "data"):
                held = getattr(holder, attribute, None)
                if isinstance(held, pd.DataFrame) and len(held) == len(short):
                    setattr(holder, attribute, full)
        return out

    return cast(_Fn, wrapper)
