"""Sample builder and OLS for :func:`statspai.did.lp_did`.

The absorbing-treatment sample at a horizon (treated entries and clean
controls), the clean-window scans behind it, and the regression with period
effects and the cluster-robust variance that both sample rules share. The
rules for a treatment that switches off and on again are in
``_lp_did_nonabsorbing``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .event_study import _outer_sum, _unsortable


def _build_lp_did_sample(
    *,
    df: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treatment: str,
    h: int,
    controls: List[str],
    clean_controls: str,
    never_treated_ids: Optional[set],
    extra_cols: Optional[List[str]] = None,
    pre_mean: Optional[Union[int, str]] = None,
) -> Optional[pd.DataFrame]:
    """Assemble the regression sample at horizon h.

    For each unit × period where treatment change Δd_{i,t} is observed
    (delta_d ∈ {-1, 0, 1}), include the observation if
    - Y_{i, t+h} exists (period t+h observed for unit i),
    - Y_{i, t-1} exists (already guaranteed since we computed delta_d),
    - "clean control" condition holds: treatment is stable (equal to
      pre-switch value) from t−1 through t+h for the control arm.

    Returns a DataFrame with columns
    [unit, time, _dy, _delta_d, *controls] or None if empty.
    """
    # Compute Δy_{i, t+h} = Y_{i, t+h} − Y_{i, t−1}
    # In the long panel, Y_{i, t−1} is the lag of y at t; Y_{i, t+h} is the
    # lead by h relative to t.
    df_local = df.copy()
    # Y_{t−1}, or the mean of several pre-periods
    df_local["_y_base"] = _baseline(df_local, y, unit, pre_mean)
    df_local["_y_future"] = df_local.groupby(unit)[y].shift(-h)  # Y_{t+h}
    df_local["_dy"] = df_local["_y_future"] - df_local["_y_base"]

    # Clean control condition.
    # For switch-on event at t (delta_d == 1):
    #   control units have d_{t−1} == 0 AND stable 0 through t+h.
    # For stay-at-zero control:
    #   d_{t−1} == 0 AND d stays == 0 through t+h.
    # We implement this by requiring, for each row:
    #   treatment value at t equals treatment value at t-1 OR the unit is
    #   "newly treated" (treated arm). The controls must have d == 0 from
    #   t−1 through t+h.

    # Stable-0 flag for each (i, t): treatment equals 0 for all periods in
    # [t−1, t+h] for this unit. For h >= 0, we check [t−1, t+h]; for h < 0
    # (placebo), we check [t+h, t−1] -- the periods whose outcomes enter the
    # long difference Y_{t+h} - Y_{t-1}.  This is the Stata ``lpdid`` rule
    # (``CCS_m<h> = CCS_0``: a control is any observation untreated at t,
    # with the lead-h difference observed).  Requiring one period more,
    # [t+h-1, t-1], drops the earliest observable calendar year at every
    # lead: the pure-control observations it removes leave the coefficient
    # unchanged but shift the residual degrees of freedom, and at the deepest
    # lead it removes early switchers and moves the point estimate.
    window_start_offset = min(-1, h)
    window_end_offset = max(0, h)

    is_stable_zero = _stable_zero_window(
        df_local, unit, time, treatment, window_start_offset, window_end_offset
    )

    df_local["_stable_zero_window"] = is_stable_zero

    # Sample: rows where Δy is computable AND
    # (treated: delta_d == 1) OR
    # (clean control: stable zero across the window AND
    #   if clean_controls == 'never_treated', unit is in never_treated set)
    treated_mask = df_local["_delta_d"] == 1
    if clean_controls == "never_treated":
        control_mask = (
            df_local[unit].isin(never_treated_ids) & df_local["_stable_zero_window"]
        )
    else:
        control_mask = df_local["_stable_zero_window"] & (df_local["_delta_d"] == 0)

    keep = (treated_mask | control_mask) & df_local["_dy"].notna()
    for c in controls:
        keep &= df_local[c].notna()

    carried = [c for c in (extra_cols or []) if c not in controls]
    sample = df_local.loc[
        keep, [unit, time, "_dy", "_delta_d"] + controls + carried
    ].copy()
    if len(sample) == 0:
        return None
    # Ensure delta_d is coded 0/1 for the regression (treated = 1).
    sample["_delta_d"] = sample["_delta_d"].clip(lower=0).astype(float)
    return sample


def _baseline(
    df: pd.DataFrame, y: str, unit: str, pre_mean: Optional[Union[int, str]]
) -> pd.Series:
    """Baseline outcome of each row: ``Y_{t-1}`` or a mean of pre-periods.

    ``pre_mean=k`` averages rows ``t-k .. t-1`` and needs all of them;
    ``'max'`` averages every earlier row with an outcome and needs ``Y_{t-1}``.
    ``df`` is sorted by unit and time.
    """
    last = df.groupby(unit)[y].shift(1)
    if pre_mean is None:
        return last
    by_unit = last.groupby(df[unit])
    if pre_mean == "max":
        return (by_unit.cumsum() / last.notna().groupby(df[unit]).cumsum()).where(
            last.notna()
        )
    k = int(pre_mean)
    return sum(by_unit.shift(j) for j in range(1, k)) / k + last / k


def _stable_zero_window(
    df: pd.DataFrame, unit: str, time: str, treatment: str, lo: int, hi: int
) -> np.ndarray:
    """Rows whose unit has treatment 0 at every row position in ``[k+lo, k+hi]``.

    The window is counted in **rows of the unit**, not calendar periods, and
    must lie entirely inside the unit's rows. ``df`` is sorted by
    ``[unit, time]`` with a default index.
    """
    codes = df.groupby(unit).ngroup().to_numpy()
    n = len(codes)
    if n == 0:
        return np.zeros(0, dtype=bool)
    new_run = np.r_[True, codes[1:] != codes[:-1]]
    times = df[time]
    tied = (
        bool(times.isna().any())
        or bool(df.duplicated([unit, time]).any())
        or int(new_run.sum()) != len(np.unique(codes))
    )
    if tied:
        # Ties in (unit, time) leave the within-unit order to the sort; only
        # the per-unit definition reproduces it.
        return _stable_zero_window_by_unit(df, unit, time, treatment, lo, hi)
    starts = np.flatnonzero(new_run)
    run_id = np.cumsum(new_run) - 1
    sizes = np.diff(np.r_[starts, n])
    pos = np.arange(n) - starts[run_id]
    inside = (pos + lo >= 0) & (pos + hi < sizes[run_id]) & (codes >= 0)
    not_zero = np.r_[0, np.cumsum(~(df[treatment].to_numpy() == 0))]
    rows = np.flatnonzero(inside)
    out = np.zeros(n, dtype=bool)
    out[rows] = not_zero[rows + hi + 1] == not_zero[rows + lo]
    return out


def _stable_zero_window_by_unit(
    df: pd.DataFrame, unit: str, time: str, treatment: str, lo: int, hi: int
) -> np.ndarray:
    """Per-unit definition of :func:`_stable_zero_window` (tied rows)."""
    out = np.zeros(len(df), dtype=bool)
    for _uid, idx in df.groupby(unit).groups.items():
        u_df = df.loc[idx].sort_values(time)
        treat_vals = u_df[treatment].values
        n = len(treat_vals)
        for k in range(n):
            w_lo = k + lo
            w_hi = k + hi
            if w_lo < 0 or w_hi >= n:
                continue
            if np.all(treat_vals[w_lo : w_hi + 1] == 0):
                out[u_df.index[k]] = True
    return out


def _ols_with_cluster_se(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    cluster_col: str,
    time_fe: bool,
    scores_out: Optional[Dict[Any, float]] = None,
) -> Tuple[float, Optional[float], int]:
    """OLS with cluster-robust SE. Returns (β on first x, SE on first x, n).

    When ``scores_out`` is a dict it is filled with the per-cluster
    influence of the first coefficient, ``sqrt(c) * [(X'X)^-1 X_g' u_g]_0``
    with ``c`` this regression's CR1 factor, so the squared scores sum to
    the reported variance and scores from several horizons' regressions
    give their joint (``suest``-style) covariance.
    """
    y = sample[y_col].values.astype(float)
    X_parts = [sample[c].values.astype(float).reshape(-1, 1) for c in x_cols]

    # Time FE via one-hot minus baseline.
    if time_fe:
        time_vals = sample[time_col].values
        unique_times = np.unique(time_vals)
        if len(unique_times) > 1:
            # Drop one for identification.
            for t in unique_times[1:]:
                X_parts.append((time_vals == t).astype(float).reshape(-1, 1))

    # Intercept.
    X_parts.append(np.ones((len(y), 1)))

    X = np.hstack(X_parts)

    # Drop rows with any NaN in X or y.
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[valid], y[valid]
    n, k = X.shape
    if n <= k:
        return np.nan, None, 0

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Cluster-robust SE.
    clusters = (
        sample.loc[sample.index[valid[: len(sample)]], cluster_col].values
        if valid.sum() == len(sample)
        else sample[cluster_col].values[valid]
    )
    if _unsortable(np.asarray(clusters)):
        unique_clusters = np.unique(clusters)
        n_cl = len(unique_clusters)
        cluster_scores = np.vstack(
            [X[clusters == c].T @ resid[clusters == c] for c in unique_clusters]
        )
    else:
        # Rows are gathered cluster by cluster (stable, so in their original
        # order) and each score is the same BLAS product the masked loop
        # formed. The operands are copied out of the sorted arrays because a
        # BLAS kernel can round differently on an unaligned view.
        unique_clusters, codes = np.unique(clusters, return_inverse=True)
        codes = np.asarray(codes).reshape(-1)
        n_cl = len(unique_clusters)
        order = np.argsort(codes, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=n_cl))]
        # ``clusters == nan`` never matched: a missing cluster is counted but
        # carries a zero score.
        matched = ~pd.isna(unique_clusters)
        Xs, rs = X[order], resid[order]
        cluster_scores = np.zeros((n_cl, k))
        for g in np.flatnonzero(matched):
            lo, hi = bounds[g], bounds[g + 1]
            cluster_scores[g] = Xs[lo:hi].copy().T @ rs[lo:hi].copy()
    meat = _outer_sum(cluster_scores)
    correction = (n_cl / max(n_cl - 1, 1)) * ((n - 1) / max(n - k, 1))
    var_cov = correction * (XtX_inv @ meat @ XtX_inv)
    if scores_out is not None:
        row0 = XtX_inv[0]
        root_c = float(np.sqrt(correction))
        for g, c in enumerate(unique_clusters):
            scores_out[c] = root_c * float(row0 @ cluster_scores[g].copy())

    beta_first = float(beta[0])
    se_first = float(np.sqrt(max(var_cov[0, 0], 0.0)))
    return beta_first, se_first, int(n)


def _equally_weighted_att(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    cluster_col: str,
    time_fe: bool,
    scores_out: Optional[Dict[Any, float]] = None,
) -> Tuple[float, Optional[float], int]:
    """ATT giving every treated row the same weight (``lpdid, rw``).

    Same signature and return value as :func:`_ols_with_cluster_se`, whose
    coefficient weights a period's effect by the variance of treatment in it.

    Without covariates this is the regression of ``y`` on treatment and period
    effects with weight ``n_t / n0_t``, which equals the mean over treated
    rows of ``y`` minus the control mean of the same period; CR1 variance.
    With covariates it is regression adjustment: period effects and slopes are
    fitted on the controls and the treated rows' mean gap to that fit is
    reported, with the cluster-summed influence function and no small-sample
    factor, as ``lpdid`` does.
    """
    keep = np.isfinite(sample[[y_col] + x_cols].to_numpy(dtype=float)).all(axis=1)
    d = sample[x_cols[0]].to_numpy(dtype=float)[keep]
    y = sample[y_col].to_numpy(dtype=float)[keep]
    Z = sample[x_cols[1:]].to_numpy(dtype=float)[keep]
    clusters = sample[cluster_col].to_numpy()[keep]
    period = (
        pd.factorize(sample[time_col].to_numpy()[keep], sort=True)[0]
        if time_fe
        else np.zeros(len(y), dtype=int)
    )
    n_all = np.bincount(period).astype(float)
    n1 = np.bincount(period, weights=d)
    n0 = n_all - n1
    # A treated row with no control in its period has no counterfactual. A
    # period without treated rows informs the covariate slopes only.
    use = n0[period] > 0
    if Z.shape[1] == 0:
        use &= n1[period] > 0
    d, y, Z, clusters, period = d[use], y[use], Z[use], clusters[use], period[use]
    n, n_treated = len(y), float(d.sum())
    n_periods = len(np.unique(period))
    if n_treated == 0 or n <= n_periods + 1 + Z.shape[1]:
        return np.nan, None, 0

    c0 = d == 0
    if Z.shape[1] == 0:
        y_bar = np.bincount(period, weights=y, minlength=len(n_all))
        share = n1[period] / n_all[period]
        dt = d - share
        yt = y - y_bar[period] / n_all[period]
        w = n_all[period] / n0[period]
        beta = float(np.sum(w * dt * yt) / n_treated)
        psi = w * dt * (yt - beta * dt) / n_treated
        k = n_periods + 1
        factor = (n - 1) / (n - k)
    else:
        X = np.column_stack(
            [(period == t).astype(float) for t in np.unique(period)] + [Z]
        )
        bread = np.linalg.pinv(X[c0].T @ X[c0])
        resid = y - X @ (bread @ (X[c0].T @ y[c0]))
        beta = float(resid[~c0].mean())
        lever = X @ (bread @ X[~c0].mean(axis=0))
        psi = np.where(c0, -lever * resid, (resid - beta) / n_treated)
        factor = None

    codes, labels = pd.factorize(clusters)
    scores = np.bincount(codes, weights=psi, minlength=len(labels))
    if factor is not None:
        g = len(labels)
        scores = scores * np.sqrt(g / max(g - 1, 1) * factor)
    if scores_out is not None:
        scores_out.update(zip(labels, scores.tolist()))
    return beta, float(np.sqrt(scores @ scores)), n
