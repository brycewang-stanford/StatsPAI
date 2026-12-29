"""Sample builder and OLS for :func:`statspai.did.lp_did`.

The absorbing-treatment sample at a horizon (treated entries and clean
controls), the clean-window scans behind it, and the regression with period
effects and the cluster-robust variance that both sample rules share. The
rules for a treatment that switches off and on again are in
``_lp_did_nonabsorbing``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ._core import scaled_pinv as _scaled_pinv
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
        df_local,
        unit,
        time,
        "_d_window" if "_d_window" in df_local else treatment,
        window_start_offset,
        window_end_offset,
    )

    if "_d_window" in df_local:
        # The last period of the window must be observed untreated, as in
        # lpdid; only the periods inside it may be filled in.
        is_stable_zero &= (
            df_local.groupby(unit)[treatment].shift(-window_end_offset) == 0
        ).to_numpy()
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
    ``'max'`` averages every earlier row with an outcome, whether or not
    ``Y_{t-1}`` is one of them (``lpdid`` 1.1.0; 1.0.2 needed it and counted
    a missing outcome as a zero). ``df`` is sorted by unit and time.
    """
    last = df.groupby(unit)[y].shift(1)
    if pre_mean is None:
        return last
    by_unit = last.groupby(df[unit])
    if pre_mean == "max":
        seen = last.notna().groupby(df[unit]).cumsum()
        total = last.fillna(0.0).groupby(df[unit]).cumsum()
        return (total / seen.where(seen > 0)).astype(float)
    k = int(pre_mean)
    return sum(by_unit.shift(j) for j in range(1, k)) / k + last / k


def _close_gaps(
    df: pd.DataFrame, unit: str, time: str, treatment: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """Give a unit's skipped periods a row, so that a row shift is a period.

    ``df`` is sorted by unit and time with a default index. Periods are the
    sorted distinct values of ``time``, as in the non-absorbing modes. An
    added row holds missing values, so a difference that reaches into the gap
    is missing, as with Stata's ``L.`` and ``F.``. Returns the panel and the
    treatment used for the clean-control window: a period of unknown status
    between two periods of the same status has that status, and one before a
    unit's first known status is untreated if that status is.

    A panel in which no unit skips a period is returned as it came.
    """
    codes = df.groupby(unit).ngroup().to_numpy()
    period = pd.factorize(df[time], sort=True)[0]
    step = np.diff(period)
    hole = np.flatnonzero((codes[1:] == codes[:-1]) & (step > 1))
    if len(hole):
        n_new = step[hole] - 1
        first = np.repeat(period[hole] + 1, n_new)
        offset = np.arange(n_new.sum()) - np.repeat(np.cumsum(n_new) - n_new, n_new)
        levels = np.sort(df[time].unique())
        filler = pd.DataFrame(
            {
                unit: df[unit].to_numpy()[np.repeat(hole, n_new)],
                time: levels[first + offset],
            }
        )
        df = (
            pd.concat([df, filler], ignore_index=True)
            .sort_values([unit, time])
            .reset_index(drop=True)
        )
    status = df[treatment]
    if bool(status.isna().any()):
        by_unit = status.groupby(df[unit])
        before, after = by_unit.ffill(), by_unit.bfill()
        status = status.fillna(before.where(before == after))
        status = status.fillna(after.where(before.isna() & (after == 0)))
    return df, status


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


def _lag_columns(
    df: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    y_lags: int,
    dy_lags: int,
) -> List[str]:
    """Add ``Y_{t-j}`` (j = 1..y_lags) and ``Y_{t-j} - Y_{t-j-1}`` (1..dy_lags).

    Periods are matched on the sorted distinct values of ``time``, so a missing
    row gives a missing lag. Returns the new column names.
    """
    depth = max(y_lags, dy_lags + 1 if dy_lags else 0)
    if not depth:
        return []
    period = pd.factorize(df[time], sort=True)[0]
    index = pd.MultiIndex.from_arrays([df[unit], period])
    outcome = pd.Series(df[y].to_numpy(dtype=float), index=index)
    lag = {
        j: outcome.reindex(pd.MultiIndex.from_arrays([df[unit], period - j])).to_numpy()
        for j in range(1, depth + 1)
    }
    names = []
    for j in range(1, y_lags + 1):
        df[f"_ylag{j}"] = lag[j]
        names.append(f"_ylag{j}")
    for j in range(1, dy_lags + 1):
        df[f"_dylag{j}"] = lag[j] - lag[j + 1]
        names.append(f"_dylag{j}")
    return names


_MAX_DUMMY_CELLS = 200_000_000


def _effect_dummies(sample: pd.DataFrame, absorb: Sequence[str]) -> np.ndarray:
    """Indicators of the absorbed effects, the first level of each left out."""
    codes = [pd.factorize(sample[c].to_numpy(), sort=False)[0] for c in absorb]
    width = sum(int(c.max()) for c in codes)
    if width * len(sample) > _MAX_DUMMY_CELLS:
        raise MethodIncompatibility(
            f"absorb= has {width} levels on {len(sample)} rows, more than the "
            "dense regression behind sp.lp_did can hold.",
            recovery_hint=(
                "Absorb a coarser variable. Unit effects are already removed "
                "by differencing the outcome."
            ),
            diagnostics={"levels": width, "rows": len(sample)},
        )
    return np.column_stack([np.eye(int(c.max()) + 1)[c][:, 1:] for c in codes])


def _is_spanned(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    time_fe: bool,
    absorb: Sequence[str],
) -> bool:
    """Whether covariates and effects reproduce the treatment or the outcome.

    Treatment: the coefficient is not identified. Outcome: with ``k`` outcome
    lags the long difference at a lead no deeper than ``k`` is a combination
    of them, so the fit is exact and the "placebo" is zero whatever the data.
    """
    parts = [np.ones((len(sample), 1)), sample[x_cols[1:]].to_numpy(dtype=float)]
    if absorb:
        parts.append(_effect_dummies(sample, absorb))
    if time_fe:
        parts.append(_effect_dummies(sample, [time_col]))
    others = np.hstack(parts)
    both = sample[[x_cols[0], y_col]].to_numpy(dtype=float)
    keep = np.isfinite(others).all(axis=1) & np.isfinite(both).all(axis=1)
    others, both = others[keep], both[keep]
    if len(both) == 0:
        return False
    total = ((both - both.mean(axis=0)) ** 2).sum(axis=0)
    coef = _lstsq(others, both, rcond=None)[0]
    left = ((both - others @ coef) ** 2).sum(axis=0)
    return bool(np.any((total > 0) & (left <= 1e-18 * total)))


def _ols_with_cluster_se(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    cluster_col: str,
    time_fe: bool,
    scores_out: Optional[Dict[Any, float]] = None,
    absorb: Sequence[str] = (),
    weights: Optional[str] = None,
) -> Tuple[float, Optional[float], int]:
    """OLS with cluster-robust SE. Returns (β on first x, SE on first x, n).

    When ``scores_out`` is a dict it is filled with the per-cluster
    influence of the first coefficient, ``sqrt(c) * [(X'X)^-1 X_g' u_g]_0``
    with ``c`` this regression's CR1 factor, so the squared scores sum to
    the reported variance and scores from several horizons' regressions
    give their joint (``suest``-style) covariance. ``absorb`` adds the
    effects of categorical columns, each charged to the residual degrees of
    freedom (the rank of the design), as ``lpdid`` does. ``weights`` names a
    column of sampling weights.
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

    if absorb:
        X_parts.append(_effect_dummies(sample, absorb))

    # Intercept.
    X_parts.append(np.ones((len(y), 1)))

    X = np.hstack(X_parts)

    # Drop rows with any NaN in X or y.
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[valid], y[valid]
    if weights is not None:
        root = np.sqrt(sample[weights].to_numpy(dtype=float)[valid])
        X, y = X * root[:, None], y * root
    n, k = X.shape
    rank = int(_matrix_rank(X)) if absorb else k
    if n <= rank:
        return np.nan, None, 0

    XtX_inv = _scaled_pinv(X, X)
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
    correction = (n_cl / max(n_cl - 1, 1)) * ((n - 1) / max(n - rank, 1))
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
    absorb: Sequence[str] = (),
    weights: Optional[str] = None,
) -> Tuple[float, Optional[float], int]:
    """ATT giving every treated row the same weight (``lpdid, rw``).

    Same signature and return value as :func:`_ols_with_cluster_se`, whose
    coefficient weights a period's effect by the variance of treatment in it.

    Without covariates this is the regression of ``y`` on treatment and period
    effects with weight ``n_t / n0_t``, which equals the mean over treated
    rows of ``y`` minus the control mean of the same period; CR1 variance.
    With covariates or absorbed effects it is regression adjustment: period effects and slopes are
    fitted on the controls and the treated rows' mean gap to that fit is
    reported, with the cluster-summed influence function and no small-sample
    factor, as ``lpdid`` does. With sampling ``weights`` every mean and fit is
    weighted: ``n_t / n0_t`` becomes the ratio of summed weights, so both forms
    give the weighted mean over treated rows.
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
    w = (
        np.ones(len(y))
        if weights is None
        else sample[weights].to_numpy(dtype=float)[keep]
    )
    n_all = np.bincount(period, weights=w)
    n1 = np.bincount(period, weights=w * d)
    n0 = np.bincount(period, weights=w * (1.0 - d))
    # A treated row with no control in its period has no counterfactual. A
    # period without treated rows informs the covariate slopes only.
    use = n0[period] > 0
    plain = Z.shape[1] == 0 and not absorb
    if plain:
        use &= n1[period] > 0
    effects = [pd.factorize(sample[c].to_numpy()[keep])[0] for c in absorb]
    for codes in effects:
        # Nor has one whose absorbed level holds no control.
        use &= np.bincount(codes, weights=1.0 - d)[codes] > 0
    d, y, Z, clusters, period = d[use], y[use], Z[use], clusters[use], period[use]
    w = w[use]
    if effects:
        levels = pd.DataFrame({str(i): c[use] for i, c in enumerate(effects)})
        Z = np.column_stack([Z, _effect_dummies(levels, list(levels))])
    n, n_treated = len(y), float(w @ d)
    n_periods = len(np.unique(period))
    if n_treated == 0 or n <= n_periods + 1 + Z.shape[1]:
        return np.nan, None, 0

    c0 = d == 0
    if plain:
        y_bar = np.bincount(period, weights=w * y, minlength=len(n_all))
        share = n1[period] / n_all[period]
        dt = d - share
        yt = y - y_bar[period] / n_all[period]
        w = w * n_all[period] / n0[period]
        beta = float(np.sum(w * dt * yt) / n_treated)
        psi = w * dt * (yt - beta * dt) / n_treated
        k = n_periods + 1
        factor = (n - 1) / (n - k)
    else:
        X = np.column_stack(
            [(period == t).astype(float) for t in np.unique(period)] + [Z]
        )
        Xw = X * w[:, None]
        bread = _scaled_pinv(Xw[c0], X[c0])
        resid = y - X @ (bread @ (Xw[c0].T @ y[c0]))
        beta = float(w[~c0] @ resid[~c0] / n_treated)
        lever = X @ (bread @ (Xw[~c0].sum(axis=0) / n_treated))
        psi = w * np.where(c0, -lever * resid, (resid - beta) / n_treated)
        factor = None

    codes, labels = pd.factorize(clusters)
    scores = np.bincount(codes, weights=psi, minlength=len(labels))
    if factor is not None:
        g = len(labels)
        scores = scores * np.sqrt(g / max(g - 1, 1) * factor)
    if scores_out is not None:
        scores_out.update(zip(labels, scores.tolist()))
    return beta, float(np.sqrt(scores @ scores)), n
