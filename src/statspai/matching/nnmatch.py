"""Nearest-neighbour matching on covariates (Abadie & Imbens 2006, 2011).

This is the estimator Stata ships as ``teffects nnmatch`` (and, before it,
``nnmatch``): match each unit to its ``m`` nearest units of the opposite
treatment arm in a covariate metric, impute the missing potential outcome by
their mean, optionally correct the bias that inexact matches leave behind
with a within-arm regression, and report the variance that accounts for
controls being used more than once.

Notation follows "Methods and formulas" of ``[CAUSAL] teffects nnmatch``
(Stata 18). For unit ``i`` with treatment ``t_i``:

* ``Omega_m(i)`` -- the ``m`` nearest opposite-arm units, **every tie at the
  ``m``-th distance included** (so the set can hold more than ``m`` units);
* ``yhat_{1-t_i, i}`` -- the mean outcome over ``Omega_m(i)``;
* ``K_m(i)`` -- the matching weight unit ``i`` carries as a match for others,
  ``sum_j 1[i in Omega_m(j)] / |Omega_m(j)|``, and ``K'_m(i)`` the same sum
  with ``1 / |Omega_m(j)|^2``.

Then::

    ATE   tau   = (1/N)  sum_i (yhat_1i - yhat_0i)
    ATET  delta = (1/N1) sum_{i: t_i = 1} (y_i - yhat_0i)

    Var(tau)   = sum_i [ (yhat_1i - yhat_0i - tau)^2
                         + xi2_i {K_m(i)^2 + 2 K_m(i) - K'_m(i)} ] / N^2
    Var(delta) = sum_i [ t_i (y_i - yhat_0i - delta)^2
                         + (1 - t_i) xi2_i {K_m(i)^2 - K'_m(i)} ] / N1^2

``xi2_i`` is the conditional outcome variance. ``vce='robust'`` estimates it
unit by unit as the sample variance of the outcome over the unit and its
``h`` nearest *same-arm* units, ties kept (``vce_nn = h``, Stata's
``vce(robust, nn(h))``, default 2). ``vce='iid'`` assumes it constant and
estimates it as half the mean squared discrepancy between a unit and each
of its matches. Both were pinned by reconstructing ``e(V)`` term by term on
the NSW-CPS sample: the same-arm set of ``nn(2)`` holds three units, not
two, and the homoskedastic estimate averages the squared pairwise
differences, not the square of the averaged one.

The bias adjustment replaces ``y_j`` in the imputation by
``y_j + (x_i - x_j)' beta_{t_j}``, with ``beta_t`` from the regression of the
outcome on the adjustment covariates among arm ``t``, weighted by
``K_m``, so only units that serve as matches contribute.

References
----------
abadie2006large, abadie2011bias
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._collinear import drop_collinear, independent_columns
from ..core._linalg import lstsq as _lstsq
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._nnmatch_pivot import stata_pivot_order
from ._nnmatch_weighted import (
    counted_weights,
    weighted_metric_transform,
    weighted_neighbour_sets,
)

__all__ = ["nnmatch"]

_METRICS = ("mahalanobis", "ivariance", "euclidean")
# Rows per block of the neighbour search; 64 x n x k doubles at a time.
_CHUNK = 64


def _metric_transform(X: np.ndarray, metric: str) -> np.ndarray:
    """Columns rescaled so that the metric is Euclidean distance on them.

    ``mahalanobis`` uses the full-sample covariance of the matching
    covariates, ``ivariance`` its diagonal, ``euclidean`` the identity.
    """
    if metric == "euclidean":
        return X.copy()
    if X.shape[0] < 2:  # pragma: no cover - guarded by the caller
        return X.copy()
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    if metric == "ivariance":
        sd = np.sqrt(np.diag(S))
        if np.any(sd <= 0):
            raise MethodIncompatibility(
                "nnmatch: a matching covariate is constant, so the "
                "inverse-variance metric is undefined.",
                recovery_hint="Drop the constant covariate.",
                diagnostics={"constant_columns": np.flatnonzero(sd <= 0).tolist()},
            )
        _ret: np.ndarray = X / sd
        return _ret
    try:
        L = np.linalg.cholesky(np.linalg.inv(S))
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "nnmatch: the covariance matrix of the matching covariates is "
            "singular, so the Mahalanobis metric is undefined.",
            recovery_hint=(
                "Drop collinear covariates, or use metric='ivariance' / " "'euclidean'."
            ),
        ) from exc
    return X @ L


def _neighbour_sets(
    Xw_rows: np.ndarray,
    Xw_pool: np.ndarray,
    k: int,
    dtol: float,
    *,
    exact_rows: Optional[np.ndarray] = None,
    exact_pool: Optional[np.ndarray] = None,
    caliper: Optional[float] = None,
    self_offset: Optional[int] = None,
) -> List[np.ndarray]:
    """For each row, the positions in the pool of its ``k`` nearest units,
    ties at the ``k``-th distance (within ``dtol``) included.

    ``self_offset`` marks the rows as the pool's own rows starting at that
    position, for same-arm searches; the unit itself then sits at distance
    zero and counts towards ``k``, as Stata's ``nn(h)`` counts it.
    """
    del self_offset  # the unit is found at distance zero like any other
    out: List[np.ndarray] = []
    n_pool = Xw_pool.shape[0]
    k_eff = int(min(max(k, 1), n_pool))
    for start in range(0, Xw_rows.shape[0], _CHUNK):
        block = Xw_rows[start : start + _CHUNK]
        diff = block[:, None, :] - Xw_pool[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        if exact_rows is not None and exact_pool is not None:
            dist[exact_rows[start : start + _CHUNK][:, None] != exact_pool[None, :]] = (
                np.inf
            )
        if caliper is not None:
            dist[dist > caliper] = np.inf
        thr = np.partition(dist, k_eff - 1, axis=1)[:, k_eff - 1]
        for r in range(block.shape[0]):
            if not np.isfinite(thr[r]):
                # Fewer than k admissible units: keep whatever is admissible.
                out.append(np.flatnonzero(np.isfinite(dist[r])))
            else:
                out.append(np.flatnonzero(dist[r] <= thr[r] + dtol))
    return out


def _wls_slopes(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    names: Optional[Sequence[str]] = None,
    arm: str = "",
) -> Tuple[np.ndarray, List[str]]:
    """Slopes (constant excluded) of the ``w``-weighted regression of ``y``
    on ``X`` over the rows with positive weight.

    A covariate that is constant or linearly dependent on the others
    among those rows is omitted, its slope set to zero, with a warning. A
    minimum-norm solution would fit the same values on these rows but
    extrapolate differently to the other arm, where the adjustment is
    applied. Which member of a dependent set goes follows Stata
    ``teffects nnmatch, biasadj()``: the one left over by a pivoted sweep
    of the weighted, centred cross-product (see ``_nnmatch_pivot``), not
    simply the later one. Returns the slopes and the omitted names.
    """
    use = w > 0
    k = X.shape[1]
    labels = list(names) if names is not None else [f"x{j + 1}" for j in range(k)]
    sw = np.sqrt(w[use])
    A = np.column_stack([np.ones(use.sum()), X[use]]) * sw[:, None]
    _, _, omitted, keep = drop_collinear(
        A,
        ["_cons", *labels],
        f"nnmatch bias adjustment{(' (' + arm + ')') if arm else ''}",
        stacklevel=4,
        order=[0, *(1 + j for j in stata_pivot_order(X, w))],
    )
    if use.sum() < len(keep):
        raise DataInsufficient(
            "nnmatch: too few matched units to fit the bias-adjustment " "regression.",
            recovery_hint="Use fewer bias-adjustment covariates.",
            diagnostics={"n_matched": int(use.sum()), "n_covariates": k},
        )
    coef = _lstsq(A[:, keep], y[use] * sw, rcond=None)[0]
    beta = np.zeros(k + 1)
    beta[keep] = coef
    return np.asarray(beta[1:], dtype=float), [o["variable"] for o in omitted]


def _weighted_moments(x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    """Mean and variance with frequency-style weights (``sum(w) - 1``)."""
    sw = float(w.sum())
    mean = float(np.sum(w * x) / sw)
    var = float(np.sum(w * (x - mean) ** 2) / (sw - 1.0)) if sw > 1 else float("nan")
    return mean, var


def _balance_table(
    X: np.ndarray,
    t: np.ndarray,
    w_matched: np.ndarray,
    names: Sequence[str],
    w_raw: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Standardized differences and variance ratios, raw and matched.

    ``std_diff = (mean_1 - mean_0) / sqrt((var_1 + var_0) / 2)`` and
    ``var_ratio = var_1 / var_0``, as Stata ``tebalance summarize``. The
    matched columns weight every unit by how often it enters the matched
    sample.
    """
    rows = []
    ones = np.ones(len(t)) if w_raw is None else w_raw
    for j, name in enumerate(names):
        rec: Dict[str, Any] = {"variable": name}
        for label, w in (("raw", ones), ("matched", w_matched)):
            m1, v1 = _weighted_moments(X[t == 1, j], w[t == 1])
            m0, v0 = _weighted_moments(X[t == 0, j], w[t == 0])
            pooled = np.sqrt((v1 + v0) / 2.0)
            rec[f"std_diff_{label}"] = (m1 - m0) / pooled if pooled > 0 else 0.0
            rec[f"var_ratio_{label}"] = v1 / v0 if v0 > 0 else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def _flag_controls_without_match(
    unmatched: np.ndarray,
    Xw: np.ndarray,
    idx0: np.ndarray,
    idx1: np.ndarray,
    *,
    exact_code: Optional[np.ndarray],
    caliper: Optional[float],
    dtol: float,
) -> None:
    """Set ``unmatched`` for the controls with no admissible treated unit."""
    sets = _neighbour_sets(
        Xw[idx0],
        Xw[idx1],
        1,
        dtol,
        exact_rows=None if exact_code is None else exact_code[idx0],
        exact_pool=None if exact_code is None else exact_code[idx1],
        caliper=caliper,
    )
    for pos, s in zip(idx0, sets):
        if s.size == 0:
            unmatched[pos] = True


def _matches_table(
    omega: Dict[int, np.ndarray],
    Xw: np.ndarray,
    t: np.ndarray,
    index: pd.Index,
    share: Optional[Dict[int, np.ndarray]] = None,
) -> pd.DataFrame:
    """Long table of the matched sets, one row per (unit, match) pair.

    ``unit`` and ``match`` are labels of ``data.index``; ``weight`` is
    ``1 / |Omega_m(unit)|`` (ties share the unit's weight), ``distance``
    the metric distance. Rows follow the data order of ``unit`` and, within
    a unit, of ``match``: the content of Stata's ``generate()`` variables
    in long form.
    """
    units: List[int] = []
    matches: List[int] = []
    weights: List[float] = []
    dists: List[float] = []
    for pos in sorted(omega):
        order = np.argsort(omega[pos])
        s = omega[pos][order]
        units.extend([pos] * len(s))
        matches.extend(s.tolist())
        if share is None:
            weights.extend([1.0 / len(s)] * len(s))
        else:
            weights.extend(share[pos][order].tolist())
        dists.extend(np.sqrt(np.sum((Xw[s] - Xw[pos]) ** 2, axis=1)).tolist())
    u = np.asarray(units, dtype=int)
    return pd.DataFrame(
        {
            "unit": index[u],
            "treated": t[u],
            "match": index[np.asarray(matches, dtype=int)],
            "weight": weights,
            "distance": dists,
        }
    )


def _raise_deficient(
    flags: np.ndarray, index: pd.Index, *, reason: str, hint: str
) -> None:
    """Raise ``DataInsufficient`` naming the flagged observations.

    The exception's ``unmatched`` attribute is a boolean Series on
    ``index`` (Stata's ``osample()``); the message lists up to ten labels.
    """
    labels = index[flags].tolist()
    shown = ", ".join(repr(v) for v in labels[:10])
    more = f" (and {len(labels) - 10} more)" if len(labels) > 10 else ""
    err = DataInsufficient(
        f"nnmatch: {len(labels)} observation(s) {reason}: index {shown}{more}.",
        recovery_hint=hint,
        diagnostics={
            "n_unmatched": len(labels),
            "n_obs": int(len(flags)),
            "unmatched_index": labels[:50],
        },
    )
    err.unmatched = pd.Series(flags, index=index, name="unmatched")
    raise err


def _column_list(value: Any, name: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        cols = list(value)
    except TypeError as exc:
        raise MethodIncompatibility(
            f"nnmatch: {name} must be a column name or a list of column names.",
            diagnostics={name: repr(value)},
        ) from exc
    if not all(isinstance(c, str) for c in cols):
        raise MethodIncompatibility(
            f"nnmatch: {name} must contain column names.",
            diagnostics={name: repr(value)},
        )
    return cols


def nnmatch(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    *,
    estimand: str = "ATT",
    n_matches: int = 1,
    metric: str = "mahalanobis",
    exact: Optional[Union[str, Sequence[str]]] = None,
    caliper: Optional[float] = None,
    bias_adjust: Optional[Union[bool, str, Sequence[str]]] = None,
    vce: str = "robust",
    vce_nn: int = 2,
    dtol: float = 1e-8,
    alpha: float = 0.05,
    se_type: str = "population",
    weights: Optional[str] = None,
) -> CausalResult:
    """Abadie-Imbens nearest-neighbour matching on covariates.

    Reached as ``sp.match(..., method='nnmatch')``. Reproduces Stata
    ``teffects nnmatch (y x) (treat)``: matching with replacement, every tie
    kept, the Abadie-Imbens (2006) variance and the Abadie-Imbens (2011)
    bias adjustment.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
        Outcome and 0/1 treatment columns.
    covariates : list of str
        Matching covariates.
    estimand : {'ATT', 'ATC', 'ATE'}, default 'ATT'
        ``'ATT'`` is Stata's ``atet``; Stata's own default is the ATE.
        ``'ATC'`` averages over the controls (``nnmatch ..., tc(atc)``):
        each control is matched to treated units, and the bias
        adjustment is fitted on the treated.
    n_matches : int, default 1
        Matches per unit, ``nneighbor(#)``. Ties at the last distance are
        all kept, so a unit can have more.
    metric : {'mahalanobis', 'ivariance', 'euclidean'}, default 'mahalanobis'
        Distance on the matching covariates: the inverse of their full-sample
        covariance, the inverse of its diagonal, or the identity. Note that
        ``sp.match(distance='euclidean')`` standardises the covariates first,
        which is the ``'ivariance'`` metric here; ``'euclidean'`` here is on
        the raw scale, as in Stata.
    exact : str or list of str, optional
        Covariates on which a match must agree exactly, ``ematch()``. They
        need not be among ``covariates``.
    caliper : float, optional
        Largest admissible distance, in units of the metric. A unit with
        fewer than ``n_matches`` admissible units keeps the ones it has,
        with a warning: Stata reads ``caliper()`` as a condition and
        stops there, so with a caliper every unit meets the two agree and
        otherwise Stata reports nothing.
    bias_adjust : bool, str or list of str, optional
        Covariates of the bias-adjustment regression, ``biasadj()``.
        ``True`` uses the matching covariates.
    vce : {'robust', 'iid'}, default 'robust'
        ``'robust'`` estimates the conditional outcome variance unit by unit
        from ``vce_nn`` nearest same-arm units; ``'iid'`` assumes it
        constant.
    vce_nn : int, default 2
        ``h`` in Stata's ``vce(robust, nn(h))``: same-arm neighbours used,
        with the unit itself, for its conditional variance.
    dtol : float, default 1e-8
        Distances within ``dtol`` of the ``n_matches``-th are ties, so two
        controls whose distances agree to rounding are both used. Stata's
        ``teffects nnmatch`` breaks ties on the exact distance (its
        ``dtolerance()`` is about exact matching, not this); ``dtol=0``
        reproduces it.
    alpha : float, default 0.05
    se_type : {'population', 'sample'}, default 'population'
        ``'population'`` is the standard error of the population effect
        (Stata ``teffects nnmatch``; ``nnmatch ..., population``).
        ``'sample'`` is that of the sample effect (SATE / SATT / SATC),
        the default of the older SSC ``nnmatch``: it conditions on the
        covariates, so it drops the spread of the unit-level effects and
        weighs each unit's conditional variance by ``(own + K_m)^2``. The
        point estimate is the same.
    weights : str, optional
        Column of positive observation weights, the ``[pw = w]`` of the
        SSC ``nnmatch`` command (``teffects nnmatch`` takes frequency
        weights only). A unit's matched set is its nearest opposite-arm
        units taken until their weights reach ``n_matches``, plus the
        ties at the last distance; the imputed outcome is their weighted
        mean; the effect is the ``w``-weighted mean over the averaged
        units; ``K_m(j) = sum_i w_i w_j / W_i`` with ``W_i`` the weight of
        ``i``'s set; the robust variance of unit ``i`` uses its nearest
        same-arm units (itself included) until their weights reach
        ``vce_nn + w_i``, with divisor ``sum w - 1``; the metric's scale
        uses weighted moments. The variance for the population ATE keeps
        the ``K_m^2 + 2 K_m - K'_m`` factor of the unweighted formula, as
        the output of ``nnmatch`` 1.3.1 shows. With unit weights the
        results are the unweighted ones. Weights that should reach
        ``n_matches`` exactly (0.7 + 0.2 + 0.1) do so here whatever their
        rounding. Stata's ``nnmatch`` may then take one more unit; with
        ``dtol=0`` weights are added and distances compared as it does.

    Returns
    -------
    CausalResult
        ``estimate`` / ``se`` / ``ci`` use the normal distribution, as
        ``teffects`` does. ``detail`` is the balance table (standardized
        differences and variance ratios, raw and matched). ``model_info``
        carries ``matches_min`` / ``matches_max``, ``n_treated``,
        ``n_control``, ``match_weights`` (``K_m`` by unit, a Series on the
        index of the estimation sample) and ``matches``, the matched sets
        in long form (columns ``unit``, ``treated``, ``match``, ``weight``,
        ``distance``; ``unit`` / ``match`` are labels of ``data.index``,
        ``weight`` is ``1 / |Omega_m(unit)|``), the content of Stata's
        ``generate()`` variables. Under the ATT only treated units have
        matched sets.

    Raises
    ------
    DataInsufficient
        When a unit has no admissible match under ``exact`` or ``caliper``,
        or, with ``vce='robust'`` and ``exact``, fewer than ``vce_nn``
        same-arm units in its exact cell. The exception's
        ``diagnostics['n_unmatched']`` counts them, the message names
        their index labels, and its ``unmatched`` attribute is a boolean
        Series flagging them, the analogue of Stata's ``osample()``. As in
        Stata, ``vce='robust'`` with ``exact`` checks every observation,
        the controls included even for the ATT; ``vce='iid'`` checks only
        the units whose missing outcome is imputed. Controls with no
        treated unit within ``caliper`` under the ATT, which Stata's
        robust variance also refuses, only warn: the estimate does not
        use their matches.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.datasets.nsw_dw()
    >>> res = sp.match(df, y='re78', treat='treat',
    ...                covariates=['age', 'education', 're74', 're75'],
    ...                method='nnmatch', bias_adjust=True)
    >>> res.estimand
    'ATT'

    References
    ----------
    abadie2006large, abadie2011bias
    """
    estimand_key = str(estimand).upper()
    if estimand_key == "ATET":
        estimand_key = "ATT"
    if estimand_key not in ("ATT", "ATE", "ATC"):
        raise MethodIncompatibility(
            f"nnmatch: estimand must be 'ATT', 'ATC' or 'ATE', got {estimand!r}.",
            diagnostics={"estimand": estimand},
        )
    se_key = str(se_type).lower()
    if se_key not in ("population", "sample"):
        raise MethodIncompatibility(
            f"nnmatch: se_type must be 'population' or 'sample', got {se_type!r}.",
            diagnostics={"se_type": se_type},
        )
    # The arm whose effect is averaged: 1 for the ATT, 0 for the ATC.
    focal = {"ATT": 1, "ATC": 0}.get(estimand_key)
    metric_key = str(metric).lower()
    if metric_key not in _METRICS:
        raise MethodIncompatibility(
            f"nnmatch: metric must be one of {_METRICS}, got {metric!r}.",
            diagnostics={"metric": metric},
        )
    vce_key = str(vce).lower()
    if vce_key not in ("robust", "iid"):
        raise MethodIncompatibility(
            f"nnmatch: vce must be 'robust' or 'iid', got {vce!r}.",
            diagnostics={"vce": vce},
        )
    m = int(n_matches)
    h = int(vce_nn)
    if m < 1:
        raise MethodIncompatibility("nnmatch: n_matches must be at least 1.")
    if h < 1:
        raise MethodIncompatibility("nnmatch: vce_nn must be at least 1.")
    if caliper is not None and not float(caliper) > 0:
        raise MethodIncompatibility("nnmatch: caliper must be positive.")

    cov_cols = _column_list(covariates, "covariates")
    if not cov_cols:
        raise MethodIncompatibility("nnmatch: covariates must not be empty.")
    exact_cols = _column_list(exact, "exact")
    if bias_adjust is True:
        bias_cols = list(cov_cols)
    elif bias_adjust is False or bias_adjust is None:
        bias_cols = []
    else:
        bias_cols = _column_list(bias_adjust, "bias_adjust")

    needed = [y, treat, *cov_cols, *exact_cols, *bias_cols]
    if weights is not None:
        needed.append(weights)
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "covariates": cov_cols,
            "exact": exact_cols,
            # bias_adjust=True reuses covariates; only a list names new columns
            "bias_adjust": None if bias_adjust is True else bias_cols,
            "weights": weights,
        },
        function="sp.match(method='nnmatch')",
    )
    clean = data[list(dict.fromkeys(needed))].dropna()
    t = clean[treat].to_numpy()
    if not np.isin(t, (0, 1)).all():
        raise MethodIncompatibility(
            f"nnmatch: treatment column {treat!r} must be coded 0/1.",
            diagnostics={"values": np.unique(t)[:10].tolist()},
        )
    t = t.astype(int)
    n = len(clean)
    idx1, idx0 = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    n1, n0 = len(idx1), len(idx0)
    if n1 < 2 or n0 < 2:
        raise DataInsufficient(
            "nnmatch: need at least two treated and two control units.",
            diagnostics={"n_treated": n1, "n_control": n0},
        )

    Y = clean[y].to_numpy(dtype=float)
    X = clean[cov_cols].to_numpy(dtype=float)
    W = None
    if weights is not None:
        W = clean[weights].to_numpy(dtype=float)
        if not np.all(np.isfinite(W)) or np.any(W <= 0):
            raise MethodIncompatibility(
                f"nnmatch: weights column {weights!r} must be positive and " "finite.",
                recovery_hint="Drop the rows with zero or negative weight.",
                diagnostics={"n_nonpositive": int(np.sum(~(W > 0)))},
            )
        Xw = weighted_metric_transform(X, metric_key, W)
    else:
        Xw = _metric_transform(X, metric_key)
    exact_code = None
    if exact_cols:
        exact_code = (
            clean[exact_cols]
            .apply(tuple, axis=1)
            .astype("category")
            .cat.codes.to_numpy()
        )
    cal = None if caliper is None else float(caliper)

    arms = {1: idx1, 0: idx0}
    # Units whose missing potential outcome must be imputed.
    targets = [1, 0] if focal is None else [focal]

    omega: Dict[int, np.ndarray] = {}
    unmatched = np.zeros(n, dtype=bool)
    for g in targets:
        own, other = arms[g], arms[1 - g]
        if W is None:
            sets = _neighbour_sets(
                Xw[own],
                Xw[other],
                m,
                dtol,
                exact_rows=None if exact_code is None else exact_code[own],
                exact_pool=None if exact_code is None else exact_code[other],
                caliper=cal,
            )
        else:
            sets = weighted_neighbour_sets(
                Xw[own],
                Xw[other],
                np.full(len(own), float(m)),
                W[other],
                dtol,
                exact_rows=None if exact_code is None else exact_code[own],
                exact_pool=None if exact_code is None else exact_code[other],
                caliper=cal,
            )
        for pos, s in zip(own, sets):
            if s.size == 0:
                unmatched[pos] = True
            omega[int(pos)] = other[s]
    n_ctrl_outside_caliper = 0
    if vce_key == "robust" and focal is not None and exact_cols:
        # Stata's robust variance needs a match for every observation, the
        # controls included, even under atet ("no exact matches for
        # observation #", r(459)); vce(iid) checks the treated only.
        _flag_controls_without_match(
            unmatched,
            Xw,
            arms[1 - focal],
            arms[focal],
            exact_code=exact_code,
            caliper=None,
            dtol=dtol,
        )
    if vce_key == "robust" and focal is not None and cal is not None:
        # Stata stops here too ("no nearest-neighbor matches for observation
        # # within caliper"). Like a treated unit short of n_matches inside
        # the caliper, this is reported with a warning below rather than
        # refused: the ATT does not use the controls' matches.
        outside = np.zeros(n, dtype=bool)
        _flag_controls_without_match(
            outside,
            Xw,
            arms[1 - focal],
            arms[focal],
            exact_code=exact_code,
            caliper=cal,
            dtol=dtol,
        )
        n_ctrl_outside_caliper = int(np.sum(outside & ~unmatched))
    if unmatched.any():
        _raise_deficient(
            unmatched,
            clean.index,
            reason=(
                "have no admissible match under "
                + (
                    " and ".join(
                        w
                        for w, on in (
                            ("exact=", bool(exact_cols)),
                            ("caliper=", cal is not None),
                        )
                        if on
                    )
                    or "the matching rule"
                )
            ),
            hint=(
                "Relax the restriction, or drop the flagged observations "
                "(the exception's `unmatched` attribute) and re-estimate."
                + (
                    " With vce='robust' Stata requires a match for the "
                    "controls as well, even for the ATT; vce='iid' checks "
                    "the treated only."
                    if vce_key == "robust" and focal is not None
                    else ""
                )
            ),
        )

    # Matching weights K_m, K'_m.
    K = np.zeros(n)
    Kp = np.zeros(n)
    n_set = np.zeros(n)
    # Share of each match in its unit's imputation: 1 / |set|, or
    # w_j / W_i with weights.
    share: Dict[int, np.ndarray] = {}
    for pos, s in omega.items():
        if W is None:
            share[pos] = np.full(len(s), 1.0 / len(s))
            K[s] += 1.0 / len(s)
            Kp[s] += 1.0 / len(s) ** 2
        else:
            share[pos] = W[s] / W[s].sum()
            K[s] += W[pos] * share[pos]
            Kp[s] += W[pos] * share[pos] ** 2
        n_set[pos] = len(s)

    # Bias-adjustment slopes by donor arm.
    beta: Dict[int, np.ndarray] = {}
    bias_omitted: Dict[int, List[str]] = {}
    Xb = None
    if bias_cols:
        # Stata checks the adjustment covariates for collinearity within
        # each treatment level (all units of the arm, unweighted) and drops
        # a collinear one from the adjustment altogether ("biasadj()
        # variable x has been dropped due to collinearity with other
        # variables at treatment level 1"), so it leaves the other arm's
        # regression too.
        dropped_all: List[str] = []
        for g in (0, 1):
            rows = arms[g]
            design = np.column_stack(
                [np.ones(len(rows)), clean[bias_cols].to_numpy(dtype=float)[rows]]
            )
            _, omitted_g = independent_columns(design, ["_cons", *bias_cols])
            gone = [o["variable"] for o in omitted_g]
            if gone:
                warnings.warn(
                    "nnmatch: bias_adjust variable(s) "
                    + ", ".join(gone)
                    + " dropped due to collinearity with other variables "
                    f"at treatment level {g} (as Stata teffects nnmatch).",
                    UserWarning,
                    stacklevel=3,
                )
                dropped_all += gone
                bias_cols = [c for c in bias_cols if c not in gone]
        if dropped_all:
            bias_omitted[-1] = dropped_all
        Xb = clean[bias_cols].to_numpy(dtype=float)
        for g in targets:
            donor = 1 - g
            rows = arms[donor]
            beta[donor], dropped = _wls_slopes(
                Xb[rows],
                Y[rows],
                K[rows],
                bias_cols,
                arm="treated" if donor == 1 else "controls",
            )
            if dropped:
                bias_omitted[int(donor)] = dropped

    # Imputed potential outcomes. `pair_ms` keeps, per target, the mean
    # squared difference between its outcome and each match's (adjusted)
    # outcome, which is what the homoskedastic variance averages.
    y_obs_arm = {1: np.full(n, np.nan), 0: np.full(n, np.nan)}
    pair_vals: Dict[int, np.ndarray] = {}
    for pos, s in omega.items():
        donor = 1 - int(t[pos])
        vals = Y[s]
        if Xb is not None:
            vals = vals + (Xb[pos] - Xb[s]) @ beta[donor]
        y_obs_arm[donor][pos] = float(vals.mean() if W is None else vals @ share[pos])
        pair_vals[pos] = vals
    for g in (1, 0):
        y_obs_arm[g][arms[g]] = Y[arms[g]]

    wt = np.ones(n) if W is None else W
    if focal is not None:
        rows_f = arms[focal]
        diff = y_obs_arm[1][rows_f] - y_obs_arm[0][rows_f]
        wt_f = wt[rows_f]
    else:
        diff = y_obs_arm[1] - y_obs_arm[0]
        wt_f = wt
    if W is None:
        est = float(diff.mean())
        denom = float(len(diff))
    else:
        denom = float(wt_f.sum())
        est = float(wt_f @ diff) / denom

    # Conditional outcome variance xi2.
    if vce_key == "robust":
        # Sample variance of the outcome over the unit and its h nearest
        # same-arm units (ties kept): h + 1 units when there are no ties.
        # The neighbours must agree on `exact` as the matches do.
        if exact_code is not None:
            # Stata: "fewer than h exact matches for observation # when
            # in-group matching for the robust() option", r(459). Every
            # unit needs h same-arm units (itself excluded) in its cell.
            short = np.zeros(n, dtype=bool)
            for g in (1, 0):
                rows = arms[g]
                codes, counts = np.unique(exact_code[rows], return_counts=True)
                n_same = dict(zip(codes.tolist(), (counts - 1).tolist()))
                short[rows] = [n_same[c] < h for c in exact_code[rows].tolist()]
            if short.any():
                _raise_deficient(
                    short,
                    clean.index,
                    reason=(
                        f"have fewer than vce_nn={h} same-arm units agreeing "
                        "on exact=, which the robust variance needs"
                    ),
                    hint=(
                        "Use vce='iid', lower vce_nn, coarsen the exact= "
                        "variables, or drop the flagged observations (the "
                        "exception's `unmatched` attribute)."
                    ),
                )
        xi2 = np.full(n, np.nan)
        for g in (1, 0):
            rows = arms[g]
            code = None if exact_code is None else exact_code[rows]
            yg = Y[rows]
            if W is None:
                sets = _neighbour_sets(
                    Xw[rows], Xw[rows], h + 1, dtol, exact_rows=code, exact_pool=code
                )
                for local, s in enumerate(sets):
                    xi2[rows[local]] = (
                        float(np.var(yg[s], ddof=1)) if len(s) > 1 else 0.0
                    )
                continue
            wg = W[rows]
            sets = weighted_neighbour_sets(
                Xw[rows],
                Xw[rows],
                h + counted_weights(wg, dtol),
                wg,
                dtol,
                exact_rows=code,
                exact_pool=code,
            )
            for local, s in enumerate(sets):
                ws = wg[s]
                total = float(ws.sum())
                if total <= 1.0:
                    raise DataInsufficient(
                        "nnmatch: the same-arm units of an observation weigh "
                        f"{total:g} in all, so their weighted variance (divisor "
                        "sum(w) - 1) is undefined.",
                        recovery_hint="Use vce='iid' or larger weights.",
                    )
                ybar = float(ws @ yg[s]) / total
                xi2[rows[local]] = float(ws @ (yg[s] - ybar) ** 2) / (total - 1.0)
    else:
        # Homoskedastic: half the mean, over targets, of the average squared
        # discrepancy between a unit and each of its matches. With one
        # match per unit this is half the mean squared matched difference;
        # with several it is larger than squaring the averaged difference.
        # With weights the mean over targets is w-weighted and the mean over
        # a unit's matches uses their shares (nnmatch: reg eps2 [aw = mw]).
        if W is None:
            sq = [
                float(np.mean(((2 * t[pos] - 1) * (Y[pos] - vals) - est) ** 2))
                for pos, vals in pair_vals.items()
            ]
            xi2 = np.full(n, 0.5 * float(np.mean(sq)))
        else:
            sq = [
                float(share[pos] @ (((2 * t[pos] - 1) * (Y[pos] - vals) - est) ** 2))
                for pos, vals in pair_vals.items()
            ]
            w_sq = np.array([W[pos] for pos in pair_vals])
            xi2 = np.full(n, 0.5 * float(w_sq @ np.array(sq)) / float(w_sq.sum()))

    if se_key == "sample":
        # Sample effect (SATE / SATT / SATC; Abadie et al. 2004, nnmatch's
        # default): conditional on the covariates, so only the outcome noise
        # counts. A unit enters with its own weight (1 when its effect is
        # averaged) plus K_m for its use as a match.
        own_w = np.ones(n) if focal is None else (t == focal).astype(float)
        if W is not None:
            own_w = own_w * W
        var = float(np.sum((own_w + K) ** 2 * xi2)) / denom**2
    else:
        # The output of nnmatch 1.3.1 with [pw=] has the squared unit effects
        # weighted by w and the K_m factors of the unweighted formula; with
        # unit weights this is Abadie-Imbens (2006).
        spread = (diff - est) ** 2 if W is None else wt_f * (diff - est) ** 2
        k_fac = K**2 - Kp if focal is not None else K**2 + 2.0 * K - Kp
        var = (float(np.sum(spread)) + float(np.sum(xi2 * k_fac))) / denom**2
    se = float(np.sqrt(var)) if var >= 0 else float("nan")

    z = est / se if se > 0 else float("nan")
    pvalue = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    crit = stats.norm.ppf(1 - alpha / 2)
    ci = (est - crit * se, est + crit * se)

    # Matched-sample weights: a unit counts once for itself when it is a
    # matching target, plus K_m for the times it is used as a match.
    w_matched = K.copy()
    for g in targets:
        w_matched[arms[g]] += 1.0 if W is None else W[arms[g]]
    balance = _balance_table(X, t, w_matched, cov_cols, w_raw=W)

    counts = n_set[np.concatenate([arms[g] for g in targets])]
    n_pool_min = min(len(arms[1 - g]) for g in targets)
    n_short = int(np.sum(counts < min(m, n_pool_min)))
    if cal is not None and n_short:
        # teffects nnmatch stops here ("fewer than m nearest-neighbor
        # matches for observation ... within caliper"); its caliper is a
        # condition, not a restriction (pinned in psm_options_Stata.json).
        warnings.warn(
            f"nnmatch: {n_short} unit(s) have fewer than n_matches={m} "
            f"admissible matches within caliper={cal:g} and are matched to "
            "the ones they have. Stata teffects nnmatch refuses this "
            "configuration, so the estimate is not one it reports; widen the "
            "caliper to reproduce it.",
            UserWarning,
            stacklevel=3,
        )
    if n_ctrl_outside_caliper:
        warnings.warn(
            f"nnmatch: {n_ctrl_outside_caliper} control(s) have no treated "
            f"unit within caliper={cal:g}. The ATT does not use their "
            "matches, but Stata teffects nnmatch with vce(robust) refuses "
            "this configuration (vce(iid) does not), so the standard error "
            "is not one it reports.",
            UserWarning,
            stacklevel=3,
        )
    model_info: Dict[str, Any] = {
        "estimator": "nnmatch",
        "reference": "Stata teffects nnmatch",
        "metric": metric_key,
        "n_matches": m,
        "matches_min": int(counts.min()),
        "matches_max": int(counts.max()),
        "exact": exact_cols,
        "caliper": cal,
        "bias_adjust": bias_cols,
        "vce": vce_key,
        "vce_nn": h if vce_key == "robust" else None,
        "se_type": se_key,
        "n_treated": n1,
        "n_control": n0,
        "n_matched_treated": float(w_matched[idx1].sum()),
        "n_matched_control": float(w_matched[idx0].sum()),
        "match_weights": pd.Series(K, index=clean.index, name="K_m"),
        "matches": _matches_table(omega, Xw, t, clean.index, share),
        "weights": weights,
        "inference": "z",
    }
    if bias_omitted:
        model_info["bias_adjust_omitted"] = {
            {1: "treated", 0: "controls", -1: "collinear_within_arm"}[g]: v
            for g, v in bias_omitted.items()
        }
        model_info["bias_adjust"] = bias_cols
    return CausalResult(
        method="Nearest-neighbour matching (Abadie-Imbens)",
        estimand=estimand_key,
        estimate=est,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=balance,
        model_info=model_info,
        _citation_key="matching",
    )
