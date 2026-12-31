"""``sp.tmle(estimand='TSM')``: treatment-specific means, any number of arms.

Each level ``a`` of a discrete treatment has its own score equation,
``I(A = a) / g_a(W) {Y - Q(a, W)}``, so its mean ``E[Y(a)]`` is targeted by
its own fluctuation. Contrasts are smooth functions of the means, and their
standard errors come from the joint influence functions.

With two levels the means are those of ``fluctuation='per_arm'``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._joint_wald import wald_or_drop
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _fluctuation as fl
from ._targeting import cluster_se

_MAX_LEVELS = 20


def multinomial_super_learner(
    W: np.ndarray,
    code: np.ndarray,
    K: int,
    library: Any,
    weights: Optional[np.ndarray],
    n_folds: int,
    seed: int,
) -> Any:
    """``W -> n x K`` probabilities: one Super Learner per level (one in all
    for two levels), rescaled to add up to one."""
    if K == 2:
        sl = fl.super_learner_fit(
            library,
            W,
            (code == 1).astype(float),
            weights,
            "classification",
            n_folds,
            seed,
        )

        def two(X: np.ndarray) -> np.ndarray:
            p = sl.predict(X)
            return np.column_stack([1 - p, p])

        return two
    fits = [
        fl.super_learner_fit(
            library,
            W,
            (code == k).astype(float),
            weights,
            "classification",
            n_folds,
            seed,
        )
        for k in range(K)
    ]

    def many(X: np.ndarray) -> np.ndarray:
        P = np.column_stack([np.clip(f.predict(X), 1e-12, 1.0) for f in fits])
        out: np.ndarray = P / P.sum(axis=1, keepdims=True)
        return out

    return many


def _given(
    value: Any, n: int, K: int, what: str, levels: Sequence[Any]
) -> Optional[np.ndarray]:
    if value is None:
        return None
    v = np.asarray(value, dtype=float)
    if v.shape != (n, K) or not np.isfinite(v).all():
        raise MethodIncompatibility(
            f"tmle: with estimand='TSM', {what} must be a finite array of shape "
            f"({n}, {K}), one column per treatment level {list(levels)}; got "
            f"shape {v.shape}.",
            recovery_hint="Order the columns by the sorted treatment levels.",
        )
    return v


def fit_tsm(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    *,
    outcome_library: Any,
    propensity_library: Any,
    n_folds: int,
    alpha: float,
    propensity_bounds: Any,
    random_state: int,
    Q: Any,
    g1W: Any,
    q_bound: float,
    fold_indices: Any,
    weights: Optional[str],
    cluster: Optional[str],
    reference: Any,
) -> CausalResult:
    """Fit every treatment-specific mean and all contrasts."""
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "covariates": covariates,
            "weights": weights,
            "cluster": cluster,
        },
        function="sp.tmle",
    )
    cols = list(
        dict.fromkeys(
            [y, treat] + list(covariates) + [c for c in (weights, cluster) if c]
        )
    )
    keep = data[cols].notna().all(axis=1).to_numpy()
    df = data.loc[keep, cols]
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    W = df[covariates].to_numpy(dtype=float)
    levels = sorted(df[treat].unique().tolist())
    K = len(levels)
    if K < 2 or K > _MAX_LEVELS:
        raise MethodIncompatibility(
            f"tmle: {treat!r} takes {K} values; estimand='TSM' is for a "
            f"discrete treatment with 2 to {_MAX_LEVELS} levels.",
            recovery_hint="Use sp.tmle_shift for a continuous treatment.",
            diagnostics={"n_levels": K},
        )
    code = np.asarray(pd.Categorical(df[treat], categories=levels).codes)
    counts = np.bincount(code, minlength=K)
    if counts.min() < 5:
        raise DataInsufficient(
            f"tmle: level {levels[int(counts.argmin())]!r} of {treat!r} has "
            f"only {int(counts.min())} rows.",
            recovery_hint="Merge sparse levels.",
            diagnostics={"counts": dict(zip(map(str, levels), counts.tolist()))},
        )
    if reference is None:
        reference = levels[0]
    if reference not in levels:
        raise MethodIncompatibility(
            f"tmle: reference={reference!r} is not a level of {treat!r}.",
            recovery_hint=f"Use one of {levels}.",
        )
    ow = None
    if weights is not None:
        ow = df[weights].to_numpy(dtype=float)
        if not np.isfinite(ow).all() or (ow <= 0).any():
            raise MethodIncompatibility(
                "tmle with a multi-valued treatment: weights must be finite and "
                "strictly positive."
            )
        ow = ow / ow.mean()
    w = np.ones(n) if ow is None else ow
    cl = pd.factorize(df[cluster])[0] if cluster else None
    folds = None
    if fold_indices is not None:
        from ..core._validate import validate_fold_indices

        if Q is not None or g1W is not None:
            raise MethodIncompatibility(
                "tmle: fold_indices cross-fits the nuisances, but Q / g1W were "
                "supplied.",
                recovery_hint="Drop one of the two.",
            )
        folds = validate_fold_indices(
            fold_indices, len(data), context="sp.tmle", keep=keep
        )
    scale = fl.OutcomeScale(Y, q_bound)
    Ys = scale.down(Y)
    Q_in = _given(Q, n, K, "Q", levels)
    g_in = _given(g1W, n, K, "g1W", levels)
    g: np.ndarray
    Qb, g = np.empty((n, K)), np.empty((n, K))
    dummies = (code[:, None] == np.arange(1, K)[None, :]).astype(float)
    for tr, te in fl.fold_splits(folds, n):
        wt = None if ow is None else ow[tr]
        if Q_in is None:
            sl = fl.super_learner_fit(
                outcome_library,
                np.column_stack([dummies, W])[tr],
                Ys[tr],
                wt,
                "classification" if scale.binary else "regression",
                n_folds,
                random_state,
            )
            for k in range(K):
                at = np.zeros((len(te), K - 1))
                if k:
                    at[:, k - 1] = 1.0
                Qb[te, k] = sl.predict(np.column_stack([at, W[te]]))
        if g_in is None:
            g[te] = multinomial_super_learner(
                W[tr], code[tr], K, propensity_library, wt, n_folds, random_state
            )(W[te])
    if Q_in is not None:
        Qb = scale.down(Q_in)
    if g_in is not None:
        g = g_in
    Qb = scale.clip(Qb)
    raw = g
    g = np.clip(raw, propensity_bounds[0], propensity_bounds[1])
    clipped = int(((raw < propensity_bounds[0]).any(axis=1)).sum())

    means, ics = np.empty(K), np.empty((n, K))
    eps = np.empty(K)
    for k in range(K):
        H = (code == k) / g[:, k]
        eps[k] = fl.solve_epsilon(Ys, Qb[:, k], H, w, "tmle")
        q = scale.up(fl.move(Qb[:, k], eps[k], 1.0 / g[:, k]))
        means[k] = float(np.mean(w * q))
        ics[:, k] = w * (H * (Y - q) + q - means[k])
    se_of = cluster_se(cl, n)
    detail, names = _table(levels, reference, means, ics, se_of, alpha, Y)
    V = _vcov(ics, cl, n)
    ref = levels.index(reference)
    others = [k for k in range(K) if k != ref]
    C = np.zeros((K - 1, K))
    for i, k in enumerate(others):
        C[i, k], C[i, ref] = 1.0, -1.0
    diff = C @ means
    wald, wald_df, _ = wald_or_drop(
        diff,
        C @ V @ C.T,
        "sp.tmle: the joint test of the contrasts",
        names=[levels[k] for k in others],
    )
    if clipped > 0.05 * n:
        import warnings

        warnings.warn(
            f"sp.tmle: {clipped}/{n} rows have a treatment probability below "
            f"{propensity_bounds[0]:g} for some level; overlap is poor.",
            UserWarning,
            stacklevel=4,
        )
    head = detail.iloc[K]  # the first contrast, level against reference
    return CausalResult(
        method="Targeted maximum likelihood, treatment-specific means",
        estimand=str(head["parameter"]),
        estimate=float(head["estimate"]),
        se=float(head["se"]),
        pvalue=float(head["pvalue"]),
        ci=(float(head["ci_lower"]), float(head["ci_upper"])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info={
            "estimand": "TSM",
            "levels": levels,
            "reference": reference,
            "n_by_level": dict(zip(levels, counts.tolist())),
            "means": pd.Series(means, index=levels),
            "vcov_means": pd.DataFrame(V, index=levels, columns=levels),
            "influence_functions": pd.DataFrame(ics, index=df.index, columns=levels),
            "joint_test": {
                "null": "all treatment-specific means are equal",
                "chi2": wald,
                "df": wald_df,
                "pvalue": float(stats.chi2.sf(wald, wald_df)),
            },
            "epsilon": dict(zip(levels, eps.tolist())),
            "fluctuation": "per_arm",
            "propensity_bounds": tuple(propensity_bounds),
            "propensity_diagnostics": {
                "min_by_level": dict(zip(levels, raw.min(axis=0).tolist())),
                "n_rows_clipped_below": clipped,
            },
            "cross_fitted": folds is not None,
            "n_cv_folds": None if folds is None else int(folds.max() + 1),
            "outcome_type": "binary" if scale.binary else "continuous",
            "weights": weights,
            "cluster": cluster,
            "se_method": "efficient_influence_function",
        },
        _citation_key="tmle",
    )


def _vcov(ics: np.ndarray, cl: Optional[np.ndarray], n: int) -> np.ndarray:
    if cl is None:
        return np.atleast_2d(np.cov(ics, rowvar=False)) / n
    G = int(cl.max()) + 1
    S = np.zeros((G, ics.shape[1]))
    np.add.at(S, cl, ics)
    S = S - S.mean(axis=0)
    out: np.ndarray = G / (G - 1) * S.T @ S / n**2
    return out


def _table(
    levels: List[Any],
    reference: Any,
    means: np.ndarray,
    ics: np.ndarray,
    se_of: Any,
    alpha: float,
    Y: np.ndarray,
) -> Any:
    z = float(stats.norm.ppf(1 - alpha / 2))
    rows: List[Dict[str, Any]] = []
    ref = levels.index(reference)
    m0, ic0 = means[ref], ics[:, ref]

    def add(name: str, est: float, ic: np.ndarray, log: bool = False) -> None:
        se = se_of(ic)
        mid = np.log(est) if log else est
        lo, hi = mid - z * se, mid + z * se
        rows.append(
            {
                "parameter": name,
                "estimate": est,
                "se": est * se if log else se,
                "ci_lower": float(np.exp(lo)) if log else lo,
                "ci_upper": float(np.exp(hi)) if log else hi,
                "pvalue": float(2 * stats.norm.sf(abs(mid / se))) if se > 0 else np.nan,
                "se_log": se if log else np.nan,
            }
        )

    others = [k for k in range(len(levels)) if k != ref]
    for k, a in enumerate(levels):
        add(f"E[Y({a})]", float(means[k]), ics[:, k])
    for k in others:
        add(
            f"E[Y({levels[k]})] - E[Y({reference})]",
            float(means[k] - m0),
            ics[:, k] - ic0,
        )
    if Y.min() >= 0 and (means > 0).all():
        for k in others:
            add(
                f"E[Y({levels[k]})] / E[Y({reference})]",
                float(means[k] / m0),
                ics[:, k] / means[k] - ic0 / m0,
                log=True,
            )
    if Y.min() >= 0 and Y.max() <= 1 and ((means > 0) & (means < 1)).all():
        for k in others:
            mk = means[k]
            add(
                f"OR {levels[k]} vs {reference}",
                float((mk / (1 - mk)) / (m0 / (1 - m0))),
                ics[:, k] / (mk * (1 - mk)) - ic0 / (m0 * (1 - m0)),
                log=True,
            )
    frame = pd.DataFrame(rows)
    return frame, frame["parameter"].tolist()
