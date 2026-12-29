"""Two-stage DiD with a user-specified first and second stage.

:func:`statspai.gardner_did` in its original form takes the first-treatment
period and fits unit and period effects. R ``did2s`` and Stata ``did2s`` are
more general: the untreated rows are whatever a treatment dummy marks, the
first stage is any set of fixed effects and covariates, and the second stage
any set of regressors. This module is that form. The algebra, including the
Butts-Gardner covariance, is the one in :mod:`statspai.did.gardner_2s`; only
the two designs are built differently.
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._reference_dist import critical_value, two_sided_p
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._crit import conventions
from ._normal_equations import identified_rows, less_level_means

__all__ = ["did2s_general"]

_FACTOR = re.compile(r"^i(?:b(\d+))?\.([^\W\d]\w*)$")


def _cell_codes(df: pd.DataFrame, spec: str) -> Tuple[np.ndarray, int]:
    """Integer codes of one fixed effect: a column, or ``a#b`` for the cell."""
    parts = [p.strip() for p in str(spec).split("#") if p.strip()]
    if not parts:
        raise MethodIncompatibility(f"gardner_did: empty fixed effect {spec!r}.")
    missing = [p for p in parts if p not in df.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            {"fe": spec} if len(parts) == 1 else missing,
            list(df.columns),
            context="sp.gardner_did",
        )
    codes = df.groupby(parts, sort=True, dropna=False).ngroup().to_numpy()
    return codes, int(codes.max()) + 1 if len(codes) else 0


def _stage1_design(
    df: pd.DataFrame,
    fe: Sequence[str],
    controls: Sequence[str],
    untreated: Optional[np.ndarray] = None,
) -> sparse.csr_matrix:
    """Intercept, one block of dummies per fixed effect (first level dropped)
    and the covariates. Levels are coded over every row; ``_imputable`` has
    dropped the rows whose level no untreated row carries."""
    n = len(df)
    rows = np.arange(n)
    parts: List[sparse.spmatrix] = [sparse.csr_matrix(np.ones((n, 1)))]
    for spec in fe:
        codes, n_levels = _cell_codes(df, spec)
        keep = codes > 0
        parts.append(
            sparse.csr_matrix(
                (np.ones(int(keep.sum())), (rows[keep], codes[keep] - 1)),
                shape=(n, max(n_levels - 1, 0)),
            )
        )
    if controls:
        x = df[list(controls)].to_numpy(dtype=float)
        if untreated is not None:
            first = _cell_codes(df, fe[0])[0] if len(fe) else None
            x = less_level_means(x, first, untreated)
        parts.append(sparse.csr_matrix(x))
    return sparse.hstack(parts, format="csr")


def _imputable(
    df: pd.DataFrame, fe: Sequence[str], untreated: np.ndarray
) -> np.ndarray:
    """Rows whose fixed effects the untreated rows identify.

    The others have no first-stage prediction. R ``did2s`` leaves them out of
    the second stage. Stata ``did2s`` sets their effect to zero, so that its
    estimate depends on which level happens to be the omitted one.
    """
    ok = np.ones(len(df), dtype=bool)
    lost: Dict[str, int] = {}
    for spec in fe:
        codes, n_levels = _cell_codes(df, spec)
        seen = np.zeros(n_levels, dtype=bool)
        seen[codes[untreated]] = True
        if not seen[codes].all():
            lost[spec] = int((~seen[codes]).sum())
            ok &= seen[codes]
    # Every level can have an untreated row and the sum of the effects still be
    # unknown: a set of units and a set of cells that no untreated row links.
    at, unlinked = np.flatnonzero(ok), 0
    if len(fe) > 1:
        kept = df.iloc[at].reset_index(drop=True)
        design = _stage1_design(kept, fe, [])
        known = identified_rows(design[untreated[at]], design)
        if not known.all():
            unlinked = int((~known).sum())
            ok[at[~known]] = False
    if not lost and not unlinked:
        return ok
    n_treated = int((~untreated).sum())
    if not (ok & ~untreated).any():
        raise DataInsufficient(
            "gardner_did: no treated observation has all its fixed effects "
            "among the untreated observations, so no effect is identified.",
            recovery_hint="Use coarser fixed effects in fe=.",
            diagnostics={"rows_without_untreated_level": lost},
        )
    n_levels = int(((~ok) & ~untreated).sum()) - unlinked
    reasons = []
    if n_levels:
        reasons.append(
            "no untreated observation has their level of "
            + ", ".join(f"'{k}' ({v})" for k, v in lost.items())
        )
    if unlinked:
        reasons.append(
            f"no chain of untreated observations links the levels of {unlinked}"
        )
    warnings.warn(
        f"gardner_did: dropped {int((~ok).sum())} of {n_treated} treated "
        "observations: "
        + "; ".join(reasons)
        + ". The estimand is the ATT over the remaining treated cells.",
        UserWarning,
        stacklevel=5,
    )
    return ok


def _level_label(level: Any, column: str) -> str:
    value = float(level)
    text = str(int(value)) if value.is_integer() else repr(value)
    return f"{text}.{column}"


def _stage2_design(
    df: pd.DataFrame, terms: Sequence[str]
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Columns of the second stage: a numeric column as it is, ``i.x`` /
    ``ib<k>.x`` as one indicator per level of ``x`` other than the base
    (the smallest level, or ``k``). Returns the design, its column names and
    the names of the base levels left out."""
    cols: List[np.ndarray] = []
    names: List[str] = []
    bases: List[str] = []
    for term in terms:
        m = _FACTOR.match(str(term).strip())
        if m is None:
            name = str(term).strip()
            if name not in df.columns:
                raise ColumnNotFound.from_missing(
                    {"second_stage": name}, list(df.columns), context="sp.gardner_did"
                )
            cols.append(pd.to_numeric(df[name], errors="coerce").to_numpy(float))
            names.append(name)
            continue
        column = m.group(2)
        if column not in df.columns:
            raise ColumnNotFound.from_missing(
                {"second_stage": column}, list(df.columns), context="sp.gardner_did"
            )
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(float)
        levels = np.unique(values[np.isfinite(values)])
        base = float(m.group(1)) if m.group(1) is not None else float(levels[0])
        if base not in levels:
            raise MethodIncompatibility(
                f"gardner_did: base level {m.group(1)} of {term!r} does not "
                f"occur in column '{column}'.",
                recovery_hint="Name a level that occurs, or write "
                f"'i.{column}' for the smallest one.",
            )
        bases.append(_level_label(base, column))
        for level in levels:
            if level == base:
                continue
            cols.append((values == level).astype(float))
            names.append(_level_label(level, column))
    if not cols:
        raise MethodIncompatibility("gardner_did: second_stage has no regressor.")
    return np.column_stack(cols), names, bases


def did2s_general(
    data: pd.DataFrame,
    y: str,
    *,
    treat: str,
    fe: Sequence[str],
    controls: Sequence[str],
    second_stage: Optional[Sequence[str]],
    cluster: str,
    weights: Optional[str],
    alpha: float,
    vce: str,
    crit_dist: str = "normal",
) -> CausalResult:
    """Two-stage DiD from a treatment dummy and explicit stages."""
    from .gardner_2s import _did2s_vcov, _sparse_normal_solve

    fe = [str(f) for f in fe]
    controls = [str(c) for c in controls]
    terms = None if second_stage is None else [str(t) for t in second_stage]
    fe_columns = [p.strip() for spec in fe for p in spec.split("#") if p.strip()]
    stage2_columns = (
        []
        if terms is None
        else [(_FACTOR.match(t.strip()) or [None, None, t.strip()])[2] for t in terms]
    )
    needed = [y, treat, cluster, *fe_columns, *controls, *stage2_columns]
    if weights is not None:
        needed.append(weights)
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "cluster": cluster,
            "fe": fe_columns,
            "controls": controls,
            "second_stage": stage2_columns,
            "weights": weights,
        },
        function="sp.gardner_did",
    )
    df = data.copy()
    df[y] = pd.to_numeric(df[y], errors="coerce")
    df = df.dropna(subset=list(dict.fromkeys(needed))).reset_index(drop=True)
    n = len(df)

    d = pd.to_numeric(df[treat], errors="coerce").to_numpy(float)
    if not np.all(np.isin(d, (0.0, 1.0))):
        raise MethodIncompatibility(
            f"gardner_did: treat='{treat}' must be a 0/1 indicator of the "
            "treated observations.",
            recovery_hint="Build it as (period >= first treatment period) "
            "for the units that are ever treated.",
            diagnostics={"values": np.unique(d)[:10].tolist()},
        )
    treated = d == 1.0
    untreated = ~treated
    if untreated.sum() < 10:
        raise ValueError(
            "did2s_general: Not enough untreated observations for Stage 1 (<10)."
        )
    if not treated.any():
        raise DataInsufficient(
            "gardner_did: no treated observations, the effect is undefined."
        )
    ok = _imputable(df, fe, untreated)
    n_dropped = int((~ok).sum())
    if n_dropped:
        df = df.loc[ok].reset_index(drop=True)
        d, treated, untreated, n = d[ok], treated[ok], untreated[ok], int(ok.sum())

    if weights is not None:
        w = pd.to_numeric(df[weights], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise MethodIncompatibility(
                f"weights column '{weights}' must not hold negative or "
                "infinite values",
                diagnostics={"weights": weights},
            )
    else:
        w = np.ones(n, dtype=float)
    sw = np.sqrt(w)

    # ── Stage 1 on the untreated rows ─────────────────────────────── #
    A_full = _stage1_design(df, fe, controls, untreated)
    A_full_w = sparse.csr_matrix(sparse.diags(sw) @ A_full)
    A_un_w = A_full_w[untreated]
    y_all = df[y].to_numpy(dtype=float)
    coefs = _sparse_normal_solve(
        A_un_w, A_un_w.T @ (y_all * sw)[untreated], n_controls=len(controls)
    )
    y_tilde = y_all - A_full @ coefs
    e1_un = y_tilde[untreated]

    # ── Stage 2: no intercept, as did2s ───────────────────────────── #
    names: List[str]
    bases: List[str]
    if terms is None:
        X2, names, bases = d.reshape(-1, 1), [treat], []
    else:
        X2, names, bases = _stage2_design(df, terms)
    present = np.abs(X2).sum(axis=0) > 0
    omitted = [nm for nm, ok in zip(names, present) if not ok]
    X2, kept = X2[:, present], [nm for nm, ok in zip(names, present) if ok]
    if X2.shape[1] == 0:
        raise DataInsufficient("gardner_did: every second-stage column is zero.")
    X2_w = X2 * sw[:, None]
    if _matrix_rank(X2_w) < X2_w.shape[1]:
        raise MethodIncompatibility(
            "gardner_did: the second-stage regressors are collinear, so "
            "their coefficients are not identified.",
            recovery_hint="Drop one of the collinear columns; the second "
            "stage has no intercept, so a full set of indicators is fine "
            "but an indicator plus its complement and a constant is not.",
            diagnostics={"second_stage": kept},
        )
    coef2 = _lstsq(X2_w, y_tilde * sw, rcond=None)[0]
    e2 = y_tilde - X2 @ coef2

    cl = df[cluster].to_numpy()
    V: Optional[np.ndarray] = None
    se = np.full(len(kept), np.nan)
    if vce == "analytic":
        V = _did2s_vcov(
            A_un_w,
            e1_un * sw[untreated],
            A_full_w,
            X2_w,
            e2 * sw,
            untreated,
            cl,
            n_controls=len(controls),
        )
        se = np.sqrt(np.clip(np.diag(V), 0.0, None))

    df_crit = math.inf if crit_dist == "normal" else float(n - len(kept))
    z = critical_value(alpha, df_crit)
    with np.errstate(divide="ignore", invalid="ignore"):
        pvalues = np.array([two_sided_p(t_, df_crit) for t_ in coef2 / se])
    detail = pd.DataFrame(
        {
            "term": kept,
            "estimate": coef2,
            "se": se,
            "ci_lower": coef2 - z * se,
            "ci_upper": coef2 + z * se,
            "pvalue": pvalues,
            "n_obs": (X2 != 0).sum(axis=0).astype(int),
        }
    )
    single = len(kept) == 1
    estimate = float(coef2[0]) if single else float("nan")
    est_se = float(se[0]) if single else float("nan")
    model_info: Dict[str, Any] = {
        "method": "Gardner 2022 two-stage DID",
        "vce": vce,
        "se_convention": (
            "did2s corrected two-stage clustered variance (Gardner 2022): "
            "Stage-1 estimation error propagated, no small-sample factor; "
            "matches R did2s::did2s and Stata did2s"
            if vce == "analytic"
            else "no inference"
        ),
        "conventions": conventions(
            None, crit_dist, None if crit_dist == "normal" else df_crit
        ),
        "weights": weights,
        "covariates": "set" if controls else "none",
        "first_stage_fe": fe,
        "second_stage": kept,
        "second_stage_base": bases,
        "second_stage_omitted": omitted,
        "treat": treat,
        "n_obs": n,
        "n_obs_unidentified_dropped": n_dropped,
        "n_clusters": int(pd.unique(cl).size),
        "alpha": alpha,
        "stage1_n": int(untreated.sum()),
        "vcov": V,
        "cell_labels": kept if V is not None else None,
        "event_study": None,
        "citation": (
            "Gardner, J. (2022). Two-stage differences in differences. "
            "arXiv:2207.05943. Butts & Gardner (2022), The R Journal."
        ),
    }
    return CausalResult(
        method="Gardner 2022 two-stage DID (did2s)",
        estimand=(
            "ATT" if terms is None else "second-stage coefficients (see .detail)"
        ),
        estimate=estimate,
        se=est_se,
        pvalue=float(pvalues[0]) if single else float("nan"),
        ci=(
            (estimate - z * est_se, estimate + z * est_se)
            if single
            else (float("nan"), float("nan"))
        ),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
    )
