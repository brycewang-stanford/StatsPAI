"""
Front end of the general LMM engine: model specification -> MixedResult.

``sp.mixed`` routes here for crossed random effects, random slopes in
models with more than one grouping level, residual covariance
structures, level-1 heteroskedasticity and Kenward-Roger degrees of
freedom (see :mod:`._lmm_general` and :mod:`._lmm_kr`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ._lmm_general import (
    GeneralFit,
    GeneralLMM,
    ResidualSpec,
    ReTerm,
    fit_general_lmm,
    residual_spec,
)
from ._lmm_kr import KR_MAX_COMPONENT, KRComponent, kenward_roger

__all__ = ["fit_mixed_general", "per_level"]

_COV_TYPES = ("unstructured", "diagonal", "identity")


def per_level(
    value: Union[Any, Mapping[str, Any]],
    levels: Sequence[str],
    default: Any,
    name: str,
    func: str = "sp.mixed",
) -> Dict[str, Any]:
    """Expand a scalar-or-dict option to one value per grouping level."""
    if isinstance(value, Mapping):
        unknown = [k for k in value if k not in levels]
        if unknown:
            raise MethodIncompatibility(
                f"{func}: {name} names unknown grouping level(s) {unknown}; "
                f"the levels are {list(levels)}."
            )
        return {lev: value.get(lev, default) for lev in levels}
    return {lev: value for lev in levels}


def _level_keys(df: pd.DataFrame, cols: Sequence[str]) -> Tuple[np.ndarray, List[Any]]:
    if len(cols) == 1:
        codes, labels = pd.factorize(df[cols[0]], sort=True)
        return np.asarray(codes, dtype=np.intp), list(labels)
    mi = pd.MultiIndex.from_frame(df[list(cols)])
    codes, labels = pd.factorize(mi, sort=True)
    return np.asarray(codes, dtype=np.intp), [tuple(v) for v in labels]


def _components(model: GeneralLMM, resid: ResidualSpec) -> np.ndarray:
    """Connected component of each row (shared random-effect level or block)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n = model.n
    cols: List[np.ndarray] = []
    off = 0
    for t in model.terms:
        cols.append(off + t.codes)
        off += t.n_levels
    _, bcodes = np.unique(resid.block, return_inverse=True)
    cols.append(off + bcodes)
    off += int(bcodes.max()) + 1
    rows = np.concatenate([np.arange(n)] * len(cols))
    adj = sparse.csr_matrix(
        (np.ones(rows.size), (rows, np.concatenate(cols))), shape=(n, off)
    )
    graph = sparse.bmat([[None, adj], [adj.T, None]], format="csr")
    _, lab = connected_components(graph, directed=False)
    return np.asarray(lab[:n])


def _resid_matrices(
    resid: ResidualSpec, rows: np.ndarray, nat: np.ndarray
) -> Tuple[np.ndarray, List[np.ndarray], Dict[Tuple[int, int], np.ndarray]]:
    """Residual covariance of ``rows`` and its natural-parameter derivatives."""
    m = rows.size
    same = resid.block[rows][:, None] == resid.block[rows][None, :]
    lev = resid.by_codes[rows]
    R = np.zeros((m, m))
    dR: List[np.ndarray] = []
    d2: Dict[Tuple[int, int], np.ndarray] = {}
    k = 0
    for lv in range(resid.n_by):
        on = (lev == lv)[:, None] & (lev == lv)[None, :] & same
        if resid.kind in ("unstructured", "banded"):
            T = resid.T
            t = resid.time[rows].astype(int) if resid.time is not None else None
            C = np.diag(nat[k : k + T])
            kk = k + T
            pairs = resid._pairs()
            for i, j in pairs:
                C[i, j] = C[j, i] = nat[kk]
                kk += 1
            R += np.where(on, C[t][:, t], 0.0)
            for i in range(T):
                dR.append(np.where(on, np.outer(t == i, t == i), 0.0))
            for i, j in pairs:
                E = np.outer(t == i, t == j)
                dR.append(np.where(on, (E + E.T).astype(float), 0.0))
            k = kk
            continue
        var = float(nat[k])
        eye = np.eye(m, dtype=bool)
        if resid.kind not in ("independent", "exchangeable", "ar1"):
            n_nat = resid.n_natural_level(lv)
            Rb, d1b, d2b = _smooth_cov_parts(resid, lv, nat[k : k + n_nat], rows)
            R += np.where(on, Rb, 0.0)
            base = len(dR)
            dR.extend(np.where(on, E, 0.0) for E in d1b)
            d2.update({(i + base, j + base): np.where(on, E, 0.0) for (i, j), E in d2b})
            k += n_nat
            continue
        if resid.kind == "independent":
            R += np.where(on & eye, var, 0.0)
            dR.append(np.where(on & eye, 1.0, 0.0))
            k += 1
        elif resid.kind == "exchangeable":
            cov = float(nat[k + 1])
            R += np.where(on, np.where(eye, var, cov), 0.0)
            dR.append(np.where(on & eye, 1.0, 0.0))
            dR.append(np.where(on & ~eye, 1.0, 0.0))
            k += 2
        else:  # ar1
            rho = float(nat[k + 1])
            t = resid.time[rows] if resid.time is not None else np.zeros(m)
            lag = np.abs(t[:, None] - t[None, :])
            pw = rho**lag
            R += np.where(on, var * pw, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                d1 = np.where(lag > 0, lag * rho ** (lag - 1), 0.0)
                d11 = np.where(lag > 1, lag * (lag - 1) * rho ** (lag - 2), 0.0)
            dR.append(np.where(on, pw, 0.0))
            dR.append(np.where(on, var * d1, 0.0))
            d2[(len(dR) - 2, len(dR) - 1)] = np.where(on, d1, 0.0)
            d2[(len(dR) - 1, len(dR) - 1)] = np.where(on, var * d11, 0.0)
            k += 2
    return R, dR, d2


def _smooth_cov_parts(
    resid: ResidualSpec, lev: int, nat: np.ndarray, rows: np.ndarray
) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[Tuple[int, int], np.ndarray]]]:
    """Block covariance, first and second derivatives in ``(var, corr...)``.

    ``Sigma = var * C(corr)`` is linear in the variance; the correlation
    matrix is differentiated by five-point differences (exact to about
    1e-11 for these smooth functions).  Toeplitz is linear in the variance
    and the covariances.
    """
    m = rows.size
    times = resid.time[rows] if resid.time is not None else None
    corr = np.asarray(nat[1:], dtype=float)
    if resid.kind == "toeplitz":
        zero = np.zeros(corr.size)
        unit = np.eye(corr.size)
        D0 = resid.corr_matrix(lev, zero, m, times)
        basis = [D0] + [resid.corr_matrix(lev, e, m, times) - D0 for e in unit]
        total = sum(v * E for v, E in zip(nat, basis))
        return np.asarray(total), basis, []

    def C(c: np.ndarray) -> np.ndarray:
        return resid.corr_matrix(lev, c, m, times)

    def diff(f: Any, c: np.ndarray, i: int, h: float = 1e-3) -> np.ndarray:
        e = np.zeros(c.size)
        e[i] = h
        return np.asarray(
            (8.0 * (f(c + e) - f(c - e)) - (f(c + 2 * e) - f(c - 2 * e))) / (12.0 * h)
        )

    var = float(nat[0])
    C0 = C(corr)
    first = [diff(C, corr, i) for i in range(corr.size)]
    d1 = [C0] + [var * D for D in first]
    d2: List[Tuple[Tuple[int, int], np.ndarray]] = []
    for i in range(corr.size):
        d2.append(((0, i + 1), first[i]))
        for j in range(i, corr.size):
            D = diff(lambda c, _i=i: diff(C, c, _i), corr, j)
            d2.append(((i + 1, j + 1), var * D))
    return var * C0, d1, d2


def kr_components(fit: GeneralFit) -> List[KRComponent]:
    """Dense blocks of ``Sigma`` and their derivatives at the REML estimates."""
    model = fit.model
    resid = model.resid
    nat = model.natural(fit.full)
    lab = _components(model, resid)
    n_term_nat = sum(len(t.natural_names()) for t in model.terms)
    comps: List[KRComponent] = []
    for c in np.unique(lab):
        rows = np.flatnonzero(lab == c)
        if rows.size > KR_MAX_COMPONENT:
            raise MethodIncompatibility(
                f"sp.mixed: dfmethod='kroger' needs dense {rows.size}x{rows.size} "
                f"matrices for one connected block of the data (limit "
                f"{KR_MAX_COMPONENT}).",
                recovery_hint="Use dfmethod=None (large-sample z inference).",
            )
        Sigma = np.zeros((rows.size, rows.size))
        dS: List[np.ndarray] = []
        k = 0
        for t in model.terms:
            Zc = t.Zt[rows]
            same = t.codes[rows][:, None] == t.codes[rows][None, :]
            n_nat = len(t.natural_names())
            G = t.cov_from_natural(nat[k : k + n_nat])
            Sigma += np.where(same, Zc @ G @ Zc.T, 0.0)
            for E in t.derivative_basis():
                dS.append(np.where(same, Zc @ E @ Zc.T, 0.0))
            k += n_nat
        R, dR, d2r = _resid_matrices(resid, rows, nat[n_term_nat:])
        Sigma += R
        base = len(dS)
        dS.extend(dR)
        d2 = {(i + base, j + base): v for (i, j), v in d2r.items()}
        comps.append(KRComponent(X=model.X[rows], Sigma=Sigma, dSigma=dS, d2Sigma=d2))
    return comps


def fit_mixed_general(
    df: pd.DataFrame,
    y: str,
    x_fixed: Sequence[str],
    group_cols: Sequence[str],
    x_random: Union[Sequence[str], Mapping[str, Sequence[str]], None],
    cov_type: Union[str, Mapping[str, str]],
    noconstant: Union[bool, Sequence[str]],
    crossed: bool,
    residuals: str,
    residuals_time: Optional[str],
    residuals_by: Optional[str],
    method: str,
    maxiter: int,
    alpha: float,
    dfmethod: Optional[str],
    residuals_order: Optional[int] = None,
    residual_covariates: Optional[Sequence[str]] = None,
    vce: str = "oim",
    cluster: Optional[str] = None,
) -> Any:
    """Fit through the general engine and package a :class:`MixedResult`."""
    from .lmm import MixedResult

    levels = list(group_cols)
    inner = levels[-1]
    if x_random is None or isinstance(x_random, Mapping):
        slopes = per_level(x_random or {}, levels, [], "x_random")
    else:
        # A list applies to the innermost level, as in a two-level model.
        slopes = {lev: (list(x_random) if lev == inner else []) for lev in levels}
    covs = per_level(cov_type, levels, "unstructured", "cov_type")
    for lev, ct in covs.items():
        if ct not in _COV_TYPES:
            raise MethodIncompatibility(
                f"sp.mixed: cov_type for level {lev!r} must be one of "
                f"{_COV_TYPES}, got {ct!r}"
            )
    if isinstance(noconstant, bool):
        no_int = {lev: (noconstant and lev == inner) for lev in levels}
    else:
        no_int = {lev: lev in set(noconstant) for lev in levels}

    # Rows sorted by the residual block (lowest-level group), stably.
    block_cols = [inner] if crossed else levels
    bcodes, _ = _level_keys(df, block_cols)
    order = np.argsort(bcodes, kind="stable")
    d = df.iloc[order]
    bcodes = bcodes[order]

    terms: List[ReTerm] = []
    for i, lev in enumerate(levels):
        cols = [lev] if crossed else levels[: i + 1]
        codes, labels = _level_keys(d, cols)
        zcols = ([] if no_int[lev] else ["__intercept__"]) + list(slopes[lev])
        names = (["_cons"] if not no_int[lev] else []) + list(slopes[lev])
        if not zcols:
            continue
        terms.append(
            ReTerm(
                level=lev,
                codes=codes,
                labels=labels,
                Zt=d[zcols].to_numpy(dtype=float),
                names=names,
                cov_type=covs[lev],
                key_cols=list(cols),
            )
        )
    resid = residual_spec(
        d,
        bcodes,
        residuals,
        residuals_time,
        residuals_by,
        order=residuals_order,
        covariates=residual_covariates,
    )
    X = d[["__intercept__"] + list(x_fixed)].to_numpy(dtype=float)
    yv = d[y].to_numpy(dtype=float)
    reml = method == "reml"
    model = GeneralLMM(yv, X, terms, resid, reml)
    if _matrix_rank(X) < X.shape[1]:
        raise MethodIncompatibility(
            "sp.mixed: the fixed-effect design is rank deficient; drop "
            "collinear regressors.",
            recovery_hint="Remove regressors that are linear combinations of others.",
        )
    fit = fit_general_lmm(model, maxiter=maxiter)
    if not fit.converged:
        import warnings

        from ..exceptions import ConvergenceWarning

        warnings.warn(
            "sp.mixed: the general LMM optimiser stopped with a non-negligible "
            "gradient; estimates may be short of the maximum.",
            ConvergenceWarning,
            stacklevel=3,
        )
    robust = None
    if vce != "oim":
        robust = _robust_parts(fit, d, levels, crossed, vce, cluster)
    out = _package(
        fit,
        d,
        order,
        y,
        x_fixed,
        levels,
        slopes,
        method,
        alpha,
        dfmethod,
        crossed,
        residuals,
        residuals_time,
        residuals_by,
        MixedResult,
        robust,
    )
    if robust is not None:
        out._vce = vce
        out._cluster = robust.name
        out._n_clusters = robust.n_clusters
        out._lr_test = None  # a pseudolikelihood (Stata prints no LR test)
    from ._ranef_system import general_system

    rows = np.empty_like(order)
    rows[order] = np.arange(order.size)
    out._system = general_system(fit, rows)
    out._spec["residuals_order"] = residuals_order
    out._spec["residual_covariates"] = list(residual_covariates or [])
    return out


def _robust_parts(
    fit: GeneralFit,
    d: pd.DataFrame,
    levels: Sequence[str],
    crossed: bool,
    vce: str,
    cluster: Optional[str],
) -> Any:
    """Cluster-robust covariance; clusters default to the top level."""
    from ._lmm_robust import general_sandwich

    name = cluster if vce == "cluster" else levels[0]
    if crossed and vce == "robust":
        raise MethodIncompatibility(
            "sp.mixed: vce='robust' clusters on the highest grouping level, and "
            "crossed factors have none (Stata: one cluster, _all).",
            recovery_hint="Pass cluster=<column> within which every crossed level "
            "lies, or use vce='oim'.",
        )
    codes = np.asarray(pd.factorize(d[str(name)])[0], dtype=np.intp)
    return general_sandwich(fit, _components(fit.model, fit.model.resid), codes, name)


def _package(
    fit: GeneralFit,
    d: pd.DataFrame,
    order: np.ndarray,
    y: str,
    x_fixed: Sequence[str],
    levels: List[str],
    slopes: Dict[str, List[str]],
    method: str,
    alpha: float,
    dfmethod: Optional[str],
    crossed: bool,
    residuals: str,
    residuals_time: Optional[str],
    residuals_by: Optional[str],
    MixedResult: Any,
    robust: Any = None,
) -> Any:
    from ._lmm_general import natural_se

    model = fit.model
    fixed_names = ["_cons"] + list(x_fixed)
    nat_names = model.natural_names()
    nat = model.natural(fit.full)
    vc: Dict[str, float] = dict(zip(nat_names, (float(v) for v in nat)))
    if robust is not None:
        fit.cov_beta, fit.theta_cov = robust.V_beta, robust.V_theta
    se_nat = natural_se(fit)
    vc_se: Dict[str, float] = (
        {} if se_nat is None else dict(zip(nat_names, (float(v) for v in se_nat)))
    )
    # Correlations of unstructured random-effect terms (estimates only).
    k = 0
    for t in model.terms:
        n_nat = len(t.natural_names())
        G = t.cov_from_natural(nat[k : k + n_nat])
        k += n_nat
        if t.cov_type == "unstructured":
            for i in range(t.q):
                for j in range(i):
                    den = np.sqrt(G[i, i] * G[j, j])
                    vc[f"corr({t.names[j]},{t.names[i]}|{t.level})"] = (
                        float(G[i, j] / den) if den > 0 else float("nan")
                    )

    # BLUPs per term ----------------------------------------------------------
    blups: Dict[Any, np.ndarray] = {}
    frames = []
    for ti, t in enumerate(model.terms):
        lo, hi = model.offsets[ti], model.offsets[ti + 1]
        bt = fit.b[lo:hi].reshape(t.n_levels, t.q)
        if t.labels and isinstance(t.labels[0], tuple) and len(model.terms) == 1:
            idx = pd.MultiIndex.from_tuples(t.labels, names=list(t.key_cols))
        else:
            idx = pd.Index(t.labels, name=t.level, tupleize_cols=False)
        if len(model.terms) == 1:
            blups.update({lab: bt[j].copy() for j, lab in enumerate(t.labels)})
        else:
            blups.update(
                {(t.level, lab): bt[j].copy() for j, lab in enumerate(t.labels)}
            )
        frames.append(pd.DataFrame(bt, index=idx, columns=t.names))
    if len(frames) == 1:
        random_effects = frames[0]
        ranef_se = None
        if fit.b_var is not None:
            t = model.terms[0]
            ranef_se = pd.DataFrame(
                np.sqrt(np.clip(fit.b_var, 0, None)).reshape(t.n_levels, t.q),
                index=random_effects.index,
                columns=t.names,
            )
    elif frames:
        random_effects = pd.concat(frames, keys=[t.level for t in model.terms])
        ranef_se = None
    else:
        random_effects = pd.DataFrame()
        ranef_se = None

    # Fitted values in data order ---------------------------------------------
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    fitted_marg_sorted = model.X @ fit.beta
    fitted_cond_sorted = fitted_marg_sorted + (model.Z @ fit.b if model.Q else 0.0)
    fitted_cond = np.asarray(fitted_cond_sorted)[inv]
    fitted_marg = np.asarray(fitted_marg_sorted)[inv]

    # Variance decomposition --------------------------------------------------
    s2 = fit.sigma2
    sig_res = float(vc.get("var(Residual)", s2))
    if model.resid.scale_Z is not None:
        # average residual variance over the estimation rows
        lin = model.resid.scale_Z @ model.resid.scale_pars(fit.par)
        sig_res = float(s2 * np.mean(np.exp(2.0 * lin)))
    int_vars = [
        vc.get(f"var(_cons|{t.level})", 0.0) for t in model.terms if "_cons" in t.names
    ]
    total = float(sum(int_vars)) + sig_res
    icc = float(int_vars[0] / total) if int_vars and total > 0 else float("nan")
    if model.resid.scale_Z is not None:
        icc = float("nan")  # it varies with the residual covariates
    var_f = float(np.var(fitted_marg, ddof=0))
    var_r = 0.0
    k = 0
    for t in model.terms:
        n_nat = len(t.natural_names())
        G = t.cov_from_natural(nat[k : k + n_nat])
        k += n_nat
        var_r += float(np.trace(G @ (t.Zt.T @ t.Zt) / model.n))
    den = var_f + var_r + sig_res
    nakagawa = {
        "marginal": var_f / den,
        "conditional": (var_f + var_r) / den,
        "var_fixed": var_f,
        "var_random": var_r,
        "var_residual": sig_res,
    }

    # Inference on the fixed effects ------------------------------------------
    cov_beta = fit.cov_beta
    df_kr: Optional[pd.Series] = None
    kr: Any = None
    cov_unadj: Optional[np.ndarray] = None
    if dfmethod is not None:
        comps = kr_components(fit)
        if dfmethod == "kroger_firstorder":
            for comp in comps:
                comp.d2Sigma = {}
        kr = kenward_roger(comps)
        cov_unadj = cov_beta
        cov_beta = kr.PhiA
        df_kr = pd.Series(kr.df, index=fixed_names)

    # LR test vs. the linear model ---------------------------------------------
    n_obs, p = model.n, model.p
    resid_ols = model.D[:, p]
    rss = float(resid_ols @ resid_ols)
    if method == "reml":
        dof = n_obs - p
        _, ldx = np.linalg.slogdet(model.X.T @ model.X)
        ll_ols = -0.5 * (dof * np.log(2 * np.pi * rss / dof) + dof + ldx)
    else:
        ll_ols = -0.5 * n_obs * (np.log(2 * np.pi * rss / n_obs) + 1)
    ll = -0.5 * fit.deviance
    n_vc = len(nat_names)
    k_lr = n_vc - 1
    chi2 = max(2.0 * (ll - ll_ols), 0.0)
    chibar = k_lr == 1 and model.resid.trivial
    if k_lr < 1:
        lr_test = None
    else:
        p_lr = (
            1.0
            if chi2 <= 0
            else (
                float(0.5 * stats.chi2.sf(chi2, 1))
                if chibar
                else float(stats.chi2.sf(chi2, k_lr))
            )
        )
        lr_test = {
            "chi2": chi2,
            "df": float(k_lr),
            "p": p_lr,
            "distribution": "chibar2(01)" if chibar else f"chi2({k_lr})",
            "basis": method,
        }

    first = model.terms[0] if model.terms else None
    G0 = (
        first.cov_from_natural(nat[: len(first.natural_names())])
        if first is not None
        else np.zeros((0, 0))
    )
    spec = {
        "levels": levels,
        "crossed": crossed,
        "x_random": {k2: list(v) for k2, v in slopes.items()},
        "terms": [
            {
                "level": t.level,
                "names": t.names,
                "cov_type": t.cov_type,
                "n_levels": t.n_levels,
            }
            for t in model.terms
        ],
        "residuals": residuals,
        "residuals_time": residuals_time,
        "residuals_by": residuals_by,
        "engine": "general",
    }
    if kr is not None:
        spec["kr"] = kr
    return MixedResult(
        fixed_effects=pd.Series(fit.beta, index=fixed_names),
        random_effects=random_effects,
        variance_components=vc,
        blups=blups,
        n_obs=n_obs,
        n_groups=int(first.n_levels) if first is not None else 0,
        icc=icc,
        log_likelihood=ll,
        _se_fixed=pd.Series(np.sqrt(np.diag(cov_beta)), index=fixed_names),
        _cov_fixed=cov_beta,
        _G=G0,
        _sigma2=s2,
        _blocks=[],
        _group_cols=list(levels),
        _fixed_names=fixed_names,
        _random_names=list(first.names) if first is not None else [],
        _x_fixed=list(x_fixed),
        _x_random=list(slopes[levels[-1]]),
        _y_name=y,
        _method=method,
        _cov_type=(first.cov_type if len(model.terms) == 1 and first else "general"),
        _converged=fit.converged,
        _alpha=alpha,
        _n_cov_params=n_vc,
        variance_components_se=vc_se,
        _lr_test=lr_test,
        _ranef_se=ranef_se,
        _nakagawa=nakagawa,
        _row_labels=d.index[inv],
        _df=df_kr,
        _cov_fixed_unadjusted=cov_unadj,
        _fitted=(fitted_cond, fitted_marg),
        _spec=spec,
    )
