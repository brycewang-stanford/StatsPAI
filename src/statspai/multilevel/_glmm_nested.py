"""
Nested multi-level GLMMs by the Laplace approximation.

``sp.meglm(..., group=["cluster", "mom"])`` (Stata ``melogit y x ||
cluster: || mom:``, lme4 ``glmer(y ~ x + (1 | cluster/mom))``).  The
random effects of all levels are integrated jointly: with ``b`` the
stacked effects, ``G`` their block-diagonal covariance and ``b_hat`` the
conditional mode,

    log L ~ log f(y | b_hat) - b_hat' G^{-1} b_hat / 2
            - log|G| / 2 - log|Z' W Z + G^{-1}| / 2,

``W`` the observed information of the conditional log-likelihood on the
linear predictor.  This is Stata's ``intmethod(laplace)`` and lme4's
Laplace approximation for canonical links.  Adaptive quadrature over
nested levels is not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from ._core import _initial_theta, _n_cov_params, _unpack_G

__all__ = ["fit_nested_glmm", "NestedFit", "meglm_nested"]


@dataclass
class NestedFit:
    theta: np.ndarray
    loglik: float
    cov_full: Optional[np.ndarray]
    G: List[np.ndarray]
    dispersion: Optional[float]
    blups: Dict[Tuple[str, Any], np.ndarray]
    converged: bool
    inner_failures: int
    n_groups: List[int]


def _design(
    df: pd.DataFrame, levels: Sequence[str], zcols: Dict[str, List[str]]
) -> Tuple[sparse.csc_matrix, List[int], List[List[Any]]]:
    """Sparse random-effects design over all levels, with group keys.

    Level ``i`` groups are the distinct combinations of ``levels[:i+1]``
    (so ``mom`` ids may repeat across clusters); its columns are grouped
    by group, ``q_i`` columns each.
    """
    n = len(df)
    rows_all, cols_all, vals_all = [], [], []
    n_groups: List[int] = []
    labels: List[List[Any]] = []
    off = 0
    for i, lev in enumerate(levels):
        cols = list(levels[: i + 1])
        codes = df.groupby(cols, sort=False).ngroup().to_numpy()
        first = pd.Series(np.arange(n)).groupby(codes).min().to_numpy()
        if len(cols) == 1:
            labels.append([df[cols[0]].iloc[int(r)] for r in first])
        else:
            sub = df[cols]
            labels.append([tuple(sub.iloc[int(r)]) for r in first])
        n_groups.append(len(first))
        Zl = df[zcols[lev]].to_numpy(dtype=float)
        q = Zl.shape[1]
        for k in range(q):
            rows_all.append(np.arange(n))
            cols_all.append(off + codes * q + k)
            vals_all.append(Zl[:, k])
        off += len(first) * q
    Z = sparse.csc_matrix(
        (
            np.concatenate(vals_all),
            (np.concatenate(rows_all), np.concatenate(cols_all)),
        ),
        shape=(n, off),
    )
    return Z, n_groups, labels


def _logdet_spd(H: sparse.csc_matrix) -> Tuple[Any, float]:
    lu = splu(
        H,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    d = lu.U.diagonal()
    if np.any(d <= 0):
        return lu, -np.inf
    return lu, float(np.sum(np.log(d)))


def fit_nested_glmm(
    df: pd.DataFrame,
    levels: Sequence[str],
    zcols: Dict[str, List[str]],
    cov_types: Dict[str, str],
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    off: np.ndarray,
    fam: Any,
    beta0: np.ndarray,
    disp0: np.ndarray,
    maxiter: int,
    tol: float,
) -> NestedFit:
    """Laplace maximum likelihood for a nested GLMM.

    The clusters are independent, so the joint Laplace approximation over
    all random effects (one sparse block-diagonal system) is the sum of
    the per-cluster approximations.
    """
    from .glmm import _newton_polish, _numerical_oim_cov

    Z, n_groups, labels = _design(df, levels, zcols)
    Zt = Z.T.tocsc()
    p = X.shape[1]
    qs = [len(zcols[lev]) for lev in levels]
    ncov = [_n_cov_params(q, cov_types[lev]) for q, lev in zip(qs, levels)]
    n_disp = fam.n_disp_params
    Q = Z.shape[1]
    cache = [np.zeros(Q)]
    failures = [0]

    def unpack(th: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], Optional[float]]:
        beta = th[:p]
        k = p
        Gs = []
        for q, lev, nc in zip(qs, levels, ncov):
            Gs.append(_unpack_G(th[k : k + nc], q, cov_types[lev]))
            k += nc
        disp = fam.parse_dispersion(th[k:]) if n_disp else None
        return beta, Gs, disp

    def laplace(
        beta: np.ndarray, Gs: List[np.ndarray], disp: Optional[float]
    ) -> Tuple[float, np.ndarray]:
        blocks = []
        logdet_G = 0.0
        for G, m in zip(Gs, n_groups):
            sign, ld = np.linalg.slogdet(G)
            if sign <= 0:
                return -np.inf, cache[0]
            blocks.append(sparse.kron(sparse.identity(m), np.linalg.inv(G)))
            logdet_G += m * float(ld)
        Ginv = sparse.block_diag(blocks, format="csc")
        base = X @ beta + off
        b = cache[0].copy()
        ok = False
        for _ in range(60):
            mu = fam.inv_link(base + Z @ b)
            Wt = fam.obs_weight(y, mu, w, disp)
            sc = fam.score_eta(y, mu, w, disp)
            H = (Zt @ sparse.diags(Wt) @ Z + Ginv).tocsc()
            grad = Zt @ sc - Ginv @ b
            try:
                lu, _ = _logdet_spd(H)
                step = lu.solve(grad)
            except RuntimeError:
                break
            if not np.all(np.isfinite(step)):
                break
            nrm = float(np.max(np.abs(step))) if step.size else 0.0
            cap = 5.0 * max(float(np.max(np.abs(b))) if b.size else 0.0, 1.0)
            if nrm > cap:
                step *= cap / nrm
            b = b + step
            if ok:
                break
            if nrm < 1e-10 * (1.0 + float(np.max(np.abs(b)))):
                ok = True  # one more quadratically convergent step
        if not ok:
            failures[0] += 1
        cache[0] = b
        mu = fam.inv_link(base + Z @ b)
        Wt = fam.obs_weight(y, mu, w, disp)
        H = (Zt @ sparse.diags(Wt) @ Z + Ginv).tocsc()
        try:
            _, logdet_H = _logdet_spd(H)
        except RuntimeError:
            return -np.inf, b
        ll = fam.log_lik(y, mu, w, disp) - 0.5 * float(b @ (Ginv @ b))
        return float(ll - 0.5 * logdet_G - 0.5 * logdet_H), b

    def objective(th: np.ndarray) -> float:
        beta, Gs, disp = unpack(th)
        ll, _ = laplace(beta, Gs, disp)
        return -ll if np.isfinite(ll) else 1e12

    theta0 = np.concatenate(
        [beta0]
        + [_initial_theta(q, cov_types[lev], s2_init=0.3) for q, lev in zip(qs, levels)]
        + [disp0]
    )
    res = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    theta, polished = _newton_polish(objective, res.x)
    cov_full = _numerical_oim_cov(objective, theta)
    failures[0] = 0
    beta, Gs, disp = unpack(theta)
    ll, b = laplace(beta, Gs, disp)
    blups: Dict[Tuple[str, Any], np.ndarray] = {}
    s0 = 0
    for lev, q, labs in zip(levels, qs, labels):
        for j, lab in enumerate(labs):
            blups[(lev, lab)] = b[s0 + j * q : s0 + (j + 1) * q].copy()
        s0 += len(labs) * q
    return NestedFit(
        theta=theta,
        loglik=float(ll),
        cov_full=cov_full,
        G=Gs,
        dispersion=disp,
        blups=blups,
        converged=bool(res.success) or polished,
        inner_failures=failures[0],
        n_groups=n_groups,
    )


def _vc_natural(
    theta_vc: np.ndarray,
    levels: Sequence[str],
    names: Dict[str, List[str]],
    cov_type: str,
    fam: Any,
    fam_key: str,
) -> Tuple[List[str], np.ndarray]:
    """Variance components of every level, labelled ``var(x|level)``."""
    labels: List[str] = []
    values: List[float] = []
    k = 0
    for lev in levels:
        q = len(names[lev])
        nc = _n_cov_params(q, cov_type)
        G = _unpack_G(theta_vc[k : k + nc], q, cov_type)
        k += nc
        nm = names[lev]
        for i in range(q):
            labels.append(f"var({nm[i]}|{lev})")
            values.append(float(G[i, i]))
        if cov_type == "unstructured" and q >= 2:
            for i in range(q):
                for j in range(i):
                    den = np.sqrt(G[i, i] * G[j, j])
                    labels.append(f"cov({nm[j]},{nm[i]}|{lev})")
                    values.append(float(G[i, j]))
                    labels.append(f"corr({nm[j]},{nm[i]}|{lev})")
                    values.append(float(G[i, j] / den) if den > 0 else np.nan)
    if fam.n_disp_params:
        disp = fam.parse_dispersion(theta_vc[k:])
        if fam_key == "gaussian":
            labels.append("var(Residual)")
        else:
            labels.append(
                "dispersion(phi)" if fam_key == "gamma" else "dispersion(alpha)"
            )
        values.append(float(disp))
    return labels, np.asarray(values, dtype=float)


def meglm_nested(
    data: pd.DataFrame,
    y: str,
    x_fixed: List[str],
    levels: List[str],
    fam: Any,
    fam_key: str,
    x_random: List[str],
    cov_type: str,
    trials: Optional[str],
    offset: Optional[str],
    maxiter: int,
    tol: float,
    alpha: float,
) -> Any:
    """``meglm`` with nested grouping levels (outermost first).

    The random intercept enters at every level; ``x_random`` slopes enter
    at the innermost level, as in ``sp.mixed`` with a list ``group``.
    """
    import warnings

    from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
    from ._core import _prepare_frame
    from .glmm import MEGLMResult, _check_outcome, _irls_init

    if len(set(levels)) != len(levels):
        raise MethodIncompatibility(
            f"meglm(): repeated grouping level in group={levels}.",
            diagnostics={"group": levels},
        )
    extra = [c for c in (trials, offset) if c]
    df = _prepare_frame(data, y, x_fixed + extra, levels, x_random)
    if len(df) == 0:
        raise DataInsufficient(
            "meglm(): no rows remain after dropping missing values (nested model).",
            diagnostics={"group": levels},
        )
    fixed_names = ["_cons"] + x_fixed
    X = df[["__intercept__"] + x_fixed].to_numpy(dtype=float)
    yv = df[y].to_numpy(dtype=float)
    w = df[trials].to_numpy(dtype=float) if trials else np.ones(len(df))
    off = df[offset].to_numpy(dtype=float) if offset else np.zeros(len(df))
    _check_outcome(fam_key, y, yv, w, trials)
    names: Dict[str, List[str]] = {lev: ["_cons"] for lev in levels}
    names[levels[-1]] = ["_cons"] + x_random
    zcols = {lev: ["__intercept__"] for lev in levels}
    zcols[levels[-1]] = ["__intercept__"] + x_random
    cov_types = {lev: cov_type for lev in levels}
    beta0 = _irls_init(X, yv, w, off, fam)
    disp0 = fam.initial_dispersion()
    if fam_key == "gaussian":
        r0 = yv - (X @ beta0 + off)
        disp0 = np.array([np.log(max(float(np.var(r0)), 1e-6))])
    fit = fit_nested_glmm(
        df, levels, zcols, cov_types, X, yv, w, off, fam, beta0, disp0, maxiter, tol
    )
    p = X.shape[1]
    beta = fit.theta[:p]
    vc_labels, vc_vals = _vc_natural(
        fit.theta[p:], levels, names, cov_type, fam, fam_key
    )
    vc = dict(zip(vc_labels, (float(v) for v in vc_vals)))
    vc_se: Dict[str, float] = {}
    cov_full = fit.cov_full
    if cov_full is not None and np.all(np.isfinite(cov_full)):
        cov_beta = cov_full[:p, :p]
        tv = fit.theta[p:]
        J = np.zeros((len(vc_vals), tv.size))
        for k in range(tv.size):
            h = 1e-5 * max(1.0, abs(tv[k]))
            up, dn = tv.copy(), tv.copy()
            up[k] += h
            dn[k] -= h
            J[:, k] = (
                _vc_natural(up, levels, names, cov_type, fam, fam_key)[1]
                - _vc_natural(dn, levels, names, cov_type, fam, fam_key)[1]
            ) / (2.0 * h)
        var = np.einsum("ij,jk,ik->i", J, cov_full[p:, p:], J)
        vc_se = dict(
            zip(vc_labels, (float(s) for s in np.sqrt(np.clip(var, 0.0, None))))
        )
        vce_method = "oim"
    else:
        cov_beta = np.full((p, p), np.nan)
        vce_method = "unavailable"
        warnings.warn(
            "meglm(): the observed information of the nested model is not "
            "positive definite at the optimum (a variance component at the "
            "boundary?); standard errors are not reported.",
            RuntimeWarning,
            stacklevel=3,
        )
    if not fit.converged or fit.inner_failures:
        warnings.warn(
            "meglm(): the nested-model optimiser did not certify convergence "
            f"({fit.inner_failures} cluster mode searches failed).",
            ConvergenceWarning,
            stacklevel=3,
        )
    cols = list(dict.fromkeys(n for lev in levels for n in names[lev]))
    rows, idx = [], []
    for (lev, lab), b in fit.blups.items():
        rows.append(dict(zip(names[lev], b)))
        idx.append((lev, lab))
    # Group keys mix scalars (outer level) and tuples (inner levels), so
    # the index holds ``(level, key)`` pairs rather than a MultiIndex.
    re_df = pd.DataFrame(
        rows,
        columns=cols,
        index=pd.Index(idx, tupleize_cols=False, name="level, group"),
    )
    se = np.sqrt(np.clip(np.diag(cov_beta), 0.0, None))
    n_cov = sum(_n_cov_params(len(names[lev]), cov_type) for lev in levels)
    return MEGLMResult(
        fixed_effects=pd.Series(beta, index=fixed_names),
        random_effects=re_df,
        variance_components=vc,
        blups=dict(fit.blups),
        n_obs=len(df),
        n_groups=int(fit.n_groups[-1]),
        log_likelihood=float(fit.loglik),
        family=fam_key,
        link=fam.link,
        _se_fixed=pd.Series(se, index=fixed_names),
        _cov_fixed=cov_beta,
        _cov_fixed_conditional=None,
        _cov_full=cov_full,
        variance_components_se=vc_se,
        _vce_method=vce_method,
        _G=fit.G[-1],
        _x_fixed=x_fixed,
        _x_random=x_random,
        _group_col=levels[-1],
        _fixed_names=fixed_names,
        _random_names=names[levels[-1]],
        _y_name=y,
        _converged=bool(fit.converged and fit.inner_failures == 0),
        _method="laplace",
        _cov_type=cov_type,
        _alpha=alpha,
        _n_cov_params=n_cov,
        _offset_name=offset,
        _dispersion=fit.dispersion,
        _nested_groups=dict(zip(levels, (int(n) for n in fit.n_groups))),
    )
