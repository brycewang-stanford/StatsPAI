"""Two-stage least squares with absorbed high-dimensional fixed effects.

``sp.hdfe_ols("y ~ exog | fe1 + fe2 | endog ~ inst", ...)`` is Stata's
``ivreghdfe y exog (endog = inst), absorb(fe1 fe2)``: every variable is swept
of the fixed effects once by the same absorber as the OLS path (same
singleton pruning, same absorbed degrees of freedom), then 2SLS runs on the
residuals (Frisch-Waugh-Lovell).

The reported statistics follow ``ivreg2`` as ``ivreghdfe`` calls it (always
with ``small``): with ``sdof`` the absorbed degrees of freedom (the FEs
nested in the cluster excluded, as ``e(sdofminus)``), ``K`` the regressors,
``L`` the instruments (excluded plus included) and ``G`` the clusters,

* 2SLS variance ``(X̂'X̂)^{-1} meat (X̂'X̂)^{-1} q`` with
  ``q = (N-1)/(N-K-sdof) · G/(G-1)`` (cluster), ``N/(N-K-sdof)`` (robust)
  or ``s² = rss/(N-K-sdof)`` (iid); t reference ``G-1`` or ``N-K-sdof``;
* first-stage Wald tests of the excluded instruments on the included ones
  partialled out: ``chi2`` without, ``F`` with the first-stage ``q``
  (``N-L-sdof`` in place of ``N-K-sdof``); for one endogenous regressor
  this is also the Kleibergen-Paap rk Wald F (``e(rkf)``);
* the Sanderson-Windmeijer conditional first-stage F / chi2 of each
  endogenous regressor (``sw_F``, ``sw_chi2``; ``_iv_sw.py``), which equal
  the plain first-stage statistics when there is one;
* Kleibergen-Paap rk LM (``e(idstat)``): the score test of the excluded
  instruments in the first stage, variance under the null; Anderson's
  canonical-correlation LM ``N·R²`` under iid;
* Cragg-Donald Wald F (``e(cdf)``): the homoskedastic first-stage F with
  ``N-L-sdof`` residual df;
* Anderson-Rubin Wald test of ``beta_endog = 0`` (``e(arf)`` / ``e(archi2)``);
* Hansen J at the two-step efficient GMM residuals (Sargan's ``N·R²`` under
  iid) for overidentified models.

With two or more endogenous regressors the rank statistics are the
Kleibergen-Paap rk form of ``ranktest`` (``sp.kleibergen_paap_rk``) on the
FE-swept, exog-partialled first stage, with ``ivreg2``'s regressor count
``L + sdof`` in the finite-sample factor. (Through 2026-10 they were reported
as NaN.)

Verified against ``ivreghdfe`` 1.1.4 / ``ivreg2`` 4.1.11 in
``tests/reference_parity/test_hdfe_iv_ivreghdfe.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .._default_change import external_stacklevel
from .._deferred import stats
from ..core._joint_wald import is_singular, wald_or_nan
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from .hdfe import Absorber, _absorbed_total_dof, _cluster_effective_fe_dof


def _meat(A: np.ndarray, e: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    """``Σ_g (A_g'e_g)(A_g'e_g)'`` (``groups=None``: one row per group).

    ``groups`` are raw cluster labels; they are factorised here. Callers
    that already hold the codes use :func:`_meat_codes`.
    """
    if groups is None:
        return _meat_codes(A, e, None)
    return _meat_codes(A, e, pd.factorize(groups)[0])


def _meat_codes(
    A: np.ndarray, e: np.ndarray, codes: Optional[np.ndarray]
) -> np.ndarray:
    """:func:`_meat` on cluster codes factorised once per fit.

    ``codes`` is ``pd.factorize(groups)[0]`` (first-appearance order), so
    the cluster sums come out in the order they always have.
    """
    U = A * e[:, None]
    if codes is None:
        M: np.ndarray = U.T @ U
        return M
    G = int(codes.max()) + 1
    # bincount adds each cluster's rows in row order -- the same sequence
    # of additions as the np.add.at it replaces (bit-identical), ~10x faster
    S = np.empty((G, U.shape[1]))
    for j in range(U.shape[1]):
        S[:, j] = np.bincount(codes, weights=U[:, j], minlength=G)
    return S.T @ S


def _partial(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if B.shape[1] == 0:
        return A
    resid: np.ndarray = A - B @ _lstsq(B, A, rcond=None)[0]
    return resid


def _rank_statistics(
    Dt: np.ndarray,
    Zt: np.ndarray,
    groups: Optional[np.ndarray],
    *,
    robust: bool,
    n_partialled: int,
) -> tuple:
    """``(rkf, idstat, cdf)`` for two or more endogenous regressors.

    ``ivreg2`` reports the Kleibergen-Paap rk Wald F (robust / cluster only),
    the under-identification LM (Kleibergen-Paap rk LM, or Anderson's
    canonical-correlation LM under iid) and the Cragg-Donald Wald F, all
    computed by ``ranktest`` on the partialled first stage. ``n_partialled``
    is the number of partialled-out columns plus the absorbed degrees of
    freedom, ``ivreg2``'s ``K`` minus the excluded instruments.
    """
    from ..iv.weak_identification import kleibergen_paap_rk

    nan = float("nan")
    common: Dict[str, Any] = dict(
        add_const=False, n_absorbed=int(n_partialled), small=True
    )
    cd = kleibergen_paap_rk(Dt, Zt, cov_type="nonrobust", **common)
    cd_f = float(cd.rk_f)
    if groups is None and not robust:
        return nan, float(cd.rk_lm), cd_f
    if groups is not None:
        kp = kleibergen_paap_rk(Dt, Zt, cov_type="cluster", cluster=groups, **common)
    else:
        kp = kleibergen_paap_rk(Dt, Zt, cov_type="robust", **common)
    return float(kp.rk_f), float(kp.rk_lm), cd_f


def _only_close(within: np.ndarray, raw: np.ndarray, *designs: np.ndarray) -> bool:
    """Whether a rank test failed over units and closeness, not over copies.

    ``matrix_rank`` compares the columns in their own units: next to the cube
    of a calendar year, the year itself looks like nothing. Every column must
    keep a part of its variation within the fixed effects, and the columns of
    unit length must have full rank.
    """
    left = np.linalg.norm(within, axis=0)
    if not np.all(left > 1e-6 * np.linalg.norm(raw - raw.mean(axis=0), axis=0)):
        return False
    return all(
        _matrix_rank(A / np.linalg.norm(A, axis=0)) == A.shape[1] for A in designs
    )


def hdfe_iv(
    *,
    df: pd.DataFrame,
    lhs: str,
    exog: np.ndarray,
    exog_names: List[str],
    endog: np.ndarray,
    endog_names: List[str],
    inst: np.ndarray,
    inst_names: List[str],
    fe_mat: Optional[np.ndarray],
    slope_specs: list,
    fe_names: List[str],
    cluster_names: List[str],
    vce: Optional[str],
    weights: Optional[np.ndarray],
    alpha: float,
    drop_singletons: bool,
    tol: float,
    maxiter: int,
    formula: str,
    df_inference: Optional[Union[str, float]],
) -> Any:
    """Fit the absorbed 2SLS model; returns a ``FEOLSResult``."""
    from .feols import FEOLSResult, _resolve_df_inference

    if weights is not None:
        raise MethodIncompatibility(
            "hdfe_ols with an IV part does not support weights= yet.",
            recovery_hint="Drop weights=, or use sp.feols (pyfixest) for weighted IV.",
            diagnostics={"weights": True},
        )
    if len(cluster_names) > 1:
        raise MethodIncompatibility(
            "hdfe_ols with an IV part supports one-way clustering only.",
            recovery_hint="Pass a single cluster column.",
            diagnostics={"cluster": cluster_names},
        )
    if vce is not None and vce not in ("robust", "hc1"):
        raise MethodIncompatibility(
            f"hdfe_ols with an IV part supports vce='robust' or cluster=; got {vce!r}.",
            recovery_hint="Use cluster='col', vce='robust', or neither (iid).",
            diagnostics={"vce": vce},
        )
    K1, L1 = endog.shape[1], inst.shape[1]
    if L1 < K1:
        raise MethodIncompatibility(
            f"Underidentified: {L1} excluded instrument(s) for {K1} endogenous "
            "regressor(s).",
            recovery_hint="Add instruments or drop endogenous regressors.",
            diagnostics={"n_endog": K1, "n_instruments": L1},
        )

    y = df[lhs].to_numpy(dtype=np.float64)
    ab = Absorber(
        fe_mat,
        drop_singletons=drop_singletons,
        tol=tol,
        maxiter=maxiter,
        slopes=slope_specs,
        n_obs=len(df),
    )
    k_ex = exog.shape[1]
    stacked = np.column_stack([y, endog, exog, inst])
    # demean() selects the kept rows by boolean mask -- always a fresh
    # array -- so the sweep can run in place on it (copy=True would copy it
    # a second time); the unswept stack is not needed afterwards
    M = ab.demean(stacked, copy=False)
    del stacked
    keep = ab.keep_mask
    yt = M[:, 0]
    D = M[:, 1 : 1 + K1]
    W = M[:, 1 + K1 : 1 + K1 + k_ex]
    Z = M[:, 1 + K1 + k_ex :]
    N = int(ab.n_kept)
    groups = df[cluster_names[0]].to_numpy()[keep] if cluster_names else None

    X = np.column_stack([D, W])
    Zf = np.column_stack([Z, W])
    K, L = X.shape[1], Zf.shape[1]
    if (_matrix_rank(Zf) < L or _matrix_rank(X) < K) and not _only_close(
        M[:, 1:], np.column_stack([endog, exog, inst]), Zf, X
    ):
        raise MethodIncompatibility(
            "hdfe_ols IV: regressors or instruments are collinear with each "
            "other or with the absorbed fixed effects.",
            recovery_hint="Drop the redundant variables.",
            diagnostics={"rank_x": int(_matrix_rank(X)), "k": K},
        )

    # Regressors or instruments that are close to collinear: both stages run
    # on uncorrelated columns with the same spans, which leaves every test
    # below as it is; the coefficients are mapped back.
    from ..fixest._basis import two_stages

    turned, back = two_stages(
        np.column_stack([W, D, Z]),
        k_ex,
        K1,
        [*exog_names, *endog_names, *inst_names],
        "sp.hdfe_ols",
    )
    to_user, to_inst = np.eye(K), np.eye(L1)
    D_user = D
    if back is not None:
        W, D, Z = np.split(turned, [k_ex, k_ex + K1], axis=1)
        X, Zf = np.column_stack([D, W]), np.column_stack([Z, W])
        at = np.r_[k_ex:K, :k_ex]  # endogenous first
        to_user = back[0][np.ix_(at, at)]
        to_inst = back[1][k_ex:, k_ex:]

    # absorbed dof, as e(sdofminus)
    dof_fe = _absorbed_total_dof(list(ab.n_fe), ab.slope_ops, fe_codes=ab.fe_codes)
    nested: List[bool] = [False] * len(ab.n_fe)
    if groups is not None:
        dof_fe_cl, nested = _cluster_effective_fe_dof(
            ab.fe_codes, list(ab.n_fe), groups, ab.slope_ops
        )
        # ivreghdfe charges at least the constant: with every absorbed FE
        # nested in the cluster reghdfe's e(df_a) is 0 and e(sdofminus) is 1
        # (Stata 18, ivreghdfe 1.1.4; until 1.41 this was 0 here, SEs too
        # small by ~1/(2N) relative -- test_hdfe_iv_ivreghdfe.py)
        sdof = max(dof_fe_cl - 1, 1) if any(nested) else dof_fe_cl
    else:
        sdof = dof_fe
    # factorised once: every cluster sum below reuses these codes
    gcodes = pd.factorize(groups)[0] if groups is not None else None
    n_clusters = int(gcodes.max()) + 1 if gcodes is not None else None
    G = n_clusters if n_clusters is not None else 0  # used only when clustered

    # --- 2SLS ------------------------------------------------------------
    ZtZ = Zf.T @ Zf
    Xhat = Zf @ np.linalg.solve(ZtZ, Zf.T @ X)
    beta = np.linalg.solve(Xhat.T @ X, Xhat.T @ yt)
    fitted_within = X @ beta
    e = yt - fitted_within
    rss = float(e @ e)
    B = np.linalg.inv(Xhat.T @ Xhat)
    dfr = N - K - sdof
    if groups is not None:
        V = B @ _meat_codes(Xhat, e, gcodes) @ B * ((N - 1) / dfr * G / (G - 1))
        se_type = "cluster"
    elif vce is not None:
        V = B @ _meat_codes(Xhat, e, None) @ B * (N / dfr)
        se_type = "hc_robust (ivreg2 small)"
    else:
        V = B * (rss / dfr)
        se_type = "iid"
    if back is not None:
        beta, V = to_user @ beta, to_user @ V @ to_user.T
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    names = list(endog_names) + list(exog_names)

    df_default = float(min(G - 1, dfr)) if n_clusters is not None else float(dfr)
    df_t = _resolve_df_inference(df_inference, df_default, float(dfr))
    t_crit = stats.t.ppf(1 - alpha / 2, df_t)
    tvals = beta / np.where(se > 0, se, np.nan)
    pvals = 2 * stats.t.sf(np.abs(np.nan_to_num(tvals)), df_t)

    # --- first stage / identification -------------------------------------
    Zt = _partial(Z, W)
    Dt = _partial(D, W)
    # the first stage is reported for each endogenous regressor as given
    Dt_user = Dt if back is None else _partial(D_user, W)
    ytw = _partial(yt[:, None], W)[:, 0]
    ZtZt_inv = np.linalg.inv(Zt.T @ Zt)
    dfr_fs = N - L - sdof
    if groups is not None:
        q_fs = (N - 1) / dfr_fs * G / (G - 1)
        ref_df2 = G - 1
    else:
        q_fs = N / dfr_fs
        ref_df2 = dfr_fs

    def robust_wald(target: np.ndarray) -> tuple:
        """(chi2 without small, F with small) for Zt-coefficients of target."""
        pi = ZtZt_inv @ (Zt.T @ target)
        u = target - Zt @ pi
        if groups is None and vce is None:
            s2n = float(u @ u) / N
            chi2 = float(pi @ (Zt.T @ Zt) @ pi) / s2n
            F = float(pi @ (Zt.T @ Zt) @ pi) / L1 / (float(u @ u) / dfr_fs)
            return pi, u, chi2, F
        Vn = ZtZt_inv @ _meat_codes(Zt, u, gcodes) @ ZtZt_inv
        # ivreg2 / ivreghdfe leave these missing with fewer clusters than
        # instruments
        chi2 = wald_or_nan(pi, Vn)
        return pi, u, chi2, chi2 / L1 / q_fs

    first_stage: Dict[str, Any] = {}
    for j, nm in enumerate(endog_names):
        pi, u, chi2, F = robust_wald(Dt_user[:, j])
        first_stage[nm] = {
            "coef": dict(zip(inst_names, (to_inst @ pi).tolist())),
            "F": F,
            "F_df": (L1, int(ref_df2)),
            "F_p": float(stats.f.sf(F, L1, ref_df2)),
            "chi2": chi2,
            "partial_r2": float(1 - (u @ u) / (Dt_user[:, j] @ Dt_user[:, j])),
        }
    # Sanderson-Windmeijer conditional first stage (ivreg2's SW F / chi2);
    # equals the entries above when there is one endogenous regressor
    from ._iv_sw import sw_first_stage

    _sw = sw_first_stage(
        Dt_user, Zt, list(endog_names), groups=groups, robust=vce is not None,
        n_obs=N, n_instruments_total=L, sdof=sdof,
    )  # fmt: skip
    for nm in endog_names:
        first_stage[nm].update(_sw[nm])

    nan = float("nan")
    kp_f = kp_lm = cd_f = nan
    if K1 > 1:
        kp_f, kp_lm, cd_f = _rank_statistics(
            Dt, Zt, groups, robust=vce is not None, n_partialled=k_ex + sdof
        )
    else:
        d1 = Dt[:, 0]
        pi, u, chi2, F = robust_wald(d1)
        cd_f = float(pi @ (Zt.T @ Zt) @ pi) / L1 / (float(u @ u) / dfr_fs)
        if groups is None and vce is None:
            kp_lm = N * first_stage[endog_names[0]]["partial_r2"]  # Anderson LM
        else:
            from ..iv.weak_identification import moment_wald, rk_wald_note

            kp = moment_wald(Zt, Dt, lambda Zs: _meat_codes(Zs, u, gcodes))
            kp_f = kp.statistic / L1 / q_fs
            if kp.dropped:
                warnings.warn(
                    rk_wald_note(L1, kp.df),
                    RuntimeWarning,
                    stacklevel=external_stacklevel(),
                )
            kp_lm = moment_wald(
                Zt, Dt, lambda Zs: _meat_codes(Zs, d1, gcodes)
            ).statistic
    lm_df = L1 - K1 + 1

    # Anderson-Rubin: excluded instruments in the reduced form of y
    _, _, ar_chi2, ar_f = robust_wald(ytw)

    if groups is not None and not np.isfinite(ar_f):
        warnings.warn(
            f"{G} clusters for {L1} excluded instruments: the joint tests of "
            "the instruments (first-stage F, Sanderson-Windmeijer F, "
            "Anderson-Rubin) have a singular covariance and are not reported, "
            "as in ivreg2.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )

    # Hansen J / Sargan
    j_stat = j_p = nan
    if L1 > K1:
        if groups is None and vce is None:
            Pe = Zf @ np.linalg.solve(ZtZ, Zf.T @ e)
            j_stat = N * float(e @ Pe) / rss
        else:
            S_mom = _meat_codes(Zf, e, gcodes)
            size = np.sqrt(((Zf * e[:, None]) ** 2).sum(axis=0))
            if not is_singular(S_mom, size):
                Winv = np.linalg.inv(S_mom)
                A = X.T @ Zf @ Winv
                b2 = np.linalg.solve(A @ Zf.T @ X, A @ Zf.T @ yt)
                g2 = Zf.T @ (yt - X @ b2)
                j_stat = float(g2 @ Winv @ g2)
        j_p = float(stats.chi2.sf(j_stat, L1 - K1))

    iv_diag: Dict[str, Any] = {
        "estimator": "2SLS",
        "endogenous": list(endog_names),
        "excluded_instruments": list(inst_names),
        "first_stage": first_stage,
        "kp_rk_wald_F": kp_f,
        "kp_rk_lm": kp_lm,
        "kp_rk_lm_df": lm_df,
        "kp_rk_lm_p": float(stats.chi2.sf(kp_lm, lm_df)) if np.isfinite(kp_lm) else nan,
        "underid_test": (
            "Anderson canon. corr. LM"
            if groups is None and vce is None
            else "Kleibergen-Paap rk LM"
        ),
        "cragg_donald_F": cd_f,
        "anderson_rubin_F": ar_f,
        "anderson_rubin_F_df": (L1, int(ref_df2)),
        "anderson_rubin_F_p": float(stats.f.sf(ar_f, L1, ref_df2)),
        "anderson_rubin_chi2": ar_chi2,
        "anderson_rubin_chi2_p": float(stats.chi2.sf(ar_chi2, L1)),
        "hansen_j": j_stat,
        "hansen_j_df": L1 - K1,
        "hansen_j_p": j_p,
        "overid_test": "Sargan" if groups is None and vce is None else "Hansen J",
        "sdofminus": int(sdof),
    }

    tss_w = float(yt @ yt)  # ivreg2: centred TSS after partialling the FEs
    r2w = 1.0 - rss / tss_w if tss_w > 0 else nan
    y_kept = y[keep]
    tss = float(np.sum((y_kept - y_kept.mean()) ** 2))
    coef_s = pd.Series(beta, index=names, name="coef")
    se_s = pd.Series(se, index=names, name="std_err")
    cluster_info: Dict[str, Any] = {}
    if groups is not None:
        cluster_info = {
            "cluster": cluster_names,
            "n_clusters": [n_clusters],
            "dof_fe_cluster": int(sdof),
            "nested_fe": [n for n, is_n in zip(fe_names, nested) if is_n],
        }
    return FEOLSResult(
        params=coef_s,
        std_errors=se_s,
        vcov=V,
        tvalues=pd.Series(tvals, index=names).fillna(0.0),
        pvalues=pd.Series(pvals, index=names),
        conf_int_lower=coef_s - t_crit * se_s,
        conf_int_upper=coef_s + t_crit * se_s,
        residuals=e,
        fitted_within=fitted_within,
        n_obs=N,
        n_singletons_dropped=int(ab.n_dropped),
        n_fe=list(ab.n_fe),
        dof_fe=int(dof_fe),
        df_resid=int(dfr),
        r2_within=r2w,
        se_type=se_type,
        cluster_info=cluster_info,
        formula=formula,
        absorber=ab,
        converged=bool(ab._converged),
        iters=int(ab._iters),
        r2=1.0 - rss / tss if tss > 0 else nan,
        r2_a=nan,
        r2_a_within=1.0 - (1.0 - r2w) * N / dfr,
        rss=rss,
        tss=tss,
        rmse=float(np.sqrt(rss / dfr)),
        df_inference=float(df_t),
        iv_diagnostics=iv_diag,
        alpha=alpha,
    )
