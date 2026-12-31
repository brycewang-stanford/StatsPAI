"""Linear control-function regression (Stata ``cfregress``).

Each endogenous regressor ``d_j`` gets a first-stage linear regression on
the exogenous regressors and its own instruments; its residual ``v_j``
enters the outcome equation as a control:

    d_j = W_j pi_j + v_j,      W_j = [exog, instruments_j, 1]
    y   = X b + sum_j rho_j v_j + e,   X = [exog, endog, 1].

The first stages and the outcome equation are one just-identified GMM
system, so the standard errors of the outcome equation account for the
estimated controls (the robust sandwich ``G^-1 S G^-T / n`` of the
stacked moments, clustered on request). The joint Wald test of the
``rho_j`` is a test of exogeneity of the endogenous regressors. When
every endogenous regressor has the same instruments the coefficients
``b`` are those of two-stage least squares (the standard errors are not
the 2SLS ones: the plug-in sandwich of the stacked system differs in
finite samples).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["cfregress"]


@records_call("cfregress")
def cfregress(
    data: pd.DataFrame,
    y: str,
    exog: Optional[Sequence[str]] = None,
    endog: Optional[Dict[str, Sequence[str]]] = None,
    vce: str = "robust",
    cluster: Optional[str] = None,
    alpha: float = 0.05,
) -> Any:
    """
    Linear regression with control functions for endogenous regressors.

    The model of Stata's ``cfregress y exog (d1 = z1 z2) (d2 = z3)``: each
    endogenous regressor is regressed on the exogenous regressors and its
    own instruments, and the first-stage residuals are added to the
    outcome equation. Estimation is joint GMM, so the standard errors
    allow for the estimated controls.

    Parameters
    ----------
    data : pd.DataFrame
        Estimation data (rows missing any variable are dropped).
    y : str
        Outcome.
    exog : list of str, optional
        Exogenous regressors (enter every equation).
    endog : dict
        Endogenous regressor -> its excluded instruments, e.g.
        ``{"iq": ["kww", "age"], "s": ["med", "age"]}``.
    vce : {'robust', 'cluster'}, default 'robust'
        Robust sandwich of the stacked moments, or clustered on
        ``cluster`` (sums of the moments within clusters, without a
        ``G / (G - 1)`` factor, as Stata's ``gmm, vce(cluster)``).
    cluster : str, optional
        Cluster variable for ``vce='cluster'``.
    alpha : float, default 0.05
        Level of the confidence intervals.

    Returns
    -------
    EconometricResults
        Outcome-equation coefficients, the controls named ``cf_<endog>``.
        ``model_info['first_stage']`` holds each first stage's coefficients
        and standard errors, ``model_info['endogeneity_test']`` the joint
        Wald test of the controls (``chi2``, ``df``, ``pvalue``) and
        ``data_info['var_cov_full']`` the covariance of all stacked
        parameters.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> df = pd.DataFrame({"z": rng.normal(size=n), "x": rng.normal(size=n)})
    >>> u = rng.normal(size=n)
    >>> df["d"] = df["z"] + 0.5 * u + rng.normal(size=n)
    >>> df["y"] = 1 + 2 * df["d"] + df["x"] + u
    >>> fit = sp.cfregress(df, "y", exog=["x"], endog={"d": ["z"]})
    >>> list(fit.params.index)
    ['x', 'd', 'cf_d', '_cons']
    """
    from ..core.results import EconometricResults

    exog = list(exog or [])
    if not endog or not isinstance(endog, dict):
        raise MethodIncompatibility(
            "cfregress: endog= must map each endogenous regressor to its "
            "instruments, e.g. {'d': ['z1', 'z2']}.",
        )
    if vce not in ("robust", "cluster"):
        raise MethodIncompatibility(
            f"cfregress: vce must be 'robust' or 'cluster', got {vce!r}."
        )
    if (vce == "cluster") != (cluster is not None):
        raise MethodIncompatibility(
            "cfregress: vce='cluster' needs cluster=<column> (and cluster= "
            "needs vce='cluster').",
        )
    endo = list(endog)
    cols = [y] + exog + endo + [z for zs in endog.values() for z in zs]
    if cluster is not None:
        cols.append(cluster)
    missing = [c for c in dict.fromkeys(cols) if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            {"columns": missing[0]},
            list(data.columns),
            message=f"cfregress: columns {missing} are not in data.",
        )
    for d, zs in endog.items():
        if d in exog or d == y:
            raise MethodIncompatibility(
                f"cfregress: {d!r} is listed as endogenous and as exogenous/outcome."
            )
        extra = [z for z in zs if z not in exog and z not in endo and z != y]
        if not extra:
            raise MethodIncompatibility(
                f"cfregress: {d!r} needs at least one excluded instrument.",
            )
    frame = data[list(dict.fromkeys(cols))].dropna()
    n = len(frame)
    one = np.ones(n)
    Xe = frame[exog].to_numpy(dtype=float) if exog else np.empty((n, 0))
    yv = frame[y].to_numpy(dtype=float)
    W_list: List[np.ndarray] = []
    pis: List[np.ndarray] = []
    V_res: List[np.ndarray] = []
    names_fs: List[List[str]] = []
    for d in endo:
        zs = [z for z in endog[d] if z not in exog]
        W = np.column_stack([Xe, frame[zs].to_numpy(dtype=float), one])
        dv = frame[d].to_numpy(dtype=float)
        pi, _, rank, _ = _lstsq(W, dv, rcond=None)
        if rank < W.shape[1]:
            raise MethodIncompatibility(
                f"cfregress: the first stage of {d!r} is collinear.",
            )
        W_list.append(W)
        pis.append(pi)
        V_res.append(dv - W @ pi)
        names_fs.append(exog + zs + ["_cons"])
    X2 = np.column_stack(
        [Xe, frame[endo].to_numpy(dtype=float), np.column_stack(V_res), one]
    )
    names = exog + endo + [f"cf_{d}" for d in endo] + ["_cons"]
    k2 = X2.shape[1]
    beta, _, rank2, _ = _lstsq(X2, yv, rcond=None)
    if rank2 < k2:
        raise MethodIncompatibility(
            "cfregress: the outcome equation is collinear (are the instruments "
            "relevant?).",
        )
    if n <= k2 + sum(W.shape[1] for W in W_list):
        raise DataInsufficient("cfregress: too few observations.")
    u = yv - X2 @ beta
    # stacked moments g_i = [W_j v_j ...; X2 u] and their Jacobian G
    sizes = [W.shape[1] for W in W_list] + [k2]
    off = np.concatenate([[0], np.cumsum(sizes)])
    K = int(off[-1])
    g = np.zeros((n, K))
    G = np.zeros((K, K))
    for j, W in enumerate(W_list):
        g[:, off[j] : off[j + 1]] = W * V_res[j][:, None]
        G[off[j] : off[j + 1], off[j] : off[j + 1]] = -W.T @ W / n
    s2 = slice(off[-2], off[-1])
    g[:, s2] = X2 * u[:, None]
    G[s2, s2] = -X2.T @ X2 / n
    J = len(endo)
    for j, W in enumerate(W_list):
        col = len(exog) + J + j  # position of v_j in X2
        e_col = np.zeros(k2)
        e_col[col] = 1.0
        # d(X2_i u_i)/d pi_j = -e_col u_i W_ij' + rho_j X2_i W_ij'
        blk = -np.outer(e_col, u @ W) + beta[col] * (X2.T @ W)
        G[s2, off[j] : off[j + 1]] = blk / n
    if cluster is None:
        S = g.T @ g / n
        n_clusters = None
    else:
        codes = pd.factorize(frame[cluster])[0]
        sums = pd.DataFrame(g).groupby(codes).sum().to_numpy()
        n_clusters = sums.shape[0]
        S = sums.T @ sums / n  # no G/(G-1), as Stata's gmm
    Ginv = np.linalg.inv(G)
    Vfull = Ginv @ S @ Ginv.T / n
    V = Vfull[s2, s2]
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    ctrl = [len(exog) + J + j for j in range(J)]
    rho = beta[ctrl]
    Vr = V[np.ix_(ctrl, ctrl)]
    chi2, chi2_df, _ = wald_or_drop(
        rho, Vr, "sp.cfregress: the endogeneity test", names=endo
    )
    first_stage = {
        d: {
            "params": pd.Series(pis[j], index=names_fs[j]),
            "se": pd.Series(
                np.sqrt(np.diag(Vfull[off[j] : off[j + 1], off[j] : off[j + 1]])),
                index=names_fs[j],
            ),
        }
        for j, d in enumerate(endo)
    }
    full_names = [f"{d}:{v}" for j, d in enumerate(endo) for v in names_fs[j]] + [
        f"{y}:{v}" for v in names
    ]
    model_info: Dict[str, Any] = {
        "model_type": "Control function (GMM)",
        "method": "cfregress",
        "endog": {d: list(endog[d]) for d in endo},
        "first_stage": first_stage,
        "endogeneity_test": {
            "chi2": chi2,
            "df": chi2_df,
            "pvalue": float(stats.chi2.sf(chi2, chi2_df)),
        },
        "robust": "robust",
        "cluster": cluster,
        "alpha": alpha,
    }
    if n_clusters is not None:
        model_info["n_clusters"] = n_clusters
    tss = float(((yv - yv.mean()) ** 2).sum())
    data_info: Dict[str, Any] = {
        "nobs": n,
        "df_resid": n - k2,
        "dependent_var": y,
        "var_names": names,
        "var_cov": V,
        "var_cov_full": pd.DataFrame(Vfull, index=full_names, columns=full_names),
        "inference": "z",
        "X": X2,
        "y": yv,
        "residuals": u,
        "fitted_values": X2 @ beta,
        "rss": float(u @ u),
        "tss": tss,
    }
    diagnostics = {
        "Endogeneity chi2": chi2,
        "Endogeneity p-value": model_info["endogeneity_test"]["pvalue"],
    }
    return EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
