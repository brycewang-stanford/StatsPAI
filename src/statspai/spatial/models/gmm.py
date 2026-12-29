"""Generalised Method of Moments estimators for spatial regression models.

Follows Kelejian & Prucha (1998, 1999) for SEM GMM and SAR 2SLS-GMM, and
Arraiz et al. (2010) for the heteroskedasticity-robust variants used in
``sphet`` / ``spreg.GM_*_Het``. Designed for large-N settings where dense
eigenvalue-based ML is intractable.

- :func:`sem_gmm`    — Kelejian-Prucha (1999) 3-moment GMM for ``λ``.
- :func:`sar_gmm`    — Kelejian-Prucha (1998) 2SLS with spatial-lag
  instruments (columns of ``[X, WX, W²X]``).
- :func:`sarar_gmm`  — combined lag + error (``GM_Combo`` in spreg).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ...core._call_record import records_call
from ...core._linalg import lstsq as _lstsq
from ...core._vcov_spec import accepts_vce
from ...core.results import EconometricResults
from ...exceptions import MethodIncompatibility, NumericalInstability
from ._gs2sls import (
    gm_error_param_se,
    gs2sls_fit,
    independent_columns,
    spatial_instruments,
)
from .ml import _coerce_W, _parse_formula

#: ``model_info['se_unavailable']`` of the two-step Kelejian-Prucha fits.
_NO_LAMBDA_SE = {"lambda": "method='gs2sls' gives lambda a standard error."}


def _check_robust(robust: Any, fn: str) -> Optional[str]:
    """``None`` or ``"het"`` (any case); anything else is refused.

    Through 1.40.2 ``sem_gmm`` / ``sar_gmm`` read every value other than
    ``"het"`` -- ``True``, ``"hc1"``, ``"HET"`` -- as the classical
    variance without saying so.
    """
    if robust is None:
        return None
    if isinstance(robust, str) and robust.lower() == "het":
        return "het"
    raise MethodIncompatibility(
        f"{fn}: robust must be None or 'het'; got {robust!r}.",
        recovery_hint="Pass robust='het' (or vce='robust') for the "
        "heteroskedasticity-robust sandwich, robust=None for the classical one.",
        diagnostics={"robust": repr(robust)},
    )


def _check_method(method: Any, fn: str, sphet: bool = False) -> str:
    """``"kp"``, ``"gs2sls"`` or, where offered, ``"sphet"`` (any case)."""
    allowed = ("kp", "gs2sls") + (("sphet",) if sphet else ())
    if isinstance(method, str) and method.lower() in allowed:
        return method.lower()
    names = " or ".join([", ".join(map(repr, allowed[:-1])), repr(allowed[-1])])
    raise MethodIncompatibility(
        f"{fn}: method must be {names}; got {method!r}.",
        recovery_hint="method='kp' is the Kelejian-Prucha estimator of R "
        "spatialreg; method='gs2sls' is the efficient-GMM sequence of Stata "
        "spregress, gs2sls"
        + ("; method='sphet' is that of R sphet::spreg." if sphet else "."),
        diagnostics={"method": repr(method)},
    )


def _gs2sls_results(
    fit: dict,
    *,
    y: np.ndarray,
    M: Any,
    indep: list,
    dep: str,
    lag: bool,
    het: bool,
) -> EconometricResults:
    """Package :func:`gs2sls_fit` output (``[X, W y]`` order) as results."""
    n = y.shape[0]
    names = ["const"] + list(indep) + (["rho"] if lag else []) + ["lambda"]
    params = np.concatenate([fit["delta"], [fit["lam"]]])
    V = fit["V"]
    e = fit["resid"]
    model_info = {
        "model_type": ("SARAR" if lag else "SEM")
        + " GS2SLS (efficient GMM"
        + (", heteroskedastic" if het else "")
        + ")",
        "method": "Generalized spatial 2SLS + efficient GMM",
        "spatial_param": "rho,lambda" if lag else "lambda",
        "spatial_param_value": float(fit["delta"][-1]) if lag else fit["lam"],
        "vcov": pd.DataFrame(V, index=names, columns=names),
    }
    return EconometricResults(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=names),
        model_info=model_info,
        data_info={
            "nobs": n,
            "df_model": len(names) - 1,
            "df_resid": n - len(names),
            "inference": "z",
            "dependent_var": dep,
            "fitted_values": y - e,
            "residuals": e,
            "W_sparse": M,
        },
        diagnostics={
            "sigma2": float(e @ e) / n,
            "lambda_2sls": fit["lam_2sls"],
            "coef_2sls": dict(zip(names[:-1], fit["delta_2sls"])),
            "lambda_moment_obj": fit["criterion"],
            "n_instruments": fit["n_instruments"],
        },
    )


# --------------------------------------------------------------------- #
#  SEM GMM (Kelejian-Prucha 1999)
# --------------------------------------------------------------------- #


def _kp_moment_residuals(
    u: np.ndarray,
    W: Any,
    lam: float,
    sigma2: float,
) -> np.ndarray:
    """Three KP 1999 moment residuals given residuals ``u`` and candidate
    ``(λ, σ²)``.

    Uses the OLS residuals (``u``) to form ``v = W u`` and
    ``w_bar = W² u`` once; returns the 3-vector of deviations from the
    theoretical moments under ``u = ε + λ W ε``.
    """
    n = u.shape[0]
    v = W @ u
    w_bar = W @ v
    tr_WtW_over_n = float((W.multiply(W)).sum()) / n
    # Moment 1
    m1 = (u @ u - 2 * lam * u @ v + lam**2 * v @ v) / n - sigma2
    # Moment 2
    m2 = (
        v @ v - 2 * lam * v @ w_bar + lam**2 * w_bar @ w_bar
    ) / n - sigma2 * tr_WtW_over_n
    # Moment 3
    m3 = (u @ v - lam * (u @ w_bar + v @ v) + lam**2 * v @ w_bar) / n
    return np.array([m1, m2, m3])


@records_call("sem_gmm")
@accepts_vce(
    default="nonrobust",
    cluster=None,
    native={"robust": {"robust": "het"}, "nonrobust": {"robust": None}},
)
def sem_gmm(
    W: Any,
    data: pd.DataFrame,
    formula: str,
    row_normalize: bool = True,
    robust: Optional[str] = None,
    method: str = "kp",
) -> EconometricResults:
    """GMM for the spatial error model ``y = Xβ + u, u = λWu + ε``.

    ``method="kp"`` (default), Kelejian-Prucha (1999):

    Stage 1 — OLS on ``y = Xβ + u`` ⇒ residuals ``u``.
    Stage 2 — minimise sum of squared KP moment residuals over ``(λ, σ²)``.
    Stage 3 — GLS with ``(I - λ̂ W)`` → final ``β̂``.

    This is the estimator of R ``spatialreg::GMerrorsar``. The standard
    error of ``λ`` is the asymptotic one for unweighted moments on
    least-squares residuals under i.i.d. innovations (the three moments
    are valid only then); with ``robust="het"`` it is NaN.

    ``method="gs2sls"`` is the sequence of Stata ``spregress, gs2sls
    errorlag(W)``: OLS; an initial ``λ`` from unweighted GMM on the two
    moments ``E[ε'Wε] = 0`` and ``E[ε'(W'W - diag(W'W))ε] = 0``; feasible
    GLS at that ``λ``; and a final ``λ`` from the same moments on the GLS
    residuals, weighted by the inverse of their estimated variance. ``β``
    comes from the GLS step, and ``λ`` has a standard error. On a 49-unit
    lattice the two methods give ``λ`` = -0.243 and -0.278.

    ``method="sphet"`` is R ``sphet::spreg(model="error", het=FALSE)``. It
    differs from ``"gs2sls"`` in three places. The moment in ``W'W`` is
    ``E[ε'(W'W - tr(W'W)/n I)ε] = 0``, which holds only under i.i.d.
    innovations; the feasible GLS step is two-stage least squares with the
    unfiltered ``X`` as instruments; and the covariance is evaluated at the
    final ``λ``.

    Parameters
    ----------
    robust : {None, "het"}
        ``method="kp"``: ``"het"`` puts the heteroskedasticity-robust
        sandwich on the final β covariance. ``method="gs2sls"``: ``"het"``
        is Stata's ``heteroskedastic`` option (the moment weighting and the
        whole covariance allow independent innovations with unequal
        variances); ``None`` is Stata's default i.i.d. form.
        The sphet method has the i.i.d. form only.
    method : {"kp", "gs2sls", "sphet"}, default "kp"
        Estimator, see above. Stata's optimiser stops a few 1e-6 short of
        the minimum of the moment objective, which here is found exactly,
        so ``λ`` agrees with ``spregress`` to about 1e-5 at Stata's default
        tolerances and to 1e-8 or better with ``nrtolerance(1e-12)``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 40
    >>> W = np.zeros((n, n))  # ring contiguity: each unit linked to neighbours
    >>> for i in range(n):
    ...     W[i, (i - 1) % n] = 1.0
    ...     W[i, (i + 1) % n] = 1.0
    >>> x = rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1.0 + 0.8 * x + rng.normal(scale=0.5, size=n),
    ...                    "x": x})
    >>> res = sp.sem_gmm(W, data=df, formula="y ~ x")
    >>> list(res.params.index)
    ['const', 'x', 'lambda']
    """
    robust = _check_robust(robust, "sem_gmm")
    method = _check_method(method, "sem_gmm", sphet=True)
    if method == "sphet" and robust == "het":
        raise MethodIncompatibility(
            "sem_gmm: method='sphet' assumes i.i.d. innovations and has no "
            "robust='het' form.",
            recovery_hint="Use method='gs2sls' with robust='het'.",
            diagnostics={"method": method, "robust": robust},
        )
    y, X, dep, indep = _parse_formula(formula, data)
    n = len(y)
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)
    if method in ("gs2sls", "sphet"):
        het = robust == "het"
        rule = "sphet" if method == "sphet" else "stata"
        fit = gs2sls_fit(y, X, M, lag=False, het=het, rule=rule)
        return _gs2sls_results(fit, y=y, M=M, indep=indep, dep=dep, lag=False, het=het)

    # Stage 1 — OLS
    XtX_inv = np.linalg.inv(X.T @ X)
    beta_ols = XtX_inv @ (X.T @ y)
    u = y - X @ beta_ols

    # Stage 2 — minimise sum of squared moment residuals
    def obj(theta: np.ndarray) -> float:
        lam, s2 = float(theta[0]), float(theta[1])
        if not (-0.99 < lam < 0.99) or s2 <= 0:
            return 1e20
        g = _kp_moment_residuals(u, M, lam, s2)
        return float(g @ g)

    s2_init = float(u @ u) / n
    opt = minimize(
        obj,
        x0=[0.1, s2_init],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 600},
    )
    lam_hat, sigma2_hat = float(opt.x[0]), float(opt.x[1])

    # Stage 3 — feasible GLS using λ̂
    import scipy.sparse as sp

    A = sp.eye(n) - lam_hat * M
    Xa = A @ X
    ya = A @ y
    XatXa_inv = np.linalg.inv(Xa.T @ Xa)
    beta = XatXa_inv @ (Xa.T @ ya)
    e = ya - Xa @ beta

    if robust == "het":
        # Sandwich: (X'X)^-1 X' diag(e^2) X (X'X)^-1  (HC0 on transformed design)
        meat = (Xa * e[:, None]).T @ (Xa * e[:, None])
        V = XatXa_inv @ meat @ XatXa_inv
    else:
        sigma2 = float(e @ e) / n
        V = sigma2 * XatXa_inv
    se_beta = np.sqrt(np.diag(V))

    names = ["const"] + list(indep) + ["lambda"]
    params = np.concatenate([beta, [lam_hat]])
    # Unweighted-moments SE of λ̂ under i.i.d. innovations; the three KP
    # moments are not valid under heteroskedasticity, so no SE there.
    se_lam = float("nan") if robust == "het" else gm_error_param_se(u, X, M, lam_hat)
    se = np.concatenate([se_beta, [se_lam]])

    return EconometricResults(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(se, index=names),
        model_info={
            "model_type": "SEM-GMM (Kelejian-Prucha 1999"
            + (" Het" if robust == "het" else "")
            + ")",
            "method": "Generalized Method of Moments",
            "spatial_param": "lambda",
            "spatial_param_value": lam_hat,
            **({"se_unavailable": _NO_LAMBDA_SE} if robust == "het" else {}),
        },
        data_info={
            "nobs": n,
            "df_model": len(indep) + 1,
            "df_resid": n - len(names),
            "dependent_var": dep,
            "fitted_values": y - e,
            "residuals": e,
            "W_sparse": M,
        },
        diagnostics={
            "sigma2_hat": float(sigma2_hat),
            "moment_obj": float(opt.fun),
        },
    )


# --------------------------------------------------------------------- #
#  SAR GMM / 2SLS (Kelejian-Prucha 1998)
# --------------------------------------------------------------------- #


@records_call("sar_gmm")
@accepts_vce(
    default="nonrobust",
    cluster=None,
    native={"robust": {"robust": "het"}, "nonrobust": {"robust": None}},
)
def sar_gmm(
    W: Any,
    data: pd.DataFrame,
    formula: str,
    row_normalize: bool = True,
    robust: Optional[str] = None,
    w_lags: int = 1,
    sig2n_k: bool = True,
) -> EconometricResults:
    """Kelejian-Prucha (1998) 2SLS for SAR with spatial-lag instruments.

    Instruments: the linearly independent columns of
    ``[X, W X, …, W^w_lags X]``, where ``X`` includes the constant. With a
    row-standardised ``W`` the lagged constant is the constant itself and
    drops out; otherwise ``W 1`` (the row sums) is an instrument, as in
    Stata ``spregress, gs2sls`` and R ``spatialreg::stsls``. Through 1.47.0
    the constant was never lagged, so a ``W`` that is not row-standardised
    gave a different (valid but less efficient) estimate. Lags that
    duplicate a regressor (a model that already contains ``W x``) are
    dropped too.

    Endogenous regressor: ``W Y``.

    Parameters
    ----------
    robust : {None, "het"}
        ``"het"``: heteroskedasticity-robust (HC0) sandwich, Stata's
        ``heteroskedastic`` option.
    w_lags : int, default 1
        Highest power of ``W`` in the instruments. ``1`` is
        ``spreg.GM_Lag``'s default and ``stsls(W2X = FALSE)``; ``2`` is
        Stata's default ``impower(2)`` and ``stsls(W2X = TRUE)``.
    sig2n_k : bool, default True
        Classical variance only: divide the residual sum of squares by
        ``n - k`` (``stsls`` default) or, when ``False``, by ``n`` (Stata
        ``spregress, gs2sls``).

    Notes
    -----
    To reproduce ``spregress y x, gs2sls dvarlag(W)`` pass ``w_lags=2,
    sig2n_k=False`` (add ``robust="het"`` for ``heteroskedastic``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 40
    >>> W = np.zeros((n, n))  # ring contiguity: each unit linked to neighbours
    >>> for i in range(n):
    ...     W[i, (i - 1) % n] = 1.0
    ...     W[i, (i + 1) % n] = 1.0
    >>> x = rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1.0 + 0.8 * x + rng.normal(scale=0.5, size=n),
    ...                    "x": x})
    >>> res = sp.sar_gmm(W, data=df, formula="y ~ x")
    >>> list(res.params.index)
    ['const', 'x', 'rho']

    References
    ----------
    kelejian1998generalized
    """
    robust = _check_robust(robust, "sar_gmm")
    if int(w_lags) < 1:
        raise MethodIncompatibility(
            f"sar_gmm: w_lags must be >= 1; got {w_lags!r} (with no spatial "
            "lag of X the lag W y has no instrument).",
            recovery_hint="Use w_lags=1 (spreg GM_Lag) or 2 (spatialreg stsls).",
        )
    y, X, dep, indep = _parse_formula(formula, data)
    n, k = X.shape
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)

    Wy = M @ y
    # Instrument matrix: independent columns of [X, W X, ..., W^w_lags X]
    Z, n_cand, n_inst = spatial_instruments(X, M, int(w_lags))
    # Regressors:  [X, W Y]
    D = np.column_stack([X, Wy])
    if n_inst < D.shape[1]:
        raise NumericalInstability(
            f"sar_gmm: {n_inst} independent instruments for {D.shape[1]} "
            "coefficients; the spatial lag is not identified",
            recovery_hint="The regressors and their spatial lags are "
            "collinear; drop a regressor or raise w_lags.",
        )

    # 2SLS: beta_hat = (D' P_Z D)^{-1} D' P_Z y
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    P_Z = Z @ ZtZ_inv @ Z.T
    DtPzD_inv = np.linalg.inv(D.T @ P_Z @ D)
    theta = DtPzD_inv @ D.T @ P_Z @ y

    e = y - D @ theta
    beta = theta[:-1]
    rho = float(theta[-1])

    if robust == "het":
        PZD_e = (P_Z @ D) * e[:, None]
        meat = PZD_e.T @ PZD_e
        V = DtPzD_inv @ meat @ DtPzD_inv
    else:
        sigma2 = float(e @ e) / (n - D.shape[1] if sig2n_k else n)
        V = sigma2 * DtPzD_inv
    se_all = np.sqrt(np.diag(V))
    se_beta = se_all[:-1]
    se_rho = float(se_all[-1])

    names = ["const"] + list(indep) + ["rho"]
    params = np.concatenate([beta, [rho]])
    se = np.concatenate([se_beta, [se_rho]])

    return EconometricResults(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(se, index=names),
        model_info={
            "model_type": "SAR-GMM (Kelejian-Prucha 1998 2SLS"
            + (" Het" if robust == "het" else "")
            + ")",
            "method": "Spatial 2SLS",
            "spatial_param": "rho",
            "spatial_param_value": rho,
        },
        data_info={
            "nobs": n,
            "df_model": len(names) - 1,
            "df_resid": n - len(names),
            "dependent_var": dep,
            "fitted_values": y - e,
            "residuals": e,
            "W_sparse": M,
        },
        diagnostics={
            "sigma2": float(e @ e) / n,
            "n_instruments": n_inst,
            "n_instruments_dropped": n_cand - n_inst,
        },
    )


# --------------------------------------------------------------------- #
#  SARAR GMM = SAR GMM + SEM GMM on residuals (spreg's GM_Combo)
# --------------------------------------------------------------------- #


def _tsls(y: np.ndarray, Z: np.ndarray, Q: np.ndarray, robust: bool, sig2n_k: bool):
    """Two-stage least squares of ``y`` on ``Z`` with instrument matrix ``Q``.

    Returns ``(coef, vcov, resid)``. Homoskedastic variance
    ``s2 (Zp'Zp)^{-1}`` with ``s2 = e'e / n`` (``/ (n - k)`` when
    ``sig2n_k``); ``robust=True`` gives the HC0 sandwich
    ``(Zp'Zp)^{-1} Zp' diag(e^2) Zp (Zp'Zp)^{-1}``, where ``Zp`` is ``Z``
    with its endogenous columns replaced by their first-stage fits.
    """
    n = y.shape[0]
    coef_fs, *_ = _lstsq(Q, Z, rcond=None)
    Zp = Q @ coef_fs
    ZpZp_inv = np.linalg.inv(Zp.T @ Zp)
    coef = ZpZp_inv @ (Zp.T @ y)
    e = y - Z @ coef
    if robust:
        meat = (Zp * (e**2)[:, None]).T @ Zp
        V = ZpZp_inv @ meat @ ZpZp_inv
    else:
        df = n - Z.shape[1] if sig2n_k else n
        V = float(e @ e) / df * ZpZp_inv
    return coef, V, e


def _kp_gm_lambda(u: np.ndarray, M: Any):
    """Kelejian-Prucha (1999) GM estimate of ``(lambda, sigma^2)`` from residuals.

    Unweighted nonlinear least squares on the three moment conditions of
    Kelejian and Prucha (1999), written as ``G [lambda, lambda^2, sigma^2]'
    - g`` with ``G`` and ``g`` the sample moments of ``u``, ``M u`` and
    ``M M u`` given in that paper.

    The minimisation is exact rather than iterative: for fixed ``lambda``
    the objective is linear least squares in ``sigma^2``, and profiling it
    out leaves a quartic in ``lambda`` whose stationary points are the real
    roots of a cubic. The quartic can have a second, spurious minimum
    outside the parameter space (on the Columbus data it sits at
    ``lambda = 4.07`` with a *lower* objective than the admissible one), so
    the minimiser is taken over stationary points with ``|lambda| < 1``,
    the Kelejian-Prucha parameter space. R ``spatialreg::gstsls`` minimises
    numerically (``nlminb`` by default, started, per its help page, from
    the residual autocorrelation coefficient); on a flat objective its
    reported ``lambda`` differs from this exact minimiser by a few 1e-9.
    """
    n = u.shape[0]
    wu = M @ u
    wwu = M @ wu
    trwpw = float(M.multiply(M).sum())
    G = np.empty((3, 3))
    G[:, 0] = np.array([2 * u @ wu, 2 * wwu @ wu, u @ wwu + wu @ wu]) / n
    G[:, 1] = -np.array([wu @ wu, wwu @ wwu, wwu @ wu]) / n
    G[:, 2] = np.array([1.0, trwpw / n, 0.0])
    g = np.array([u @ u, wu @ wu, u @ wu]) / n

    c = G[:, 2]
    P = np.eye(3) - np.outer(c, c) / float(c @ c)
    A = [-g, G[:, 0], G[:, 1]]  # residual = A0 + A1 lam + A2 lam^2 + c s2
    # Profiled objective: sum_{i,j} lam^(i+j) A_i' P A_j  (quartic in lam)
    quart = np.zeros(5)
    for i in range(3):
        for j in range(3):
            quart[i + j] += float(A[i] @ P @ A[j])
    deriv = np.array([k * quart[k] for k in range(1, 5)])  # ascending
    roots = np.roots(deriv[::-1])
    real = roots[np.abs(roots.imag) <= 1e-12 * np.maximum(1.0, np.abs(roots))].real
    if real.size == 0:  # pragma: no cover - a quartic with positive leading term
        raise NumericalInstability("KP GM moment objective has no stationary point")

    def profile(lam: float):
        a_vec = A[0] + A[1] * lam + A[2] * lam * lam
        s2 = -float(a_vec @ c) / float(c @ c)
        r = a_vec + c * s2
        return float(r @ r), s2

    real = real[np.abs(real) < 1.0]
    if real.size == 0:
        raise NumericalInstability(
            "KP GM moment objective has no stationary point with |lambda| < 1; "
            "the spatial-error parameter is not identified on these residuals"
        )
    # Minima only (second derivative of the quartic > 0).
    d2 = np.array(
        [sum(k * (k - 1) * quart[k] * r ** (k - 2) for k in range(2, 5)) for r in real]
    )
    real = real[d2 > 0] if np.any(d2 > 0) else real
    vals = [profile(float(r)) for r in real]
    best = int(np.argmin([v[0] for v in vals]))
    lam_hat = float(real[best])
    obj, s2_hat = vals[best]
    return lam_hat, s2_hat, obj


@records_call("sarar_gmm")
@accepts_vce(
    default="nonrobust",
    cluster=None,
    native={"robust": {"robust": "het"}, "nonrobust": {"robust": None}},
)
def sarar_gmm(
    W: Any,
    data: pd.DataFrame,
    formula: str,
    row_normalize: bool = True,
    robust: Optional[str] = None,
    sig2n_k: bool = False,
    w_lags: int = 2,
    method: str = "kp",
) -> EconometricResults:
    """SARAR (spatial lag + spatial error) by generalized spatial 2SLS.

    ``method="kp"`` (default) is the Kelejian-Prucha (1998) GS2SLS
    estimator for ``y = rho W y + X beta + u,  u = lambda W u + e``, in
    the three steps of Kelejian and Prucha (1998):

    1. 2SLS of ``y`` on ``[W y, X]`` with instruments
       ``H = [X, W X, W^2 X]`` (lags of the non-constant columns; lags
       that duplicate a regressor are dropped). The constant is not
       lagged, which is what R ``spatialreg::gstsls`` does also when
       ``W`` is not row-standardised (run as a black box on a 49-unit
       lattice with ``W`` = rook contiguity / 4, it returns the same
       ``rho`` = 0.567273 and ``lambda`` = -0.754333).
    2. ``lambda`` from the Kelejian-Prucha (1999) generalized moments on the
       2SLS residuals (unweighted nonlinear least squares).
    3. Spatial Cochrane-Orcutt: 2SLS of ``y - lambda W y`` on
       ``[(I - lambda W) W y, (I - lambda W) X]``, instruments
       ``[(I - lambda W) X, W X, W^2 X]``. With a row-standardised ``W``
       these span the same space as ``H``, the instruments Kelejian and
       Prucha (1998) use in the third step; only the regressors are
       filtered.

    ``beta``, ``rho`` and their standard errors come from step 3. The GM
    step does not deliver a standard error for ``lambda``; it is reported
    as NaN (R ``spatialreg::gstsls`` likewise reports no standard error
    for ``lambda``).

    ``method="gs2sls"`` is the sequence of Stata ``spregress, gs2sls
    dvarlag(W) errorlag(W)``, which differs in every step after the first:
    the initial ``lambda`` uses two moments that stay valid under
    heteroskedasticity, ``E[e'We] = 0`` and ``E[e'(W'W - diag(W'W))e] =
    0``, without weights; the Cochrane-Orcutt 2SLS uses the instruments
    ``[H, W H]`` (independent columns); and ``lambda`` is then
    re-estimated from the residuals of that step by GMM weighted with the
    inverse of the estimated variance of the moments. ``lambda`` gets a
    standard error and the covariance of all parameters is joint.
    ``robust=None`` is Stata's default i.i.d. form of that variance and
    ``robust="het"`` its ``heteroskedastic`` option. Stata's optimiser
    stops a few 1e-6 short of the minimum of the moment objective, which
    here is found exactly; estimates agree with ``spregress`` to about
    1e-5 at Stata's default tolerances and to 1e-8 or better when Stata
    is run with ``nrtolerance(1e-12)``.

    Parameters
    ----------
    W : array-like, sparse matrix or :class:`W`
        Spatial weights.
    data : DataFrame
    formula : str
        ``"y ~ x1 + x2"``; a constant is always added.
    row_normalize : bool, default True
        Row-standardise ``W`` (``spdep`` style ``"W"``).
    robust : {None, "het"}
        ``"het"``: HC0 sandwich in both 2SLS steps
        (``gstsls(robust = TRUE)``). The ``lambda`` moments are still the
        homoskedastic Kelejian-Prucha (1999) ones; this is *not* the
        Arraiz et al. (2010) heteroskedastic GM estimator of
        ``sphet::spreg(het = TRUE)``.
    sig2n_k : bool, default False
        Divide the residual sum of squares by ``n - k`` instead of ``n``
        in the homoskedastic variance (``gstsls(sig2n_k = TRUE)``).
    w_lags : int, default 2
        Spatial lags of ``X`` used as instruments: ``[W X, ..., W^w_lags X]``.
        ``2`` is Kelejian-Prucha's ``H = [X, WX, W^2 X]`` and what R
        ``spatialreg::gstsls`` uses (run as a black box on the columbus
        data, its estimates and standard errors are identical with
        ``W2X = TRUE`` and ``W2X = FALSE``); ``1`` is PySAL
        ``spreg.GM_Combo``'s default. ``2`` is also Stata's default
        ``impower(2)``.
    method : {"kp", "gs2sls"}, default "kp"
        ``"kp"``: Kelejian-Prucha (1998), R ``spatialreg::gstsls``.
        ``"gs2sls"``: efficient-GMM sequence of Stata ``spregress,
        gs2sls``. On the same data the two can differ visibly (49-unit
        lattice: ``lambda`` -0.754 against -0.624).

    Returns
    -------
    EconometricResults
        ``params`` ``[const, x..., rho, lambda]``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 40
    >>> W = np.zeros((n, n))  # ring contiguity: each unit linked to neighbours
    >>> for i in range(n):
    ...     W[i, (i - 1) % n] = 1.0
    ...     W[i, (i + 1) % n] = 1.0
    >>> x = rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1.0 + 0.8 * x + rng.normal(scale=0.5, size=n),
    ...                    "x": x})
    >>> res = sp.sarar_gmm(W, data=df, formula="y ~ x")
    >>> list(res.params.index)
    ['const', 'x', 'rho', 'lambda']

    References
    ----------
    kelejian1998generalized
    """
    robust = _check_robust(robust, "sarar_gmm")
    method = _check_method(method, "sarar_gmm")
    is_robust = robust == "het"
    y, X, dep, indep = _parse_formula(formula, data)
    n = len(y)
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)

    Wy = M @ y
    if int(w_lags) < 1:
        raise MethodIncompatibility(f"w_lags must be >= 1; got {w_lags!r}")
    if method == "gs2sls":
        if sig2n_k:
            raise MethodIncompatibility(
                "sarar_gmm: sig2n_k=True applies to method='kp' only; the "
                "gs2sls covariance has no degrees-of-freedom divisor.",
                recovery_hint="Drop sig2n_k or use method='kp'.",
            )
        fit = gs2sls_fit(y, X, M, lag=True, het=is_robust, order=int(w_lags))
        return _gs2sls_results(
            fit, y=y, M=M, indep=indep, dep=dep, lag=True, het=is_robust
        )
    # [X, W X, ..., W^w_lags X] over the non-constant columns, keeping the
    # independent ones; X comes first, so the columns after it are the
    # instruments excluded from the equation.
    lags = []
    cur = X[:, 1:]
    for _ in range(int(w_lags)):
        cur = M @ cur
        lags.append(cur)
    H, _ = independent_columns(np.column_stack([X] + lags))
    if H.shape[1] <= X.shape[1]:
        raise NumericalInstability(
            "sarar_gmm: no spatial lag of X is independent of X; the spatial "
            "lag is not identified",
            recovery_hint="Drop a collinear regressor or raise w_lags.",
        )
    instr = H[:, X.shape[1] :]

    # Step 1 -- 2SLS
    Z1 = np.column_stack([Wy, X])
    Q1 = np.column_stack([X, instr])
    _, _, u = _tsls(y, Z1, Q1, is_robust, sig2n_k)

    # Step 2 -- KP GM moments for lambda
    lam_hat, gm_s2, gm_obj = _kp_gm_lambda(u, M)

    # Step 3 -- spatial Cochrane-Orcutt 2SLS
    yt = y - lam_hat * (M @ y)
    Xt = X - lam_hat * (M @ X)
    Wyt = Wy - lam_hat * (M @ Wy)
    Z2 = np.column_stack([Wyt, Xt])
    Q2 = np.column_stack([Xt, instr])
    coef, V, e = _tsls(yt, Z2, Q2, is_robust, sig2n_k)
    se_all = np.sqrt(np.diag(V))
    rho_hat = float(coef[0])
    beta = coef[1:]

    names = ["const"] + list(indep) + ["rho", "lambda"]
    params = np.concatenate([beta, [rho_hat, lam_hat]])
    se = np.concatenate([se_all[1:], [se_all[0], float("nan")]])
    fitted = y - e  # fitted = y minus the residual of the filtered model

    return EconometricResults(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(se, index=names),
        model_info={
            "model_type": "SARAR GS2SLS (Kelejian-Prucha 1998"
            + (", HC0" if is_robust else "")
            + ")",
            "method": "Generalized spatial 2SLS + KP 1999 GM",
            "spatial_param": "rho,lambda",
            "spatial_param_value": rho_hat,
            "se_unavailable": _NO_LAMBDA_SE,
        },
        data_info={
            "nobs": n,
            "df_model": len(names) - 1,
            "df_resid": n - len(names),
            "dependent_var": dep,
            "fitted_values": fitted,
            "residuals": e,
            "W_sparse": M,
        },
        diagnostics={
            "sigma2": float(e @ e) / (n - Z2.shape[1] if sig2n_k else n),
            "gm_sigma2": gm_s2,
            "lambda_moment_obj": gm_obj,
        },
    )
