"""
Extrapolation and external validity for regression discontinuity designs.

Addresses the fundamental limitation that RD effects are only identified at the
cutoff by providing methods to extrapolate treatment effects away from it.

Implements:
- Angrist & Rokkanen (2015) conditional-independence extrapolation
- Cattaneo, Keele, Titiunik & Vazquez-Bare (2021) extrapolation between two
  cutoffs under a constant bias (``_constant_bias.py``)
- Multi-cutoff meta-regression: a polynomial in the cutoff fitted to the
  cutoff-specific effects
- External validity diagnostics

References
----------
Angrist, J.D. and Rokkanen, M. (2015).
"Wanna Get Away? Regression Discontinuity Estimation of Exam School
Effects Away From the Cutoff."
*Journal of the American Statistical Association*, 110(512), 1331-1344.
doi:10.1080/01621459.2015.1012259
[@angrist2015wanna]

Cattaneo, M.D., Keele, L., Titiunik, R. and Vazquez-Bare, G. (2021).
"Extrapolating Treatment Effects in Multi-Cutoff Regression Discontinuity
Designs." *Journal of the American Statistical Association*, 116(536),
1941-1952. doi:10.1080/01621459.2020.1751646
[@cattaneo2021extrapolating]
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, IdentificationFailure, MethodIncompatibility
from ._constant_bias import constant_bias_fit, pick_cutoffs
from .rdrobust import rdrobust

# ======================================================================
# Citations
# ======================================================================

CausalResult._CITATIONS["rd_extrapolate"] = (
    "@article{angrist2015wanna,\n"
    "  title={Wanna get away? Regression discontinuity estimation\n"
    "  of exam school effects away from the cutoff},\n"
    "  author={Angrist, Joshua D and Rokkanen, Miikka},\n"
    "  journal={Journal of the American Statistical Association},\n"
    "  volume={110},\n"
    "  number={512},\n"
    "  pages={1331--1344},\n"
    "  year={2015},\n"
    "  doi={10.1080/01621459.2015.1012259}\n"
    "}"
)

CausalResult._CITATIONS["rd_multi_extrapolate"] = (
    "@article{cattaneo2021extrapolating,\n"
    "  title={Extrapolating treatment effects in multi-cutoff\n"
    "  regression discontinuity designs},\n"
    "  author={Cattaneo, Matias D and Keele, Luke and\n"
    "  Titiunik, Roc{\\'\\i}o and Vazquez-Bare, Gonzalo},\n"
    "  journal={Journal of the American Statistical Association},\n"
    "  volume={116},\n"
    "  number={536},\n"
    "  pages={1941--1952},\n"
    "  year={2021},\n"
    "  doi={10.1080/01621459.2020.1751646}\n"
    "}"
)


# ======================================================================
# Internal helpers
# ======================================================================


def _ols_fit(
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    OLS regression via QR decomposition with fallback to lstsq.

    Returns (coefficients, residuals, variance-covariance matrix of beta).
    """
    n, k = X.shape
    try:
        Q, R = np.linalg.qr(X, mode="reduced")
        beta = np.linalg.solve(R, Q.T @ y)
        resid = y - X @ beta
        sigma2 = np.sum(resid**2) / max(n - k, 1)
        R_inv = np.linalg.inv(R)
        vcov = sigma2 * (R_inv @ R_inv.T)
    except np.linalg.LinAlgError:  # pragma: no cover
        # Fallback for singular/near-singular design matrices
        beta, _, _, _ = _lstsq(X, y, rcond=None)
        resid = y - X @ beta
        sigma2 = np.sum(resid**2) / max(n - k, 1)
        XtX_inv = _pinv(X.T @ X)
        vcov = sigma2 * XtX_inv
    return beta, resid, vcov


def _add_intercept(Z: np.ndarray) -> np.ndarray:
    """Prepend a column of ones."""
    n = Z.shape[0] if Z.ndim > 1 else len(Z)
    ones = np.ones((n, 1))
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    return np.hstack([ones, Z])


def _partial_f_test(
    y: np.ndarray,
    Z: np.ndarray,
    x_running: np.ndarray,
) -> Tuple[float, float]:
    """
    Partial F-test for conditional independence: test whether the running
    variable X adds predictive power for Y beyond covariates Z.

    H0: coefficient on x_running is zero in regression Y ~ Z + X.
    """
    # Restricted model: Y ~ Z (with intercept)
    X_r = _add_intercept(Z)
    beta_r, resid_r, _ = _ols_fit(X_r, y)
    ssr_r = np.sum(resid_r**2)

    # Unrestricted model: Y ~ Z + x_running
    X_u = np.hstack([X_r, x_running.reshape(-1, 1)])
    beta_u, resid_u, _ = _ols_fit(X_u, y)
    ssr_u = np.sum(resid_u**2)

    n, k_u = X_u.shape
    q = 1  # one restriction (coefficient on x_running = 0)
    df_resid = n - k_u
    if df_resid <= 0:
        return np.nan, np.nan  # pragma: no cover
    f_stat = ((ssr_r - ssr_u) / q) / (ssr_u / df_resid)
    p_value = sp_stats.f.sf(f_stat, q, df_resid)
    return float(f_stat), float(p_value)


def _propensity_score(
    Z: np.ndarray,
    D: np.ndarray,
    max_iter: int = 50,
) -> np.ndarray:
    """
    Logistic regression P(D=1|Z) via iteratively reweighted least squares.

    Returns predicted probabilities, clipped to [0.01, 0.99].
    """
    X = _add_intercept(Z)
    n, k = X.shape
    beta = np.zeros(k)

    for _ in range(max_iter):
        eta = X @ beta
        eta = np.clip(eta, -20, 20)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = mu * (1.0 - mu)
        W = np.maximum(W, 1e-10)
        z_tilde = eta + (D - mu) / W
        XtW = X.T * W[np.newaxis, :]
        try:
            beta_new = np.linalg.solve(XtW @ X, XtW @ z_tilde)
        except np.linalg.LinAlgError:  # pragma: no cover
            break  # pragma: no cover
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new

    eta = X @ beta
    eta = np.clip(eta, -20, 20)
    ps = 1.0 / (1.0 + np.exp(-eta))
    return np.asarray(np.clip(ps, 0.01, 0.99), dtype=float)


def _bootstrap_cate(
    y: np.ndarray,
    Z: np.ndarray,
    x_running: np.ndarray,
    D: np.ndarray,
    eval_points: np.ndarray,
    degree: int,
    method: str,
    n_boot: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Bootstrap draws of the CATE at ``eval_points``; the covariate profile is
    refitted in every draw.

    Returns array of shape (n_eval, n_boot) with bootstrapped CATE values.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(y)
    n_eval = len(eval_points)
    boot_cates = np.empty((n_eval, n_boot))

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b, Z_b, D_b = y[idx], Z[idx], D[idx]

        treated = D_b == 1
        control = D_b == 0

        if treated.sum() < 3 or control.sum() < 3:
            boot_cates[:, b] = np.nan
            continue  # pragma: no cover

        eval_Z = _covariate_profile(Z_b, x_running[idx], eval_points, degree)
        if method == "ipw":
            cate_b = _cate_ipw(y_b, Z_b, D_b, eval_Z)
        else:
            cate_b = _cate_dr(y_b, Z_b, D_b, eval_Z)

        boot_cates[:, b] = cate_b

    return boot_cates


def _score_powers(x: np.ndarray, at: np.ndarray, degree: int) -> np.ndarray:
    """Powers of the standardised score (the scale cancels in predictions)."""
    return np.vander((at - x.mean()) / x.std(), degree + 1, increasing=True)


def _covariate_profile(
    Z: np.ndarray, x: np.ndarray, at: np.ndarray, degree: int
) -> np.ndarray:
    """Fitted ``E[Z | X = at]``: a polynomial in the score per covariate."""
    coef = _lstsq(_score_powers(x, x, degree), Z, rcond=None)[0]
    return np.asarray(_score_powers(x, at, degree) @ coef, dtype=float)


def _profile_curvature_p(Z: np.ndarray, x: np.ndarray, degree: int) -> float:
    """Smallest Bonferroni-adjusted p-value, over the covariates, of one more
    power of the score in the covariate profile."""
    best = 1.0
    if np.unique(x).size <= degree + 2:
        return best
    for j in range(Z.shape[1]):
        P = _score_powers(x, x, degree + 1)
        beta, resid, vcov = _ols_fit(P, Z[:, j])
        if np.sum(resid**2) <= 1e-20 * np.sum(Z[:, j] ** 2):
            continue
        t = beta[-1] / np.sqrt(vcov[-1, -1])
        df = len(x) - P.shape[1]
        best = min(best, float(2 * sp_stats.t.sf(abs(t), df)) * Z.shape[1])
    return min(best, 1.0)


def _cate_ols(
    y: np.ndarray,
    Z: np.ndarray,
    x: np.ndarray,
    D: np.ndarray,
    eval_points: np.ndarray,
    degree: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear reweighting: ``(b1 - b0)'(1, E[Z | X = x])`` and its covariance.

    The last row is the effect at the sample mean of the covariates. The
    covariance stacks the influence functions of the two outcome
    regressions and of the covariate profile, so it accounts for the
    estimated profile; the factor n/(n-1) is the one of Stata ``suest``.
    """
    n = len(y)
    W = _add_intercept(Z)
    P = _score_powers(x, x, degree)
    for label, rows, design in (
        ("treated", D == 1, W),
        ("control", D == 0, W),
        ("score", np.ones(n, dtype=bool), P),
    ):
        if _matrix_rank(design[rows]) < design.shape[1]:
            raise IdentificationFailure(
                f"rd_extrapolate: the {label} regression is not identified "
                "(a covariate is constant or collinear there).",
                recovery_hint="Drop the redundant covariate, or lower "
                "profile_degree if the score takes few values.",
            )
    P_at = np.vstack([_score_powers(x, eval_points, degree), P.mean(axis=0)])
    bread_p = np.linalg.inv(P.T @ P)
    gamma = bread_p @ (P.T @ Z)
    profile = _add_intercept(P_at @ gamma)

    delta = np.zeros(W.shape[1])
    psi = np.zeros((n, P_at.shape[0]))
    for sign, rows in ((1.0, D == 1), (-1.0, D == 0)):
        bread = np.linalg.inv(W[rows].T @ W[rows])
        beta = bread @ (W[rows].T @ y[rows])
        resid = y[rows] - W[rows] @ beta
        delta += sign * beta
        psi[rows] += sign * resid[:, None] * (W[rows] @ bread @ profile.T)
    psi += ((Z - P @ gamma) @ delta[1:])[:, None] * (P @ bread_p @ P_at.T)
    # the sample mean of the covariates also varies through mean(P)
    psi[:, -1] += (P - P.mean(axis=0)) @ gamma @ delta[1:] / n
    return profile @ delta, psi.T @ psi * n / (n - 1)


def _cate_ipw(
    y: np.ndarray, Z: np.ndarray, D: np.ndarray, eval_Z: np.ndarray
) -> np.ndarray:
    """
    Estimate CATE via inverse probability weighting.

    For each eval point, compute weighted means using kernel-smoothed weights
    combined with IPW.
    """
    ps = _propensity_score(Z, D)
    n_eval = eval_Z.shape[0]
    cate = np.empty(n_eval)

    # Use a bandwidth based on Silverman's rule applied to Z
    if Z.ndim == 1:
        Z_2d = Z.reshape(-1, 1)
    else:
        Z_2d = Z
    eval_2d = eval_Z if eval_Z.ndim > 1 else eval_Z.reshape(-1, 1)

    n = len(y)
    d = Z_2d.shape[1]
    # Silverman bandwidth
    h_bw = 1.06 * np.std(Z_2d, axis=0) * n ** (-1.0 / (d + 4))
    h_bw = np.maximum(h_bw, 1e-10)

    for i in range(n_eval):
        # Gaussian kernel weights
        diff = (Z_2d - eval_2d[i]) / h_bw
        kern = np.exp(-0.5 * np.sum(diff**2, axis=1))

        w1 = kern * D / ps
        w0 = kern * (1 - D) / (1 - ps)

        sum_w1 = np.sum(w1)
        sum_w0 = np.sum(w0)

        if sum_w1 < 1e-10 or sum_w0 < 1e-10:
            cate[i] = np.nan  # pragma: no cover
        else:
            mu1 = np.sum(w1 * y) / sum_w1
            mu0 = np.sum(w0 * y) / sum_w0
            cate[i] = mu1 - mu0

    return cate


def _cate_dr(
    y: np.ndarray, Z: np.ndarray, D: np.ndarray, eval_Z: np.ndarray
) -> np.ndarray:
    """
    Doubly robust (AIPW) CATE estimation.

    Combines outcome regression with IPW for double robustness.
    """
    ps = _propensity_score(Z, D)

    treated = D == 1
    control = D == 0

    X_t = _add_intercept(Z[treated])
    X_c = _add_intercept(Z[control])
    beta_t, _, _ = _ols_fit(X_t, y[treated])
    beta_c, _, _ = _ols_fit(X_c, y[control])

    X_all = _add_intercept(Z)
    mu1_hat = X_all @ beta_t
    mu0_hat = X_all @ beta_c

    n_eval = eval_Z.shape[0]
    eval_X = _add_intercept(eval_Z)
    mu1_eval = eval_X @ beta_t
    mu0_eval = eval_X @ beta_c

    if Z.ndim == 1:
        Z_2d = Z.reshape(-1, 1)
    else:
        Z_2d = Z
    eval_2d = eval_Z if eval_Z.ndim > 1 else eval_Z.reshape(-1, 1)

    n = len(y)
    d = Z_2d.shape[1]
    h_bw = 1.06 * np.std(Z_2d, axis=0) * n ** (-1.0 / (d + 4))
    h_bw = np.maximum(h_bw, 1e-10)

    cate = np.empty(n_eval)
    for i in range(n_eval):
        diff = (Z_2d - eval_2d[i]) / h_bw
        kern = np.exp(-0.5 * np.sum(diff**2, axis=1))

        # AIPW score
        aipw_1 = kern * (D * (y - mu1_hat) / ps + mu1_hat)
        aipw_0 = kern * ((1 - D) * (y - mu0_hat) / (1 - ps) + mu0_hat)

        sum_k = np.sum(kern)
        if sum_k < 1e-10:
            cate[i] = mu1_eval[i] - mu0_eval[i]
        else:
            cate[i] = np.sum(aipw_1) / sum_k - np.sum(aipw_0) / sum_k

    return cate


# ======================================================================
# Public API
# ======================================================================


@accepts_aliases(covariates="covs", treat="treatment")
def rd_extrapolate(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    treatment: Optional[str] = None,
    eval_points: Optional[np.ndarray] = None,
    n_eval: int = 20,
    method: str = "ols",
    h_local: Optional[float] = None,
    alpha: float = 0.05,
    profile_degree: int = 1,
) -> CausalResult:
    """
    Angrist-Rokkanen (2015) extrapolation of RD effects away from the cutoff.

    If Y(0), Y(1) are independent of X conditional on covariates Z, then
    treatment effects can be estimated at any value of the running variable,
    not just at the cutoff.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    x : str
        Running variable name.
    c : float, default 0
        RD cutoff value.
    covs : list of str, optional
        Covariate names for conditional independence. Required.
    treatment : str, optional
        Treatment variable for fuzzy RD. If None, sharp design assumed
        (D = 1{X >= c}).
    eval_points : np.ndarray, optional
        Running variable values at which to extrapolate the CATE.
        If None, ``n_eval`` equally spaced points spanning the data range.
    n_eval : int, default 20
        Number of evaluation points when ``eval_points`` is None.
    method : str, default 'ols'
        Estimation method: ``'ols'``, ``'ipw'``, or ``'doubly_robust'``.
    h_local : float, optional
        Bandwidth for local RD estimate at the cutoff (for comparison).
        If None, the MSE-optimal bandwidth from ``rdrobust`` is used.
    alpha : float, default 0.05
        Significance level.
    profile_degree : int, default 1
        Degree of the polynomial in the score that predicts the covariates
        at each evaluation point, ``E[Z | X = x]``.

    Returns
    -------
    CausalResult
        ``estimate`` is the average treatment effect across evaluation points.
        ``detail`` is a DataFrame with columns
        ``[x_value, cate, se, ci_lower, ci_upper]``.
        ``model_info`` contains conditional independence test results and
        the local RD estimate for comparison, and with ``method='ols'``
        ``effect_at_covariate_means``, the effect at the sample mean of the
        covariates.

    Notes
    -----
    With ``method='ols'`` the outcome is regressed on the covariates
    separately for treated and control units, and the effect at ``x`` is
    ``(b1 - b0)'(1, E[Z | X = x])``: it moves with ``x`` through the average
    covariates of the units found there. Standard errors are
    heteroskedasticity-robust and include the estimation of
    ``E[Z | X = x]``; they equal Stata ``suest`` followed by ``nlcom`` on the
    two arms and the covariate regressions, or the stacked sandwich in R.
    ``'ipw'`` and ``'doubly_robust'`` evaluate a kernel-smoothed (augmented)
    weighting estimator at the covariate profile ``E[Z | X = x]``, which is
    the effect for units with average covariates at ``x``, and bootstrap
    200 times.

    An ``AssumptionWarning`` is issued when one more power of the score is
    significant at 1% in the covariate regressions: raise
    ``profile_degree`` then.

    .. versionchanged:: 1.61.0
        The effects vary with the evaluation point. Before, every method
        evaluated the covariates at their sample mean, so ``detail['cate']``
        held one number repeated and the headline was the effect at the
        covariate means (now ``model_info['effect_at_covariate_means']``).
        Standard errors of ``'ols'`` were a 200-draw bootstrap.

    The key identifying assumption is *conditional independence*:
    ``Y(0), Y(1) ⊥ X | Z``.  A partial F-test is run on each side of the
    cutoff to check whether X retains predictive power for Y after
    conditioning on Z.  A rejection suggests the assumption may fail.

    References
    ----------
    Angrist, J.D. and Rokkanen, M. (2015). "Wanna Get Away? Regression
    Discontinuity Estimation of Exam School Effects Away from the Cutoff."
    *JASA*, 110(512), 1331-1344. [@angrist2015wanna]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 2000
    >>> Z = rng.normal(0, 1, n)
    >>> X = Z + rng.normal(0, 0.5, n)
    >>> D = (X >= 0).astype(int)
    >>> Y = 1.0 + 2.0 * Z + 3.0 * D + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({'y': Y, 'x': X, 'z': Z})
    >>> result = sp.rd_extrapolate(df, y='y', x='x', c=0, covs=['z'])
    >>> bool(abs(result.estimate - 3.0) < 1.0)
    True
    """
    if covs is None or len(covs) == 0:
        raise ValueError(
            "covs is required for Angrist-Rokkanen extrapolation. "
            "Conditional independence Y(d) ⊥ X | Z requires covariates Z."
        )
    if method not in ("ols", "ipw", "doubly_robust"):
        raise ValueError(
            f"method must be 'ols', 'ipw', or 'doubly_robust', got '{method}'"
        )
    if int(profile_degree) != profile_degree or profile_degree < 1:
        raise MethodIncompatibility(
            f"profile_degree must be a positive integer, got {profile_degree!r}.",
            recovery_hint="Use 1 (linear) or 2 (quadratic).",
        )
    profile_degree = int(profile_degree)

    df = data.dropna(subset=[y, x] + covs).copy()
    Y_arr = df[y].values.astype(float)
    X_arr = df[x].values.astype(float)
    Z_arr = df[covs].values.astype(float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)

    if treatment is not None:
        D_arr = df[treatment].values.astype(float)
    else:
        D_arr = (X_arr >= c).astype(float)

    n = len(Y_arr)

    # ------------------------------------------------------------------
    # Step 1: Local RD estimate at the cutoff for comparison
    # ------------------------------------------------------------------
    rd_kwargs = dict(data=df, y=y, x=x, c=c, alpha=alpha)
    if h_local is not None:
        rd_kwargs["h"] = h_local
    if treatment is not None:
        rd_kwargs["fuzzy"] = treatment

    local_rd = rdrobust(**rd_kwargs)
    local_est = local_rd.estimate
    local_se = local_rd.se
    local_ci = local_rd.ci

    # ------------------------------------------------------------------
    # Step 2: Conditional independence tests (partial F-test on each side)
    # ------------------------------------------------------------------
    treated = D_arr == 1
    control = D_arr == 0

    if control.sum() < 5 or treated.sum() < 5:
        raise ValueError(  # pragma: no cover
            "Insufficient observations on one side of the cutoff "
            f"(control={control.sum()}, treated={treated.sum()})."
        )

    f_control, p_control = _partial_f_test(
        Y_arr[control], Z_arr[control], X_arr[control]
    )
    f_treated, p_treated = _partial_f_test(
        Y_arr[treated], Z_arr[treated], X_arr[treated]
    )

    ci_test = {
        "control_side": {"f_stat": f_control, "p_value": p_control},
        "treated_side": {"f_stat": f_treated, "p_value": p_treated},
        "ci_holds": bool(p_control > alpha and p_treated > alpha),
    }

    # ------------------------------------------------------------------
    # Step 3: Evaluation points
    # ------------------------------------------------------------------
    if eval_points is None:
        x_min, x_max = np.min(X_arr), np.max(X_arr)
        eval_points = np.linspace(x_min, x_max, n_eval)
    else:
        eval_points = np.asarray(eval_points, dtype=float)

    n_ep = len(eval_points)
    curvature_p = _profile_curvature_p(Z_arr, X_arr, profile_degree)
    if curvature_p < 0.01:
        warnings.warn(
            "rd_extrapolate: the covariates are not a polynomial of degree "
            f"{profile_degree} in the score (p = {curvature_p:.2g} for the "
            "next power), so the effects away from the centre of the data "
            "are read at the wrong covariate values. Raise profile_degree.",
            AssumptionWarning,
            stacklevel=3,
        )

    # ------------------------------------------------------------------
    # Step 4: CATE at eval_points, with standard errors
    # ------------------------------------------------------------------
    from ..core._bootstrap import bootstrap_se

    at_means: Optional[Dict[str, float]] = None
    if method == "ols":
        values, V = _cate_ols(Y_arr, Z_arr, X_arr, D_arr, eval_points, profile_degree)
        cate_hat, V_ep = values[:-1], V[:-1, :-1]
        se_hat = np.sqrt(np.diag(V_ep))
        ate_se = float(np.sqrt(V_ep.mean()))
        at_means = {"estimate": float(values[-1]), "se": float(np.sqrt(V[-1, -1]))}
    else:
        eval_Z = _covariate_profile(Z_arr, X_arr, eval_points, profile_degree)
        estimator = _cate_ipw if method == "ipw" else _cate_dr
        cate_hat = estimator(Y_arr, Z_arr, D_arr, eval_Z)
        boot_cates = _bootstrap_cate(
            Y_arr,
            Z_arr,
            X_arr,
            D_arr,
            eval_points,
            profile_degree,
            method,
            n_boot=200,
            rng=np.random.default_rng(42),
        )
        valid_boot = ~np.isnan(boot_cates)
        se_hat = np.full(n_ep, np.nan)
        for i in range(n_ep):
            valid_i = boot_cates[i, valid_boot[i]]
            if len(valid_i) > 1:
                se_hat[i] = np.std(valid_i, ddof=1)
        # SE of the average: the spread, across draws, of the same average.
        # The points come from one sample and are close to perfectly
        # correlated, so their variances do not average down.
        valid = ~np.isnan(cate_hat)
        draw_ok = valid_boot[valid].any(axis=0) if valid.any() else np.zeros(0, bool)
        boot_ate = np.full(boot_cates.shape[1], np.nan)
        if valid.any():
            boot_ate[draw_ok] = np.nanmean(boot_cates[valid][:, draw_ok], axis=0)
        ate_se = bootstrap_se(boot_ate, label="rd.rd_extrapolate")

    z_crit = sp_stats.norm.ppf(1 - alpha / 2)
    ci_lower = cate_hat - z_crit * se_hat
    ci_upper = cate_hat + z_crit * se_hat

    # ------------------------------------------------------------------
    # Assemble results
    # ------------------------------------------------------------------
    detail = pd.DataFrame(
        {
            "x_value": eval_points,
            "cate": cate_hat,
            "se": se_hat,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }
    )

    # Average treatment effect across evaluation points
    ate = float(np.nanmean(cate_hat))
    ate_pv = float(2 * sp_stats.norm.sf(abs(ate) / max(ate_se, 1e-20)))
    ate_ci = (ate - z_crit * ate_se, ate + z_crit * ate_se)

    model_info = {
        "method": method,
        "cutoff": c,
        "n_control": int(control.sum()),
        "n_treated": int(treated.sum()),
        "covariates": covs,
        "profile_degree": profile_degree,
        "profile_curvature_pvalue": curvature_p,
        "effect_at_covariate_means": at_means,
        "se_method": "sandwich" if method == "ols" else "bootstrap",
        "conditional_independence_test": ci_test,
        "local_rd_estimate": {
            "estimate": local_est,
            "se": local_se,
            "ci": local_ci,
        },
        "n_eval_points": n_ep,
    }

    return CausalResult(
        method="RD Extrapolation (Angrist-Rokkanen 2015)",
        estimand="ATE (extrapolated)",
        estimate=ate,
        se=ate_se,
        pvalue=ate_pv,
        ci=ate_ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="rd_extrapolate",
    )


def rd_multi_extrapolate(
    data: pd.DataFrame,
    y: str,
    x: str,
    cutoffs: Optional[List[float]] = None,
    eval_points: Optional[np.ndarray] = None,
    method: Optional[str] = None,
    alpha: float = 0.05,
    cutoff_var: Optional[str] = None,
    h: Optional[float] = None,
    kernel: str = "triangular",
) -> CausalResult:
    """
    RD effects away from the cutoff in a multi-cutoff design.

    With ``cutoff_var=``, the estimator of Cattaneo, Keele, Titiunik and
    Vazquez-Bare (2021). Some units face the cutoff ``l``, others a higher
    cutoff ``h``. Between the two, the units of ``l`` are treated and those
    of ``h`` are not; if the control regression functions of the two groups
    differ by a constant, the effect for the units of ``l`` at
    ``l < x <= h`` is ::

        tau_l(x) = mu_1l(x) - mu_0h(x) - [mu_0l(l) - mu_0h(l)].

    Each term is a local linear fit (``sp.lprobust``) on the units of one
    cutoff and one treatment status, with its own MSE-optimal bandwidth.

    Without ``cutoff_var=``, all units cross every cutoff and that
    comparison does not exist. The function then estimates a local effect
    at each cutoff with ``sp.rdrobust``, fits a low-order polynomial in the
    cutoff value to those estimates and reads it off at ``eval_points``.
    This meta-regression is not the estimator of the paper.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    x : str
        Running variable name.
    cutoffs : list of float, optional
        Cutoff values. With ``cutoff_var=`` the pair ``[l, h]``, which may
        be left out when the column holds exactly two values; otherwise at
        least two cutoffs, required.
    eval_points : np.ndarray, optional
        Running variable values at which to estimate the effect. With
        ``cutoff_var=`` they must lie in ``[l, h]`` and default to 10
        equally spaced points strictly between the two; otherwise the
        default is 30 equally spaced points over the data range.
    method : str, optional
        ``'constant_bias'`` (the default, and the only choice, with
        ``cutoff_var=``), or the meta-regression on the cutoff:

        - ``'linear'`` (default without ``cutoff_var=``): tau(x) = a + b*x
        - ``'polynomial'``: polynomial of degree min(len(cutoffs)-1, 3)
        - ``'weighted'``: linear, weighted by the inverse variances
    alpha : float, default 0.05
        Significance level.
    cutoff_var : str, optional
        Column with the cutoff that each unit faces.
    h : float, optional
        One bandwidth for all local fits of ``'constant_bias'``. Default:
        MSE-optimal for each fit.
    kernel : str, default 'triangular'
        Kernel of the ``'constant_bias'`` fits.

    Returns
    -------
    CausalResult
        ``estimate`` is the average effect over ``eval_points``.
        ``detail`` is a DataFrame with columns
        ``[x_value, cate_extrapolated, se, ci_lower, ci_upper]``. With
        ``'constant_bias'`` these are bias-corrected estimates with robust
        standard errors, as in ``sp.rdrobust``; further columns give the
        conventional estimate and standard error (the point estimate the
        paper reports), the naive difference ``mu_1l(x) - mu_0h(x)``,
        bandwidths and effective sample sizes. ``model_info`` holds
        ``bias`` (the difference of the two control groups at ``l``) and
        ``parallel_test``, an F test that the control curves below ``l``
        are parallel (quadratic in the score). For the meta-regression it
        holds the cutoff-specific estimates and a heterogeneity test.

    Notes
    -----
    ``parallel_test`` rejecting is evidence against the constant bias; not
    rejecting is no proof of it, and the units below ``l`` say nothing
    about the region between the cutoffs, where the assumption is used.

    .. versionchanged:: 1.61.0
        ``cutoff_var=`` and ``method='constant_bias'`` are new. The function
        used to offer the meta-regression only.

    References
    ----------
    Cattaneo, M.D., Keele, L., Titiunik, R. and Vazquez-Bare, G. (2021).
    "Extrapolating Treatment Effects in Multi-Cutoff Regression Discontinuity
    Designs." *Journal of the American Statistical Association*, 116(536),
    1941-1952. doi:10.1080/01621459.2020.1751646
    [@cattaneo2021extrapolating]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 3000
    >>> X = rng.uniform(-2, 4, n)
    >>> tau_true = 2.0 + 0.5 * X
    >>> D = ((X >= 1) | (X >= 3)).astype(int)
    >>> Y = 0.5 * X + tau_true * D + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({'y': Y, 'x': X})
    >>> result = sp.rd_multi_extrapolate(df, y='y', x='x', cutoffs=[1.0, 3.0])
    >>> bool(result.estimate > 0)
    True

    Two populations with their own cutoff, control curves 0.5 apart and an
    effect of 1 everywhere:

    >>> C = rng.choice([-0.5, 0.5], n)
    >>> X = rng.uniform(-1, 1, n)
    >>> Y = X + 0.5 * (C > 0) + (X >= C) + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame({'y': Y, 'x': X, 'c': C})
    >>> res = sp.rd_multi_extrapolate(df, y='y', x='x', cutoff_var='c',
    ...                               eval_points=[0.0, 0.25])
    >>> bool(abs(res.estimate - 1.0) < 3 * res.se)
    True
    """
    if method is None:
        method = "linear" if cutoff_var is None else "constant_bias"
    if (method == "constant_bias") != (cutoff_var is not None):
        raise MethodIncompatibility(
            "rd_multi_extrapolate: method='constant_bias' compares units that "
            "face different cutoffs and needs cutoff_var=; the meta-regression "
            "methods do not use it.",
            recovery_hint="Pass cutoff_var=<column with each unit's cutoff> and "
            "leave method out, or drop cutoff_var=. For the effect at each "
            "cutoff use sp.rdmc(cutoff_var=...).",
            alternative_functions=["sp.rdmc"],
        )
    if cutoff_var is not None:
        return _multi_constant_bias(
            data, y, x, cutoff_var, cutoffs, eval_points, h, kernel, alpha
        )
    if h is not None or kernel != "triangular":
        raise MethodIncompatibility(
            "rd_multi_extrapolate: h= and kernel= belong to " "method='constant_bias'.",
            recovery_hint="Drop them, or pass cutoff_var=.",
        )
    if cutoffs is None or len(cutoffs) < 2:
        raise ValueError(
            "At least 2 cutoffs are required for multi-cutoff extrapolation."
        )
    if method not in ("linear", "polynomial", "weighted"):
        raise ValueError(
            f"method must be 'linear', 'polynomial', or 'weighted', got '{method}'"
        )

    cutoffs = sorted(cutoffs)
    df = data.dropna(subset=[y, x]).copy()

    # ------------------------------------------------------------------
    # Step 1: Estimate local RD at each cutoff
    # ------------------------------------------------------------------
    cutoff_estimates = []
    for ci in cutoffs:
        try:
            res_i = rdrobust(df, y=y, x=x, c=ci, alpha=alpha, manipulation_test=False)
            cutoff_estimates.append(
                {
                    "cutoff": ci,
                    "estimate": res_i.estimate,
                    "se": res_i.se,
                    "ci_lower": res_i.ci[0],
                    "ci_upper": res_i.ci[1],
                    "n_obs": res_i.n_obs,
                }
            )
        except (ValueError, np.linalg.LinAlgError):  # pragma: no cover
            # Skip cutoffs with insufficient data
            continue  # pragma: no cover

    if len(cutoff_estimates) < 2:
        raise ValueError(  # pragma: no cover
            "Could not estimate local RD at enough cutoffs. "
            f"Successfully estimated at {len(cutoff_estimates)}/{len(cutoffs)} cutoffs."
        )

    c_vals = np.array([e["cutoff"] for e in cutoff_estimates])
    tau_vals = np.array([e["estimate"] for e in cutoff_estimates])
    se_vals = np.array([e["se"] for e in cutoff_estimates])

    # ------------------------------------------------------------------
    # Step 2: Fit tau(x) through the (cutoff, tau_hat) pairs
    # ------------------------------------------------------------------
    if eval_points is None:
        x_min, x_max = df[x].min(), df[x].max()
        eval_points = np.linspace(x_min, x_max, 30)
    else:
        eval_points = np.asarray(eval_points, dtype=float)

    n_ep = len(eval_points)
    k = len(cutoff_estimates)

    if method == "linear":
        degree = 1
    elif method == "polynomial":
        degree = min(k - 1, 3)
    else:  # weighted
        degree = 1

    # Weights for WLS
    if method == "weighted":
        weights = 1.0 / (se_vals**2)
    else:
        weights = np.ones(k)

    # Construct Vandermonde matrix
    V = np.vander(c_vals, N=degree + 1, increasing=True)
    W = np.diag(weights)

    # WLS: (V'WV)^{-1} V'W tau
    VtW = V.T @ W
    try:
        A = VtW @ V
        A_inv = np.linalg.inv(A)
        beta_fit = A_inv @ (VtW @ tau_vals)
    except np.linalg.LinAlgError:  # pragma: no cover
        # Fallback: simple OLS
        beta_fit = _lstsq(V, tau_vals, rcond=None)[0]
        A_inv = np.eye(degree + 1)

    # Residual variance for SE calculation
    tau_fitted = V @ beta_fit
    residuals = tau_vals - tau_fitted
    if k > degree + 1:
        sigma2 = np.sum(weights * residuals**2) / (k - degree - 1)
    else:
        # Just-identified: use average SE^2 from local estimates
        sigma2 = np.mean(se_vals**2)

    vcov_beta = sigma2 * A_inv

    # Predict at evaluation points
    V_eval = np.vander(eval_points, N=degree + 1, increasing=True)
    tau_pred = V_eval @ beta_fit

    # SE via delta method: Var(tau(x)) = v(x)' Vcov v(x)
    se_pred = np.empty(n_ep)
    for i in range(n_ep):
        v_i = V_eval[i]
        se_pred[i] = np.sqrt(max(v_i @ vcov_beta @ v_i, 0))

    z_crit = sp_stats.norm.ppf(1 - alpha / 2)
    ci_lower = tau_pred - z_crit * se_pred
    ci_upper = tau_pred + z_crit * se_pred

    # ------------------------------------------------------------------
    # Step 3: Heterogeneity test (Wald test: are all tau_j equal?)
    # ------------------------------------------------------------------
    if k >= 2:
        # Inverse-variance weighted mean (GLS-optimal for Wald test)
        iv_weights = 1.0 / (se_vals**2)
        tau_wbar = np.sum(iv_weights * tau_vals) / iv_weights.sum()
        # Wald statistic: sum of (tau_j - tau_wbar)^2 / se_j^2
        wald_stat = np.sum(iv_weights * (tau_vals - tau_wbar) ** 2)
        wald_df = k - 1
        wald_pval = sp_stats.chi2.sf(wald_stat, wald_df)
        heterogeneity_test = {
            "wald_statistic": float(wald_stat),
            "df": wald_df,
            "p_value": float(wald_pval),
            "heterogeneous": bool(wald_pval < alpha),
        }
    else:
        heterogeneity_test = None

    # ------------------------------------------------------------------
    # Assemble results
    # ------------------------------------------------------------------
    detail = pd.DataFrame(
        {
            "x_value": eval_points,
            "cate_extrapolated": tau_pred,
            "se": se_pred,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }
    )

    ate = float(np.mean(tau_pred))
    # The average is the linear combination mean(V_eval) @ beta, so its
    # variance is that row's quadratic form in vcov(beta). (The predictions
    # share one coefficient vector; averaging their variances as if they
    # were independent made the SE shrink with the number of grid points.)
    v_bar = V_eval.mean(axis=0)
    ate_se = float(np.sqrt(max(v_bar @ vcov_beta @ v_bar, 0.0)))
    ate_pv = float(2 * sp_stats.norm.sf(abs(ate) / max(ate_se, 1e-20)))
    ate_ci = (ate - z_crit * ate_se, ate + z_crit * ate_se)

    cutoff_detail = pd.DataFrame(cutoff_estimates)

    model_info = {
        "method": method,
        "degree": degree,
        "coefficients": beta_fit.tolist(),
        "cutoff_estimates": cutoff_detail,
        "heterogeneity_test": heterogeneity_test,
        "n_cutoffs": k,
        "n_eval_points": n_ep,
    }

    return CausalResult(
        method="Multi-Cutoff RD Extrapolation (polynomial in the cutoff)",
        estimand="ATE (multi-cutoff extrapolated)",
        estimate=ate,
        se=ate_se,
        pvalue=ate_pv,
        ci=ate_ci,
        alpha=alpha,
        n_obs=len(df),
        detail=detail,
        model_info=model_info,
        _citation_key="rdrobust",
    )


def _multi_constant_bias(
    data: pd.DataFrame,
    y: str,
    x: str,
    cutoff_var: str,
    cutoffs: Optional[List[float]],
    eval_points: Optional[np.ndarray],
    h: Optional[float],
    kernel: str,
    alpha: float,
) -> CausalResult:
    """``rd_multi_extrapolate(cutoff_var=...)``."""
    df = data[[y, x, cutoff_var]].dropna()
    group = df[cutoff_var].to_numpy(dtype=float)
    low, high = pick_cutoffs(group, cutoffs, cutoff_var)
    points = (
        np.linspace(low, high, 12)[1:-1]
        if eval_points is None
        else np.atleast_1d(np.asarray(eval_points, dtype=float))
    )
    fit = constant_bias_fit(
        df[y].to_numpy(dtype=float),
        df[x].to_numpy(dtype=float),
        group,
        low,
        high,
        points,
        h,
        kernel,
        alpha,
    )
    if fit["parallel_test"]["p_value"] < alpha:
        warnings.warn(
            "rd_multi_extrapolate: below the low cutoff the two control "
            "curves are not parallel (p = "
            f"{fit['parallel_test']['p_value']:.2g}), which speaks against the "
            "constant bias on which the extrapolation rests.",
            AssumptionWarning,
            stacklevel=3,
        )
    estimate = float(fit["rb"]["tau"].mean())
    se = float(np.sqrt(fit["rb"]["cov"].mean()))
    z = float(sp_stats.norm.ppf(1 - alpha / 2))
    return CausalResult(
        method="Multi-Cutoff RD Extrapolation (constant bias)",
        estimand=f"Effect for units of cutoff {low:g}, averaged over eval_points",
        estimate=estimate,
        se=se,
        pvalue=float(2 * sp_stats.norm.sf(abs(estimate / se))),
        ci=(estimate - z * se, estimate + z * se),
        alpha=alpha,
        n_obs=int(sum(fit["n_units"].values())),
        detail=fit["detail"],
        model_info={
            "method": "constant_bias",
            "cutoffs": (low, high),
            "n_units": fit["n_units"],
            "n_eval_points": len(points),
            "kernel": kernel,
            "conventional": {
                "estimate": float(fit["us"]["tau"].mean()),
                "se": float(np.sqrt(fit["us"]["cov"].mean())),
            },
            "bias": fit["bias"],
            "parallel_test": fit["parallel_test"],
        },
        _citation_key="rd_multi_extrapolate",
    )


@accepts_aliases(covariates="covs")
def rd_external_validity(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    target_x_range: Optional[tuple] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Diagnostic assessment of RD external validity.

    Compares covariate distributions between the cutoff neighborhood and a
    target population, runs the conditional independence test, and provides
    a recommendation on whether extrapolation is credible.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    x : str
        Running variable name.
    c : float, default 0
        RD cutoff value.
    covs : list of str, optional
        Covariate names for overlap and CI testing.
    target_x_range : tuple of (float, float), optional
        Running variable range ``(x_low, x_high)`` defining the target
        population. Defaults to the full data range.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    dict
        Keys:

        - ``'local_estimate'``: local RD effect at the cutoff (CausalResult).
        - ``'ci_test'``: conditional independence test results (dict or None).
        - ``'overlap'``: covariate overlap statistics (dict or None).
        - ``'extrapolated_estimate'``: extrapolated ATE for the target
          population if CI test passes (CausalResult or None).
        - ``'recommendation'``: human-readable guidance string.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 2000
    >>> Z = rng.normal(0, 1, n)
    >>> X = Z + rng.normal(0, 0.5, n)
    >>> D = (X >= 0).astype(int)
    >>> Y = 1.0 + 2.0 * Z + 3.0 * D + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({'y': Y, 'x': X, 'z': Z})
    >>> diag = sp.rd_external_validity(df, y='y', x='x', c=0, covs=['z'])
    >>> bool('recommendation' in diag)
    True
    """
    df = data.dropna(subset=[y, x]).copy()
    X_arr = df[x].values.astype(float)

    if target_x_range is None:
        target_x_range = (float(np.min(X_arr)), float(np.max(X_arr)))

    # ------------------------------------------------------------------
    # 1. Local RD estimate
    # ------------------------------------------------------------------
    local_rd = rdrobust(df, y=y, x=x, c=c, alpha=alpha)

    # ------------------------------------------------------------------
    # 2. Conditional independence test (if covariates provided)
    # ------------------------------------------------------------------
    ci_test = None
    if covs is not None and len(covs) > 0:
        df_clean = df.dropna(subset=covs)
        Y_arr = df_clean[y].values.astype(float)
        X_arr_c = df_clean[x].values.astype(float)
        Z_arr = df_clean[covs].values.astype(float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        D_arr = (X_arr_c >= c).astype(float)

        treated = D_arr == 1
        control = D_arr == 0

        if control.sum() >= 5 and treated.sum() >= 5:
            f_c, p_c = _partial_f_test(Y_arr[control], Z_arr[control], X_arr_c[control])
            f_t, p_t = _partial_f_test(Y_arr[treated], Z_arr[treated], X_arr_c[treated])
            ci_test = {
                "control_side": {"f_stat": f_c, "p_value": p_c},
                "treated_side": {"f_stat": f_t, "p_value": p_t},
                "ci_holds": bool(p_c > alpha and p_t > alpha),
            }

    # ------------------------------------------------------------------
    # 3. Covariate overlap diagnostics
    # ------------------------------------------------------------------
    overlap = None
    if covs is not None and len(covs) > 0:
        df_clean = df.dropna(subset=covs)
        X_arr_c = df_clean[x].values.astype(float)
        Z_arr = df_clean[covs].values.astype(float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)

        # Get bandwidth from local RD for cutoff neighborhood definition
        # (``bandwidth_h`` is the key sp.rdrobust writes. This block used to
        # look for ``h_left`` / ``bandwidth``, found neither, and fell back
        # to 0.2 standard deviations of the score while reporting the
        # result as the bandwidth used.)
        h_bw = local_rd.model_info["bandwidth_h"]
        if isinstance(h_bw, (tuple, list)):
            h_bw = max(h_bw)
        h_bw = float(h_bw)

        # Cutoff neighborhood
        near_cutoff = np.abs(X_arr_c - c) <= h_bw
        # Target population
        in_target = (X_arr_c >= target_x_range[0]) & (X_arr_c <= target_x_range[1])

        overlap_stats = {}
        if near_cutoff.sum() >= 5 and in_target.sum() >= 5:
            Z_local = Z_arr[near_cutoff]
            Z_target = Z_arr[in_target]

            for j, cov_name in enumerate(covs):
                z_loc = Z_local[:, j]
                z_tgt = Z_target[:, j]

                # Standardized mean difference
                pooled_sd = np.sqrt((np.var(z_loc, ddof=1) + np.var(z_tgt, ddof=1)) / 2)
                if pooled_sd < 1e-10:
                    smd = 0.0
                else:
                    smd = (np.mean(z_loc) - np.mean(z_tgt)) / pooled_sd

                # KS test for distributional overlap
                ks_stat, ks_pval = sp_stats.ks_2samp(z_loc, z_tgt)

                # Overlap coefficient: proportion of target support
                # covered by local distribution (via histogram overlap)
                bins = np.linspace(
                    min(z_loc.min(), z_tgt.min()),
                    max(z_loc.max(), z_tgt.max()),
                    50,
                )
                h_loc, _ = np.histogram(z_loc, bins=bins, density=True)
                h_tgt, _ = np.histogram(z_tgt, bins=bins, density=True)
                bin_w = bins[1] - bins[0]
                overlap_coeff = float(np.sum(np.minimum(h_loc, h_tgt)) * bin_w)

                overlap_stats[cov_name] = {
                    "std_mean_diff": float(smd),
                    "ks_statistic": float(ks_stat),
                    "ks_pvalue": float(ks_pval),
                    "overlap_coefficient": overlap_coeff,
                    "local_mean": float(np.mean(z_loc)),
                    "target_mean": float(np.mean(z_tgt)),
                }

            overlap = {
                "n_local": int(near_cutoff.sum()),
                "n_target": int(in_target.sum()),
                "bandwidth_used": float(h_bw),
                "covariate_diagnostics": overlap_stats,
            }

    # ------------------------------------------------------------------
    # 4. Extrapolated estimate (if CI test passes)
    # ------------------------------------------------------------------
    extrapolated = None
    if ci_test is not None and ci_test["ci_holds"] and covs is not None:
        target_eval = np.linspace(target_x_range[0], target_x_range[1], 20)
        try:
            extrapolated = rd_extrapolate(
                data=data,
                y=y,
                x=x,
                c=c,
                covs=covs,
                eval_points=target_eval,
                method="ols",
                alpha=alpha,
            )
        except (ValueError, np.linalg.LinAlgError):  # pragma: no cover
            extrapolated = None

    # ------------------------------------------------------------------
    # 5. Recommendation
    # ------------------------------------------------------------------
    recommendation = _build_recommendation(ci_test, overlap, alpha)

    return {
        "local_estimate": local_rd,
        "ci_test": ci_test,
        "overlap": overlap,
        "extrapolated_estimate": extrapolated,
        "recommendation": recommendation,
    }


def _build_recommendation(
    ci_test: Optional[Dict[str, Any]],
    overlap: Optional[Dict[str, Any]],
    alpha: float,
) -> str:
    """Build a human-readable recommendation string."""
    lines = []

    if ci_test is None:
        lines.append(
            "No covariates provided: conditional independence cannot be tested. "
            "Extrapolation is not recommended without covariates."
        )
        return " ".join(lines)

    ci_pass = ci_test["ci_holds"]
    if ci_pass:
        lines.append(
            "Conditional independence test PASSED on both sides of the cutoff "
            f"(alpha={alpha}). The running variable does not appear to have "
            "additional predictive power for the outcome beyond the covariates."
        )
    else:
        failed_sides = []
        if ci_test["control_side"]["p_value"] <= alpha:
            failed_sides.append(
                f"control (F={ci_test['control_side']['f_stat']:.2f}, "
                f"p={ci_test['control_side']['p_value']:.4f})"
            )
        if ci_test["treated_side"]["p_value"] <= alpha:
            failed_sides.append(
                f"treated (F={ci_test['treated_side']['f_stat']:.2f}, "
                f"p={ci_test['treated_side']['p_value']:.4f})"
            )
        lines.append(
            "Conditional independence test FAILED on: " + ", ".join(failed_sides) + ". "
            "The running variable retains predictive power for the outcome "
            "after conditioning on covariates. Extrapolation may not be valid."
        )

    if overlap is not None:
        cov_diag = overlap.get("covariate_diagnostics", {})
        poor_overlap = []
        for cname, cstats in cov_diag.items():
            if abs(cstats["std_mean_diff"]) > 0.25:
                poor_overlap.append(f"{cname} (SMD={cstats['std_mean_diff']:.3f})")
        if poor_overlap:
            lines.append(
                "Covariate balance concern: large standardized mean differences "
                "between cutoff neighborhood and target for: "
                + ", ".join(poor_overlap)
                + "."
            )
        else:
            lines.append(
                "Covariate distributions are reasonably similar between the "
                "cutoff neighborhood and target population."
            )

    if ci_pass and (
        overlap is None
        or not any(
            abs(s["std_mean_diff"]) > 0.25
            for s in (overlap or {}).get("covariate_diagnostics", {}).values()
        )
    ):
        lines.append(
            "RECOMMENDATION: Extrapolation appears credible. The Angrist-Rokkanen "
            "conditional independence assumption is supported by the data."
        )
    else:
        lines.append(
            "RECOMMENDATION: Exercise caution with extrapolation. Consider "
            "additional covariates or sensitivity analyses before relying on "
            "treatment effect estimates away from the cutoff."
        )

    return " ".join(lines)


# ======================================================================
# Plot helper
# ======================================================================


def _extrapolation_plot(
    result: CausalResult,
    local_estimate: Optional[float] = None,
    cutoffs: Optional[List[float]] = None,
    ax: Any = None,
    figsize: Tuple[int, int] = (10, 7),
    title: Optional[str] = None,
    xlabel: str = "Running Variable (X)",
    ylabel: str = "Treatment Effect",
    show_ci: bool = True,
    ci_alpha: float = 0.15,
    **kwargs: Any,
) -> Any:
    """
    Plot extrapolated CATE(x) curve with confidence bands.

    Parameters
    ----------
    result : CausalResult
        Output from ``rd_extrapolate`` or ``rd_multi_extrapolate``.
    local_estimate : float, optional
        Local RD estimate at the cutoff (shown as reference line).
        Automatically extracted from model_info if available.
    cutoffs : list of float, optional
        Cutoff values to mark with diamond markers.
        Automatically extracted from model_info if available.
    ax : matplotlib Axes, optional
        Axes to plot on. Created if None.
    figsize : tuple, default (10, 7)
        Figure size.
    title : str, optional
        Plot title.
    xlabel, ylabel : str
        Axis labels.
    show_ci : bool, default True
        Show confidence band.
    ci_alpha : float, default 0.15
        Transparency for CI shading.
    **kwargs
        Passed to ``ax.plot``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        raise ImportError("matplotlib is required for plotting.")  # pragma: no cover

    if result.detail is None:
        raise ValueError("Result has no detail DataFrame to plot.")  # pragma: no cover

    detail = result.detail

    # Determine column names (rd_extrapolate vs rd_multi_extrapolate)
    if "cate" in detail.columns:
        cate_col = "cate"
    elif "cate_extrapolated" in detail.columns:
        cate_col = "cate_extrapolated"
    else:
        raise ValueError(
            "Cannot find CATE column in detail DataFrame."
        )  # pragma: no cover

    x_vals = detail["x_value"].values
    cate_vals = detail[cate_col].values

    # Auto-extract from model_info
    mi = result.model_info or {}
    if local_estimate is None:
        local_info = mi.get("local_rd_estimate")
        if local_info is not None:
            local_estimate = local_info.get("estimate")

    if cutoffs is None:
        # From single-cutoff extrapolation
        if "cutoff" in mi:
            cutoffs = [mi["cutoff"]]
        # From multi-cutoff
        ce = mi.get("cutoff_estimates")
        if ce is not None and hasattr(ce, "cutoff"):
            cutoffs = ce["cutoff"].tolist()

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Main CATE curve
    line_kw = dict(color="#2166ac", linewidth=2, label="Extrapolated CATE(x)")
    line_kw.update(kwargs)
    ax.plot(x_vals, cate_vals, **line_kw)

    # Confidence band
    if show_ci and "ci_lower" in detail.columns and "ci_upper" in detail.columns:
        ax.fill_between(
            x_vals,
            detail["ci_lower"].values,
            detail["ci_upper"].values,
            alpha=ci_alpha,
            color="#2166ac",
            label=f"{(1 - result.alpha) * 100:g}% CI",
        )

    # Shade interpolation vs extrapolation regions
    if cutoffs is not None and len(cutoffs) >= 2:
        c_min, c_max = min(cutoffs), max(cutoffs)
        # Interpolation region (between cutoffs)
        interp_mask = (x_vals >= c_min) & (x_vals <= c_max)
        if interp_mask.any():
            ax.axvspan(
                x_vals[interp_mask].min(),
                x_vals[interp_mask].max(),
                alpha=0.05,
                color="green",
                label="Interpolation region",
            )
        # Extrapolation regions
        extrap_left = x_vals < c_min
        extrap_right = x_vals > c_max
        if extrap_left.any():
            ax.axvspan(
                x_vals[extrap_left].min(),
                c_min,
                alpha=0.05,
                color="red",
                label="Extrapolation region",
            )
        if extrap_right.any():
            ax.axvspan(
                c_max,
                x_vals[extrap_right].max(),
                alpha=0.05,
                color="red",
            )

    # Mark cutoffs with diamonds
    if cutoffs is not None:
        for i, ci in enumerate(cutoffs):
            # Find nearest eval point or interpolate
            idx_near = np.argmin(np.abs(x_vals - ci))
            tau_at_c = cate_vals[idx_near]
            label = "Cutoff RD estimate" if i == 0 else None
            ax.plot(
                ci,
                tau_at_c,
                marker="D",
                markersize=10,
                color="#b2182b",
                zorder=5,
                label=label,
            )

    # Local estimate reference line
    if local_estimate is not None:
        ax.axhline(
            local_estimate,
            linestyle="--",
            color="#b2182b",
            alpha=0.6,
            linewidth=1.2,
            label=f"Local RD = {local_estimate:.3f}",
        )

    # Zero reference
    ax.axhline(0, linestyle=":", color="grey", alpha=0.5, linewidth=0.8)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or "RD Treatment Effect Extrapolation")
    ax.legend(frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax
