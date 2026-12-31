"""
Random-effects Poisson with gamma heterogeneity (Stata ``xtpoisson, re``).

Model: ``y_it | nu_i ~ Poisson(nu_i mu_it)``, ``mu_it = exp(x_it' beta)``
(times exposure), ``nu_i ~ Gamma(1/alpha, 1/alpha)`` with mean one and
variance ``alpha``.  Integrating ``nu_i`` out gives the closed-form panel
likelihood printed in Stata's [XT] ``xtpoisson`` Methods and formulas;
with ``r = 1/alpha``, ``Y_i = sum_t y_it`` and ``M_i = sum_t mu_it``,

    log L_i = sum_t [y_it log mu_it - log y_it!] + r log r - log Gamma(r)
              + log Gamma(Y_i + r) - (Y_i + r) log(M_i + r).

The parameters are ``beta`` and ``ln alpha`` (Stata ``/lnalpha``); the
standard errors are the inverse observed information (``vce(oim)``),
formed by central differences of the analytic score.  The likelihood-
ratio test of ``alpha = 0`` against the pooled Poisson model is referred
to the 50:50 mixture ``chibar2(01)``, as Stata reports it.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._deferred import stats
from .._input_validation import offset_rule
from ..core._collinear import drop_collinear, scaled_qr
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..regression._nb_loglik import lgamma_ratio_excess, nb2_size_derivatives

__all__ = ["xtpoisson"]


def _loglik_parts(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    off: np.ndarray,
    g: np.ndarray,
    Y: np.ndarray,
    const: float,
) -> tuple:
    k = X.shape[1]
    eta = X @ theta[:k] + off
    mu = np.exp(eta)
    r = float(np.exp(-theta[k]))
    M = np.bincount(g, weights=mu, minlength=Y.size)
    ll = (
        float(y @ eta)
        + const
        + float(
            np.sum(
                # r log r - lgamma(r) + lgamma(Y + r) - (Y + r) log(M + r)
                lgamma_ratio_excess(Y, r)
                - (Y + r) * np.log1p(M / r)
            )
        )
    )
    return ll, mu, r, M


def _score(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    off: np.ndarray,
    g: np.ndarray,
    Y: np.ndarray,
    const: float,
) -> np.ndarray:
    _, mu, r, M = _loglik_parts(theta, X, y, off, g, Y, const)
    ratio = ((Y + r) / (M + r))[g]
    gb = X.T @ (y - ratio * mu)
    dr, _ = nb2_size_derivatives(Y, M, np.asarray(r))
    # d/d ln(alpha) = -r d/dr
    return np.append(gb, -r * float(np.sum(dr)))


@offset_rule("xtpoisson", drop=False)
def xtpoisson(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    id: str,
    offset: Optional[str] = None,
    exposure: Optional[str] = None,
    irr: bool = False,
    alpha: float = 0.05,
    maxiter: int = 1000,
    tol: float = 1e-10,
) -> Any:
    """Random-effects Poisson regression with gamma heterogeneity.

    Stata ``xtpoisson y x, re`` (the default ``re`` distribution).  For
    the conditional fixed-effects Poisson (``xtpoisson, fe``) use
    ``sp.fepois("y ~ x | id", data, vcov="iid", ssc=sp.ssc("xtpoisson"))``
    (``vcov={"CRV1": "id"}`` for ``xtpoisson, fe vce(robust)``). The
    ``ssc=`` is needed: ``xtpoisson, fe`` applies no finite-sample factor,
    while ``sp.fepois``'s default (fixest's) counts the absorbed panel
    effects in ``(N - 1)/(N - K)`` and gives larger standard errors (18%
    larger in MUS 2e section 22.8). For normal random effects
    (``xtpoisson, re normal``) use ``sp.mepoisson(..., nAGQ=12)``.

    Parameters
    ----------
    data : DataFrame
        Long panel data.
    y : str
        Count outcome (non-negative).
    x : list of str
        Regressors; a constant is added. One that depends on the constant
        and the regressors before it is omitted with a note, as in Stata,
        and listed in ``model_info['omitted']``.
    id : str
        Panel identifier.
    offset, exposure : str, optional
        Offset column, or exposure column entering as ``log(exposure)``.
    irr : bool, default False
        Report incidence-rate ratios ``exp(b)`` (delta-method SEs).
    alpha : float, default 0.05
        Significance level of the confidence intervals.
    maxiter, tol : optimiser controls.

    Returns
    -------
    EconometricResults
        ``params`` holds the coefficients and ``lnalpha``;
        ``model_info["re_alpha"]`` / ``["re_alpha_se"]`` the variance of the
        gamma heterogeneity and its standard error, and
        ``diagnostics["lr_test_alpha"]`` the test of ``alpha = 0``.

    Notes
    -----
    The panel-level likelihood is closed form, so the estimates are exact
    maximum likelihood (no quadrature).  Panels of any length are used;
    all-zero panels contribute to the estimates, as in Stata.

    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> ids = np.repeat(np.arange(200), 5)
    >>> x = rng.normal(size=1000)
    >>> nu = rng.gamma(2.0, 0.5, 200)[ids]  # mean 1, variance 0.5
    >>> cnt = rng.poisson(nu * np.exp(0.3 + 0.5 * x))
    >>> df = pd.DataFrame({"y": cnt, "x": x, "id": ids})
    >>> res = sp.xtpoisson(df, "y", ["x"], "id")
    >>> round(float(res.params["x"]), 1)
    0.5
    >>> bool(0.2 < res.model_info["re_alpha"] < 1.0)
    True
    """
    from ..core.results import EconometricResults
    from ..regression._ratio_results import RatioResults

    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility("sp.xtpoisson: data must be a pandas DataFrame.")
    x_list: List[str] = [x] if isinstance(x, str) else list(x)
    if offset is not None and exposure is not None:
        raise MethodIncompatibility(
            "sp.xtpoisson: pass offset= or exposure=, not both.",
            recovery_hint="Use offset=log(exposure) or exposure= alone.",
        )
    cols = [y] + x_list + [id] + [c for c in (offset, exposure) if c is not None]
    missing = [c for c in dict.fromkeys(cols) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(f"sp.xtpoisson: missing column(s) {missing}")
    df = data[list(dict.fromkeys(cols))].dropna()
    if len(df) == 0:
        raise DataInsufficient("sp.xtpoisson: no complete rows.")
    yv = df[y].to_numpy(dtype=float)
    if np.any(yv < 0) or not np.allclose(yv, np.round(yv)):
        raise MethodIncompatibility(
            f"sp.xtpoisson: the outcome {y!r} must be non-negative integer counts."
        )
    X = np.column_stack([df[x_list].to_numpy(dtype=float), np.ones(len(df))])
    X, terms, omitted, _ = drop_collinear(X, x_list + ["_cons"], "sp.xtpoisson")
    off = np.zeros(len(df))
    if offset is not None:
        off = df[offset].to_numpy(dtype=float)
    if exposure is not None:
        ex = df[exposure].to_numpy(dtype=float)
        if np.any(ex <= 0):
            raise MethodIncompatibility("sp.xtpoisson: exposure must be positive.")
        off = np.log(ex)
    g = np.asarray(pd.factorize(df[id])[0], dtype=np.intp)
    n_groups = int(g.max()) + 1
    if n_groups < 2:
        raise DataInsufficient("sp.xtpoisson: needs at least two panels.")
    Y = np.bincount(g, weights=yv, minlength=n_groups)
    const = -float(np.sum(special.gammaln(yv + 1.0)))
    k = X.shape[1]
    # Orthogonal columns near unit size: the Hessian's steps are in fixed
    # units, and powers of a calendar year are close to collinear.
    G = scaled_qr(X)[1] * np.sqrt(len(X))
    X = X @ G
    args = (X, yv, off, g, Y, const)

    def negll(th: np.ndarray) -> float:
        val = _loglik_parts(th, *args)[0]
        return -val if np.isfinite(val) else 1e300

    def neggrad(th: np.ndarray) -> np.ndarray:
        return -_score(th, *args)

    # Start from the pooled Poisson fit (also the restricted model).
    level = np.log(max(yv.mean(), 1e-8)) - float(np.mean(off))
    beta0: np.ndarray = level * X.mean(axis=0)  # X beta0 = level
    for _ in range(100):
        mu = np.exp(X @ beta0 + off)
        step = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (yv - mu))
        beta0 = beta0 + step
        if np.max(np.abs(step)) < 1e-12:
            break
    eta0 = X @ beta0 + off
    ll_pooled = float(yv @ eta0 - np.exp(eta0).sum() + const)
    start = np.append(beta0, 0.0)
    res = optimize.minimize(
        negll,
        start,
        jac=neggrad,
        method="BFGS",
        options={"gtol": tol, "maxiter": maxiter},
    )
    th = res.x

    def hessian(t: np.ndarray) -> np.ndarray:
        H = np.zeros((k + 1, k + 1))
        for j in range(k + 1):
            e = np.zeros(k + 1)
            e[j] = 1e-6 * max(1.0, abs(t[j]))
            H[:, j] = (neggrad(t + e) - neggrad(t - e)) / (2.0 * e[j])
        return 0.5 * (H + H.T)

    # Newton finish on the analytic score.
    converged = bool(res.success)
    for _ in range(20):
        gr = neggrad(th)
        H = hessian(th)
        try:
            step = np.linalg.solve(H, gr)
        except np.linalg.LinAlgError:
            break
        th = th - step
        if np.max(np.abs(step)) < 1e-11:
            converged = True
            break
    H = hessian(th)
    try:
        V = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "sp.xtpoisson: the information matrix is singular at the estimates."
        ) from exc
    if not converged:
        import warnings

        from ..exceptions import ConvergenceWarning

        warnings.warn(
            "sp.xtpoisson: the optimiser did not certify convergence.",
            ConvergenceWarning,
            stacklevel=2,
        )
    ll = -negll(th)
    D = np.eye(k + 1)
    D[:k, :k] = G
    th, V = D @ th, D @ V @ D.T
    names = terms + ["lnalpha"]
    params = th.copy()
    vcov = V.copy()
    if irr:
        J = np.eye(k + 1)
        J[:k, :k] = np.diag(np.exp(th[:k]))
        params[:k] = np.exp(th[:k])
        vcov = J @ V @ J.T
    se = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
    re_alpha = float(np.exp(th[k]))
    re_alpha_se = float(re_alpha * np.sqrt(V[k, k]))
    lr = max(2.0 * (ll - ll_pooled), 0.0)
    p_lr = float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0
    n_par = k + 1
    model_info = {
        "model_type": "Random-effects Poisson (gamma heterogeneity)",
        "stata_equivalent": "xtpoisson, re",
        "family": "Poisson",
        "link": "log",
        "panel_model": "random_effects",
        "method": "MLE (closed-form panel likelihood, observed information)",
        "entity": id,
        "n_groups": n_groups,
        "converged": converged,
        "irr": irr,
        "omitted": omitted,
        "re_alpha": re_alpha,
        "re_alpha_se": re_alpha_se,
        "ll": ll,
        "ll_pooled": ll_pooled,
        "aic": -2.0 * ll + 2.0 * n_par,
        "bic": -2.0 * ll + np.log(len(df)) * n_par,
        "alpha": alpha,
    }
    data_info = {
        "nobs": int(len(df)),
        "df_model": k - 1,
        "df_resid": int(len(df)) - n_par,
        "dependent_var": y,
        "var_cov": vcov,
        "var_names": names,
        "inference": "z",
    }
    if irr:
        data_info["not_ratios"] = ["lnalpha"]
    diagnostics = {
        "Log-Likelihood": ll,
        "AIC": model_info["aic"],
        "BIC": model_info["bic"],
        "Number of groups": n_groups,
        "lr_test_alpha": {
            "chi2": lr,
            "p": p_lr,
            "distribution": "chibar2(01)",
        },
    }
    # the test and the interval of a ratio are those of its coefficient
    return (RatioResults if irr else EconometricResults)(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )
