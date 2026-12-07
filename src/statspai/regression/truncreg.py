"""
Truncated regression model.

MLE estimation for outcomes that are only observed within a range
(left-truncated, right-truncated, or both).

Equivalent to Stata's ``truncreg`` and R's ``truncreg::truncreg()``.

References
----------
Hausman, J.A. & Wise, D.A. (1977).
"Social Experimentation, Truncated Distributions, and Efficient
Estimation." *Econometrica*, 45(4), 919-938. [@hausman1977social]
"""

from typing import List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases, accepts_formula_first
from ..core._call_record import records_call
from ..core._label_guard import refuses_label_columns
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults


@records_call("truncreg")
@accepts_formula_first()
@accepts_aliases(vce="robust")
@markout_clusters
@refuses_label_columns("x")
def truncreg(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    ll: Optional[float] = None,
    ul: Optional[float] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
) -> EconometricResults:
    """
    Truncated regression (MLE).

    For samples where the outcome is only observed if it falls
    within [ll, ul]. Different from censoring (Tobit): here the
    *observation itself* is missing outside the range.

    Equivalent to Stata's ``truncreg y x, ll(0)`` and
    R's ``truncreg::truncreg()``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    x : list of str
        Regressors.
    ll : float, optional
        Lower truncation point. None = no lower truncation.
    ul : float, optional
        Upper truncation point. None = no upper truncation.
    robust : str, default 'nonrobust'
    cluster : str, optional
    maxiter : int, default 200
    alpha : float, default 0.05
    formula : str, optional
        ``"y ~ x1 + I(x1**2) + C(g)"`` in place of ``y=`` and ``x=``.
        Transformed, factor and interaction terms are built as columns
        and named as ``sp.regress`` names them.

    Returns
    -------
    EconometricResults
        ``model_info['converged']`` is ``False``, with a
        ``ConvergenceWarning``, when no maximum was reached; the numbers
        returned are then not estimates. ``predict(data, what='xb')``
        gives ``x'b`` (Stata's default) and ``what='e'`` the mean within
        the truncation limits; ``sp.margins`` takes Stata's
        ``predict(xb / e(a,b) / pr(a,b) / ystar(a,b))``.

    Notes
    -----
    The likelihood is maximised in standardised units (outcome and limits
    divided by the standard deviation of ``y``, regressors centred and
    scaled) and the estimates and their covariance are mapped back
    exactly, so the fit does not depend on the units of ``y`` or ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> education = rng.integers(8, 18, n)
    >>> experience = rng.integers(0, 30, n)
    >>> wage = (2.0 + 0.4 * education + 0.1 * experience
    ...         + rng.normal(0, 2, n))
    >>> df = pd.DataFrame({'wage': wage, 'education': education,
    ...                    'experience': experience})
    >>> df = df[df['wage'] > 0]  # observed only if wage > 0 (truncated)
    >>> result = sp.truncreg(df, y='wage',
    ...                      x=['education', 'experience'], ll=0)
    >>> print(result.summary())  # doctest: +SKIP
    """
    if data is None:
        raise ValueError("'data' must be provided.")
    if formula is not None:
        if y is not None or x is not None:
            raise ValueError("Pass a formula or 'y' and 'x', not both.")
        from ..core.utils import formula_to_columns

        data, y, x = formula_to_columns(formula, data)
    if y is None or x is None:
        raise ValueError("Both 'y' and 'x' must be provided.")
    if ll is not None and ul is not None and ll >= ul:
        raise ValueError(f"Lower limit ({ll}) must be < upper limit ({ul})")

    import warnings

    from scipy import special

    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ._optim_helpers import (
        LocationScaleStandardiser,
        inverse_information,
        ml_fit,
        outcome_scale,
        se_from_vcov,
        warn_not_converged,
    )

    # Stata grammar; robust= and cluster= used to be accepted and ignored.
    se_req = parse_se_request(
        robust,
        cluster,
        function="truncreg",
        supported=("nonrobust", "robust", "hc0", "hc1", "cluster"),
    )
    robust, cluster = se_req.kind, se_req.cluster

    x_names = list(x)
    df = data.dropna(subset=[y] + x_names + ([cluster] if cluster is not None else []))

    # Observations outside the truncation limits cannot have come from the
    # truncated distribution; Stata's truncreg drops them, and so do we
    # (previously they were kept and the density evaluated where it is 0).
    inside = np.ones(len(df), dtype=bool)
    if ll is not None:
        inside &= df[y].values > ll
    if ul is not None:
        inside &= df[y].values < ul
    n_truncated = int((~inside).sum())
    if n_truncated:
        warnings.warn(
            f"truncreg: dropped {n_truncated} observation(s) outside the "
            "truncation limits, as Stata's truncreg does.",
            stacklevel=2,
        )
        df = df[inside]
    n = len(df)

    y_data = df[y].values.astype(float)
    X_data = np.column_stack([np.ones(n), df[x_names].values.astype(float)])
    k = X_data.shape[1]
    var_names = [INTERCEPT] + x_names

    # The likelihood is fitted in standardised units (outcome and limits
    # divided by sd(y), regressors centred and scaled) and mapped back
    # exactly: on the raw scale an outcome in dollars left BFGS far from
    # the maximum (MUS ambexp: age -7384 where the maximum is 28484).
    std = LocationScaleStandardiser(X_data, outcome_scale(y_data), intercept=0)
    X_std = std.X
    y_std = y_data / std.y_scale
    ll_std = None if ll is None else float(ll) / std.y_scale
    ul_std = None if ul is None else float(ul) / std.y_scale

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation log-likelihood at (beta, ln sigma); complex-safe."""
        ln_sigma = theta[k]
        sigma = np.exp(ln_sigma)
        xb = X_std @ theta[:k]
        z = (y_std - xb) / sigma
        out = -0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - ln_sigma
        if ll_std is not None and ul_std is not None:
            out = out - np.log(
                special.ndtr((ul_std - xb) / sigma)
                - special.ndtr((ll_std - xb) / sigma)
            )
        elif ll_std is not None:
            out = out - special.log_ndtr((xb - ll_std) / sigma)
        elif ul_std is not None:
            out = out - special.log_ndtr((ul_std - xb) / sigma)
        return np.asarray(out)

    # Initialize with OLS
    beta_init = np.linalg.lstsq(X_std, y_std, rcond=None)[0]
    resid = y_std - X_std @ beta_init
    theta0 = np.concatenate([beta_init, [np.log(max(float(np.std(resid)), 1e-3))]])

    theta_std, scores, H, converged, grad_norm, n_iter = ml_fit(
        obs_loglik, theta0, maxiter=maxiter, gtol=tol
    )
    if not converged:
        warn_not_converged("truncreg", grad_norm)
    theta_hat = std.to_original(theta_std)

    beta_hat = theta_hat[:k]
    sigma_hat = float(np.exp(theta_hat[k]))

    cluster_vals = df[cluster].values if cluster is not None else None
    var_cov = std.vcov(
        ml_vcov(inverse_information(H), scores, kind=robust, clusters=cluster_vals)
    )
    se = se_from_vcov(var_cov)
    k_total = len(theta_hat)

    all_names = var_names + ["ln_sigma"]
    all_params = np.concatenate([beta_hat, [theta_hat[k]]])

    params = pd.Series(all_params, index=all_names)
    std_errors = pd.Series(se, index=all_names)

    with np.errstate(all="ignore"):
        ll_val = std.loglik(float(np.sum(obs_loglik(theta_std))), float(n))

    result = attach_term_aliases(
        EconometricResults(
            params=params,
            std_errors=std_errors,
            model_info={
                "alpha": alpha,
                "model_type": "Truncated Regression",
                "lower_limit": ll,
                "upper_limit": ul,
                "sigma": sigma_hat,
                "converged": converged,
                "gradient_norm": grad_norm,
                "n_iter": n_iter,
                "robust": robust,
                "cluster": cluster,
                "n_truncated": n_truncated,
            },
            data_info={
                "n_obs": n,
                "dep_var": y,
                "dependent_var": y,
                "df_resid": n - k - 1,
                # z / chi2 inference, as Stata's truncreg; covariance of
                # (beta, ln_sigma) in params order for sp.test / sp.lincom.
                "inference": "z",
                "var_cov": var_cov,
            },
            diagnostics={
                "log_likelihood": ll_val,
                "sigma": sigma_hat,
                "aic": -2 * ll_val + 2 * k_total,
                "bic": -2 * ll_val + np.log(n) * k_total,
            },
        ),
        {"_cons": INTERCEPT},
        "sp.truncreg",
    )
    # sp.margins: Stata's truncreg predict statistics (xb default, e(a,b),
    # pr(a,b), ystar(a,b)) through the tobit adapter, whose parameters are
    # the same (b, ln sigma); there are no censoring limits of its own.
    result._ml_state = {  # type: ignore[attr-defined]
        "model": "truncreg",
        "theta": np.asarray(all_params, dtype=float),
        "vcov": np.asarray(var_cov, dtype=float),
        "terms": list(var_names),
        "ll": ll,
        "ul": ul,
        "y": y,
        "formula": formula,
        "nobs": n,
    }
    from ._ldv_predict import bind_predict

    lo_t = -np.inf if ll is None else float(ll)
    hi_t = np.inf if ul is None else float(ul)

    def _cond_mean(idx: dict) -> np.ndarray:
        from ..postestimation._ldv_models import _tobit_moments

        return _tobit_moments(idx["xb"], sigma_hat, lo_t, hi_t, "e")

    bind_predict(
        result,
        {"xb": list(var_names)},
        {"xb": lambda idx: idx["xb"], "e": _cond_mean},
        "xb",
        "truncreg",
    )
    return result
