"""
Sample selection and treatment effect models.

Bivariate probit, treatment effects model (endogenous treatment),
and switching regression.

Equivalent to Stata's ``biprobit``, ``etregress``, ``movestay``.

References
----------
Heckman, J.J. (1978).
"Dummy Endogenous Variables in a Simultaneous Equation System."
*Econometrica*, 46(4), 931-959. [@heckman1978dummy]

Maddala, G.S. (1983).
"Limited-Dependent and Qualitative Variables in Econometrics."
*Cambridge University Press*. [@maddala1983limited]
"""

from typing import Any, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .._aliases import accepts_aliases
from ..core._call_record import records_call
from ..core._label_guard import refuses_label_columns
from ..core._linalg import lstsq as _lstsq
from ..core._reframe import centred, joint_map
from ..core._term_names import INTERCEPT, RENAMED_IN_SYSTEMS, attach_term_aliases
from ..core._units import column_scales, unit_scale, unscale_matrix
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ..exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    MethodIncompatibility,
    warn,
)
from ._optim_helpers import newton_convergence, robust_convergence


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


@records_call("biprobit")
@accepts_aliases(vce="robust")
@markout_clusters
def biprobit(
    data: pd.DataFrame,
    y1: str,
    y2: str,
    x1: List[str],
    x2: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
    equation_names: str = "eq",
) -> EconometricResults:
    """
    Bivariate probit model.

    Jointly estimates two binary outcomes with correlated errors:
        y1* = x1'β1 + ε1,  y1 = 1(y1* > 0)
        y2* = x2'β2 + ε2,  y2 = 1(y2* > 0)
        (ε1, ε2) ~ BVN(0, 0, 1, 1, ρ)

    Equivalent to Stata's ``biprobit y1 y2 = x1, x2``.

    Parameters
    ----------
    data : pd.DataFrame
    y1 : str
        First binary outcome.
    y2 : str
        Second binary outcome.
    x1 : list of str
        Regressors for equation 1.
    x2 : list of str, optional
        Regressors for equation 2. If None, same as x1.
    robust : str, default 'nonrobust'
    cluster : str, optional
    maxiter : int, default 200
    alpha : float, default 0.05
    equation_names : {'eq', 'outcome'}, default 'eq'
        Prefix of the coefficient labels. ``'eq'`` gives ``eq1:x`` and
        ``eq2:x``. ``'outcome'`` uses the names of the two outcomes, as
        Stata's ``biprobit`` labels its equations: ``employed:x``. The
        numbers are the same.

    Returns
    -------
    EconometricResults
        Coefficients labelled ``<equation>:<regressor>`` with
        ``<equation>:Intercept`` for the constants (Stata ``_cons``), then
        the correlation ``rho`` (Stata reports ``/athrho``, its inverse
        hyperbolic tangent, and ``rho`` below the table).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 40
    >>> age = rng.normal(40, 10, n)
    >>> education = rng.normal(13, 3, n)
    >>> e1 = rng.normal(0, 1, n)
    >>> e2 = 0.5 * e1 + rng.normal(0, 1, n)  # correlated errors
    >>> employed = ((-1.0 + 0.03 * age + 0.1 * education + e1) > 0).astype(int)
    >>> married = ((-0.5 + 0.02 * age + e2) > 0).astype(int)
    >>> df = pd.DataFrame({"employed": employed, "married": married,
    ...                    "age": age, "education": education})
    >>> result = sp.biprobit(df, y1='employed', y2='married',
    ...                      x1=['age', 'education'])
    >>> bool('rho' in result.model_info)  # error correlation reported
    True
    >>> named = sp.biprobit(df, y1='employed', y2='married', x1=['age'],
    ...                     equation_names='outcome')
    >>> list(named.params.index)[:2]
    ['employed:Intercept', 'employed:age']
    """
    if equation_names not in ("eq", "outcome"):
        raise MethodIncompatibility(
            f"sp.biprobit: equation_names={equation_names!r} is not one of "
            "'eq', 'outcome'.",
            recovery_hint="Use 'eq' (eq1:x, eq2:x) or 'outcome' (the names of "
            "the two outcomes, as Stata).",
        )
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ._optim_helpers import inverse_information, ml_newton_polish, se_from_vcov

    # Stata grammar; robust= and cluster= used to be accepted and ignored.
    se_req = parse_se_request(
        robust,
        cluster,
        function="biprobit",
        supported=("nonrobust", "robust", "hc0", "hc1", "cluster"),
    )
    robust, cluster = se_req.kind, se_req.cluster

    x2_names = list(x1) if x2 is None else list(x2)

    df = data.dropna(
        subset=[y1, y2] + x1 + x2_names + ([cluster] if cluster is not None else [])
    )
    n = len(df)

    # A dependent regressor has no coefficient: the optimiser returned
    # offsetting values of order 1e4 with NaN standard errors. Omitted with a
    # note, as Stata's biprobit does.
    from ..core._collinear import drop_collinear_names

    x1, om1 = drop_collinear_names(df, x1, "biprobit (equation 1)", stacklevel=5)
    x2_names, om2 = drop_collinear_names(
        df, x2_names, "biprobit (equation 2)", stacklevel=5
    )
    omitted = [{**o, "variable": f"eq1:{o['variable']}"} for o in om1] + [
        {**o, "variable": f"eq2:{o['variable']}"} for o in om2
    ]

    y1_data = df[y1].values.astype(float)
    y2_data = df[y2].values.astype(float)
    # a 1/2 coding was read as two kinds of success: signs reversed, no message
    for name, values in ((y1, y1_data), (y2, y2_data)):
        found = np.unique(values)
        if not np.array_equal(found, [0.0, 1.0]):
            raise MethodIncompatibility(
                f"biprobit: the outcome '{name}' must be 0/1 with both values "
                f"present; found {found[:5].tolist()}.",
                recovery_hint="Recode it as 0 and 1.",
                diagnostics={"outcome": name, "values": found[:5].tolist()},
            )
    X1 = np.column_stack([np.ones(n), df[x1].values.astype(float)])
    X2 = np.column_stack([np.ones(n), df[x2_names].values.astype(float)])
    k1 = X1.shape[1]
    k2 = X2.shape[1]

    # Bivariate normal CDF shared with sp.heckprobit (complex-step safe).
    # It replaced a 24-node rule in r, accurate to ~1e-10 for |rho| < 0.9
    # but off by 9e-7 at |rho| = 0.99 and 4e-4 at 0.999.
    from ._bivariate_normal import binormal_cdf as _bvn_cdf

    # Adjust signs for different (y1, y2) combinations
    q1 = 2 * y1_data - 1  # +1 if y=1, -1 if y=0
    q2 = 2 * y2_data - 1

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation log-likelihood at (beta1, beta2, athrho)."""
        rho = np.tanh(theta[-1])
        probs = _bvn_cdf(
            q1 * (X1 @ theta[:k1]), q2 * (X2 @ theta[k1 : k1 + k2]), q1 * q2 * rho
        )
        _ret: np.ndarray = np.log(probs)
        return _ret

    def neg_ll(theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(-np.sum(obs_loglik(theta)))
        return value if np.isfinite(value) else 1e300

    # Initialize with separate probits
    beta1_init = _lstsq(X1, y1_data, rcond=None)[0]
    beta2_init = _lstsq(X2, y2_data, rcond=None)[0]
    theta0 = np.concatenate([beta1_init, beta2_init, [0.0]])

    try:
        result = minimize(
            neg_ll, theta0, method="BFGS", options={"maxiter": maxiter, "gtol": tol}
        )
        theta_start = _as_float_array(result.x)
        bfgs_converged = robust_convergence(result)[0]
    except Exception:
        theta_start = theta0
        bfgs_converged = False

    # Exact Newton steps to the optimum, then the observed information and
    # per-observation scores for the oim / robust / cluster variances.
    theta_hat, scores, H, newton_steps = ml_newton_polish(obs_loglik, theta_start)
    grad_norm = float(np.linalg.norm(scores.sum(axis=0)))
    # Near |rho| = 1 the likelihood is flat in athrho: a small gradient is not
    # a maximum there, and rounding decides whether it passes the tolerance. A
    # likelihood that does not fall towards the end has its supremum at the end.
    rho_hat = float(np.tanh(theta_hat[-1]))
    at_the_end = abs(rho_hat) > 1.0 - 1e-6
    if not at_the_end and abs(rho_hat) > 0.999:
        end = np.array([np.sign(rho_hat) * 10.0])
        slopes = ml_newton_polish(
            lambda b: obs_loglik(np.concatenate([b, end])), theta_hat[:-1]
        )[0]
        at_the_end = neg_ll(np.concatenate([slopes, end])) <= neg_ll(theta_hat)
    converged = bool((bfgs_converged or grad_norm < 1e-6) and not at_the_end)
    k_total = len(theta_hat)
    if not converged:
        warn(
            ConvergenceWarning,
            "biprobit: "
            + (
                f"rho went to {np.sign(theta_hat[-1]):+.0f}, the end of its interval; "
                "the likelihood has no interior maximum and the standard error of "
                "rho means nothing."
                if at_the_end
                else f"the likelihood did not reach a maximum (gradient "
                f"{grad_norm:.3g})."
            )
            + " model_info['converged'] is False.",
            recovery_hint="Two outcomes with the same unobserved part cannot be told "
            "apart: check whether one is nearly a function of the other. Otherwise "
            "raise maxiter.",
            diagnostics={"gradient": grad_norm, "rho": float(np.tanh(theta_hat[-1]))},
            stacklevel=5,
        )

    beta1 = theta_hat[:k1]
    beta2 = theta_hat[k1 : k1 + k2]
    rho = float(np.tanh(theta_hat[-1]))

    cluster_vals = df[cluster].values if cluster is not None else None
    var_cov = ml_vcov(
        inverse_information(H), scores, kind=robust, clusters=cluster_vals
    )
    se = se_from_vcov(var_cov)

    # Delta method for rho SE
    rho_se = float(se[-1] * (1 - rho**2))  # d(tanh)/d(atanh) = 1-tanh^2
    _rho_scale = np.eye(k_total)
    _rho_scale[-1, -1] = 1 - rho**2

    # eq1:Intercept, eq1:x ... (eq1._cons, eq1.x before 1.49)
    old_names = (
        ["eq1._cons"]
        + [f"eq1.{v}" for v in x1]
        + ["eq2._cons"]
        + [f"eq2.{v}" for v in x2_names]
    )
    new_names = [
        (
            n.replace(".", ":", 1).replace(":_cons", f":{INTERCEPT}", 1)
            if n.endswith("._cons")
            else n.replace(".", ":", 1)
        )
        for n in old_names
    ]
    if equation_names == "outcome":
        new_names = [
            f"{y1 if n.startswith('eq1:') else y2}:{n.split(':', 1)[1]}"
            for n in new_names
        ]
    names = new_names + ["rho"]
    param_vals = np.concatenate([beta1, beta2, [rho]])
    se_vals = np.concatenate([se[:k1], se[k1 : k1 + k2], [rho_se]])

    params = pd.Series(param_vals, index=names)
    std_errors = pd.Series(se_vals, index=names)

    ll = float(-neg_ll(theta_hat))

    from ._separation import check_binary_separation

    # whatever rho is, a row's probability rises to that of the other
    # equation alone as one index goes to infinity
    separation, separated_terms = None, []
    for X, outcome, b, labels in (
        (X1, y1_data, beta1, names[:k1]),
        (X2, y2_data, beta2, names[k1 : k1 + k2]),
    ):
        verdict, terms = check_binary_separation(
            "biprobit", labels, X, outcome, stats.norm.cdf(X @ b)
        )
        separation = separation or verdict
        separated_terms += terms

    fit = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": "Bivariate Probit",
            "separation": separation,
            "separated_terms": separated_terms,
            "robust": robust,
            "cluster": cluster,
            "omitted": omitted,
            "converged": converged,
            "gradient_norm": grad_norm,
            "rho": rho,
            "rho_se": rho_se,
            "rho_test_p": (
                float(2 * stats.norm.sf(abs(rho / rho_se))) if rho_se > 0 else np.nan
            ),
        },
        data_info={
            "n_obs": n,
            "dep_var_1": y1,
            "dep_var_2": y2,
            "df_resid": n - k_total,
            # z / chi2 inference, as Stata's biprobit. params report rho, so
            # the athrho row/column is mapped by d rho / d athrho = 1 - rho^2.
            "inference": "z",
            "var_cov": _rho_scale @ var_cov @ _rho_scale,
        },
        diagnostics={
            "log_likelihood": ll,
            "aic": -2 * ll + 2 * k_total,
            "bic": -2 * ll + np.log(n) * k_total,
        },
    )
    if equation_names == "outcome":
        return fit  # new labels: no earlier spelling to keep alive
    return attach_term_aliases(
        fit, dict(zip(old_names, new_names)), "sp.biprobit", RENAMED_IN_SYSTEMS
    )


# ══════════════════════════════════════════════════════════════════════
#  etregress: likelihood, score and the two variance estimators
# ══════════════════════════════════════════════════════════════════════


def _probit_coefficients(Z: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Probit MLE coefficients for the selection equation."""

    def _neg(g: Any) -> Any:
        zg = Z @ g
        ll = np.where(D == 1, stats.norm.logcdf(zg), stats.norm.logcdf(-zg))
        q = 2.0 * D - 1.0
        lam = q * np.exp(stats.norm.logpdf(zg) - stats.norm.logcdf(q * zg))
        return -float(np.sum(ll)), -(Z * lam[:, None]).sum(0)

    start = _lstsq(Z, D - 0.5, rcond=None)[0]
    res = minimize(
        _neg, start, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 500}
    )
    _ret: np.ndarray = res.x
    return _ret


def _etregress_scores(
    theta: np.ndarray,
    yv: np.ndarray,
    W: np.ndarray,
    Z: np.ndarray,
    D: np.ndarray,
) -> Any:
    """Log-likelihood and **per-observation** scores for Stata ``etregress``.

    The model is the common-slopes endogenous-treatment regression

        y  = w'b + eps           (w already carries the treatment column)
        D* = z'g + u,  D = 1(D* > 0)
        (eps, u) ~ BVN(0, 0, sigma^2, 1, rho*sigma)

    with Stata's parameterisation ``athrho = atanh(rho)``,
    ``lnsigma = log(sigma)`` -- both unbounded, which is what keeps the
    optimiser away from the |rho| = 1 boundary.

    Writing ``e = (y - w'b)/sigma``, ``a = (z'g + rho e)/sqrt(1 - rho^2)``
    and ``q = 2D - 1``, the contribution is

        l_i = log Phi(q_i a_i) - e_i^2/2 - log sigma - log(2 pi)/2

    The scores are returned per observation rather than summed because the
    robust and cluster covariance estimators need them that way; the caller
    sums when it wants the gradient.
    """
    kb, kg = W.shape[1], Z.shape[1]
    beta = theta[:kb]
    gamma = theta[kb : kb + kg]
    athrho, lnsigma = theta[kb + kg], theta[kb + kg + 1]
    rho = np.tanh(athrho)
    sigma = np.exp(lnsigma)
    one_m = 1.0 - rho**2
    root = np.sqrt(one_m)
    e = (yv - W @ beta) / sigma
    zg = Z @ gamma
    a = (zg + rho * e) / root
    q = 2.0 * D - 1.0
    m = q * a
    logcdf = stats.norm.logcdf(m)
    ll_i = logcdf - 0.5 * e**2 - lnsigma - 0.5 * np.log(2 * np.pi)
    # exp(logpdf - logcdf) rather than pdf/cdf: the ratio underflows to 0/0
    # in the far tail, where the log form is still exact.
    ql = q * np.exp(stats.norm.logpdf(m) - logcdf)
    s_beta = W * ((e - ql * rho / root) / sigma)[:, None]
    s_gamma = Z * (ql / root)[:, None]
    s_lnsigma = -ql * rho * e / root + e**2 - 1.0
    da_drho = e / root + (zg + rho * e) * rho / one_m**1.5
    s_athrho = ql * da_drho * one_m
    scores = np.column_stack([s_beta, s_gamma, s_athrho, s_lnsigma])
    return float(np.sum(ll_i)), scores


def _etregress_hessian(theta: Any, yv: Any, W: Any, Z: Any, D: Any) -> Any:
    """Observed information: the analytic score differenced once.

    Stata reports ``vce(oim)`` here. Differencing the *score* rather than
    the log-likelihood costs one power of eps -- second differences of the
    objective lose about half the digits, which showed up directly as
    standard errors an order of magnitude further from Stata's.
    """

    def _g(t: Any) -> Any:
        return _etregress_scores(t, yv, W, Z, D)[1].sum(0)

    n_ = len(theta)
    H = np.zeros((n_, n_))
    step = np.maximum(np.abs(theta), 1.0) * (np.finfo(float).eps ** (1 / 3))
    for i in range(n_):
        tp = theta.copy()
        tp[i] += step[i]
        tm = theta.copy()
        tm[i] -= step[i]
        H[:, i] = -(_g(tp) - _g(tm)) / (2 * step[i])
    return 0.5 * (H + H.T)


def _etregress_fit_mle(
    yv: Any, W: Any, Z: Any, D: Any, maxiter: int, tol: float
) -> Any:
    """Full-information ML, matching ``etregress`` (no ``twostep`` option).

    Returns ``(theta, hessian, loglik)``.

    The residual disagreement with Stata is ~5e-7 on the parameters and
    ~7e-16 on the log-likelihood, and that ordering is the whole story: the
    likelihood is flat to machine precision across the parameter gap.
    Starting BFGS from Stata's own reported theta neither raises the
    likelihood nor reduces the gradient, so neither optimiser is "closer to
    the optimum" than the other -- there is no further optimum to reach in
    float64. See tests/reference_parity/test_etregress_stata_parity.py.
    """
    beta0 = _lstsq(W, yv, rcond=None)[0]
    resid0 = yv - W @ beta0
    theta = np.concatenate(
        [
            beta0,
            _lstsq(Z, D - 0.5, rcond=None)[0],
            [0.0],
            [np.log(np.sqrt(np.mean(resid0**2)))],
        ]
    )

    def _neg(t: Any) -> Any:
        ll, s = _etregress_scores(t, yv, W, Z, D)
        return -ll, -s.sum(0)

    res = minimize(
        _neg,
        theta,
        jac=True,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": max(tol, 1e-12)},
    )
    theta = res.x
    best_ll = _etregress_scores(theta, yv, W, Z, D)[0]
    # Newton polish, but only accepting steps that raise the likelihood.
    # On a surface this flat an unguarded Newton step drifts sideways: an
    # earlier version accepted every step and landed 2.5e-4 from Stata with
    # a *lower* likelihood than where it started.
    for _ in range(25):
        g = _etregress_scores(theta, yv, W, Z, D)[1].sum(0)
        H = _etregress_hessian(theta, yv, W, Z, D)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate design
            break
        moved = False
        for shrink in (1.0, 0.5, 0.25, 0.125):
            cand = theta + shrink * step
            ll_c = _etregress_scores(cand, yv, W, Z, D)[0]
            if ll_c > best_ll:
                theta, best_ll, moved = cand, ll_c, True
                break
        if not moved:
            break
    return theta, _etregress_hessian(theta, yv, W, Z, D), best_ll


def _sandwich(H: Any, scores: Any, cluster_vals: Any) -> Any:
    """Robust / cluster covariance from the observed information and scores."""
    Hinv = np.linalg.inv(H)
    n, k = scores.shape
    if cluster_vals is None:
        # Stata's ML robust VCE carries N/(N-1) on the meat. Omitting it is
        # a uniform 1/(2N) shortfall on every standard error -- 2.5e-4 at
        # N = 2000, which reads as noise until you notice it is the same
        # 2.5e-4 on all of them.
        meat = (n / (n - 1.0)) * (scores.T @ scores)
        return Hinv @ meat @ Hinv
    codes = pd.Categorical(cluster_vals).codes
    g = int(codes.max()) + 1
    agg = np.zeros((g, k))
    np.add.at(agg, codes, scores)
    meat = agg.T @ agg
    # Stata's ML cluster factor: g/(g-1) only. Not (n-1)/(n-k)*g/(g-1),
    # which is the regress-family factor.
    return (g / (g - 1.0)) * (Hinv @ meat @ Hinv)


@records_call("etregress")
@accepts_aliases(treat="treatment", vce="robust")
@markout_clusters
@refuses_label_columns("x")
def etregress(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    treatment: str,
    z: List[str],
    method: str = "mle",
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Endogenous treatment effects model.

    Estimates the effect of an endogenous binary treatment on a
    continuous outcome, accounting for selection on unobservables.

        Outcome:  y = x'β + δ*D + ε
        Selection: D* = z'γ + u, D = 1(D* > 0)
        (ε, u) ~ BVN(0, 0, σ², 1, ρσ)

    Equivalent to Stata's ``etregress y x, treat(D = z)``, and pinned
    against it: the two-step agrees to 5e-9 on every coefficient and every
    standard error, and the ML fit's likelihood, score and observed
    information reproduce Stata's standard errors to 1e-10 when evaluated
    at Stata's own parameter vector. See
    ``tests/reference_parity/test_etregress_stata_parity.py``.

    .. versionchanged:: 1.27.0
       Three fixes, all of which change published numbers:

       * ``method='mle'`` now runs a maximum likelihood fit. It previously
         executed a verbatim copy of the two-step branch — the two code
         paths were identical — while the docstring named Stata's MLE.
       * ``method='twostep'`` standard errors now carry Heckman's
         correction for the estimated first stage. They were the naive OLS
         standard errors of the hazard-augmented regression, ~11% too
         small on a two-instrument design.
       * ``robust`` and ``cluster`` were accepted and then never
         referenced. Both now select the variance estimator.

       See MIGRATION.md — treatment effects and their inference should be
       recomputed.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    x : list of str
        Exogenous regressors.
    treatment : str
        Binary treatment variable (0/1, both values present).
    z : list of str
        Instruments for the selection equation.
    method : str, default 'mle'
        ``'mle'`` for full-information maximum likelihood (Stata's
        default) or ``'twostep'`` for the control-function estimator
        (Stata's ``twostep`` option). They are different estimators, not
        two routes to the same numbers.
    robust : str, default 'nonrobust'
        ``'nonrobust'`` (observed information), ``'robust'`` (sandwich,
        with Stata's ``N/(N-1)`` factor) or ``'cluster'``. Passing
        ``cluster=`` implies ``'cluster'``. ``vce=`` is accepted as an
        alias.
    cluster : str, optional
        Cluster column. Uses Stata's ML cluster factor ``g/(g-1)``.
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``params`` carries the outcome equation, then the selection
        equation as ``<treatment>:<name>``, then ``athrho`` and
        ``lnsigma`` (ML) or ``hazard:lambda`` (two-step).
        ``diagnostics`` carries ``ate``, ``ate_se``, ``rho``, ``sigma``,
        ``lambda`` and, for ML, ``loglik``.

    Notes
    -----
    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        outcome or the covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> experience = rng.normal(15, 7, n)
    >>> education = rng.normal(13, 3, n)
    >>> father_union = rng.integers(0, 2, n)
    >>> region = rng.integers(0, 4, n)
    >>> u = rng.normal(0, 1, n)  # selection error, correlated with wage
    >>> union = ((-0.5 + 0.4 * father_union + 0.1 * region + u) > 0).astype(int)
    >>> wage = (8.0 + 0.3 * experience + 0.5 * education + 2.0 * union
    ...         + 1.5 * u + rng.normal(0, 2, n))
    >>> df = pd.DataFrame({"wage": wage, "experience": experience,
    ...                    "education": education, "union": union,
    ...                    "father_union": father_union, "region": region})
    >>> result = sp.etregress(df, y='wage', x=['experience', 'education'],
    ...                       treatment='union', z=['father_union', 'region'])
    >>> bool('ate' in result.diagnostics)  # endogenous treatment effect
    True
    """
    if method not in ("mle", "twostep"):
        raise ValueError(f"method must be 'mle' or 'twostep', got {method!r}")
    from ..core._vcov_spec import parse_se_request

    # Stata grammar: vce='robust' / True / 'cluster firm' / 'oim'.
    _se = parse_se_request(
        robust,
        cluster,
        function="etregress",
        supported=("nonrobust", "robust", "cluster"),
    )
    robust_kind, cluster = _se.kind, _se.cluster
    subset = [y, treatment] + x + z + ([cluster] if cluster else [])
    df = data.dropna(subset=subset)
    n = len(df)

    y_data = df[y].values.astype(float)
    D_data = df[treatment].values.astype(float)
    uniq = np.unique(D_data)
    if not np.all(np.isin(uniq, (0.0, 1.0))) or uniq.size < 2:
        raise ValueError(
            f"treatment '{treatment}' must be binary 0/1 with both values "
            f"present; got {uniq[:5]}"
        )
    # a dependent column left the search at arbitrary values; the treatment is
    # scanned first, so a regressor that repeats it is what goes
    from ..core._collinear import drop_collinear_names

    x_kept, x_omitted = drop_collinear_names(
        df, [treatment, *x], "etregress", stacklevel=5
    )
    x = [v for v in x_kept if v != treatment]
    z, z_omitted = drop_collinear_names(
        df, z, "etregress (treatment equation)", stacklevel=5
    )
    W = np.column_stack([np.ones(n), df[x].values.astype(float), D_data])
    Z = np.column_stack([np.ones(n), df[z].values.astype(float)])
    k_out = W.shape[1]
    # Search and finite differences are in fixed units: theta = D * theta_s +
    # shift, with the outcome's residual SD and the covariates near 1.
    s_w, s_z = column_scales(W), column_scales(Z)
    # and centred: neither survives a regressor far from zero (a timestamp)
    f_w, f_z = centred(W / s_w), centred(Z / s_z)
    W, Z = f_w.Z, f_z.Z
    resid_ols = y_data - W @ _lstsq(W, y_data, rcond=None)[0]
    c_y = unit_scale(float(np.std(resid_ols)), 2.0**-4, 2.0**4)
    y_data = y_data / c_y
    out_names = [INTERCEPT] + list(x) + [treatment]
    sel_names = [f"{treatment}:{INTERCEPT}"] + [f"{treatment}:{v}" for v in z]
    cluster_vals = df[cluster].values if cluster else None
    if robust_kind == "cluster" and cluster_vals is None:
        raise ValueError("robust='cluster' requires cluster=<column name>")
    if cluster_vals is not None:
        robust_kind = "cluster"

    if method == "twostep":
        # Stata's `etregress ..., twostep`: probit, then OLS on the
        # treatment-specific hazard, with Heckman's corrected covariance.
        gamma = _probit_coefficients(Z, D_data)
        zg = Z @ gamma
        hazard = np.where(
            D_data == 1,
            np.exp(stats.norm.logpdf(zg) - stats.norm.logcdf(zg)),
            -np.exp(stats.norm.logpdf(zg) - stats.norm.logcdf(-zg)),
        )
        delta_i = hazard * (hazard + zg)
        Wa = np.column_stack([W, hazard])
        XtX_inv = np.linalg.inv(Wa.T @ Wa)
        beta = XtX_inv @ (Wa.T @ y_data)
        resid = y_data - Wa @ beta
        # sigma^2 is NOT the residual variance: the hazard term absorbs part
        # of it, so Heckman adds rho^2 * sum(delta_i) back before dividing
        # by n. Using the plain residual variance understates sigma and,
        # through it, every standard error.
        sigma2 = (resid @ resid + beta[-1] ** 2 * np.sum(delta_i)) / n
        sigma = np.sqrt(sigma2)
        rho = rho_two_step = beta[-1] / sigma
        sigma = sigma * c_y
        if abs(rho) > 1.0:
            # 1 - rho^2 delta_i would be negative weights. Stata's etregress puts
            # rho at the end of the interval and leaves sigma as it is.
            rho = float(np.sign(rho))
            warn(
                AssumptionWarning,
                f"etregress: the two-step estimate of rho is {rho_two_step:.4f}, "
                f"outside [-1, 1]; it is set to {rho:+.0f} for the standard errors, "
                "as Stata does.",
                recovery_hint="Such an estimate usually means that z has no "
                "variable that is excluded from the outcome equation, or that the "
                "model does not fit. method='mle' keeps rho inside the interval.",
                diagnostics={"rho_two_step": float(rho_two_step)},
                stacklevel=5,
            )
        probit_info = np.linalg.inv((Z * delta_i[:, None]).T @ Z)
        cross = (Wa * delta_i[:, None]).T @ Z
        Q = (rho**2) * cross @ probit_info @ cross.T
        vcov = (
            sigma2
            * XtX_inv
            @ ((Wa * (1.0 - rho**2 * delta_i)[:, None]).T @ Wa + Q)
            @ XtX_inv
        )
        D = c_y * np.append(1.0 / s_w, 1.0)
        beta, vcov = D * f_w.coef(beta), unscale_matrix(f_w.vcov(vcov), D)
        se_all = np.sqrt(np.diag(vcov))
        params = pd.Series(beta, index=out_names + ["hazard:lambda"])
        std_errors = pd.Series(se_all, index=params.index)
        loglik = None
        converged = True
        extra = {
            "rho_two_step": float(rho_two_step),
            "rho_truncated": bool(abs(rho_two_step) > 1.0),
        }
    else:
        theta, hessian, loglik = _etregress_fit_mle(
            y_data, W, Z, D_data, maxiter=maxiter, tol=tol
        )
        scores = _etregress_scores(theta, y_data, W, Z, D_data)[1]
        converged, criterion = newton_convergence(scores, -hessian)
        if not converged:
            warn(
                ConvergenceWarning,
                f"etregress: the likelihood did not reach an interior maximum "
                f"(scaled gradient {criterion:.3g}); the estimates are not an "
                "optimum. diagnostics['converged'] is False.",
                recovery_hint="Raise maxiter. A correlation near -1 or 1 means "
                "that the model does not fit the data; method='twostep' has no "
                "maximum to find.",
                diagnostics={"scaled_gradient": criterion, "maxiter": maxiter},
                stacklevel=5,
            )
        if robust_kind == "nonrobust":
            vcov = np.linalg.inv(hessian)
        else:
            vcov = _sandwich(
                hessian, scores, cluster_vals if robust_kind == "cluster" else None
            )
        T = joint_map(len(theta), [(0, f_w), (k_out, f_z)])
        if T is not None:
            theta, vcov = T @ theta, T @ vcov @ T.T
        D = np.concatenate([c_y / s_w, 1.0 / s_z, np.ones(2)])
        theta, vcov = D * theta, unscale_matrix(vcov, D)
        theta[-1] += np.log(c_y)
        loglik = loglik - n * np.log(c_y)
        se_all = np.sqrt(np.diag(vcov))
        kg = Z.shape[1]
        rho = float(np.tanh(theta[k_out + kg]))
        sigma = float(np.exp(theta[k_out + kg + 1]))
        names = out_names + sel_names + ["athrho", "lnsigma"]
        params = pd.Series(theta, index=names)
        std_errors = pd.Series(se_all, index=names)
        extra = {
            "athrho": float(theta[k_out + kg]),
            "lnsigma": float(theta[k_out + kg + 1]),
            "loglik": float(loglik),
        }

    ate = float(params.iloc[k_out - 1])
    ate_se = float(std_errors.iloc[k_out - 1])
    beta = params.values

    diagnostics = {
        "ate": ate,
        "ate_se": ate_se,
        "rho": float(rho),
        "sigma": float(sigma),
        "lambda": float(rho * sigma if method == "mle" else beta[-1]),
        "converged": converged,
    }
    diagnostics.update(extra)
    # ``selection_corr`` is rho under both methods -- it is the parameter the
    # name always meant. ``mills_coef`` / ``mills_se`` are two-step objects
    # (the hazard coefficient rho*sigma and its SE) and have no counterpart
    # in the MLE, which never forms a Mills ratio, so they appear only there
    # rather than being faked from rho*sigma.
    diagnostics["selection_corr"] = float(rho)
    if method == "twostep":
        diagnostics["mills_coef"] = float(params.iloc[-1])
        diagnostics["mills_se"] = float(std_errors.iloc[-1])

    fit = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": "Endogenous Treatment Effects",
            "method": method,
            "vce": robust_kind,
            "treatment_effect": ate,
            "treatment_var": treatment,
            "rho": float(rho),
            "sigma": float(sigma),
            "log_likelihood": None if loglik is None else float(loglik),
            "omitted": x_omitted
            + [{**o, "variable": f"{treatment}:{o['variable']}"} for o in z_omitted],
        },
        data_info={
            "n_obs": n,
            "dep_var": y,
            "df_resid": n - len(beta),
            # z / chi2 inference, as Stata's etregress (MLE and twostep).
            "inference": "z",
            "var_cov": vcov,
        },
        diagnostics=diagnostics,
    )
    # the constants were _cons / <treatment>:_cons before 1.49
    return attach_term_aliases(
        fit,
        {"_cons": INTERCEPT, f"{treatment}:_cons": f"{treatment}:{INTERCEPT}"},
        "sp.etregress",
        RENAMED_IN_SYSTEMS,
    )
