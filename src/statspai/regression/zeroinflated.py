"""
Zero-Inflated and Hurdle Count Models.

Implements Zero-Inflated Poisson (ZIP), Zero-Inflated Negative Binomial
(ZINB), and Hurdle models for count data with excess zeros.

Zero-Inflated models assume two data-generating processes:
  1. A binary process (logit) that generates structural zeros with
     probability π_i = Λ(z_i'γ).
  2. A count process (Poisson or NB2) that generates counts (including
     sampling zeros) with mean μ_i = exp(x_i'β).

Hurdle models differ: zeros come from ONE process only (the logit gate),
and positive counts come from a truncated-at-zero count distribution.

References
----------
Lambert, D. (1992).
"Zero-Inflated Poisson Regression, with an Application to Defects in
Manufacturing." *Technometrics*, 34(1), 1-14. [@lambert1992zero]

Vuong, Q.H. (1989).
"Likelihood Ratio Tests for Model Selection and Non-Nested Hypotheses."
*Econometrica*, 57(2), 307-333. [@vuong1989likelihood]

Cameron, A.C. and P.K. Trivedi (2013).
*Regression Analysis of Count Data*, 2nd ed. Cambridge University Press.
[@cameron2013regression]

Mullahy, J. (1986).
"Specification and Testing of Some Modified Count Data Models."
*Journal of Econometrics*, 33(3), 341-365. [@mullahy1986specification]
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_aliases
from .._default_change import external_stacklevel
from .._deferred import optimize, stats
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._units import column_scales
from ..core._vcov import ml_vcov
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ..core.utils import parse_formula, refuse_bar_block, refuse_no_intercept
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._nb_loglik import nb_log_pmf, nb_log_pmf_zero
from ._optim_helpers import (
    inverse_information,
    ml_newton_polish,
    ml_scores_hessian,
    require_two_clusters,
    robust_convergence,
    se_from_vcov,
)
from ._zi_limit import (
    _DISPERSION_BOUNDARY,
    _LN_ALPHA_FLOOR_FACTOR,
    ZILimit,
    _log_expit,
    _logaddexp,
    limit_fit,
)
from ._zi_predict import TwoPartCountResults, truncated_mean


class _FittedArraysDict(Dict[str, Any]):
    """Unpickling shim for zero-inflated / hurdle results saved by 1.39-1.40.

    Those releases kept the fitted-value vectors (``predicted_*``) in
    ``diagnostics`` as hidden keys that warned (``DeprecationWarning``)
    and pointed to ``data_info``, where the vectors live. The keys were
    removed in 1.41: new fits store a plain ``dict`` of scalars, and a
    pickled 1.39 / 1.40 result still loads, its ``diagnostics`` keeping
    the scalars and dropping the vectors (they are in ``data_info``).
    """

    def __init__(
        self,
        scalars: Optional[Dict[str, Any]] = None,
        arrays: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(scalars or {})

    def __reduce__(self) -> Any:
        return (dict, (dict(self),))


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _logit(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, numerically stable."""
    return _as_float_array(special.expit(z))


def _nb_standard_errors(
    H: np.ndarray,
    score_obs: np.ndarray,
    *,
    alpha_hat: float,
    mean_mu: float,
    robust: str,
    clusters: Any,
    obs_loglik: Any = None,
    theta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool, np.ndarray]:
    """Standard errors of an NB2 model whose last parameter is ln(alpha),
    the boundary flag and the covariance matrix behind them.

    At the boundary the covariance of the other parameters is taken with
    alpha held at its estimate (the Poisson limit, so they equal the
    zero-inflated / hurdle Poisson standard errors) and ln(alpha) gets NaN,
    which the result reports as a non-finite standard error.

    The optimiser stops anywhere along the flat ln(alpha) direction, and
    below about ``ln(alpha) = -20`` the NB2 log-density loses the digits a
    numerical Hessian needs (``lgamma(y + 1/alpha) - lgamma(1/alpha)``
    cancels). Given ``obs_loglik`` and ``theta``, the scores and Hessian of
    a boundary fit are therefore evaluated with ``ln(alpha)`` no lower
    than ``_LN_ALPHA_FLOOR_FACTOR`` times the boundary threshold, where
    the model is the Poisson limit to 1e-6 and the density is exact. The
    standard errors then do not depend on where the optimiser stopped.

    At the boundary the returned matrix has NaN in the ln(alpha) row and
    column.
    """
    if alpha_hat * mean_mu >= _DISPERSION_BOUNDARY:
        V = ml_vcov(inverse_information(H), score_obs, kind=robust, clusters=clusters)
        return se_from_vcov(V), False, V
    if obs_loglik is not None and theta is not None:
        floor = float(
            np.log(_DISPERSION_BOUNDARY * _LN_ALPHA_FLOOR_FACTOR / max(mean_mu, 1e-300))
        )
        if theta[-1] < floor:
            held = np.array(theta, dtype=float)
            held[-1] = floor
            score_obs, H = ml_scores_hessian(obs_loglik, held)
    V = ml_vcov(
        inverse_information(H[:-1, :-1]),
        score_obs[:, :-1],
        kind=robust,
        clusters=clusters,
    )
    k = V.shape[0]
    V_full = np.full((k + 1, k + 1), np.nan)
    V_full[:k, :k] = V
    return np.append(se_from_vcov(V), np.nan), True, V_full


def _settle_nb_boundary(
    obs_loglik: Any,
    theta: np.ndarray,
    score_obs: np.ndarray,
    H: np.ndarray,
    start: np.ndarray,
    X_count: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-solve an NB2 fit that reached the dispersion boundary with
    ln(alpha) held at the safe floor of :func:`_nb_standard_errors`.

    At the boundary the likelihood is flat in ln(alpha), so the Hessian is
    near singular and the Newton polish can push ln(alpha) towards -30 or
    beyond, where ``lgamma(y + 1/alpha) - lgamma(1/alpha)`` has lost its
    digits; how far it goes, and how much the other estimates move with
    it, depended on the platform (Windows CI, 2026-12-05). Holding
    ln(alpha) at the floor, where the model equals its Poisson limit to
    1e-6, leaves a well-conditioned problem whose maximum does not depend
    on the platform. Interior fits are returned unchanged.
    """
    mean_mu = float(
        np.mean(np.exp(np.clip(X_count @ theta[: X_count.shape[1]], -20, 20)))
    )
    if float(np.exp(theta[-1])) * mean_mu >= _DISPERSION_BOUNDARY:
        return theta, score_obs, H
    floor = float(
        np.log(_DISPERSION_BOUNDARY * _LN_ALPHA_FLOOR_FACTOR / max(mean_mu, 1e-300))
    )

    def held(t: np.ndarray) -> np.ndarray:
        full = np.concatenate([t, np.full(1, floor, dtype=t.dtype)])
        return np.asarray(obs_loglik(full))

    best, best_ll = None, -np.inf
    for t0 in (
        np.asarray(start[:-1], dtype=float),
        np.asarray(theta[:-1], dtype=float),
    ):
        if not np.all(np.isfinite(t0)):
            continue
        t, _, _, _ = ml_newton_polish(held, t0, extrapolate=False)
        with np.errstate(all="ignore"):
            ll = float(np.sum(np.real(held(t))))
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = t, ll
    if best is None:
        return theta, score_obs, H
    settled = np.append(best, floor)
    score_obs, H = ml_scores_hessian(obs_loglik, settled)
    return settled, score_obs, H


def _model_based_se(
    H: np.ndarray,
    score_obs: np.ndarray,
    se: np.ndarray,
    robust: str,
    nb_args: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Model-based (OIM) standard errors for the flat-likelihood check.

    A sandwich hides a flat direction: along it the scores are ~0, so the
    meat is ~0 and the robust standard error stays moderate (Cameron and
    Trivedi's recreational trips, hurdle ``FC3``: robust 1.0, OIM 1.5e7).
    The check therefore reads the inverse information whatever ``robust=``
    asks for; the reported standard errors are unchanged.
    """
    if robust == "nonrobust":
        return np.asarray(se, dtype=float)
    if nb_args is not None:
        return np.asarray(
            _nb_standard_errors(
                H, score_obs, robust="nonrobust", clusters=None, **nb_args
            )[0],
            dtype=float,
        )
    return np.asarray(
        se_from_vcov(ml_vcov(inverse_information(H), kind="nonrobust")), dtype=float
    )


def _warn_flat_terms(
    se: pd.Series,
    function: str,
    pi_hat: Optional[np.ndarray] = None,
    inflate_names: Optional[List[str]] = None,
    model_se: Optional[np.ndarray] = None,
) -> bool:
    """Warn when the likelihood is flat along some coefficient; return
    whether it warned.

    Under quasi-complete separation in the binary part a coefficient runs
    off towards infinity and its standard error explodes (R ``pscl``
    prints ~2e4 at its looser stopping rule, the exact optimum gives far
    more). The other coefficients are unaffected, so the fit is returned,
    but the term is named rather than left for the reader to spot.

    How large the standard error gets depends on where the search stops
    along the flat direction, which differs across BLAS builds. When the
    fitted inflation probabilities are given, a fit that expects fewer
    than ``1e-3`` structural zeros in the whole sample (or fewer than
    that many non-structural observations) is flat along the inflation
    intercept whatever the reported standard error is.
    """
    flat = [str(name) for name, v in se.items() if np.isfinite(v) and v > 1e4]
    if model_se is not None:
        # the model-based SE: a sandwich can be moderate along a flat ridge
        for name, v in zip(se.index, np.asarray(model_se, dtype=float)):
            if np.isfinite(v) and v > 1e4 and str(name) not in flat:
                flat.append(str(name))
    if pi_hat is not None and inflate_names:
        pi = np.asarray(pi_hat, dtype=float)
        if min(float(pi.sum()), float((1.0 - pi).sum())) < 1e-3:
            head = str(inflate_names[0])
            if head not in flat:
                flat.append(head)
    if flat:
        import warnings

        from ..exceptions import ConvergenceWarning
        from ._zi_predict import _new_label

        # the labels the result carries (inflate:z, hurdle:Intercept ...)
        shown = [_new_label(name, function.startswith("hurdle")) for name in flat]
        warnings.warn(
            f"{function}: the likelihood is flat along {shown} (model-based "
            "standard error above 1e4, or no structural zeros expected; a "
            "robust standard error can look moderate there), which is what "
            "quasi-complete separation in the zero / hurdle part looks like. "
            "Those coefficients are not "
            "identified; the remaining estimates and standard errors are "
            "unaffected. Drop or recode the separating regressor to remove "
            "the term.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return bool(flat)


def _convergence(
    opt_result: Any,
    score_obs: np.ndarray,
    H: np.ndarray,
    function: str,
    *,
    flat_warned: bool,
    drop_last: bool = False,
) -> bool:
    """Convergence of the reported (Newton-polished) estimates.

    The BFGS start's own flag described where BFGS stopped, not the
    polished optimum that is reported: on a flat ridge of the inflation
    equation it said ``False`` for an exact maximum (scaled gradient 1e-27).
    The polished point counts as converged when its Hessian is negative
    definite and its scaled gradient is below Stata's ``nrtolerance``. With
    the NB2 dispersion at its boundary (``drop_last``) the flat
    ``ln(alpha)`` direction is left out of the check. A fit that is not
    converged warns, unless the flat-likelihood warning already named it.
    """
    from ._optim_helpers import newton_convergence

    S, Hm = (score_obs[:, :-1], H[:-1, :-1]) if drop_last else (score_obs, H)
    converged = bool(robust_convergence(opt_result)[0]) or newton_convergence(S, Hm)[0]
    if not converged and not flat_warned:
        import warnings

        from ..exceptions import ConvergenceWarning

        warnings.warn(
            f"{function}: the maximisation did not converge (the Hessian at the "
            "reported estimates is not negative definite or the scaled "
            "gradient exceeds 1e-5); model_info['converged'] is False. Treat "
            "the estimates and standard errors as unreliable.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return converged


def _warn_limit(
    limit: ZILimit, function: str, names: List[str], n: int
) -> Tuple[str, List[str]]:
    """Name the coefficients without a finite estimate and say what the fit
    is instead; returns the verdict and the labels."""
    from ..exceptions import ConvergenceWarning
    from ..exceptions import warn as _sp_warn
    from ._zi_predict import _new_label

    terms = [_new_label(str(v), False) for v, u in zip(names, limit.unbounded) if u]
    plain = "Poisson" if function == "zip_model" else "negative binomial"
    verdict = "quasi-complete" if limit.n_mixed else "complete"
    parts = []
    if limit.n_empty:
        parts.append(
            f"in {limit.n_empty} observations the count mean goes to zero: the "
            "count regressors separate a group in which every count is zero"
        )
    if limit.n_certain and limit.n_pure:
        parts.append(
            f"{limit.n_certain} observations are structural zeros with "
            f"probability one and {limit.n_pure} with probability zero"
        )
    elif limit.n_certain:
        parts.append(
            f"{limit.n_certain} observations are structural zeros with probability one"
        )
    elif limit.n_mixed and limit.n_pure:
        parts.append(
            f"in {limit.n_pure} observations the probability of a structural zero is 0"
        )
    if limit.n_pure and not limit.n_mixed:
        parts.append(
            "no structural zeros are expected in the other observations, whose "
            f"fit is the {plain} regression"
            if limit.n_certain or limit.n_empty
            else "no structural zeros are expected in any observation, and the "
            f"fit is the {plain} regression"
        )
    kind = "Complete" if verdict == "complete" else "Quasi-complete"
    what = f"{kind} separation of {n - limit.n_mixed} of {n} rows: " + "; ".join(parts)
    _sp_warn(
        ConvergenceWarning,
        f"{function}: the likelihood is flat along {terms}. "
        f"{what}. The listed coefficients have no finite estimate: their "
        "values mark the direction and their standard errors, of order 1e6, "
        "the absence of information; do not interpret them. The remaining "
        "estimates, standard errors and the log likelihood are those of the "
        "limit and do not depend on where a search would have stopped.",
        recovery_hint=(
            "Drop or recode the separating regressors of the listed terms."
            if limit.n_mixed or limit.n_certain or limit.n_empty
            else f"Report the {plain} regression: the data show no excess zeros."
        ),
        diagnostics={
            "separation": verdict,
            "separated_terms": terms,
            "n_structural_zeros": limit.n_certain,
            "n_empty_counts": limit.n_empty,
            "n_count_only": limit.n_pure,
            "n_zero_inflated": limit.n_mixed,
        },
        stacklevel=external_stacklevel() + 1,
    )
    return verdict, terms


def _log_poisson_pmf(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Log P(Y=y | mu) for Poisson, vectorized."""
    return _as_float_array(
        y * np.log(np.maximum(mu, 1e-20)) - mu - special.gammaln(y + 1)
    )


def _log_nb2_pmf(y: np.ndarray, mu: np.ndarray, alpha: Any) -> np.ndarray:
    """
    Log P(Y=y | mu, alpha) for NB2 parameterization (NB1 when ``alpha`` is
    ``delta / mu``, one value per row).

    Var(Y) = mu + alpha * mu^2.  Let r = 1/alpha.
    P(Y=y) = Gamma(y+r)/(Gamma(r)*y!) * (r/(r+mu))^r * (mu/(r+mu))^y
    """
    r = 1.0 / np.maximum(alpha, 1e-10)
    # accurate as alpha -> 0 (see _nb_loglik)
    return _as_float_array(nb_log_pmf(y, np.maximum(mu, 1e-20), r))


def _require_plain_columns(data: pd.DataFrame, names: List[str], function: str) -> None:
    """Every regressor of this family is a column of ``data``.

    The zero-inflated / hurdle estimators read names as columns; a patsy
    term (``C(g)``, ``x1:x2``) or a misspelled ``inflate=`` name used to end
    in a bare pandas ``KeyError``.
    """
    missing = [str(v) for v in names if v not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{function}: {missing} not found among the columns of data. "
            "A regressor is a column name, a factor C(g) / i.g, an "
            "expression I(x**2) or an interaction x1:x2; other formula "
            "syntax (x1*x2, - 1, C(g, Treatment(...))) is not expanded.",
            recovery_hint=(
                "Check the spelling, or build the term as a column first "
                "(pd.get_dummies for a factor, a product for an interaction)."
            ),
            diagnostics={"missing": missing},
        )


def _formula_terms(formula: str, function: str) -> Tuple[str, List[str]]:
    """Outcome and regressors of ``y ~ a + C(g) + I(a**2) + a:b``.

    ``parse_formula`` reads names, not terms, so a formula with a call or
    an interaction is split here on the ``+`` signs outside parentheses.
    """
    refuse_no_intercept(formula, function)
    parsed = parse_formula(formula)
    rhs = formula.split("~", 1)[1] if "~" in formula else ""
    if "(" not in rhs and ":" not in rhs:
        return str(parsed["dependent"]), [str(v) for v in parsed["exogenous"]]
    terms: List[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(rhs):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "+" and depth == 0:
            terms.append(rhs[start:i].strip())
            start = i + 1
    terms.append(rhs[start:].strip())
    return str(parsed["dependent"]), [t for t in terms if t and t != "1"]


def _expand_terms(
    data: pd.DataFrame, names: List[str], function: str
) -> Tuple[pd.DataFrame, List[str]]:
    """Build the columns of ``C(g)`` / ``i.g`` / ``I(expr)`` / ``a:b``
    entries, as the ``covariates=`` lists of the library do.

    Entries that name a column are left alone (a text column is still
    refused by ``refuse_label_columns``: a factor has to be written
    ``C(col)``). Returns the frame, with the new columns, and the list
    with each term replaced by its column name(s).
    """
    if all(v in data.columns for v in names):
        return data, names
    from ..core._covariates import (
        _factor_column,
        expand_categorical_covariates,
        expand_term_covariates,
    )

    data, names = expand_term_covariates(data, names, function=function)
    out: List[str] = []
    for entry in names:
        if entry in data.columns or _factor_column(entry) is None:
            out.append(entry)
            continue
        data, cols, _ = expand_categorical_covariates(data, [entry], function=function)
        out.extend(str(c) for c in cols)
    return data, out


def _complete_rows(data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Rows of ``data[columns]`` without a missing value; their positions
    in ``data`` are left in ``attrs['row_pos']`` so that a cluster column
    is taken by position (index labels may repeat)."""
    sub = data[columns]
    keep = sub.notna().all(axis=1).to_numpy()
    df = sub.loc[keep]
    df.attrs["row_pos"] = np.flatnonzero(keep)
    return df


def _omit_collinear(
    X: np.ndarray, names: List[str], function: str
) -> Tuple[np.ndarray, List[str], List[Dict[str, str]]]:
    """Drop dependent columns with a note, as the other ML estimators do."""
    from ..core._collinear import drop_collinear

    X, names, omitted, _ = drop_collinear(X, names, function, stacklevel=5)
    return X, names, omitted


def _build_matrices(
    data: Optional[pd.DataFrame],
    formula: Optional[str],
    y: Optional[str],
    x: Optional[List[str]],
    inflate: Optional[List[str]],
    function: str = "zip_model",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], str, pd.DataFrame]:
    """
    Parse inputs and return
    (Y, X_count, X_inflate, count_names, inflate_names, dep_var, df).

    X matrices include a constant column. Collinear regressors are omitted
    from each equation; the records are left in ``df.attrs['omitted']``.
    """
    if data is None:
        raise ValueError("`data` must be provided.")
    if formula is not None:
        refuse_bar_block(
            formula,
            f"sp.{function}",
            "Regressors of the inflation equation go in inflate=[...] (R's "
            "pscl writes them after the bar).",
        )
        dep_var, x_vars = _formula_terms(formula, function)
    else:
        if y is None or x is None:
            raise ValueError("Provide either `formula` or both `y` and `x`.")
        dep_var = y
        x_vars = list(x)

    from ._zi_design import equation_terms, record_levels

    if inflate is None:
        inflate_vars = list(x_vars)
    else:
        # ['1'] / ['Intercept'] / ['_cons']: the constant alone
        inflate_vars = equation_terms(inflate)

    raw_count, raw_inflate = list(x_vars), list(inflate_vars)
    levels = record_levels(data, raw_count + raw_inflate)
    data, x_vars = _expand_terms(data, x_vars, function)
    data, inflate_vars = _expand_terms(data, inflate_vars, function)

    all_vars = list(set([dep_var] + x_vars + inflate_vars))
    _require_plain_columns(data, [dep_var] + x_vars + inflate_vars, function)
    from ..core.utils import refuse_label_columns

    refuse_label_columns(
        data, list(dict.fromkeys(x_vars + inflate_vars)), function=function
    )
    df = _complete_rows(data, all_vars)

    Y = df[dep_var].values.astype(float)
    if np.any(Y < 0) or not np.all(Y == Y.astype(int)):
        raise ValueError("Dependent variable must contain non-negative integers.")
    Y = Y.astype(int)

    # Count equation design matrix (with constant)
    X_count = np.column_stack(
        [np.ones(len(df))] + [df[v].values.astype(float) for v in x_vars]
    )
    count_names = ["const"] + x_vars

    # Inflate equation design matrix (with constant)
    X_inflate = np.column_stack(
        [np.ones(len(df))] + [df[v].values.astype(float) for v in inflate_vars]
    )
    inflate_bare = ["const"] + list(inflate_vars)

    # A dependent regressor leaves the likelihood flat in one direction
    # (a constant column gave offsetting coefficients of order 1e4).
    X_count, count_names, om_c = _omit_collinear(X_count, count_names, function)
    # the note names the variable, as hurdle's zero equation does
    X_inflate, inflate_bare, om_i = _omit_collinear(X_inflate, inflate_bare, function)
    om_i = [{**o, "variable": f"inflate_{o['variable']}"} for o in om_i]
    inflate_names = [f"inflate_{v}" for v in inflate_bare]
    df.attrs["omitted"] = om_c + om_i
    # for predict(data): the terms, factor levels and kept columns
    df.attrs["zi_design"] = {
        "count_terms": raw_count,
        "zero_terms": raw_inflate,
        "zi_levels": levels,
        "count_columns": list(count_names),
        "zero_columns": [
            "const" if v == "inflate_const" else v[len("inflate_") :]
            for v in inflate_names
        ],
    }

    return Y, X_count, X_inflate, count_names, inflate_names, dep_var, df


#: SE kinds the zero-inflated / hurdle family implements.
_SE_KINDS = ("nonrobust", "robust", "hc0", "hc1", "cluster")


def _parse_se(robust: Any, cluster: Any, function: str) -> Tuple[str, Any]:
    """Resolve ``robust=`` / ``cluster=`` through the shared Stata grammar."""
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(robust, cluster, function=function, supported=_SE_KINDS)
    return req.kind, req.cluster


def _cluster_values(
    robust: str, cluster: Any, data: Optional[pd.DataFrame], df: pd.DataFrame
) -> Optional[np.ndarray]:
    """Cluster labels of the rows of ``df`` when ``robust == 'cluster'``."""
    if robust != "cluster":
        return None
    if data is None:
        raise ValueError("`data` must be provided for clustered SEs.")
    clusters = (
        df[cluster].values
        if cluster in df.columns
        else data[cluster].to_numpy()[df.attrs["row_pos"]]
    )
    require_two_clusters(clusters, "zip_model / zinb / hurdle")
    return np.asarray(clusters)


def _numerical_score(
    neg_loglik: Callable[[np.ndarray], float],
    theta: np.ndarray,
    n_obs: int,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute per-observation numerical score (gradient of log-lik contribution)."""
    # This is an approximation — compute gradient of total neg_loglik
    k = len(theta)
    grad = np.zeros(k)
    for j in range(k):
        theta_p = theta.copy()
        theta_m = theta.copy()
        theta_p[j] += eps
        theta_m[j] -= eps
        grad[j] = (neg_loglik(theta_p) - neg_loglik(theta_m)) / (2 * eps)
    return _as_float_array(grad)


def _vuong_test(
    loglik_model1: np.ndarray, loglik_model2: np.ndarray
) -> Dict[str, float]:
    """
    Vuong (1989) non-nested likelihood ratio test.

    H0: models are equivalent.
    V > 1.96 favours model 1; V < -1.96 favours model 2.

    Parameters
    ----------
    loglik_model1, loglik_model2 : array of per-obs log-likelihoods.

    Returns
    -------
    dict with vuong_stat, vuong_p.
    """
    m = loglik_model1 - loglik_model2
    n = len(m)
    m_bar = m.mean()
    s_m = m.std(ddof=1)
    if s_m < 1e-15:
        return {"vuong_stat": 0.0, "vuong_p": 1.0}
    V = np.sqrt(n) * m_bar / s_m
    p = 2 * stats.norm.sf(np.abs(V))
    return {"vuong_stat": float(V), "vuong_p": float(p)}


# ===================================================================
# ZIP — Zero-Inflated Poisson
# ===================================================================


@records_call("zip_model")
@accepts_aliases(vce="robust")
@markout_clusters
def zip_model(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    inflate: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Zero-Inflated Poisson (ZIP) regression via MLE.

    Two-part model:
      - Inflate equation: logit model for P(structural zero) = Λ(z'γ)
      - Count equation:  Poisson model with mean μ = exp(x'β)

    Equivalent to Stata's ``zip y x, inflate(z)``.

    Parameters
    ----------
    formula : str, optional
        Formula for the count equation, e.g. "y ~ x1 + x2". A term is a
        column name, a factor ``C(g)`` / ``i.g`` (first level omitted,
        columns ``g[T.level]``), an expression ``I(x**2)`` or an
        interaction ``x1:x2``; the same holds for the name lists.
    data : pd.DataFrame
        Dataset.
    y : str, optional
        Dependent variable name (alternative to formula).
    x : list of str, optional
        Count-equation regressors (alternative to formula).
    inflate : list of str, optional
        Inflation-equation regressors. Default: same as count regressors.
        ``['1']`` (or ``['Intercept']``, ``['_cons']``, ``[]``) fits a
        constant-only inflation equation, Stata ``inflate(_cons)``.
    robust : str, default "nonrobust"
        "nonrobust", "HC0", "HC1", etc.
    cluster : str, optional
        Cluster variable name for clustered standard errors.
    maxiter : int, default 200
        Maximum iterations for optimizer.
    tol : float, default 1e-8
        Convergence tolerance.
    alpha : float, default 0.05
        Significance level for confidence intervals.

    Returns
    -------
    EconometricResults
        Coefficients for both equations, Vuong test, diagnostics.
        ``diagnostics['vuong_stat']`` compares the fit with a Poisson
        regression fitted on its own. Read it as a description of fit,
        not as a test for zero inflation: the two models are nested on a
        boundary and the statistic is not standard normal under the null
        [@wilson2015misuse].
        ``vcov()`` is the full covariance of both equations (Stata
        ``e(V)``); ``predict()`` gives the expected count, ``Pr(y = 0)``,
        the structural-zero probability and the count-part mean (see
        :meth:`TwoPartCountResults.predict`).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> age = rng.normal(0, 1, n)
    >>> chronic = rng.integers(0, 2, n)
    >>> visits = rng.poisson(np.exp(0.5 + 0.3 * age))
    >>> visits[rng.random(n) < 0.3] = 0  # excess structural zeros
    >>> df = pd.DataFrame({'visits': visits, 'age': age, 'chronic': chronic})
    >>> result = sp.zip_model(data=df, y='visits', x=['age'],
    ...                       inflate=['chronic'])
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(result.model_info['model_type'] == 'zip')
    True

    Notes
    -----
    Log-likelihood for ZIP:

    .. math::
        y_i = 0: \\log[\\pi_i + (1-\\pi_i) e^{-\\mu_i}]
        y_i > 0: \\log(1-\\pi_i) + y_i \\log\\mu_i - \\mu_i - \\log(y_i!)

    where π_i = Λ(z_i'γ) and μ_i = exp(x_i'β).

    **Separation.** When the inflation regressors single out rows that are all
    zeros, or rows without excess zeros, some coefficients have no finite
    estimate: the likelihood rises towards a limit it never reaches. The fit
    reported is that limit, the maximum of the model in which the separated
    rows are structural zeros with probability one or zero. The remaining
    estimates and standard errors are those Stata gives when the separated
    coefficients are held there with ``constraints()``. A ``ConvergenceWarning``
    names the terms; ``model_info['separation']`` is ``None``,
    ``'quasi-complete'`` or ``'complete'`` and ``model_info['separated_terms']``
    lists them. Their values mark a direction and their standard errors, of
    order 1e6, the absence of information. Without excess zeros the fit is the
    Poisson regression.

    See Lambert (1992, *Technometrics*).
    """
    robust, cluster = _parse_se(robust, cluster, "zip_model")
    Y, X_count, X_inflate, count_names, inflate_names, dep_var, df = _build_matrices(
        data, formula, y, x, inflate, "zip_model"
    )
    n = len(Y)
    k_count = X_count.shape[1]
    k_inflate = X_inflate.shape[1]
    k_total = k_count + k_inflate

    # --- Negative log-likelihood ---
    def neg_loglik(theta: np.ndarray) -> float:
        beta = theta[:k_count]
        gamma = theta[k_count:]

        mu = np.exp(np.clip(X_count @ beta, -20, 20))
        pi = _logit(X_inflate @ gamma)

        # y == 0
        zero_mask = Y == 0
        ll = np.zeros(n)
        ll[zero_mask] = np.log(
            np.maximum(
                pi[zero_mask] + (1 - pi[zero_mask]) * np.exp(-mu[zero_mask]), 1e-20
            )
        )
        # y > 0
        pos_mask = ~zero_mask
        ll[pos_mask] = np.log(np.maximum(1 - pi[pos_mask], 1e-20)) + _log_poisson_pmf(
            Y[pos_mask], mu[pos_mask]
        )
        return float(-ll.sum())

    def neg_loglik_obs(theta: np.ndarray) -> np.ndarray:
        """Per-observation negative log-likelihood (for robust SE)."""
        beta = theta[:k_count]
        gamma = theta[k_count:]
        mu = np.exp(np.clip(X_count @ beta, -20, 20))
        pi = _logit(X_inflate @ gamma)
        zero_mask = Y == 0
        ll = np.zeros(n)
        ll[zero_mask] = np.log(
            np.maximum(
                pi[zero_mask] + (1 - pi[zero_mask]) * np.exp(-mu[zero_mask]), 1e-20
            )
        )
        pos_mask = ~zero_mask
        ll[pos_mask] = np.log(np.maximum(1 - pi[pos_mask], 1e-20)) + _log_poisson_pmf(
            Y[pos_mask], mu[pos_mask]
        )
        return _as_float_array(ll)

    # --- Initial values ---
    # Count: log-linear OLS on log(y+1)
    beta0 = _lstsq(X_count, np.log(Y + 1), rcond=None)[0]
    gamma0 = np.zeros(k_inflate)

    theta0 = np.concatenate([beta0, gamma0])

    # --- Optimise ---
    # The likelihood can have several local maxima: also start from the
    # Poisson fit, with no inflation and with a logit of the zeros, and
    # keep the best (the first start unless another is better).
    from ._zi_starts import logit_start, minimize_from_starts
    from .count import _poisson_irls

    beta_pois = _poisson_irls(Y.astype(float), X_count, tol=1e-8)[0]
    starts = [
        theta0,
        np.concatenate([beta_pois, gamma0]),
        np.concatenate([beta_pois, logit_start((Y == 0).astype(float), X_inflate)]),
    ]
    result = minimize_from_starts(
        neg_loglik,
        starts,
        maxiter,
        tol,
        units=np.concatenate(
            [
                column_scales(X_count, centred=True),
                column_scales(X_inflate, centred=True),
            ]
        ),
    )

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation ZIP log-likelihood; complex-step safe."""
        mu = np.exp(X_count @ theta[:k_count])
        zg = X_inflate @ theta[k_count:]
        log_pi, log_1mpi = _log_expit(zg), _log_expit(-zg)
        positive = log_1mpi + Y * np.log(mu) - mu - special.gammaln(Y + 1)
        zero = _logaddexp(log_pi, log_1mpi - mu)
        return np.where(Y == 0, zero, positive)

    clusters = _cluster_values(robust, cluster, data, df)

    # Inflation coefficients that run off to infinity: there is no maximum to
    # polish towards, and the fit is that of the limit model (_zi_limit).
    start = _as_float_array(result.x)
    limit, start = limit_fit(
        Y,
        X_count,
        X_inflate,
        start,
        nb=False,
        robust=robust,
        clusters=clusters,
        starts=starts,
    )
    if limit is None:
        # Exact Newton steps from the BFGS solution; the same call returns the
        # observed information and per-observation scores by complex-step
        # differentiation, replacing a second-difference Hessian and a central-
        # difference score that each carried ~1e-5 relative error.
        theta_hat, score_obs, H, _ = ml_newton_polish(obs_loglik, start)
        ll_zip_obs = np.real(obs_loglik(theta_hat))
        V = ml_vcov(inverse_information(H), score_obs, kind=robust, clusters=clusters)
        se = se_from_vcov(V)
    else:
        theta_hat, ll_zip_obs = limit.theta, limit.llobs
        V, se = limit.vcov, limit.se
    beta_hat = theta_hat[:k_count]
    gamma_hat = theta_hat[k_count:]
    ll_zip = float(np.sum(ll_zip_obs))

    # --- Vuong test: ZIP vs plain Poisson ---
    mu_hat = np.exp(np.clip(X_count @ beta_hat, -20, 20))
    pi_hat = _logit(X_inflate @ gamma_hat)

    # The comparison model is the Poisson regression fitted on its own. Before
    # 1.39 the Poisson density was evaluated at the ZIP count coefficients,
    # which is not a maximum of the Poisson likelihood and overstated the
    # statistic in favour of ZIP.
    from .count import _poisson_irls

    mu_poisson = _poisson_irls(Y, X_count, tol=1e-12)[1]
    ll_poisson_obs = _log_poisson_pmf(Y, mu_poisson)
    vuong = _vuong_test(ll_zip_obs, ll_poisson_obs)

    # --- Predicted values ---
    pred_structural_zero = pi_hat
    pred_count = mu_hat
    pred_overall = (1 - pi_hat) * mu_hat

    # --- Assemble results ---
    all_names = count_names + inflate_names
    params = pd.Series(theta_hat, index=all_names)
    std_errors = pd.Series(se, index=all_names)
    separation: Optional[str] = None
    separated_terms: List[str] = []
    if limit is None:
        flat_warned = _warn_flat_terms(
            std_errors,
            "zip_model",
            pi_hat,
            inflate_names,
            model_se=_model_based_se(H, score_obs, se, robust),
        )
        converged = _convergence(
            result, score_obs, H, "zip_model", flat_warned=flat_warned
        )
    else:
        separation, separated_terms = _warn_limit(limit, "zip_model", all_names, n)
        converged = limit.converged

    model_info = {
        "model_type": "zip",
        "method": "Zero-Inflated Poisson (MLE)",
        "dependent_var": dep_var,
        "ll": ll_zip,
        "aic": -2 * ll_zip + 2 * k_total,
        "bic": -2 * ll_zip + np.log(n) * k_total,
        "vuong_stat": vuong["vuong_stat"],
        "vuong_p": vuong["vuong_p"],
        "converged": converged,
        "separation": separation,
        "separated_terms": separated_terms,
        "robust": robust if cluster is None else f"cluster({cluster})",
        "n_zeros": int((Y == 0).sum()),
        "pct_zeros": float((Y == 0).mean() * 100),
        "omitted": list(df.attrs.get("omitted", [])),
    }

    data_info = {
        "n_obs": n,
        "nobs": n,
        "y": Y,
        "llobs": ll_zip_obs,
        "dependent_var": dep_var,
        "df_resid": n - k_total,
        # Likelihood-based: z / chi2 inference, as Stata's zip / zinb.
        "inference": "z",
        "k_count": k_count,
        "k_inflate": k_inflate,
        "count_names": count_names,
        "inflate_names": inflate_names,
        # full covariance of params (Stata e(V)), labelled by var_names
        "var_cov": V,
        # without the placeholder variance of the separated coefficients, for
        # the variance of predictions, which do not depend on them
        "var_cov_estimable": V if limit is None else limit.vcov_estimable,
        "var_names": list(all_names),
        "X_count": X_count,
        "X_zero": X_inflate,
        **df.attrs["zi_design"],
    }

    fitted_arrays = {
        "predicted_structural_zero": pred_structural_zero,
        "predicted_count": pred_count,
        "predicted_overall": pred_overall,
    }
    data_info.update(fitted_arrays)
    # scalars only: the fitted-value vectors are in data_info (since 1.41
    # no longer reachable through diagnostics)
    diagnostics: Dict[str, Any] = {
        "vuong_stat": vuong["vuong_stat"],
        "vuong_p": vuong["vuong_p"],
        "ll": ll_zip,
        "aic": model_info["aic"],
        "bic": model_info["bic"],
        # the same three under the names the other count models use
        "Log-Likelihood": ll_zip,
        "AIC": model_info["aic"],
        "BIC": model_info["bic"],
    }

    model_info["alpha"] = alpha
    data_info["zi_kind"] = "zip"
    return TwoPartCountResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def _compute_zip_score_obs(
    theta: np.ndarray,
    Y: np.ndarray,
    X_count: np.ndarray,
    X_inflate: np.ndarray,
    k_count: int,
    n: int,
) -> np.ndarray:
    """Compute per-observation score for ZIP (numerical)."""
    k_total = len(theta)
    eps = 1e-5
    score = np.zeros((n, k_total))

    beta = theta[:k_count]
    gamma = theta[k_count:]
    mu = np.exp(np.clip(X_count @ beta, -20, 20))
    pi = _logit(X_inflate @ gamma)

    zero_mask = Y == 0
    pos_mask = ~zero_mask

    # Per-obs log-likelihood
    ll_obs = np.zeros(n)
    ll_obs[zero_mask] = np.log(
        np.maximum(pi[zero_mask] + (1 - pi[zero_mask]) * np.exp(-mu[zero_mask]), 1e-20)
    )
    ll_obs[pos_mask] = np.log(np.maximum(1 - pi[pos_mask], 1e-20)) + _log_poisson_pmf(
        Y[pos_mask], mu[pos_mask]
    )

    for j in range(k_total):
        theta_p = theta.copy()
        theta_m = theta.copy()
        theta_p[j] += eps
        theta_m[j] -= eps

        beta_p = theta_p[:k_count]
        gamma_p = theta_p[k_count:]
        mu_p = np.exp(np.clip(X_count @ beta_p, -20, 20))
        pi_p = _logit(X_inflate @ gamma_p)
        ll_p = np.zeros(n)
        ll_p[zero_mask] = np.log(
            np.maximum(
                pi_p[zero_mask] + (1 - pi_p[zero_mask]) * np.exp(-mu_p[zero_mask]),
                1e-20,
            )
        )
        ll_p[pos_mask] = np.log(
            np.maximum(1 - pi_p[pos_mask], 1e-20)
        ) + _log_poisson_pmf(Y[pos_mask], mu_p[pos_mask])

        beta_m = theta_m[:k_count]
        gamma_m = theta_m[k_count:]
        mu_m = np.exp(np.clip(X_count @ beta_m, -20, 20))
        pi_m = _logit(X_inflate @ gamma_m)
        ll_m = np.zeros(n)
        ll_m[zero_mask] = np.log(
            np.maximum(
                pi_m[zero_mask] + (1 - pi_m[zero_mask]) * np.exp(-mu_m[zero_mask]),
                1e-20,
            )
        )
        ll_m[pos_mask] = np.log(
            np.maximum(1 - pi_m[pos_mask], 1e-20)
        ) + _log_poisson_pmf(Y[pos_mask], mu_m[pos_mask])

        score[:, j] = (ll_p - ll_m) / (2 * eps)

    return _as_float_array(score)


# ===================================================================
# ZINB — Zero-Inflated Negative Binomial
# ===================================================================


@records_call("zinb")
@accepts_aliases(vce="robust")
@markout_clusters
def zinb(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    inflate: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Zero-Inflated Negative Binomial (ZINB) regression via MLE.

    Two-part model:
      - Inflate equation: logit for P(structural zero) = Λ(z'γ)
      - Count equation:  NB2 with mean μ = exp(x'β), Var = μ + α·μ²

    Equivalent to Stata's ``zinb y x, inflate(z)``.

    Parameters
    ----------
    formula : str, optional
        Formula for the count equation. A term is a
        column name, a factor ``C(g)`` / ``i.g`` (first level omitted,
        columns ``g[T.level]``), an expression ``I(x**2)`` or an
        interaction ``x1:x2``; the same holds for the name lists.
    data : pd.DataFrame
        Dataset.
    y : str, optional
        Dependent variable name.
    x : list of str, optional
        Count-equation regressors.
    inflate : list of str, optional
        Inflation-equation regressors. Default: same as count regressors.
        ``['1']`` (or ``['Intercept']``, ``['_cons']``, ``[]``) fits a
        constant-only inflation equation, Stata ``inflate(_cons)``.
    robust : str, default "nonrobust"
        Standard error type.
    cluster : str, optional
        Cluster variable name.
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        Coefficients for count, inflate, and dispersion parameter.
        ``vcov()`` is their full covariance, ``ln_alpha`` included (Stata
        ``e(V)``); ``predict()`` as after ``zip_model``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> age = rng.normal(0, 1, n)
    >>> chronic = rng.integers(0, 2, n)
    >>> visits = rng.poisson(np.exp(0.5 + 0.3 * age))
    >>> visits[rng.random(n) < 0.3] = 0  # excess structural zeros
    >>> df = pd.DataFrame({'visits': visits, 'age': age, 'chronic': chronic})
    >>> result = sp.zinb(data=df, y='visits', x=['age'],
    ...                  inflate=['chronic'])
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(result.model_info['model_type'] == 'zinb')
    True

    Notes
    -----
    The NB2 parameterization uses dispersion parameter α so that
    Var(Y|μ) = μ + α·μ². When α → 0 the model collapses to ZIP.

    **Separation.** When the inflation regressors single out rows that are all
    zeros, or rows without excess zeros, some coefficients have no finite
    estimate: the likelihood rises towards a limit it never reaches. The fit
    reported is that limit, the maximum of the model in which the separated
    rows are structural zeros with probability one or zero. The remaining
    estimates and standard errors are those Stata gives when the separated
    coefficients are held there with ``constraints()``. A ``ConvergenceWarning``
    names the terms; ``model_info['separation']`` is ``None``,
    ``'quasi-complete'`` or ``'complete'`` and ``model_info['separated_terms']``
    lists them. Their values mark a direction and their standard errors, of
    order 1e6, the absence of information. Without excess zeros the fit is the
    negative binomial regression.

    See Cameron & Trivedi (2013, Ch. 4).
    """
    robust, cluster = _parse_se(robust, cluster, "zinb")
    Y, X_count, X_inflate, count_names, inflate_names, dep_var, df = _build_matrices(
        data, formula, y, x, inflate, "zinb"
    )
    n = len(Y)
    k_count = X_count.shape[1]
    k_inflate = X_inflate.shape[1]
    # theta = [beta, gamma, log_alpha]
    k_total = k_count + k_inflate + 1

    def neg_loglik(theta: np.ndarray) -> float:
        beta = theta[:k_count]
        gamma = theta[k_count : k_count + k_inflate]
        log_alpha = theta[-1]
        disp = np.exp(np.clip(log_alpha, -10, 10))

        mu = np.exp(np.clip(X_count @ beta, -20, 20))
        pi = _logit(X_inflate @ gamma)

        zero_mask = Y == 0
        ll = np.zeros(n)

        # NB2 pmf at y=0
        nb_zero = _log_nb2_pmf(np.zeros_like(mu[zero_mask]), mu[zero_mask], disp)
        ll[zero_mask] = np.log(
            np.maximum(pi[zero_mask] + (1 - pi[zero_mask]) * np.exp(nb_zero), 1e-20)
        )

        pos_mask = ~zero_mask
        ll[pos_mask] = np.log(np.maximum(1 - pi[pos_mask], 1e-20)) + _log_nb2_pmf(
            Y[pos_mask], mu[pos_mask], disp
        )
        return float(-ll.sum())

    def neg_loglik_obs(theta: np.ndarray) -> np.ndarray:
        beta = theta[:k_count]
        gamma = theta[k_count : k_count + k_inflate]
        log_alpha = theta[-1]
        disp = np.exp(np.clip(log_alpha, -10, 10))
        mu = np.exp(np.clip(X_count @ beta, -20, 20))
        pi = _logit(X_inflate @ gamma)
        zero_mask = Y == 0
        ll = np.zeros(n)
        nb_zero = _log_nb2_pmf(np.zeros_like(mu[zero_mask]), mu[zero_mask], disp)
        ll[zero_mask] = np.log(
            np.maximum(pi[zero_mask] + (1 - pi[zero_mask]) * np.exp(nb_zero), 1e-20)
        )
        pos_mask = ~zero_mask
        ll[pos_mask] = np.log(np.maximum(1 - pi[pos_mask], 1e-20)) + _log_nb2_pmf(
            Y[pos_mask], mu[pos_mask], disp
        )
        return _as_float_array(ll)

    # Initial values
    beta0 = _lstsq(X_count, np.log(Y + 1), rcond=None)[0]
    gamma0 = np.zeros(k_inflate)
    log_alpha0 = np.array([0.0])  # alpha = 1 initial guess
    theta0 = np.concatenate([beta0, gamma0, log_alpha0])

    # The likelihood can have several local maxima (McNulty's absenteeism
    # data: -2811.613 from this start, -2811.329 in Stata). Also start from
    # the NB2 fit, with no inflation and with a logit of the zeros, and
    # keep the best (the first start unless another is better).
    from ._negbin import negbin_joint
    from ._zi_starts import logit_start, minimize_from_starts
    from .count import _nb2_fit

    b_nb, _, a_nb, _, _ = _nb2_fit(Y, X_count)
    nb = negbin_joint(Y, X_count, None, b_nb, a_nb, nb2=True)
    ln_a_nb = np.array([np.log(max(float(nb.dispersion), 1e-8))])
    starts = [
        theta0,
        np.concatenate([nb.beta, gamma0, ln_a_nb]),
        np.concatenate(
            [nb.beta, logit_start((Y == 0).astype(float), X_inflate), ln_a_nb]
        ),
    ]
    result = minimize_from_starts(
        neg_loglik,
        starts,
        maxiter,
        tol,
        units=np.concatenate(
            [
                column_scales(X_count, centred=True),
                column_scales(X_inflate, centred=True),
                np.ones(1),
            ]
        ),
    )

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation ZINB (NB2) log-likelihood; complex-step safe."""
        mu = np.exp(X_count @ theta[:k_count])
        zg = X_inflate @ theta[k_count : k_count + k_inflate]
        log_pi, log_1mpi = _log_expit(zg), _log_expit(-zg)
        m = np.exp(-theta[-1])  # 1 / alpha
        log_nb_zero = nb_log_pmf_zero(mu, m)
        log_nb = nb_log_pmf(Y, mu, m)
        zero = _logaddexp(log_pi, log_1mpi + log_nb_zero)
        return np.where(Y == 0, zero, log_1mpi + log_nb)

    clusters = _cluster_values(robust, cluster, data, df)

    # Inflation coefficients that run off to infinity: see zip_model.
    start = _as_float_array(result.x)
    limit, start = limit_fit(
        Y,
        X_count,
        X_inflate,
        start,
        nb=True,
        robust=robust,
        clusters=clusters,
        starts=starts,
    )
    if limit is None:
        # Exact Newton steps from the BFGS solution; the same call returns the
        # observed information and per-observation scores by complex-step
        # differentiation (see zip_model).
        theta_hat, score_obs, H, _ = ml_newton_polish(obs_loglik, start)
        theta_hat, score_obs, H = _settle_nb_boundary(
            obs_loglik, theta_hat, score_obs, H, start, X_count
        )
        ll_zinb_obs = np.real(obs_loglik(theta_hat))
    else:
        theta_hat, ll_zinb_obs = limit.theta, limit.llobs
    beta_hat = theta_hat[:k_count]
    gamma_hat = theta_hat[k_count : k_count + k_inflate]
    alpha_hat = float(np.exp(theta_hat[-1]))
    ll_zinb = float(np.sum(ll_zinb_obs))

    # Standard errors
    mu_hat = np.exp(np.clip(X_count @ beta_hat, -20, 20))
    if limit is None:
        se, dispersion_at_boundary, V = _nb_standard_errors(
            H,
            score_obs,
            alpha_hat=alpha_hat,
            mean_mu=float(np.mean(mu_hat)),
            robust=robust,
            clusters=clusters,
            obs_loglik=obs_loglik,
            theta=theta_hat,
        )
    else:
        se, dispersion_at_boundary, V = limit.se, limit.at_boundary, limit.vcov

    # Vuong test: ZINB vs plain NB
    # The comparison model is the NB2 regression fitted on its own (see
    # zip_model).
    # (``nb`` is the NB2 fit computed for the starting values)
    ll_nb_obs = _log_nb2_pmf(Y, nb.mu, float(nb.dispersion))
    vuong = _vuong_test(ll_zinb_obs, ll_nb_obs)

    # Predicted values
    pi_hat = _logit(X_inflate @ gamma_hat)
    pred_structural_zero = pi_hat
    pred_count = mu_hat
    pred_overall = (1 - pi_hat) * mu_hat

    # Assemble
    all_names = count_names + inflate_names + ["ln_alpha"]
    params = pd.Series(theta_hat, index=all_names)
    std_errors = pd.Series(se, index=all_names)
    separation: Optional[str] = None
    separated_terms: List[str] = []
    if limit is None:
        flat_warned = _warn_flat_terms(
            std_errors,
            "zinb",
            pi_hat,
            inflate_names,
            model_se=_model_based_se(
                H,
                score_obs,
                se,
                robust,
                nb_args=dict(
                    alpha_hat=float(np.exp(theta_hat[-1])),
                    mean_mu=float(np.mean(mu_hat)),
                    obs_loglik=obs_loglik,
                    theta=theta_hat,
                ),
            ),
        )
        converged = _convergence(
            result,
            score_obs,
            H,
            "zinb",
            flat_warned=flat_warned,
            drop_last=dispersion_at_boundary,
        )
    else:
        separation, separated_terms = _warn_limit(limit, "zinb", all_names, n)
        converged = limit.converged

    model_info = {
        "model_type": "zinb",
        # NB2 dispersion at alpha = 0: ln_alpha has no standard error and
        # the other standard errors hold alpha at its estimate.
        "dispersion_at_boundary": dispersion_at_boundary,
        "method": "Zero-Inflated Negative Binomial (MLE)",
        "dependent_var": dep_var,
        "ll": ll_zinb,
        "aic": -2 * ll_zinb + 2 * k_total,
        "bic": -2 * ll_zinb + np.log(n) * k_total,
        "alpha_dispersion": float(alpha_hat),
        "vuong_stat": vuong["vuong_stat"],
        "vuong_p": vuong["vuong_p"],
        "converged": converged,
        "separation": separation,
        "separated_terms": separated_terms,
        "robust": robust if cluster is None else f"cluster({cluster})",
        "n_zeros": int((Y == 0).sum()),
        "pct_zeros": float((Y == 0).mean() * 100),
        "omitted": list(df.attrs.get("omitted", [])),
    }

    data_info = {
        "n_obs": n,
        "nobs": n,
        "y": Y,
        "llobs": ll_zinb_obs,
        "dependent_var": dep_var,
        "df_resid": n - k_total,
        # Likelihood-based: z / chi2 inference, as Stata's zip / zinb.
        "inference": "z",
        "k_count": k_count,
        "k_inflate": k_inflate,
        "count_names": count_names,
        "inflate_names": inflate_names,
        # full covariance of params (Stata e(V)), labelled by var_names
        "var_cov": V,
        # without the placeholder variance of the separated coefficients, for
        # the variance of predictions, which do not depend on them
        "var_cov_estimable": V if limit is None else limit.vcov_estimable,
        "var_names": list(all_names),
        "X_count": X_count,
        "X_zero": X_inflate,
        **df.attrs["zi_design"],
    }

    fitted_arrays = {
        "predicted_structural_zero": pred_structural_zero,
        "predicted_count": pred_count,
        "predicted_overall": pred_overall,
    }
    data_info.update(fitted_arrays)
    diagnostics: Dict[str, Any] = {
        "alpha_dispersion": float(alpha_hat),
        "vuong_stat": vuong["vuong_stat"],
        "vuong_p": vuong["vuong_p"],
        "ll": ll_zinb,
        "aic": model_info["aic"],
        "bic": model_info["bic"],
        # the same three under the names the other count models use
        "Log-Likelihood": ll_zinb,
        "AIC": model_info["aic"],
        "BIC": model_info["bic"],
    }

    model_info["alpha"] = alpha
    data_info["zi_kind"] = "zinb"
    return TwoPartCountResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def _compute_zi_score_obs(
    neg_loglik_obs_fn: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    Y: np.ndarray,
    X_count: np.ndarray,
    X_inflate: np.ndarray,
    k_count: int,
    k_inflate: int,
    n: int,
    nb: bool = False,
) -> np.ndarray:
    """Numerical per-observation score for ZI models."""
    k_total = len(theta)
    eps = 1e-5
    score = np.zeros((n, k_total))

    for j in range(k_total):
        theta_p = theta.copy()
        theta_m = theta.copy()
        theta_p[j] += eps
        theta_m[j] -= eps
        ll_p = neg_loglik_obs_fn(theta_p)
        ll_m = neg_loglik_obs_fn(theta_m)
        score[:, j] = (ll_p - ll_m) / (2 * eps)

    return _as_float_array(score)


# ===================================================================
# Hurdle Model
# ===================================================================


@records_call("hurdle")
@accepts_aliases(vce="robust")
@markout_clusters
def hurdle(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    count_model: str = "poisson",
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
    zero: Optional[List[str]] = None,
    ssc: Literal["joint", "stata"] = "joint",
) -> EconometricResults:
    """
    Hurdle (two-part) model for count data.

    Part 1 (binary): logit model for P(Y > 0).
    Part 2 (count):  truncated-at-zero Poisson or Negative Binomial for
                     the distribution of Y | Y > 0.

    Unlike zero-inflated models, ALL zeros come from the binary process.

    Equivalent to R's ``pscl::hurdle()``.

    Parameters
    ----------
    formula : str, optional
        Formula. A term is a
        column name, a factor ``C(g)`` / ``i.g`` (first level omitted,
        columns ``g[T.level]``), an expression ``I(x**2)`` or an
        interaction ``x1:x2``; the same holds for the name lists.
        ``"y ~ x1 + x2 | z1 + z2"`` (R ``pscl::hurdle``) gives the count
        part ``x1 + x2`` and the zero hurdle ``z1 + z2``.
    data : pd.DataFrame
        Dataset.
    y : str, optional
        Dependent variable name.
    x : list of str, optional
        Regressors of the count part, and of the zero hurdle unless
        ``zero=`` (or a ``| z`` block in the formula) names its own.
    count_model : str, default "poisson"
        Count distribution: "poisson", "negbin" (NB2, variance
        ``mu (1 + alpha mu)``) or "nb1" (NB1, variance ``mu (1 + delta)``;
        the zero part equals a logit and the count part
        ``sp.tnbreg(dispersion="constant")``).
    robust : str, default "nonrobust"
    cluster : str, optional
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05
    zero : list of str, optional
        Regressors of the zero hurdle (the binary part), each equation
        with its own constant. Default: the count-part regressors.
        ``['1']`` (or ``['Intercept']``, ``[]``) is a constant-only hurdle.
    ssc : {'joint', 'stata'}, default 'joint'
        Which rows the finite-sample factor of ``robust='robust'`` and of
        ``cluster=`` counts in the count part. ``'joint'`` counts all rows
        (clusters), the sample of the joint likelihood, in both parts.
        ``'stata'`` counts the positive outcomes only, ``n+/(n+ - 1)`` (or
        ``G+/(G+ - 1)``), which is what ``tpoisson`` / ``tnbreg`` with
        ``vce(robust)`` / ``vce(cluster g)`` report when the count part is
        fitted on its own on the positives. The logit part is the same.

    Returns
    -------
    EconometricResults
        ``params`` are the hurdle coefficients (``hurdle_*``), the count
        coefficients (``count_*``) and, for ``count_model='negbin'``,
        ``ln_alpha`` (``ln_delta`` for ``"nb1"``). ``vcov()`` is their full
        covariance; ``predict()``
        gives the expected count, ``Pr(y > 0)``, ``Pr(y = 0)`` and the
        count-part mean (see :meth:`TwoPartCountResults.predict`).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> age = rng.normal(0, 1, n)
    >>> visits = rng.poisson(np.exp(0.5 + 0.3 * age))
    >>> visits[rng.random(n) < 0.3] = 0  # excess zeros below the hurdle
    >>> df = pd.DataFrame({'visits': visits, 'age': age})
    >>> result = sp.hurdle(data=df, y='visits', x=['age'],
    ...                    count_model='negbin')
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(result.model_info['model_type'] == 'hurdle')
    True

    Notes
    -----
    The hurdle log-likelihood decomposes as:

    .. math::
        \\ell = \\sum_{y_i=0} \\log(1-p_i) + \\sum_{y_i>0} [\\log p_i
        + \\log f(y_i|\\mu_i) - \\log(1 - f(0|\\mu_i))]

    where p_i = Λ(x_i'δ) is the hurdle probability.

    See Mullahy (1986, *Journal of Econometrics*).
    """
    robust, cluster = _parse_se(robust, cluster, "hurdle")
    if ssc not in ("joint", "stata"):
        raise MethodIncompatibility(
            f"hurdle: ssc must be 'joint' or 'stata'; got {ssc!r}.",
            recovery_hint="'stata' gives the count part the factor of "
            "tpoisson / tnbreg on the positive outcomes.",
            diagnostics={"ssc": ssc},
        )
    if data is None:
        raise ValueError("`data` must be provided.")
    zero_from_formula: Optional[List[str]] = None
    if formula is not None:
        from ._zi_design import split_bar_formula

        main, zero_part = split_bar_formula(formula)
        if zero_part is not None and zero is not None:
            raise MethodIncompatibility(
                "hurdle: the zero-hurdle regressors are given twice, after "
                "the '|' of the formula and in zero=.",
                recovery_hint="Keep one of the two.",
                diagnostics={"formula": formula, "zero": list(zero)},
            )
        dep_var, x_vars = _formula_terms(main, "hurdle")
        if zero_part is not None:
            zero_from_formula = _formula_terms(zero_part, "hurdle")[1]
    else:
        if y is None or x is None:
            raise ValueError("Provide either `formula` or both `y` and `x`.")
        dep_var = y
        x_vars = list(x)
    own_zero = zero is not None or zero_from_formula is not None
    if zero is not None:
        from ._zi_design import equation_terms

        # ['1'] / ['Intercept'] / ['_cons']: the constant alone
        zero_vars = equation_terms(zero)
    elif zero_from_formula is not None:
        zero_vars = zero_from_formula
    else:
        zero_vars = list(x_vars)
    from ._zi_design import record_levels

    raw_count, raw_zero = list(x_vars), list(zero_vars)
    levels = record_levels(data, raw_count + raw_zero)
    data, x_vars = _expand_terms(data, x_vars, "hurdle")
    data, zero_vars = _expand_terms(data, zero_vars, "hurdle")

    nb1 = str(count_model).lower() in ("nb1", "negbin1")
    if not nb1 and str(count_model).lower() not in (
        "poisson",
        "negbin",
        "nb",
        "nb2",
        "nbreg",
    ):
        raise MethodIncompatibility(
            f"hurdle: unknown count_model={count_model!r}. Choose 'poisson', "
            "'negbin' (NB2) or 'nb1'.",
            recovery_hint="Use count_model='poisson', 'negbin' or 'nb1'.",
            diagnostics={
                "count_model": count_model,
                "valid": ["poisson", "negbin", "nb1"],
            },
        )
    all_vars = list(set([dep_var] + x_vars + zero_vars))
    _require_plain_columns(data, [dep_var] + x_vars + zero_vars, "hurdle")
    from ..core.utils import refuse_label_columns

    refuse_label_columns(
        data, list(dict.fromkeys(x_vars + zero_vars)), function="hurdle"
    )
    df = _complete_rows(data, all_vars)

    Y = df[dep_var].values.astype(float)
    if np.any(Y < 0) or not np.all(Y == Y.astype(int)):
        raise ValueError("Dependent variable must contain non-negative integers.")
    Y = Y.astype(int)

    X = np.column_stack(
        [np.ones(len(df))] + [df[v].values.astype(float) for v in x_vars]
    )
    var_names = ["const"] + x_vars
    X, var_names, collinear_omitted = _omit_collinear(X, var_names, "hurdle")
    if own_zero:
        X_h = np.column_stack(
            [np.ones(len(df))] + [df[v].values.astype(float) for v in zero_vars]
        )
        zero_names = ["const"] + zero_vars
        X_h, zero_names, zero_omitted = _omit_collinear(X_h, zero_names, "hurdle")
        collinear_omitted = collinear_omitted + [
            {**o, "variable": f"hurdle_{o['variable']}"} for o in zero_omitted
        ]
    else:
        X_h, zero_names = X, list(var_names)
    hurdle_names = ["hurdle_const"] + [f"hurdle_{v}" for v in zero_names[1:]]
    n, k = X.shape

    zero_mask = Y == 0
    pos_mask = ~zero_mask
    Y_pos = Y[pos_mask]
    X_pos = X[pos_mask]
    # The count equation is a zero-truncated model on the positive
    # outcomes only. With none of them it has no data (it used to be
    # reported as coefficients 0 with standard errors 0), and a regressor
    # that does not vary independently among them has no coefficient there.
    if not pos_mask.any():
        raise DataInsufficient(
            f"hurdle: the outcome '{dep_var}' has no positive counts, so the "
            "count equation is not estimable.",
            recovery_hint=(
                "Check the outcome; with zeros only there is nothing above "
                "the hurdle to model."
            ),
            diagnostics={"n_obs": int(n), "n_positive": 0},
        )
    from ..core._collinear import independent_columns

    _, _pos_dependent = independent_columns(X_pos, var_names)
    if _pos_dependent:
        raise DataInsufficient(
            "hurdle: among the positive outcomes the regressor(s) "
            f"{[o['variable'] for o in _pos_dependent]} are collinear with "
            "the others, so their count-equation coefficients are not "
            "identified.",
            recovery_hint=(
                "Drop those regressors, or check that there are more "
                "positive outcomes than count-equation coefficients."
            ),
            diagnostics={
                "n_positive": int(pos_mask.sum()),
                "dependent": _pos_dependent,
            },
        )

    use_negbin = count_model.lower() != "poisson"

    def nb_alpha(value: Any, mean: np.ndarray) -> Any:
        """NB1 is NB2 with ``alpha = delta / mu`` in each row."""
        return value / mean if nb1 else value

    # k_hurdle params + k_count params (+ 1 if negbin for log_alpha)
    k_hurdle = X_h.shape[1]
    k_count = k
    k_total = k_hurdle + k_count + (1 if use_negbin else 0)

    def neg_loglik(theta: np.ndarray) -> float:
        delta = theta[:k_hurdle]
        beta = theta[k_hurdle : k_hurdle + k_count]

        p = _logit(X_h @ delta)  # P(Y > 0)
        mu = np.exp(np.clip(X @ beta, -20, 20))

        # Part 1: binary
        ll_binary = np.zeros(n)
        ll_binary[zero_mask] = np.log(np.maximum(1 - p[zero_mask], 1e-20))
        ll_binary[pos_mask] = np.log(np.maximum(p[pos_mask], 1e-20))

        # Part 2: truncated count for positive obs
        if use_negbin:
            disp = nb_alpha(np.exp(np.clip(theta[-1], -10, 10)), mu[pos_mask])
            log_f = _log_nb2_pmf(Y_pos, mu[pos_mask], disp)
            log_f0 = _log_nb2_pmf(np.zeros(pos_mask.sum()), mu[pos_mask], disp)
        else:
            log_f = _log_poisson_pmf(Y_pos, mu[pos_mask])
            log_f0 = -mu[pos_mask]  # log P(Y=0|mu) for Poisson

        # Truncated: f(y) / (1 - f(0))
        ll_count = log_f - np.log(np.maximum(1 - np.exp(log_f0), 1e-20))

        total = ll_binary.sum() + ll_count.sum()
        return float(-total)

    def neg_loglik_obs(theta: np.ndarray) -> np.ndarray:
        delta = theta[:k_hurdle]
        beta = theta[k_hurdle : k_hurdle + k_count]
        p = _logit(X_h @ delta)
        mu = np.exp(np.clip(X @ beta, -20, 20))

        ll = np.zeros(n)
        ll[zero_mask] = np.log(np.maximum(1 - p[zero_mask], 1e-20))

        if use_negbin:
            disp = nb_alpha(np.exp(np.clip(theta[-1], -10, 10)), mu[pos_mask])
            log_f = _log_nb2_pmf(Y[pos_mask], mu[pos_mask], disp)
            log_f0 = _log_nb2_pmf(np.zeros(pos_mask.sum()), mu[pos_mask], disp)
        else:
            log_f = _log_poisson_pmf(Y[pos_mask], mu[pos_mask])
            log_f0 = -mu[pos_mask]

        ll[pos_mask] = (
            np.log(np.maximum(p[pos_mask], 1e-20))
            + log_f
            - np.log(np.maximum(1 - np.exp(log_f0), 1e-20))
        )
        return _as_float_array(ll)

    # Initial values
    delta0 = np.zeros(k_hurdle)
    beta0 = _lstsq(X_pos, np.log(Y_pos), rcond=None)[0]
    if use_negbin:
        theta0 = np.concatenate([delta0, beta0, [0.0]])
    else:
        theta0 = np.concatenate([delta0, beta0])

    # The search runs on coefficients of covariates near unit spread: the
    # finite-difference gradient and the stopping rule are absolute numbers.
    # With a covariate in small units it could end at ln_alpha = -inf, where
    # the likelihood is lower.
    units = np.concatenate(
        [column_scales(X_h, centred=True), column_scales(X, centred=True)]
        + ([np.ones(1)] if use_negbin else [])
    )
    result = optimize.minimize(
        lambda t: neg_loglik(t / units),
        theta0 * units,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": tol},
    )
    result.x = result.x / units

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation hurdle log-likelihood; complex-step safe."""
        zd = X_h @ theta[:k_hurdle]  # index of P(Y > 0)
        mu = np.exp(X @ theta[k_hurdle : k_hurdle + k_count])
        if use_negbin:
            m = np.exp(-theta[-1]) * (mu if nb1 else 1.0)  # 1 / alpha
            log_f0 = nb_log_pmf_zero(mu, m)
            log_f = nb_log_pmf(Y, mu, m)
        else:
            log_f0 = -mu
            log_f = Y * np.log(mu) - mu - special.gammaln(Y + 1)
        # Zero-truncated count density f(y) / (1 - f(0)) above the hurdle.
        positive = _log_expit(zd) + log_f - np.log(-np.expm1(log_f0))
        return np.where(Y == 0, _log_expit(-zd), positive)

    # Exact Newton steps from the BFGS solution; the same call returns the
    # observed information and per-observation scores by complex-step
    # differentiation (see zip_model).
    theta_hat, score_obs, H, _ = ml_newton_polish(obs_loglik, _as_float_array(result.x))
    delta_hat = theta_hat[:k_hurdle]
    beta_hat = theta_hat[k_hurdle : k_hurdle + k_count]
    ll_hurdle = float(np.sum(obs_loglik(theta_hat)))

    # Standard errors
    clusters = None
    if robust == "cluster":
        clusters = (
            df[cluster].values
            if cluster in df.columns
            else data[cluster].to_numpy()[df.attrs["row_pos"]]
        )
        require_two_clusters(clusters, "zip_model / zinb / hurdle")
    p_hat = _logit(X_h @ delta_hat)
    mu_hat = np.exp(np.clip(X @ beta_hat, -20, 20))
    dispersion_at_boundary = False
    # what makes alpha small: Var / mu - 1 = alpha mu (NB2) or delta (NB1)
    mean_mu = 1.0 if nb1 else float(np.mean(mu_hat))
    if use_negbin:
        se, dispersion_at_boundary, V = _nb_standard_errors(
            H,
            score_obs,
            alpha_hat=float(np.exp(theta_hat[-1])),
            mean_mu=mean_mu,
            robust=robust,
            clusters=clusters,
            obs_loglik=obs_loglik,
            theta=theta_hat,
        )
    else:
        V = ml_vcov(inverse_information(H), score_obs, kind=robust, clusters=clusters)
        se = se_from_vcov(V)
    if ssc == "stata" and robust in ("robust", "cluster"):
        # the count part of a separate tpoisson / tnbreg on the positives
        positive = ~zero_mask
        if clusters is None:
            m_all, m_pos = n, int(positive.sum())
        else:
            m_all = len(np.unique(clusters))
            m_pos = len(np.unique(np.asarray(clusters)[positive]))
        ratio = (m_pos / (m_pos - 1.0)) / (m_all / (m_all - 1.0))
        scale = np.ones(k_total)
        scale[k_hurdle:] = np.sqrt(ratio)
        V = V * np.outer(scale, scale)
        se = np.asarray(se) * scale

    # Predicted values
    if use_negbin:
        alpha_hat = float(np.exp(theta_hat[-1]))
        log_f0 = (
            -mu_hat * (np.log1p(alpha_hat) / alpha_hat)
            if nb1
            else -np.log1p(alpha_hat * mu_hat) / alpha_hat
        )
    else:
        alpha_hat = None
        log_f0 = -mu_hat

    pred_hurdle_prob = p_hat  # P(Y > 0)
    # E[Y] = P(Y>0) * E[Y | Y>0] = p * mu / (1 - f(0))
    pred_overall = p_hat * truncated_mean(mu_hat, log_f0)

    # Assemble names
    all_names = hurdle_names + count_names_from_vars(var_names)
    if use_negbin:
        all_names.append("ln_delta" if nb1 else "ln_alpha")

    params = pd.Series(theta_hat, index=all_names)
    std_errors = pd.Series(se, index=all_names)
    flat_warned = _warn_flat_terms(
        std_errors,
        "hurdle",
        model_se=_model_based_se(
            H,
            score_obs,
            se,
            robust,
            nb_args=(
                dict(
                    alpha_hat=float(np.exp(theta_hat[-1])),
                    mean_mu=mean_mu,
                    obs_loglik=obs_loglik,
                    theta=theta_hat,
                )
                if use_negbin
                else None
            ),
        ),
    )
    converged = _convergence(
        result,
        score_obs,
        H,
        "hurdle",
        flat_warned=flat_warned,
        drop_last=dispersion_at_boundary,
    )

    model_info = {
        "model_type": "hurdle",
        # NB2 dispersion at alpha = 0: ln_alpha has no standard error and
        # the other standard errors hold alpha at its estimate.
        "dispersion_at_boundary": dispersion_at_boundary,
        "method": f"Hurdle ({count_model.title()}, MLE)",
        "dependent_var": dep_var,
        "count_dist": count_model,
        "ll": ll_hurdle,
        "aic": -2 * ll_hurdle + 2 * k_total,
        "bic": -2 * ll_hurdle + np.log(n) * k_total,
        "converged": converged,
        "robust": robust if cluster is None else f"cluster({cluster})",
        "ssc": ssc,
        "n_zeros": int(zero_mask.sum()),
        "pct_zeros": float(zero_mask.mean() * 100),
        "omitted": collinear_omitted,
    }
    if use_negbin:
        assert alpha_hat is not None
        model_info["alpha_dispersion"] = float(alpha_hat)

    data_info = {
        "n_obs": n,
        "nobs": n,
        "y": Y,
        "llobs": np.real(obs_loglik(theta_hat)),
        "dependent_var": dep_var,
        "df_resid": n - k_total,
        # Likelihood-based: z / chi2 inference.
        "inference": "z",
        "k_hurdle": k_hurdle,
        "k_count": k_count,
        "hurdle_names": hurdle_names,
        "count_names": count_names_from_vars(var_names),
        # full covariance of params, labelled by var_names
        "var_cov": V,
        "var_names": list(all_names),
        # for predict(data): terms, factor levels and kept columns
        "X_count": X,
        "X_zero": X_h,
        "count_terms": raw_count,
        "zero_terms": raw_zero,
        "zi_levels": levels,
        "count_columns": list(var_names),
        "zero_columns": list(zero_names),
    }

    fitted_arrays = {
        "predicted_hurdle_prob": pred_hurdle_prob,
        "predicted_count_mean": mu_hat,
        "predicted_overall": pred_overall,
    }
    data_info.update(fitted_arrays)
    diagnostics: Dict[str, Any] = {
        "ll": ll_hurdle,
        "aic": model_info["aic"],
        "bic": model_info["bic"],
        # the same three under the names the other count models use
        "Log-Likelihood": ll_hurdle,
        "AIC": model_info["aic"],
        "BIC": model_info["bic"],
    }
    if use_negbin:
        assert alpha_hat is not None
        diagnostics["alpha_dispersion"] = float(alpha_hat)

    model_info["alpha"] = alpha
    data_info["zi_kind"] = (
        "hurdle_nb1" if nb1 else "hurdle_negbin" if use_negbin else "hurdle_poisson"
    )
    return TwoPartCountResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def count_names_from_vars(var_names: List[str]) -> List[str]:
    """Prefix count-equation variable names."""
    return ["count_" + v for v in var_names]


def _compute_hurdle_score_obs(
    neg_loglik_obs_fn: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    n: int,
) -> np.ndarray:
    """Numerical per-observation score for hurdle models."""
    k_total = len(theta)
    eps = 1e-5
    score = np.zeros((n, k_total))

    for j in range(k_total):
        theta_p = theta.copy()
        theta_m = theta.copy()
        theta_p[j] += eps
        theta_m[j] -= eps
        ll_p = neg_loglik_obs_fn(theta_p)
        ll_m = neg_loglik_obs_fn(theta_m)
        score[:, j] = (ll_p - ll_m) / (2 * eps)

    return _as_float_array(score)
