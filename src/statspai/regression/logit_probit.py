"""
Logit, probit, and complementary log-log discrete choice models.

Maximum-likelihood estimation with analytical gradients and Hessians,
robust/clustered standard errors, marginal effects, and full diagnostics.

    P(Y=1|X) = F(X'β)

where F is the logistic CDF (logit), standard normal CDF (probit),
or 1 - exp(-exp(·)) (cloglog).

References
----------
Cameron, A.C. & Trivedi, P.K. (2005).
    *Microeconometrics: Methods and Applications*. Cambridge.

Greene, W.H. (2018).
    *Econometric Analysis*, 8th ed. Pearson.

Hosmer, D.W. & Lemeshow, S. (2000).
    *Applied Logistic Regression*, 2nd ed. Wiley. [@hosmer2000applied]
"""

import functools
import inspect
import warnings
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit as _expit
from scipy.special import ndtr as _ndtr

from .._aliases import accepts_aliases
from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import MissingPolicy, checks_input, weight_rule
from ..core._call_record import records_call
from ..core._formula_state import FIT_STATE_ATTR
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._projection import _certified_cholesky, weighted_gram
from ..core._reframe import reframe
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance

LinkFunc = Callable[[np.ndarray], np.ndarray]
LinkTriplet = Tuple[LinkFunc, LinkFunc, LinkFunc]


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


# =========================================================================
# Link functions: CDF, PDF, and derivatives
# =========================================================================


def _logit_cdf(z: np.ndarray) -> np.ndarray:
    """Logistic CDF  Λ(z) = 1/(1+exp(-z))  (numerically stable)."""
    # both branches of a np.where are evaluated, so the "stable" two-sided
    # form still overflowed (with a RuntimeWarning) on a large index
    return _as_float_array(_expit(np.asarray(z, dtype=float)))


def _logit_pdf(z: np.ndarray) -> np.ndarray:
    """Logistic PDF  λ(z) = Λ(z)(1-Λ(z))."""
    p = _logit_cdf(z)
    return _as_float_array(p * (1.0 - p))


def _logit_pdf_deriv(z: np.ndarray) -> np.ndarray:
    """d/dz of logistic PDF:  λ'(z) = λ(z)(1-2Λ(z))."""
    p = _logit_cdf(z)
    return _as_float_array(p * (1.0 - p) * (1.0 - 2.0 * p))


_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _probit_cdf(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF  Φ(z)."""
    return _as_float_array(_ndtr(np.asarray(z, dtype=float)))


def _probit_pdf(z: np.ndarray) -> np.ndarray:
    """Standard normal PDF  φ(z)."""
    z = np.asarray(z, dtype=float)
    return _as_float_array(np.exp(-(z**2) / 2.0) / _SQRT_2PI)


def _probit_pdf_deriv(z: np.ndarray) -> np.ndarray:
    """d/dz of normal PDF:  φ'(z) = -z φ(z)."""
    return _as_float_array(-z * _probit_pdf(z))


# exp(z) is finite below this, and exp(-exp(z)) is zero long before it
_CLOGLOG_MAX = 700.0


def _cloglog_cdf(z: np.ndarray) -> np.ndarray:
    """Complementary log-log CDF  1 - exp(-exp(z)).

    ``expm1`` keeps every digit when the probability is close to zero.
    """
    return _as_float_array(-np.expm1(-np.exp(np.minimum(z, _CLOGLOG_MAX))))


def _cloglog_pdf(z: np.ndarray) -> np.ndarray:
    """Complementary log-log PDF  exp(z) * exp(-exp(z))."""
    z_clip = np.minimum(z, _CLOGLOG_MAX)
    return _as_float_array(np.exp(z_clip - np.exp(z_clip)))


def _cloglog_pdf_deriv(z: np.ndarray) -> np.ndarray:
    """d/dz of cloglog PDF."""
    z_clip = np.minimum(z, _CLOGLOG_MAX)
    ez = np.exp(z_clip)
    return _as_float_array(np.exp(z_clip - ez) * (1.0 - ez))


def _cloglog_terms(
    z: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-likelihood of each row and its two derivatives in the index.

    With ``u = exp(z)``: a zero contributes ``-u``, whose derivatives are
    ``-u`` as well. A one contributes ``log(1 - exp(-u))``, with score
    ``u / (exp(u) - 1)`` and second derivative
    ``score * (1 - u / (1 - exp(-u)))``. Written in ``u``, neither tail
    subtracts nearly equal numbers, and no probability has to be clipped.
    """
    u = np.exp(np.minimum(z, _CLOGLOG_MAX))
    p = -np.expm1(-u)
    one = y == 1
    with np.errstate(all="ignore"):
        # below exp(-700) the ratio is 1 and log(1 - exp(-u)) is z itself
        tiny = z < -_CLOGLOG_MAX
        ratio = np.where(tiny, 1.0, u / np.where(p > 0, p, 1.0))
        ll_one = np.where(tiny, z, np.log(np.where(p > 0, p, 1.0)))
        score_one = np.exp(-u) * ratio
        d2_one = score_one * (1.0 - ratio)
    return (
        _as_float_array(np.where(one, ll_one, -u)),
        _as_float_array(np.where(one, score_one, -u)),
        _as_float_array(np.where(one, d2_one, -u)),
    )


_LINKS: Dict[str, LinkTriplet] = {
    "logit": (_logit_cdf, _logit_pdf, _logit_pdf_deriv),
    "probit": (_probit_cdf, _probit_pdf, _probit_pdf_deriv),
    "cloglog": (_cloglog_cdf, _cloglog_pdf, _cloglog_pdf_deriv),
}


# =========================================================================
# Core MLE engine
# =========================================================================


# Rows evaluated together: a block of the design and its working vectors stay
# in the processor's cache, so one pass costs less than whole-array steps.
_BLOCK_ROWS = 8192
_CLIP = 1e-15


def _evaluate(
    beta: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    link: str,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood, score and Hessian at ``beta``, in one pass.

    ``sum_i w_i [y_i log F(x_i'b) + (1 - y_i) log(1 - F(x_i'b))]`` and its
    first two derivatives, for a 0/1 outcome. The index and ``F`` are
    computed once per row and shared by the three. Logit and probit clip the
    probabilities to ``[1e-15, 1 - 1e-15]``; cloglog has closed forms that
    need no clipping (:func:`_cloglog_terms`). The blocks are fixed and added in order, so
    the result does not depend on the number of threads.
    """
    cdf_func, pdf_func, pdf_deriv_func = _LINKS[link]
    n, k = X.shape
    ll = 0.0
    g = np.zeros(k)
    H = np.zeros((k, k))
    for start in range(0, n, _BLOCK_ROWS):
        rows = slice(start, start + _BLOCK_ROWS)
        Xb, yb = X[rows], y[rows]
        z = Xb @ beta
        if link == "cloglog":
            ll_i, resid, d2 = _cloglog_terms(z, yb)
        else:
            F = cdf_func(z)
            p = np.clip(F, _CLIP, 1.0 - _CLIP)
            ll_i = np.log(np.where(yb == 1, p, 1.0 - p))
            if link == "logit" and np.array_equal(p, F):
                # f = p (1 - p) and f' = f (1 - 2p): everything else cancels
                resid = yb - p
                d2 = -p * (1.0 - p)
            else:
                f, fp = pdf_func(z), pdf_deriv_func(z)
                pq = p * (1.0 - p)
                resid = (yb - p) * f / pq
                # second derivative of each contribution in the index
                bend = fp * pq - f**2 * (1.0 - 2.0 * p)
                d2 = (yb - p) * bend / pq**2 - f**2 / pq
        if weights is not None:
            wb = weights[rows]
            ll_i, resid, d2 = ll_i * wb, resid * wb, d2 * wb
        ll += float(np.sum(ll_i))
        g += Xb.T @ resid
        if np.all(d2 <= 0):
            H -= weighted_gram(Xb, -d2)
        else:
            H += Xb.T @ (d2[:, np.newaxis] * Xb)
    return ll, g, H


def _start_values(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Least squares of the outcome, clipped to 0.01-0.99, on the design.

    From the cross-product when its Cholesky factor certifies full rank,
    from the singular values of the whole design otherwise. It is only where
    the search starts.
    """
    y_star = np.clip(y, 0.01, 0.99)
    with np.errstate(all="ignore"):
        gram = X.T @ X
    if _certified_cholesky(gram) is not None:
        size = np.sqrt(np.diag(gram))
        scaled = np.linalg.solve(gram / np.outer(size, size), (X.T @ y_star) / size)
        return _as_float_array(scaled / size)
    try:
        return _as_float_array(_lstsq(X, y_star, rcond=None)[0])
    except np.linalg.LinAlgError:
        return np.zeros(X.shape[1])


def _null_loglik(y: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Log-likelihood of the constant alone: ``F`` is the share of ones."""
    w1 = float(np.sum(y)) if weights is None else float(np.sum(y * weights))
    total = float(len(y)) if weights is None else float(np.sum(weights))
    p = min(max(w1 / total, _CLIP), 1.0 - _CLIP)
    return float(w1 * np.log(p) + (total - w1) * np.log(1.0 - p))


def _expected_hessian(
    beta: np.ndarray,
    X: np.ndarray,
    cdf_func: LinkFunc,
    pdf_func: LinkFunc,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Minus the expected information, ``-X' diag(f^2 / (p (1 - p))) X``."""
    z = X @ beta
    if cdf_func is _cloglog_cdf:
        # f^2 / (p (1 - p)) = u^2 / (exp(u) - 1) with u = exp(z)
        u = np.exp(np.minimum(z, _CLOGLOG_MAX))
        with np.errstate(over="ignore"):
            d2 = -u * np.where(u > 0, u / np.expm1(np.where(u > 0, u, 1.0)), 1.0)
    else:
        p = np.clip(cdf_func(z), 1e-15, 1.0 - 1e-15)
        f = pdf_func(z)
        d2 = -(f**2) / (p * (1.0 - p))
    if weights is not None:
        d2 = d2 * weights
    return _as_float_array(X.T @ (d2[:, np.newaxis] * X))


# Separation LP: problems with more cells than this are not certified (the
# dense LP would cost more than the fit) and keep the hedged wording.
_SEPARATION_LP_MAX_CELLS = 5_000_000
# fitted probabilities this close to 0 or 1 open the separation LP
_NEAR_BOUNDARY = 1e-6


def _separating_direction(
    y: np.ndarray, X: np.ndarray, weights: Optional[np.ndarray] = None
) -> Optional[bool]:
    """Whether some direction ``b`` separates the outcomes (an LP check).

    The binary-response MLE fails to exist exactly when some ``b`` gives
    ``(2 y_i - 1) x_i'b >= 0`` for every observation with at least one
    inequality strict (complete or quasi-complete separation). Maximising
    ``sum_i (2 y_i - 1) x_i'b`` over the box
    ``|b_j| <= 1`` subject to those inequalities finds such a ``b`` when
    one exists. The columns are scaled to unit maximum so the box does not
    favour a regressor's units. Rows with zero weight do not enter the
    likelihood and are left out.

    Returns True (separated), False (no separating direction: the MLE
    exists) or None (not checked: problem too large or the solver failed).
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if weights is not None:
        keep = np.asarray(weights, dtype=float).ravel() > 0
        y_arr, X_arr = y_arr[keep], X_arr[keep]
    if X_arr.shape[0] == 0 or X_arr.size > _SEPARATION_LP_MAX_CELLS:
        return None
    if not np.all(np.isfinite(X_arr)):
        return None
    col_max = np.max(np.abs(X_arr), axis=0)
    used = col_max > 0
    if not np.any(used):
        return False
    A = (2.0 * y_arr - 1.0)[:, None] * (X_arr[:, used] / col_max[used])
    from scipy.optimize import linprog

    try:
        sol = linprog(
            -A.sum(axis=0),
            A_ub=-A,
            b_ub=np.zeros(A.shape[0]),
            bounds=[(-1.0, 1.0)] * A.shape[1],
            method="highs",
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    if sol.status != 0 or sol.x is None:
        return None
    margin = A @ sol.x
    # a certificate: no row on the wrong side (beyond the solver's
    # feasibility tolerance) and some row strictly on the right one
    return bool(margin.min() >= -1e-7 and margin.max() > 1e-6)


def _warn_if_separated(
    y: np.ndarray,
    p_hat: np.ndarray,
    X: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
) -> Optional[str]:
    """Warn on (quasi-)complete separation, where the MLE does not exist.

    Under separation Newton-Raphson does not diverge loudly: it "converges"
    by the step tolerance while coefficients drift toward +/- infinity, so
    the reported estimates and standard errors are artefacts of the stopping
    rule, not a finite optimum.

    Two cheap signals open the check:

    * every observation is classified correctly by the sign of the fitted
      index. That *is* complete separation: a linear index that puts all
      the ones on one side and all the zeros on the other can be scaled up
      without bound, each step raising the likelihood.
    * some fitted probabilities are 0 or 1 to machine precision (R ``glm``
      warns on the same event). That is what quasi-complete separation
      looks like (a category in which the outcome never varies), but a
      finite optimum can put an observation there too: an outlying
      regressor value under a steep but well-identified slope (GitHub
      issue #53). With the design ``X`` the separation is then decided by
      the linear program of :func:`_separating_direction`; only a found
      separating direction is reported as non-existence of the MLE.

    An earlier version also required 99 percent of the fitted probabilities
    to lie within 0.01 of the boundary. With a few dozen observations one
    point near the separating threshold was enough to silence the warning
    while the slope ran into the thousands.

    Returns ``"complete"``, ``"quasi-complete"`` (separation found),
    ``"suspected"`` (boundary probabilities, no design to check),
    ``"boundary"`` (boundary probabilities, the data are not separated)
    or None.
    """
    y_arr = np.asarray(y).ravel()
    p = np.asarray(p_hat).ravel()
    if p.size == 0 or np.unique(y_arr).size < 2:
        return None
    complete = np.array_equal((p >= 0.5).astype(int), y_arr.astype(int))
    eps = 10.0 * np.finfo(float).eps
    n_boundary = int(np.sum((p < eps) | (p > 1.0 - eps)))
    # With the design at hand the LP also runs when probabilities are near
    # (not yet at) the bound: the iterations often stop on a quasi-separated
    # category with p around 1 - 1e-9, which the machine-precision signal
    # missed. The LP decides; nearness alone claims nothing.
    n_near = int(np.sum((p < _NEAR_BOUNDARY) | (p > 1.0 - _NEAR_BOUNDARY)))
    if not complete and n_boundary == 0 and (X is None or n_near == 0):
        return None
    from ..exceptions import ConvergenceWarning, StatsPAIWarning
    from ..exceptions import warn as _sp_warn

    separated: Optional[bool] = True if complete else None
    if not complete and X is not None:
        separated = _separating_direction(y_arr, X, weights)
    if separated is None and n_boundary == 0 and not complete:
        return None

    if separated is False:
        if n_boundary == 0:
            return None
        _sp_warn(
            StatsPAIWarning,
            f"{n_boundary} fitted probabilities are numerically 0 or 1, but "
            "the data are not separated (no linear combination of the "
            "regressors splits the two outcomes; checked by linear "
            "programming), so the maximum-likelihood estimates exist and "
            "the fit is a finite optimum. Those observations lie far out "
            "in the regressor space; their probabilities are reported as "
            "computed rather than floored.",
            recovery_hint=(
                "Check the observations with extreme fitted probabilities "
                "for outlying regressor values or a misspecified functional "
                "form."
            ),
            diagnostics={"n_boundary": n_boundary, "separated": False},
            stacklevel=3,
        )
        return "boundary"

    if complete:
        what = (
            "Complete separation detected: the linear index classifies every "
            "observation correctly, so the maximum-likelihood estimates do "
            "not exist"
        )
        verdict = "complete"
    elif separated:
        what = (
            f"Quasi-complete separation detected: {n_near} fitted "
            f"probabilities are within {_NEAR_BOUNDARY:g} of 0 or 1 and a "
            "linear combination "
            "of the regressors splits the two outcomes (checked by linear "
            "programming), so the maximum-likelihood estimates do not exist"
        )
        verdict = "quasi-complete"
    else:
        what = (
            f"Quasi-complete separation suspected: {n_boundary} fitted "
            "probabilities are numerically 0 or 1. If the data are "
            "separated, the maximum-likelihood estimates do not exist"
        )
        verdict = "suspected"
    _sp_warn(
        ConvergenceWarning,
        what + ". The "
        "reported coefficients and standard errors are driven by the "
        "optimizer's stopping rule, not a finite optimum, and should not be "
        "interpreted.",
        recovery_hint=(
            "Use a weakly informative prior "
            "(sp.bayes_regress(..., model='logit', "
            "prior='weakly_informative')), drop the perfectly separating "
            "predictor, or pool sparse categories."
        ),
        diagnostics={"n_boundary": n_boundary, "separation": verdict},
        stacklevel=3,
    )
    return verdict


def _binary_r2(
    y: np.ndarray,
    p: np.ndarray,
    xb: np.ndarray,
    ll: float,
    ll_null: float,
    link: str,
) -> Dict[str, float]:
    """Goodness-of-fit measures of a binary response model (unweighted).

    No single one is "the" R-squared of a probit or logit; they answer
    different questions and are reported together under their usual names.
    ``mckelvey_zavoina`` is the share of the variance of the latent
    variable explained by the index, with the error variance of the link
    (1 for probit, pi^2 / 3 for logit); it is not defined for cloglog.
    """
    n = float(len(y))
    ybar = float(np.mean(y))
    tss = float(np.sum((y - ybar) ** 2))
    lr = 2.0 * (ll - ll_null)
    cox_snell = 1.0 - np.exp(-lr / n)
    out = {
        "mcfadden": 1.0 - ll / ll_null if ll_null != 0 else np.nan,
        "cox_snell": cox_snell,
        "nagelkerke": cox_snell / (1.0 - np.exp(2.0 * ll_null / n)),
        "efron": 1.0 - float(np.sum((y - p) ** 2)) / tss,
        "tjur": float(np.mean(p[y == 1]) - np.mean(p[y == 0])),
        "estrella": (
            1.0 - (ll / ll_null) ** (-2.0 / n * ll_null) if ll_null != 0 else np.nan
        ),
    }
    err_var = {"probit": 1.0, "logit": np.pi**2 / 3.0}.get(link)
    if err_var is not None:
        v = float(np.var(xb))
        out["mckelvey_zavoina"] = v / (v + err_var)
    return {k: float(val) for k, val in out.items()}


def _newton_raphson(
    y: np.ndarray,
    X: np.ndarray,
    link: str,
    weights: Optional[np.ndarray] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    info: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Newton-Raphson MLE for binary choice models.

    Returns
    -------
    beta : parameter vector
    H : Hessian at convergence
    ll : log-likelihood at convergence
    n_iter : iterations used

    ``info``, when given, receives ``converged`` (the log-likelihood
    change fell below ``tol`` within ``maxiter`` iterations).
    """
    beta = _start_values(y, X)
    here = _evaluate(beta, y, X, link, weights)
    ll_old = -np.inf
    converged = False

    for iteration in range(maxiter):
        ll_val, g, H = here
        if np.abs(ll_val - ll_old) < tol:
            converged = True
            break
        ll_old = ll_val

        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = _lstsq(H, g, rcond=None)[0]

        # Line search with step halving
        step_size = 1.0
        for _ in range(20):
            beta_new = beta - step_size * step
            here = _evaluate(beta_new, y, X, link, weights)
            if here[0] > ll_val - 1e-4:
                break
            step_size *= 0.5
        beta = beta_new

    if info is not None:
        info["converged"] = converged
    if not converged:
        warnings.warn(
            f"Newton-Raphson did not converge after {maxiter} iterations. "
            "Consider increasing maxiter or checking data.",
            stacklevel=3,
        )

    # ``here`` belongs to the last ``beta``: its Hessian gives the variance
    ll_val, _, H = here
    return beta, H, ll_val, iteration + 1


# =========================================================================
# Variance-covariance estimators
# =========================================================================


def _mle_vcov(H: np.ndarray) -> np.ndarray:
    """MLE (observed information) variance: V = -H^{-1}."""
    try:
        return _as_float_array(np.linalg.inv(-H))
    except np.linalg.LinAlgError:
        warnings.warn("Hessian is singular; using pseudo-inverse.", stacklevel=3)
        return _as_float_array(_pinv(-H))


def _score_obs(
    beta: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    cdf_func: LinkFunc,
    pdf_func: LinkFunc,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-observation score vectors (n × k)."""
    z = X @ beta
    if cdf_func is _cloglog_cdf:
        gen_resid = _cloglog_terms(z, y)[1]
    else:
        eps = 1e-15
        p = np.clip(cdf_func(z), eps, 1.0 - eps)
        gen_resid = (y - p) * pdf_func(z) / (p * (1.0 - p))
    if weights is not None:
        gen_resid = gen_resid * weights
    return _as_float_array(gen_resid[:, np.newaxis] * X)


# =========================================================================
# Marginal effects
# =========================================================================


def _is_frequency_count(w: np.ndarray) -> bool:
    """Whole-number weights: every row stands for ``w`` identical rows."""
    return bool(np.array_equal(w, np.round(w)))


def _frequency_vcov(
    bread: np.ndarray,
    scores_w: np.ndarray,
    w: np.ndarray,
    kind: str,
    clusters: Optional[np.ndarray],
    n_obs: float,
) -> np.ndarray:
    """Variance under frequency weights: the one the expanded rows give.

    ``scores_w`` are the weighted scores ``w_i * s_i``. A row that stands
    for ``w_i`` identical observations adds ``w_i * s_i s_i'`` to the
    robust meat (not ``(w_i s_i)(w_i s_i)'``, which is the sampling-weight
    meat), and the small-sample factors count ``N = sum(w)`` observations.
    Within a cluster the copies add up, so the cluster meat is the one on
    the weighted scores; rows of weight zero are not in the sample.
    """
    from ..core._vcov import ml_vcov, sandwich_vcov

    if kind == "nonrobust":
        return ml_vcov(bread, kind=kind)
    pos = w > 0
    if kind == "cluster":
        assert clusters is not None
        return ml_vcov(bread, scores_w[pos], kind=kind, clusters=clusters[pos])
    k = scores_w.shape[1]
    factor = {
        "robust": n_obs / (n_obs - 1.0),
        "hc0": 1.0,
        "hc1": n_obs / max(n_obs - k, 1.0),
    }[kind]
    per_copy = scores_w[pos] / np.sqrt(w[pos])[:, None]
    return sandwich_vcov(bread, per_copy, dof_adjust=factor)


def _marginal_effects(
    beta: np.ndarray,
    X: np.ndarray,
    pdf_func: LinkFunc,
    var_names: List[str],
    kind: str = "average",
    at_values: Optional[Dict[str, float]] = None,
    weights: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compute marginal effects ∂P/∂x_j = f(X'β) β_j.

    Parameters
    ----------
    kind : 'average' (AME), 'mean' (MEM), 'at' (MER)
    at_values : dict of variable -> value (for kind='at')
    weights : the estimation weights. Averages over the sample (of the
        density for the AME, of the regressors for MEM / MER) are weighted,
        sum_i w_i a_i / sum_i w_i, as Stata's ``margins`` does after a
        weighted fit; frequency weights then reproduce the expanded data.
    """

    def _avg(a: np.ndarray) -> np.ndarray:
        if weights is None:
            return np.asarray(a.mean(axis=0))
        return np.asarray(np.average(a, axis=0, weights=weights))

    if kind == "average":
        # AME: average of f(x_i'β) across all obs
        z = X @ beta
        f = pdf_func(z)
        me = _avg(f) * beta
    elif kind == "mean":
        # MEM: f evaluated at sample means
        x_bar = _avg(X)
        z_bar = x_bar @ beta
        f_bar = pdf_func(np.array([z_bar]))[0]
        me = f_bar * beta
    elif kind == "at":
        # MER: at representative values
        if at_values is None:
            # Default to means
            x_rep = _avg(X)
        else:
            x_rep = _avg(X).copy()
            unknown = [v for v in at_values if v not in var_names]
            if unknown:
                raise MethodIncompatibility(
                    f"at_values names {unknown} that are not regressors of "
                    f"the model; the regressors are {list(var_names)}.",
                    recovery_hint="Use the coefficient names of the fit as keys.",
                    diagnostics={"unknown": unknown, "valid": list(var_names)},
                )
            for vname, val in at_values.items():
                if vname in var_names:
                    idx = var_names.index(vname)
                    x_rep[idx] = val
        z_rep = x_rep @ beta
        f_rep = pdf_func(np.array([z_rep]))[0]
        me = f_rep * beta
    else:
        raise ValueError(f"Unknown marginal_effects kind: {kind}")

    return pd.DataFrame(
        {
            "dy/dx": me,
        },
        index=var_names,
    )


# =========================================================================
# Diagnostics
# =========================================================================


def _hosmer_lemeshow(
    y: np.ndarray,
    p_hat: np.ndarray,
    n_groups: int = 10,
    counts: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Hosmer-Lemeshow goodness-of-fit test, grouped as Stata ``estat gof,
    group(n_groups)``: the cut points are the quantiles of the fitted
    probability and rows with equal probabilities stay in one group, so
    fewer than ``n_groups`` groups can form (df = groups formed - 2).
    ``sp.logit_gof(result, groups=)`` is the same test with its table.

    ``counts`` are frequency weights: each row stands for that many
    identical observations, so the test is the one on the expanded data.

    Returns (chi2_stat, p_value).
    """
    if counts is not None:
        reps = np.rint(np.asarray(counts, dtype=float)).astype(np.int64)
        y, p_hat = np.repeat(y, reps), np.repeat(p_hat, reps)
    n = len(y)
    cuts = []
    # only the order statistics next to the cut points are read
    near = {
        min(max(int(np.floor(n * q / n_groups + 1e-12)) + shift, 0), n - 1)
        for q in range(1, n_groups)
        for shift in (-1, 0)
    }
    ordered = np.partition(p_hat, sorted(near))
    for q in range(1, n_groups):
        h = n * q / n_groups
        i = int(np.floor(h + 1e-12))
        if abs(h - i) < 1e-12:
            cuts.append((ordered[max(i, 1) - 1] + ordered[min(i + 1, n) - 1]) / 2.0)
        else:
            cuts.append(ordered[min(i + 1, n) - 1])
    group = np.searchsorted(np.asarray(cuts), p_hat, side="left")

    n_g = np.bincount(group)
    held = n_g > 0
    n_g = n_g[held]
    o_g = np.bincount(group, weights=y)[held]
    e_g = np.bincount(group, weights=p_hat)[held]
    formed = len(n_g)
    denom = e_g * (1.0 - e_g / n_g)
    used = denom > 1e-15
    chi2 = float(np.sum((o_g[used] - e_g[used]) ** 2 / denom[used]))

    df = formed - 2
    p_value = stats.chi2.sf(chi2, df) if df > 0 else np.nan
    return chi2, p_value


def _roc_auc(
    y: np.ndarray, p_hat: np.ndarray, weights: Optional[np.ndarray] = None
) -> float:
    """Area under the ROC curve (Mann-Whitney U statistic).

    With ``weights`` it is the weighted statistic
    ``sum_{i: y=1} sum_{j: y=0} w_i w_j [1(p_i > p_j) + 1(p_i = p_j) / 2]
    / (sum_{y=1} w * sum_{y=0} w)``: the AUC of the data with each row
    repeated ``w`` times. Stata ``lroc`` after ``logit [fw=]`` and
    ``logit [iw=]`` reports exactly this number (Stata 18, checked to
    1e-15); ``lroc`` refuses ``[pw=]``, and sampling weights get the same
    weighted statistic, the estimate of the population AUC.
    """
    if weights is not None:
        return _weighted_roc_auc(y, p_hat, np.asarray(weights, dtype=float))
    pos = p_hat[y == 1]
    neg = p_hat[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # a rank is not defined for a NaN score
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        return np.nan
    # each success scores the failures below it and half of those it ties with
    n1, n0 = len(pos), len(neg)
    pos, neg = np.sort(pos), np.sort(neg)
    below = int(np.searchsorted(neg, pos, side="left").sum())
    upto = int(np.searchsorted(neg, pos, side="right").sum())
    return float((below + upto) / 2.0 / (n1 * n0))


def _weighted_roc_auc(y: np.ndarray, p_hat: np.ndarray, w: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC, ``O(n log n)`` by sorting the scores."""
    if not np.isfinite(p_hat).all():
        return np.nan
    w1 = np.where(y == 1, w, 0.0)
    w0 = np.where(y == 0, w, 0.0)
    total1, total0 = float(w1.sum()), float(w0.sum())
    if not (total1 > 0 and total0 > 0):
        return np.nan
    # weights of each arm at every distinct score, in increasing order
    scores, inverse = np.unique(p_hat, return_inverse=True)
    pos = np.bincount(inverse, weights=w1, minlength=len(scores))
    neg = np.bincount(inverse, weights=w0, minlength=len(scores))
    below = np.cumsum(neg) - neg  # control weight strictly below each score
    return float(np.sum(pos * (below + 0.5 * neg)) / (total1 * total0))


def _classification_table(
    y: np.ndarray,
    p_hat: np.ndarray,
    cutoff: float = 0.5,
    counts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Confusion matrix with sensitivity/specificity.

    ``counts`` are frequency weights: every cell counts each row that many
    times, as Stata's ``estat classification`` after ``[fweight=]``.
    """
    c = np.ones(len(y)) if counts is None else np.asarray(counts, dtype=float)
    y_pred = (p_hat >= cutoff).astype(int)
    tp = np.rint(np.sum(c[(y == 1) & (y_pred == 1)]))
    tn = np.rint(np.sum(c[(y == 0) & (y_pred == 0)]))
    fp = np.rint(np.sum(c[(y == 0) & (y_pred == 1)]))
    fn = np.rint(np.sum(c[(y == 1) & (y_pred == 0)]))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    pcp = (tp + tn) / (tp + tn + fp + fn) * 100

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "pcp": pcp,
        "cutoff": cutoff,
    }


# =========================================================================
# Prediction helper
# =========================================================================


def _predict(
    beta: np.ndarray,
    X: np.ndarray,
    cdf_func: LinkFunc,
    pred_type: str = "response",
    cutoff: float = 0.5,
) -> np.ndarray:
    """
    Predict from a fitted binary choice model.

    Parameters
    ----------
    pred_type : 'response' (probabilities), 'link' (xβ), 'class' (0/1)
    """
    xb = X @ beta
    if pred_type == "link":
        return _as_float_array(xb)
    elif pred_type == "response":
        return _as_float_array(cdf_func(xb))
    elif pred_type == "class":
        label = _as_float_array((cdf_func(xb) >= cutoff).astype(int))
        return np.where(np.isfinite(xb), label, np.nan)
    else:
        raise ValueError(f"Unknown predict type: {pred_type}")


# =========================================================================
# Public API
# =========================================================================


def _fit_binary(
    formula: Optional[str],
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[List[str]],
    link: str,
    robust: str,
    cluster: Optional[str],
    weights: Optional[str],
    marginal_effects: Optional[str],
    odds_ratio: bool,
    maxiter: int,
    tol: float,
    alpha: float,
    at_values: Optional[Dict[str, float]] = None,
    perfect_prediction: str = "drop",
    weights_as: Optional[str] = None,
    design: Optional[Any] = None,
    information: str = "observed",
) -> EconometricResults:
    """
    Internal workhorse for logit / probit / cloglog estimation.
    """
    information = str(information).lower()
    if information not in ("observed", "expected"):
        raise MethodIncompatibility(
            f"{link}: information must be 'observed' or 'expected', got "
            f"{information!r}.",
            recovery_hint=(
                "'observed' is Stata's probit / cloglog; 'expected' is R "
                "glm()'s Fisher scoring."
            ),
            diagnostics={"information": information},
        )
    svy = None
    if design is not None:
        from ..survey._regression_design import refuse_design_options
        from ..survey.linearization import check_design

        refuse_design_options(
            link,
            robust=robust,
            cluster=cluster,
            weights=weights,
            weights_as=weights_as,
        )
        if data is None:
            raise MethodIncompatibility(f"{link}: design= needs data=.")
        svy = check_design(design, data, function=link)
    if marginal_effects is not None and marginal_effects not in (
        "average",
        "mean",
        "at",
    ):
        raise MethodIncompatibility(
            f"Unknown marginal_effects={marginal_effects!r}. Choose "
            "'average' (AME), 'mean' (at the means) or 'at' (with at_values=).",
            recovery_hint="Use marginal_effects='average', 'mean' or 'at'.",
            diagnostics={
                "marginal_effects": marginal_effects,
                "valid": ["average", "mean", "at"],
            },
        )

    # ── Prepare data ────────────────────────────────────────────────────
    factor_levels: Optional[Dict[str, Any]] = None
    if formula is not None and data is not None:
        from ._design_rows import design_frame, design_rows

        # positional, so that repeated index labels do not multiply rows
        _frame = design_frame(data)
        y_df, X_df = create_design_matrices(formula, _frame)
        row_pos, row_index = design_rows(data, _frame, X_df.index)
        from ..postestimation._design import fitted_factor_levels

        # for predict(): which values of each factor the fit saw
        factor_levels = fitted_factor_levels(
            getattr(X_df, "design_info", None), data.columns
        )
        y_vec = y_df.values.ravel()
        X_mat = X_df.values
        var_names = list(X_df.columns)
        dep_var = y_df.columns[0]
    elif y is not None and x is not None and data is not None:
        from ..core.utils import refuse_label_columns

        refuse_label_columns(data, list(x), function="logit / probit")
        cols = [y] + list(x)
        clean = data[cols].dropna()
        row_pos = np.flatnonzero(data[cols].notna().all(axis=1).to_numpy())
        row_index = clean.index
        y_vec = clean[y].values.astype(float)
        dep_var = y
        X_raw = clean[x].values.astype(float)
        X_mat = np.column_stack([np.ones(len(X_raw)), X_raw])
        var_names = ["Intercept"] + list(x)
    else:
        raise ValueError("Provide either (formula, data) or (y, x, data).")

    # Stata drops regressors that predict the outcome perfectly together with
    # the rows they predict; keeping them leaves an MLE that does not exist
    # and a sample that differs from Stata's (silently).
    from ..core._collinear import drop_collinear
    from ._perfect_prediction import perfect_prediction as _perfect_prediction_rule
    from .ols import _written_column_order

    X_mat = np.asarray(X_mat, dtype=float)
    design_info = (
        getattr(X_df, "design_info", None)
        if formula is not None and data is not None
        else None
    )
    scan = _written_column_order(formula, design_info, X_mat.shape[1])
    pp_dropped: List[str] = []
    pp_rules: Tuple[Any, ...] = ()
    n_pp = 0
    if perfect_prediction not in ("drop", "keep"):
        raise MethodIncompatibility("perfect_prediction must be 'drop' or 'keep'")
    if perfect_prediction == "drop" and X_mat.shape[1] > 1:
        pp = _perfect_prediction_rule(
            np.asarray(y_vec, float),
            X_mat,
            var_names,
            design_info=design_info,
            frame=None if design_info is None else _frame.iloc[row_pos],
            order=scan,
            # rows of weight zero are not in the sample
            used=(
                None
                if weights is None or data is None
                else data[weights].to_numpy(dtype=float)[row_pos] > 0
            ),
        )
        if pp.separated is not None:
            # Stata r(2000)
            culprit, sentence = pp.separated
            before = f" (after: {'; '.join(pp.notes)})" if pp.notes else ""
            raise DataInsufficient(
                f"{link}: {sentence}{before}. The regressor {culprit!r} "
                f"separates the zeros and the ones of {dep_var!r} completely, "
                "so the maximum-likelihood estimates do not exist.",
                recovery_hint=(
                    f"Leave {culprit!r} out, or check whether it is a "
                    "consequence of the outcome. perfect_prediction='keep' "
                    "fits the model anyway and flags it (R's glm, Stata's "
                    "asis); sp.bayes_regress(model='logit', "
                    "prior='weakly_informative') gives finite estimates."
                ),
                diagnostics={"separation": "complete", "regressor": culprit},
            )
        if pp.rules:
            pp_dropped, pp_rules = pp.omitted, tuple(pp.rules)
            n_pp = int((~pp.keep).sum())
            live = [j for j, v in enumerate(var_names) if v not in pp_dropped]
            scan = [live.index(j) for j in scan if j in set(live)]
            y_vec = y_vec[pp.keep]
            X_mat = X_mat[pp.keep][:, live]
            var_names = [var_names[j] for j in live]
            row_index = row_index[pp.keep]
            row_pos = row_pos[pp.keep]
            warnings.warn(
                f"{link}: " + "; ".join(pp.notes) + " (Stata's rule). "
                "Pass perfect_prediction='keep' to keep them.",
                UserWarning,
                stacklevel=3,
            )

    # A dependent regressor leaves the likelihood flat in one direction;
    # omit it (Stata's rule) instead of reporting wherever Newton stopped.
    X_mat, var_names, collinear_omitted, _ = drop_collinear(
        X_mat, var_names, link, stacklevel=4, order=scan
    )

    # Validate binary outcome
    unique_vals = np.unique(y_vec)
    if not np.array_equal(np.sort(unique_vals), np.array([0.0, 1.0])):
        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            # Stata r(2000) "outcome does not vary": the MLE does not exist
            # (the intercept diverges). This used to run on and end in a
            # ZeroDivisionError from the null log-likelihood of zero.
            only = "empty" if len(unique_vals) == 0 else f"all {unique_vals[0]:g}"
            raise DataInsufficient(
                f"{link}: the outcome '{dep_var}' does not vary in the "
                f"estimation sample ({only}); a binary response model needs "
                "both zeros and ones.",
                recovery_hint=(
                    "Check the outcome coding and any sample restriction; "
                    "rows dropped for perfect prediction also leave the sample."
                ),
                diagnostics={"n_obs": int(len(y_vec))},
            )
        else:
            raise MethodIncompatibility(
                f"Dependent variable must be binary (0/1). "
                f"Found values: {unique_vals[:10]}",
                recovery_hint="Recode the outcome as 0/1 (e.g. "
                "(data[y] > threshold).astype(int)). A two-level outcome "
                "stored as 1/2 or as labels must be mapped to 0/1 first; for "
                "a fractional outcome in [0, 1] use sp.fracreg, for counts "
                "sp.poisson.",
                diagnostics={"values": [float(v) for v in unique_vals[:10]]},
            )

    n, k = X_mat.shape

    # Weights
    w = None
    svy_rows = None
    if svy is not None:
        from ..survey._regression_design import positions

        assert data is not None
        svy_rows = positions(data, row_index, link)
        w = svy.weights[svy_rows]
    if weights is not None and data is not None:
        w = data[weights].to_numpy()[row_pos].astype(float)
        # Same rules as sp.glm / sp.regress: a missing weight is refused
        # (it made every fitted probability NaN), and so are negative or
        # all-zero weights (the fit returned its starting values).
        if not np.isfinite(w).all():
            raise DataInsufficient(
                f"{link}: weights column '{weights}' contains NaN or "
                "infinite values in the estimation sample.",
                recovery_hint="Drop or impute the rows with a missing weight.",
                diagnostics={"n_bad": int((~np.isfinite(w)).sum())},
            )
        if (w < 0).any() or not (w > 0).any():
            raise MethodIncompatibility(
                f"{link}: weights must be non-negative with at least one "
                "positive value.",
                recovery_hint="Pass a column of non-negative weights.",
                diagnostics={"n_negative": int((w < 0).sum())},
            )

    # Standard-error request (Stata grammar: vce='robust', 'cluster firm', ...)
    from ..core._agent_summary import resolve_weights_as
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry=f"sp.{link}",
    )
    if (
        weights_as == "sampling"
        and cluster is None
        and str(robust).lower() == "nonrobust"
    ):
        robust = "robust"
    # Stata vce(opg): the inverse outer product of the scores; the shared
    # SE grammar has no such kind, so the request is taken out first.
    from ._count_vce import opg_vcov, split_opg_request

    if svy is not None and isinstance(robust, str) and "opg" in robust.lower():
        raise MethodIncompatibility(
            f"{link}: vce='opg' cannot be combined with a survey design.",
            recovery_hint="Use the design-based variance.",
        )
    robust, opg = split_opg_request(robust, cluster, weights, link)
    se_req = parse_se_request(
        robust,
        cluster,
        function=link,
        supported=("nonrobust", "robust", "hc0", "hc1", "hc2", "hc3", "cluster"),
    )
    robust, cluster = se_req.kind, se_req.cluster

    # Declared frequency weights that are whole numbers are Stata's [fw=]:
    # the fit is the one on the expanded rows, so N is the sum of the
    # weights and the robust meat counts every copy. Declared with
    # fractional weights they are importance weights ([iw=]), for which
    # Stata keeps the row count and the weighted-score sandwich.
    fw_mode = weights_as == "frequency" and w is not None and _is_frequency_count(w)
    n_rows = n
    n_obs = int(round(float(np.sum(w)))) if fw_mode and w is not None else n

    # Cluster variable
    cluster_arr = None
    if cluster is not None:
        if data is None:
            raise ValueError("`data` must be provided for clustered SEs.")
        cluster_arr = data[cluster].to_numpy()[row_pos]
        from ._optim_helpers import require_two_clusters

        require_two_clusters(
            cluster_arr[w > 0] if fw_mode and w is not None else cluster_arr, link
        )

    cdf_func, pdf_func, _ = _LINKS[link]

    # ── Estimation ──────────────────────────────────────────────────────
    _nr_info: Dict[str, Any] = {}
    # Columns far from zero (a timestamp) take the digits of the information
    # matrix, and so do columns close to each other (the powers of a year): fit
    # and variance on centred, uncorrelated columns, mapped back below.
    frame = reframe(X_mat, "find", rotate=True)
    Z_mat = frame.Z
    beta, H, ll, n_iter = _newton_raphson(
        y_vec, Z_mat, link, w, maxiter, tol, info=_nr_info
    )
    if information == "expected":
        # Fisher scoring's information X'WX, W = f^2 / (p (1 - p)): what R's
        # glm() inverts for every link. It equals the observed information
        # for the logit link only.
        H = _expected_hessian(beta, Z_mat, cdf_func, pdf_func, w)

    # ── Variance-covariance ─────────────────────────────────────────────
    # Stata conventions (core._vcov.ml_vcov): vce(robust) carries N/(N-1),
    # vce(cluster) carries G/(G-1) only.
    # The model-based variance needs no scores.
    s_obs = np.empty((0, k))
    if (
        svy is not None
        or fw_mode
        or opg
        or se_req.kind not in ("nonrobust", "hc2", "hc3")
    ):
        s_obs = _score_obs(beta, y_vec, Z_mat, cdf_func, pdf_func, w)
    svy_df: Optional[float] = None
    if svy is not None:
        from ..survey._regression_design import design_sandwich
        from ..survey.linearization import design_df

        assert svy_rows is not None
        vcov = design_sandwich(s_obs, _mle_vcov(H), svy, svy_rows)
        svy_df = design_df(svy, svy_rows)
    elif se_req.kind in ("hc2", "hc3"):
        from ._binary_hc import leverage_vcov

        vcov = leverage_vcov(
            beta,
            y_vec,
            Z_mat,
            cdf_func,
            pdf_func,
            w,
            se_req.kind,
            frequency=fw_mode,
            function=link,
        )
    elif fw_mode and w is not None:
        vcov = _frequency_vcov(
            _mle_vcov(H), s_obs, w, se_req.kind, cluster_arr, float(n_obs)
        )
    elif opg:
        vcov = opg_vcov(s_obs, link)
    else:
        vcov = ml_vcov(_mle_vcov(H), s_obs, kind=se_req.kind, clusters=cluster_arr)
    beta, vcov = frame.coef(beta), frame.vcov(vcov)
    se_type = {
        "nonrobust": f"MLE ({information} information)",
        "robust": "Robust (sandwich, N/(N-1))",
        "hc0": "HC0 (sandwich, no small-sample factor)",
        "hc1": "HC1 (sandwich, N/(N-K))",
        "hc2": "HC2 (leverage-adjusted sandwich, expected information)",
        "hc3": "HC3 (leverage-adjusted sandwich, expected information)",
        "cluster": f"Clustered ({cluster})",
    }[se_req.kind]
    if opg:
        se_type = "OPG (outer product of gradients)"
        robust = "opg"
    if svy is not None:
        se_type = "Survey linearisation (strata / PSU / fpc; R svyglm)"

    std_errors = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    # ── Null model log-likelihood ───────────────────────────────────────
    # a model of the constant alone is its own null model
    ll_null = ll if k == 1 and np.ptp(X_mat) == 0 else _null_loglik(y_vec, w)

    # ── Diagnostics ─────────────────────────────────────────────────────
    xb = X_mat @ beta
    p_hat = cdf_func(xb)
    separation = _warn_if_separated(y_vec, p_hat, X_mat, w)
    lr_chi2 = 2.0 * (ll - ll_null)
    lr_df = k - 1
    lr_pvalue = stats.chi2.sf(lr_chi2, lr_df) if lr_df > 0 else np.nan
    pseudo_r2 = 1.0 - ll / ll_null if ll_null != 0 else np.nan
    aic = -2.0 * ll + 2.0 * k
    bic = -2.0 * ll + np.log(n_obs) * k
    # frequency weights: the statistics of the expanded data, as Stata's
    # estat classification / estat gof after [fweight=]
    fw_counts = w if fw_mode else None
    cls_table = _classification_table(y_vec, p_hat, counts=fw_counts)
    hl_chi2, hl_pval = _hosmer_lemeshow(y_vec, p_hat, counts=fw_counts)
    # under the fit's weights, as Stata's lroc after a weighted logit
    auc = _roc_auc(y_vec, p_hat, w)

    # ── Marginal effects ────────────────────────────────────────────────
    me_df = None
    if marginal_effects is not None:
        me_df = _marginal_effects(
            beta, X_mat, pdf_func, var_names, marginal_effects, at_values, w
        )

    # ── Odds ratios (logit only) ────────────────────────────────────────
    or_series = None
    if odds_ratio and link == "logit":
        or_vals = np.exp(beta)
        or_se = or_vals * std_errors  # delta-method
        or_series = pd.DataFrame(
            {
                "OR": or_vals,
                "Std. Err.": or_se,
                f"[{alpha / 2:.3f}": np.exp(
                    beta - stats.norm.ppf(1 - alpha / 2) * std_errors
                ),
                f"{1 - alpha / 2:.3f}]": np.exp(
                    beta + stats.norm.ppf(1 - alpha / 2) * std_errors
                ),
            },
            index=var_names,
        )

    # ── Build result ────────────────────────────────────────────────────
    params = pd.Series(beta, index=var_names)
    se_series = pd.Series(std_errors, index=var_names)

    link_label = {
        "logit": "Logit",
        "probit": "Probit",
        "cloglog": "Complementary log-log",
    }
    model_info = {
        "model_type": link_label[link],
        "method": "Maximum Likelihood (Newton-Raphson)",
        "r2": (
            _binary_r2(y_vec, p_hat, xb, ll, ll_null, link) if weights is None else None
        ),
        "family": "binomial",
        "link": link,
        "ll": ll,
        "ll_null": ll_null,
        "lr_chi2": lr_chi2,
        "lr_df": lr_df,
        "lr_pvalue": lr_pvalue,
        "pseudo_r2": pseudo_r2,
        "aic": aic,
        "bic": bic,
        "pcp": cls_table["pcp"],
        "robust": robust,
        "cluster": cluster,
        "se_type": se_type,
        "information": information,
        "n_iter": n_iter,
        # Under certified separation the MLE does not exist (Stata r(2000)):
        # Newton stops on its step rule, which is not convergence.
        "converged": bool(_nr_info.get("converged", False))
        and separation not in ("complete", "quasi-complete"),
        # 'complete' / 'quasi-complete' (certified), 'suspected',
        # 'boundary' (boundary probabilities, not separated) or None
        "separation": separation,
        "odds_ratio": or_series,
        "marginal_effects": me_df,
        "classification": cls_table,
        "hosmer_lemeshow": {"chi2": hl_chi2, "p_value": hl_pval},
        "auc": auc,
        "perfect_prediction": perfect_prediction,
        "perfect_prediction_omitted": list(pp_dropped),
        # what sends a row out of the sample, for predict and margins
        "perfect_prediction_rules": [asdict(rule) for rule in pp_rules],
        "omitted": collinear_omitted,
        "n_perfect_prediction_dropped": n_pp,
    }

    data_info = {
        "nobs": n_obs,
        "df_model": k - 1,
        "df_resid": n_obs - k,
        "dependent_var": dep_var,
        "fitted_values": p_hat,
        "residuals": y_vec - p_hat,
        "X": X_mat,
        "y": y_vec,
        "var_cov": vcov,
        "var_names": var_names,
        # Likelihood-based: z / chi2 inference, as Stata's logit/probit.
        "inference": "z",
        # Estimation weights, row-aligned with X (sp.logit_gof after a
        # frequency / importance-weighted fit); None when unweighted.
        "fit_weights": None if w is None else np.asarray(w, dtype=float),
        # Unweighted per-observation log-likelihood (sp.vuong).
        "llobs": np.where(
            y_vec == 1,
            np.log(np.maximum(p_hat, 1e-300)),
            np.log(np.maximum(1.0 - p_hat, 1e-300)),
        ),
    }

    diagnostics = {
        "Pseudo R-squared": pseudo_r2,
        "Log-Likelihood": ll,
        "Log-Lik. (null)": ll_null,
        "LR chi2": lr_chi2,
        "Prob > chi2": lr_pvalue,
        "AIC": aic,
        "BIC": bic,
        "PCP": cls_table["pcp"],
        "AUC (ROC)": auc,
    }
    # Surface the number of clusters so result.violations() flags few-cluster
    # inference (the CRVE is unreliable with few clusters), consistent with
    # sp.regress / sp.panel.
    if cluster_arr is not None:
        model_info["n_clusters"] = int(
            len(
                pd.unique(
                    cluster_arr[w > 0] if fw_mode and w is not None else cluster_arr
                )
            )
        )
    if fw_mode:
        # nobs is the sum of the frequencies (Stata e(N)); the arrays in
        # data_info stay one row per row of the data, with fit_weights
        model_info["n_rows"] = int(n_rows)
    if w is not None and svy is None:
        from ..core._agent_summary import note_weight_diagnostics

        note_weight_diagnostics(
            model_info,
            w,
            (
                "cluster"
                if cluster_arr is not None
                else ("classical" if robust == "nonrobust" else "robust")
            ),
            entry=f"sp.{link}",
            robust_option="robust='robust' (Stata [pw=])",
            classical_reading="frequency weights (Stata [fw=])",
            classical_assumption=(
                "frequencies (each row standing for w identical observations)"
            ),
            cluster_keys=cluster_arr,
            cluster=cluster,
            weights_as=weights_as,
        )

    model_info["alpha"] = alpha
    # Picklable design recipe for postestimation (sp.margins rebuilds the
    # design, incl. C() factors and I() transforms, from the formula).
    if formula is not None:
        model_info["formula"] = formula
    if isinstance(weights, str):
        model_info["weights"] = weights
    if svy is not None:
        from ..survey.linearization import design_info

        assert svy_df is not None
        model_info["robust"] = "survey"
        model_info["vcov_type"] = se_type
        model_info["survey_design"] = design_info(svy, svy_df, svy_rows)
        # Stata svy: t with the design degrees of freedom
        data_info.pop("inference", None)
        data_info["df_inference"] = svy_df
    # labels of the rows the fit used (e(sample)), in fit order
    data_info["sample_index"] = row_index
    if factor_levels:
        data_info["factor_levels"] = factor_levels
    result = EconometricResults(
        params=params,
        std_errors=se_series,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )

    # functools.partial over module-level helpers, not closures: a closure
    # attribute made every logit/probit result unpicklable, which broke the
    # MCP result cache and replication packs.
    # filled by @records_call (core/_formula_state.remember_fit_state) with
    # what poly() / ns() ... memorised, which the predict below reads
    fit_state: Dict[str, Any] = {}
    setattr(result, FIT_STATE_ATTR, fit_state)
    predict = functools.partial(
        _bound_result_predict,
        beta,
        X_mat,
        cdf_func,
        _names=tuple(str(n) for n in var_names),
        _formula=formula,
        _vcov=np.asarray(vcov, dtype=float),
        _alpha=alpha,
        _levels=factor_levels,
        _fit_state=fit_state,
        # Stata cloglog keeps no record of the rule and predicts these rows
        # with the coefficients that are left
        _certain_is_missing=link != "cloglog",
        _omitted={
            key: model_info[key]
            for key in (
                "omitted",
                "perfect_prediction_omitted",
                "perfect_prediction_rules",
            )
        },
    )
    # The partial carries the fit (coefficients, covariance matrix) as bound
    # arguments; ``inspect.signature`` and ``help`` would print them all.
    # Show the arguments a caller passes instead.
    predict.__signature__ = _PREDICT_SIGNATURE  # type: ignore[attr-defined]
    predict.__doc__ = _bound_result_predict.__doc__
    setattr(result, "predict", predict)
    setattr(
        result,
        "classification_table",
        functools.partial(
            _bound_classification_table,
            beta,
            X_mat,
            y_vec,
            p_hat,
            cdf_func,
            counts=fw_counts,
        ),
    )
    if link == "logit":
        # exp(b) is an odds ratio after any logit fit; odds_ratio=True also
        # prints this table in summary() (core/_report.summary_block)
        setattr(
            result,
            "odds_ratios",
            functools.partial(
                _bound_odds_ratios,
                np.asarray(beta, dtype=float),
                np.asarray(std_errors, dtype=float),
                tuple(str(v) for v in var_names),
                float(result._inference_df()),
                float(alpha),
            ),
        )

    return result


@accepts_frames
def _bound_result_predict(
    beta: np.ndarray,
    X_mat: np.ndarray,
    cdf_func: Any,
    X_new: Any = None,
    pred_type: str = "response",
    cutoff: float = 0.5,
    *,
    data: Optional[pd.DataFrame] = None,
    what: Optional[str] = None,
    alpha: Optional[float] = None,
    newdata: Optional[pd.DataFrame] = None,
    _names: Tuple[str, ...] = (),
    _formula: Optional[str] = None,
    _vcov: Optional[np.ndarray] = None,
    _alpha: float = 0.05,
    _levels: Optional[Dict[str, Any]] = None,
    _fit_state: Optional[Dict[str, Any]] = None,
    _certain_is_missing: bool = True,
    _omitted: Optional[Dict[str, Any]] = None,
) -> Any:
    """``result.predict`` for binary-response fits (picklable via partial).

    ``X_new`` (or ``data=``, or ``newdata=`` as in R and ``sp.regress``)
    is a DataFrame holding the variables of the model, from which the
    design -- transforms, factors and interactions included -- is rebuilt,
    or an array that already is the design matrix. Only one of the three
    spellings may be given.
    ``pred_type`` is ``'response'`` (probabilities), ``'link'`` (the index)
    or ``'class'`` (0/1 at ``cutoff``).

    ``what='confidence'`` returns a DataFrame instead, as ``sp.regress``
    and ``sp.glm`` results do: ``yhat`` (the probability), its delta-method
    standard error ``se`` (R ``predict(type = "response", se.fit = TRUE)``)
    and an interval ``lower`` / ``upper`` formed on the index and mapped
    through the link, so it stays inside (0, 1). ``what='mean'`` and
    ``what='link'`` are the probability and the index.

    A row of the new data whose outcome was certain in the sample, by a
    regressor that the fit omitted for predicting it perfectly, gets
    ``NaN`` with a warning after ``logit`` and ``probit``: the remaining
    coefficients say nothing about it. After ``cloglog`` it gets a
    probability that ignores the regressor, with the warning. Both are what
    Stata returns. Fit with
    ``perfect_prediction='keep'`` for a probability near 0 or 1 there.
    """
    if what is not None:
        key = str(what).lower()
        if key == "mean":
            pred_type = "response"
        elif key == "link":
            pred_type = "link"
        elif key != "confidence":
            raise MethodIncompatibility(
                f"predict(): what={what!r} is not available for a binary "
                "outcome; use 'mean', 'link' or 'confidence'.",
                recovery_hint="A 0/1 outcome has no prediction interval.",
            )
    given = [
        name
        for name, value in (("X_new", X_new), ("data", data), ("newdata", newdata))
        if value is not None
    ]
    if len(given) > 1:
        raise MethodIncompatibility(
            f"predict(): new data given twice ({' and '.join(given)}).",
            recovery_hint="Pass the new data once, as newdata= (or data=, or "
            "positionally).",
            diagnostics={"given": given},
        )
    if data is not None:
        X_new = data
    elif newdata is not None:
        X_new = newdata
    certain = None
    if isinstance(X_new, pd.DataFrame):
        from types import SimpleNamespace

        from ..postestimation._design import design_for, reject_unseen_levels

        # an unseen factor level would be predicted as the reference level
        reject_unseen_levels(_levels, X_new)
        shim = SimpleNamespace(
            params=pd.Series(np.asarray(beta, dtype=float), index=list(_names)),
            model_info={"formula": _formula, **(_omitted or {})},
            # the levels seen at fit time code a new frame that lacks some
            data_info={"factor_levels": _levels},
            # the state of poly() / ns() ... at fit time
            **{FIT_STATE_ATTR: _fit_state},
        )
        try:
            X_pred = np.asarray(design_for(shim, X_new).build(X_new), dtype=float)
        except MethodIncompatibility as exc:
            message = str(exc).split("\n")[0].replace("margins: ", "")
            raise MethodIncompatibility(
                f"predict(): {message}",
                recovery_hint="Pass a DataFrame with every variable of the "
                "fitted formula.",
            ) from exc
        certain = _perfectly_predicted_rows(shim, X_new, _certain_is_missing)
        if not _certain_is_missing:
            certain = None
    else:
        X_pred = X_mat if X_new is None else _as_float_array(X_new)
    if X_pred.ndim != 2 or X_pred.shape[1] != np.asarray(beta).shape[0]:
        raise MethodIncompatibility(
            f"predict(): the design has shape {X_pred.shape} but the model has "
            f"{np.asarray(beta).shape[0]} coefficients.",
            recovery_hint="Pass a DataFrame with the variables of the model, "
            "or the full design matrix including the constant.",
        )
    if what is not None and str(what).lower() == "confidence":
        if _vcov is None:
            raise MethodIncompatibility(
                "predict(what='confidence'): the fit did not keep its "
                "covariance matrix.",
            )
        from .._deferred import stats as _stats

        level = _alpha if alpha is None else float(alpha)
        xb = X_pred @ np.asarray(beta, dtype=float)
        V = np.asarray(_vcov, dtype=float)
        se_link = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X_pred, V, X_pred), 0.0))
        step = 1e-6
        density = (cdf_func(xb + step) - cdf_func(xb - step)) / (2.0 * step)
        z = float(_stats.norm.ppf(1.0 - level / 2.0))
        index = X_new.index if isinstance(X_new, pd.DataFrame) else None
        band = pd.DataFrame(
            {
                "yhat": _as_float_array(cdf_func(xb)),
                "se": _as_float_array(density * se_link),
                "lower": _as_float_array(cdf_func(xb - z * se_link)),
                "upper": _as_float_array(cdf_func(xb + z * se_link)),
            },
            index=index,
        )
        if certain is not None:
            band.loc[certain] = np.nan
        return band
    out = _predict(beta, X_pred, cdf_func, pred_type, cutoff)
    if certain is not None:
        out = np.where(certain, np.nan, out)
    return out


def _perfectly_predicted_rows(
    shim: Any, frame: pd.DataFrame, missing: bool
) -> Optional[np.ndarray]:
    """Rows whose outcome was certain by the perfect-prediction rules of the
    fit, with a warning; ``missing`` says whether the caller leaves them
    without a prediction. ``None`` when there is none.
    """
    from ..postestimation._design import rows_without_prediction

    reasons: List[str] = []
    rows = rows_without_prediction(shim, frame, reasons)
    if rows is None:
        return None
    what = ", ".join(reasons)
    warnings.warn(
        f"predict(): {int(rows.sum())} row(s) have {what}, which predicted the "
        "outcome perfectly and left the fit; "
        + (
            "their prediction is NaN (Stata's rule)."
            if missing
            else "their prediction ignores that regressor, as after Stata "
            "cloglog, although the outcome was certain in the sample."
        )
        + " Fit with perfect_prediction='keep' for a probability near 0 or 1.",
        UserWarning,
        stacklevel=3,
    )
    return rows


def _bound_classification_table(
    beta: np.ndarray,
    X_mat: np.ndarray,
    y_vec: np.ndarray,
    p_hat: np.ndarray,
    cdf_func: Any,
    cutoff: float = 0.5,
    counts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """``result.classification_table`` (picklable via partial)."""
    probs = p_hat if cutoff == 0.5 else cdf_func(X_mat @ beta)
    return _classification_table(y_vec, _as_float_array(probs), cutoff, counts)


def _bound_odds_ratios(
    beta: np.ndarray,
    se: np.ndarray,
    names: Tuple[str, ...],
    df: float,
    fit_alpha: float,
    alpha: Optional[float] = None,
) -> pd.DataFrame:
    """``result.odds_ratios`` after ``sp.logit`` (picklable via partial).

    Stata ``logit, or`` / ``logistic``: ``exp(b)``, its delta-method
    standard error ``exp(b) se``, the z (or design t) statistic and p-value
    of ``b`` (the same test as the coefficient table) and the interval
    ``exp(b -/+ c se)``, the endpoints of the coefficient interval mapped
    through ``exp``. ``alpha`` defaults to the level of the fit.
    """
    level = fit_alpha if alpha is None else alpha
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"odds_ratios(): alpha must be in (0, 1), got {level!r}.")
    beta = np.asarray(beta, dtype=float)
    se = np.asarray(se, dtype=float)
    dist = stats.norm if not np.isfinite(df) else stats.t(df)
    crit = float(dist.ppf(1.0 - level / 2.0))
    stat = beta / se
    name = "z" if not np.isfinite(df) else "t"
    return pd.DataFrame(
        {
            "Odds ratio": np.exp(beta),
            "Std. err.": np.exp(beta) * se,
            name: stat,
            f"P>|{name}|": 2.0 * dist.sf(np.abs(stat)),
            f"[{level / 2:.3f}": np.exp(beta - crit * se),
            f"{1 - level / 2:.3f}]": np.exp(beta + crit * se),
        },
        index=list(names),
    )


# =========================================================================
# Public functions
# =========================================================================


@records_call("logit")
@accepts_aliases(vce="robust")
@checks_input("logit", outcome=("formula", "y"))
@records_provenance("sp.logit")
@markout_clusters
def logit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    marginal_effects: Optional[str] = None,
    odds_ratio: bool = False,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    at_values: Optional[Dict[str, float]] = None,
    perfect_prediction: str = "drop",
    weights_as: Optional[str] = None,
    design: Optional[Any] = None,
    *,
    missing: MissingPolicy = "drop",
) -> EconometricResults:
    """
    Logit (logistic) regression via maximum likelihood.

    Equivalent to Stata's ``logit y x1 x2`` or ``logistic`` (with ``or=True``).

    Parameters
    ----------
    formula : str, optional
        Formula like ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Data containing the variables.
    y : str, optional
        Dependent variable name (alternative to formula).
    x : list of str, optional
        Regressor names (alternative to formula).
    robust : str, default ``'nonrobust'``
        ``'nonrobust'`` for the MLE (information-matrix) SE. Two sandwich
        variances that differ only in the finite-sample factor:
        ``'robust'`` is Stata's ``vce(robust)`` (HC0 times ``N/(N-1)``) and
        ``'hc1'`` scales by ``N/(N-K)`` instead. They are not synonyms; to
        match Stata use ``'robust'``. ``result.inference_rule()`` reports
        which one a fit used. ``'opg'`` is Stata's ``vce(opg)``, the
        inverse outer product of the scores (unweighted fits only).
        ``'hc2'`` / ``'hc3'`` divide each score by ``(1 - h)^(1/2)`` /
        ``(1 - h)``, ``h`` the leverage of the row (R ``sandwich::vcovHC``
        on a ``glm``; not available in Stata), for small samples with
        influential rows; they use the expected information.
    cluster : str, optional
        Column name for clustered standard errors.
    weights : str, optional
        Weight column. Alone it is a frequency weight (Stata ``[fw=]`` /
        ``[iw=]``): the model-based variance scales with the weights. For
        sampling weights say so with ``weights_as='sampling'``. The number
        of observations and a robust or clustered variance read the
        weights as counts only when ``weights_as='frequency'`` says so.
    weights_as : {'frequency', 'sampling'}, optional
        What the weights are. ``'frequency'`` is the model-based variance
        ``weights=`` alone already gives. With whole-number weights it is
        Stata's ``[fw=]`` in full, the fit on the data with every row
        repeated ``w`` times: ``nobs`` is the sum of the weights (the row
        count is ``model_info['n_rows']``), BIC uses it, and
        ``robust=`` / ``cluster=`` give the variance of the expanded rows.
        With fractional weights it is ``[iw=]``: the row count, and
        Stata's weighted-score sandwich. ``'sampling'`` (Stata ``[pw=]``)
        is for sampling and inverse-probability weights: the same
        coefficients with the robust variance, unless ``robust=`` or
        ``cluster=`` asks for another.
        Saying which also silences the warning about dispersed weights
        under the model-based variance. ``'analytic'`` is refused: Stata's
        ``[aw=]`` rescales the weights to sum to ``N``, which this
        function does not do.
    marginal_effects : str, optional
        ``'average'`` (AME), ``'mean'`` (MEM), or ``'at'`` (MER).
    odds_ratio : bool, default False
        Also report odds ratios (Stata ``logit, or``): ``summary()`` prints
        the table of ``exp(b)`` with its delta-method standard error and
        interval under the coefficient table, and
        ``model_info['odds_ratio']`` holds it. ``params`` stay log-odds, so
        postestimation is unchanged. ``result.odds_ratios(alpha=None)``
        returns the table after any logit fit, with or without this flag.
    maxiter : int, default 100
        Maximum Newton-Raphson iterations.
    tol : float, default 1e-8
        Convergence tolerance on log-likelihood change.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    at_values : dict, optional
        Variable values for ``marginal_effects='at'``.
    perfect_prediction : {'drop', 'keep'}, default 'drop'
        A regressor predicts the outcome perfectly when all successes lie on
        one side of some value of it and all failures on the other (an
        industry dummy with no treated firm, or one whose zero rows are all
        treated): its coefficient is infinite. ``'drop'`` keeps only the
        rows at that value and omits the regressor, as Stata does ("x != 0
        predicts failure perfectly"). Every level of a factor is checked,
        the reference level included, and the check is repeated until none
        is left. The omitted names and row count are in ``model_info``, and
        ``predict`` returns ``NaN`` for such rows.
        A regressor that separates the outcomes completely, so that no value
        of it holds both, raises ``DataInsufficient``, as Stata's r(2000)
        does.
        ``'keep'`` leaves the regressor in with a large coefficient, as R's
        ``glm`` and Stata's ``asis`` do; a complete separation is then
        flagged in ``model_info['separation']`` with a warning.

    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows): the likelihood is weighted by the design
        weights and the covariance is the survey linearisation sandwich
        over strata, PSUs and the finite population correction (R
        ``svyglm``, Stata ``svy: logit``), with t inference on the design
        degrees of freedom (#PSU - #strata). Cannot be combined with
        ``weights=``, ``cluster=`` or ``robust=``.
        The entry ``nobs_svy`` of ``survey_design`` in ``model_info`` is
        Stata's ``e(N)``, which also counts the zero-weight rows with a
        missing variable.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    EconometricResults
        Fitted model with ``.summary()``, ``.predict()``, diagnostics, etc.
        ``model_info['auc']`` is the area under the ROC curve of the
        fitted probabilities, weighted by the fit's weights when there are
        any (Stata ``lroc`` after a ``[fw=]`` or ``[iw=]`` fit gives the
        same number).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()  # binary `union` outcome
    >>> result = sp.logit("union ~ education + experience", data=df)
    >>> print(result.summary())  # doctest: +SKIP

    >>> # With odds ratios and robust SE
    >>> result = sp.logit("union ~ education + experience", data=df,
    ...                   robust='hc1', odds_ratio=True)

    >>> # Marginal effects at the mean
    >>> result = sp.logit("union ~ education + experience", data=df,
    ...                   marginal_effects='mean')
    >>> me = result.model_info['marginal_effects']
    >>> bool('dy/dx' in me.columns)
    True
    """
    if design is not None and getattr(design, "is_replicate_design", False):
        _args = dict(locals())
        from ..survey._replicate_refit import replicate_refit

        return replicate_refit(logit, _args, design, function="sp.logit")
    return _fit_binary(
        formula=formula,
        data=data,
        y=y,
        x=x,
        link="logit",
        robust=robust,
        cluster=cluster,
        weights=weights,
        marginal_effects=marginal_effects,
        odds_ratio=odds_ratio,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
        at_values=at_values,
        perfect_prediction=perfect_prediction,
        weights_as=weights_as,
        design=design,
    )


@records_call("probit")
@accepts_aliases(vce="robust")
@checks_input("probit", outcome=("formula", "y"))
@records_provenance("sp.probit")
@markout_clusters
def probit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    marginal_effects: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    at_values: Optional[Dict[str, float]] = None,
    perfect_prediction: str = "drop",
    weights_as: Optional[str] = None,
    design: Optional[Any] = None,
    *,
    missing: MissingPolicy = "drop",
    information: str = "observed",
) -> EconometricResults:
    """
    Probit regression via maximum likelihood.

    Equivalent to Stata's ``probit y x1 x2``.

    Parameters
    ----------
    formula : str, optional
        Formula like ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Data containing the variables.
    y : str, optional
        Dependent variable name (alternative to formula).
    x : list of str, optional
        Regressor names (alternative to formula).
    robust : str, default ``'nonrobust'``
        ``'nonrobust'`` for the MLE (information-matrix) SE. Two sandwich
        variances that differ only in the finite-sample factor:
        ``'robust'`` is Stata's ``vce(robust)`` (HC0 times ``N/(N-1)``) and
        ``'hc1'`` scales by ``N/(N-K)`` instead. They are not synonyms; to
        match Stata use ``'robust'``. ``result.inference_rule()`` reports
        which one a fit used. ``'opg'`` is Stata's ``vce(opg)``, the
        inverse outer product of the scores (unweighted fits only).
        ``'hc2'`` / ``'hc3'`` divide each score by ``(1 - h)^(1/2)`` /
        ``(1 - h)``, ``h`` the leverage of the row (R ``sandwich::vcovHC``
        on a ``glm``; not available in Stata), for small samples with
        influential rows; they use the expected information.
    cluster : str, optional
        Column name for clustered standard errors.
    weights : str, optional
        Weight column. Alone it is a frequency weight (Stata ``[fw=]`` /
        ``[iw=]``): the model-based variance scales with the weights. For
        sampling weights say so with ``weights_as='sampling'``. The number
        of observations and a robust or clustered variance read the
        weights as counts only when ``weights_as='frequency'`` says so.
    weights_as : {'frequency', 'sampling'}, optional
        What the weights are. ``'frequency'`` is the model-based variance
        ``weights=`` alone already gives. With whole-number weights it is
        Stata's ``[fw=]`` in full, the fit on the data with every row
        repeated ``w`` times: ``nobs`` is the sum of the weights (the row
        count is ``model_info['n_rows']``), BIC uses it, and
        ``robust=`` / ``cluster=`` give the variance of the expanded rows.
        With fractional weights it is ``[iw=]``: the row count, and
        Stata's weighted-score sandwich. ``'sampling'`` (Stata ``[pw=]``)
        is for sampling and inverse-probability weights: the same
        coefficients with the robust variance, unless ``robust=`` or
        ``cluster=`` asks for another.
        Saying which also silences the warning about dispersed weights
        under the model-based variance. ``'analytic'`` is refused: Stata's
        ``[aw=]`` rescales the weights to sum to ``N``, which this
        function does not do.
    marginal_effects : str, optional
        ``'average'`` (AME), ``'mean'`` (MEM), or ``'at'`` (MER).
    maxiter : int, default 100
        Maximum Newton-Raphson iterations.
    tol : float, default 1e-8
        Convergence tolerance on log-likelihood change.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    at_values : dict, optional
        Variable values for ``marginal_effects='at'``.
    perfect_prediction : {'drop', 'keep'}, default 'drop'
        A regressor predicts the outcome perfectly when all successes lie on
        one side of some value of it and all failures on the other (an
        industry dummy with no treated firm, or one whose zero rows are all
        treated): its coefficient is infinite. ``'drop'`` keeps only the
        rows at that value and omits the regressor, as Stata does ("x != 0
        predicts failure perfectly"). Every level of a factor is checked,
        the reference level included, and the check is repeated until none
        is left. The omitted names and row count are in ``model_info``, and
        ``predict`` returns ``NaN`` for such rows.
        A regressor that separates the outcomes completely, so that no value
        of it holds both, raises ``DataInsufficient``, as Stata's r(2000)
        does.
        ``'keep'`` leaves the regressor in with a large coefficient, as R's
        ``glm`` and Stata's ``asis`` do; a complete separation is then
        flagged in ``model_info['separation']`` with a warning.

    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows): the likelihood is weighted by the design
        weights and the covariance is the survey linearisation sandwich
        over strata, PSUs and the finite population correction (R
        ``svyglm``, Stata ``svy: probit``), with t inference on the design
        degrees of freedom (#PSU - #strata). Cannot be combined with
        ``weights=``, ``cluster=`` or ``robust=``.
        The entry ``nobs_svy`` of ``survey_design`` in ``model_info`` is
        Stata's ``e(N)``, which also counts the zero-weight rows with a
        missing variable.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).
    information : {'observed', 'expected'}, default 'observed'
        Information matrix the model-based and sandwich variances invert.
        ``'observed'`` is the negative Hessian of the log likelihood
        (Stata's ``probit``). ``'expected'`` is Fisher scoring's
        ``X' diag(f^2 / (p (1 - p))) X``, the one R's ``glm(family =
        binomial(link = "probit"))`` reports, also inside
        ``sandwich::vcovHC``. The two agree for the logit link only;
        point estimates are the same.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    EconometricResults
        Fitted model with ``.summary()``, ``.predict()``, diagnostics, etc.
        ``model_info['auc']`` is the area under the ROC curve of the
        fitted probabilities, weighted by the fit's weights when there are
        any (Stata ``lroc`` after a ``[fw=]`` or ``[iw=]`` fit gives the
        same number).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()  # binary `union` outcome
    >>> result = sp.probit("union ~ education + experience", data=df)
    >>> print(result.summary())  # doctest: +SKIP

    >>> # Average marginal effects with robust SE
    >>> result = sp.probit("union ~ education + experience", data=df,
    ...                    robust='hc1', marginal_effects='average')
    >>> me = result.model_info['marginal_effects']
    >>> bool('dy/dx' in me.columns)
    True
    """
    if design is not None and getattr(design, "is_replicate_design", False):
        _args = dict(locals())
        from ..survey._replicate_refit import replicate_refit

        return replicate_refit(probit, _args, design, function="sp.probit")
    return _fit_binary(
        formula=formula,
        data=data,
        y=y,
        x=x,
        link="probit",
        robust=robust,
        cluster=cluster,
        weights=weights,
        marginal_effects=marginal_effects,
        odds_ratio=False,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
        at_values=at_values,
        perfect_prediction=perfect_prediction,
        weights_as=weights_as,
        design=design,
        information=information,
    )


@records_call("cloglog")
@accepts_aliases(vce="robust")
@weight_rule("cloglog", recorded=True)
@records_provenance("sp.cloglog")
@markout_clusters
def cloglog(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    marginal_effects: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    at_values: Optional[Dict[str, float]] = None,
    perfect_prediction: str = "drop",
    weights_as: Optional[str] = None,
    information: str = "observed",
) -> EconometricResults:
    """
    Complementary log-log regression via maximum likelihood.

    Appropriate when P(Y=1) is small (rare events) or when the latent
    distribution is asymmetric (extreme value type I).

    Equivalent to Stata's ``cloglog y x1 x2``.

    Parameters
    ----------
    formula : str, optional
        Formula like ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Data containing the variables.
    y : str, optional
        Dependent variable name (alternative to formula).
    x : list of str, optional
        Regressor names (alternative to formula).
    robust : str, default ``'nonrobust'``
        ``'nonrobust'`` for the MLE (information-matrix) SE. Two sandwich
        variances that differ only in the finite-sample factor:
        ``'robust'`` is Stata's ``vce(robust)`` (HC0 times ``N/(N-1)``) and
        ``'hc1'`` scales by ``N/(N-K)`` instead. They are not synonyms; to
        match Stata use ``'robust'``. ``result.inference_rule()`` reports
        which one a fit used. ``'opg'`` is Stata's ``vce(opg)``, the
        inverse outer product of the scores (unweighted fits only).
        ``'hc2'`` / ``'hc3'`` divide each score by ``(1 - h)^(1/2)`` /
        ``(1 - h)``, ``h`` the leverage of the row (R ``sandwich::vcovHC``
        on a ``glm``; not available in Stata), for small samples with
        influential rows; they use the expected information.
    cluster : str, optional
        Column name for clustered standard errors.
    weights : str, optional
        Weight column. Alone it is a frequency weight (Stata ``[fw=]`` /
        ``[iw=]``): the model-based variance scales with the weights. For
        sampling weights say so with ``weights_as='sampling'``. The number
        of observations and a robust or clustered variance read the
        weights as counts only when ``weights_as='frequency'`` says so.
    weights_as : {'frequency', 'sampling'}, optional
        What the weights are. ``'frequency'`` is the model-based variance
        ``weights=`` alone already gives. With whole-number weights it is
        Stata's ``[fw=]`` in full, the fit on the data with every row
        repeated ``w`` times: ``nobs`` is the sum of the weights (the row
        count is ``model_info['n_rows']``), BIC uses it, and
        ``robust=`` / ``cluster=`` give the variance of the expanded rows.
        With fractional weights it is ``[iw=]``: the row count, and
        Stata's weighted-score sandwich. ``'sampling'`` (Stata ``[pw=]``)
        is for sampling and inverse-probability weights: the same
        coefficients with the robust variance, unless ``robust=`` or
        ``cluster=`` asks for another.
        Saying which also silences the warning about dispersed weights
        under the model-based variance. ``'analytic'`` is refused: Stata's
        ``[aw=]`` rescales the weights to sum to ``N``, which this
        function does not do.
    marginal_effects : str, optional
        ``'average'`` (AME), ``'mean'`` (MEM), or ``'at'`` (MER).
    maxiter : int, default 100
        Maximum Newton-Raphson iterations.
    tol : float, default 1e-8
        Convergence tolerance on log-likelihood change.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    at_values : dict, optional
        Variable values for ``marginal_effects='at'``.
    perfect_prediction : {'drop', 'keep'}, default 'drop'
        A regressor predicts the outcome perfectly when all successes lie on
        one side of some value of it and all failures on the other (an
        industry dummy with no treated firm, or one whose zero rows are all
        treated): its coefficient is infinite. ``'drop'`` keeps only the
        rows at that value and omits the regressor, as Stata does ("x != 0
        predicts failure perfectly"). Every level of a factor is checked,
        the reference level included, and the check is repeated until none
        is left. The omitted names and row count are in ``model_info``, and
        ``predict`` warns that its value for such rows ignores the regressor.
        A regressor that separates the outcomes completely, so that no value
        of it holds both, raises ``DataInsufficient``, as Stata's r(2000)
        does.
        ``'keep'`` leaves the regressor in with a large coefficient, as R's
        ``glm`` and Stata's ``asis`` do; a complete separation is then
        flagged in ``model_info['separation']`` with a warning.

    information : {'observed', 'expected'}, default 'observed'
        Information matrix the model-based and sandwich variances invert.
        ``'observed'`` is the negative Hessian of the log likelihood
        (Stata's ``cloglog``). ``'expected'`` is Fisher scoring's
        ``X' diag(f^2 / (p (1 - p))) X``, the one R's ``glm(family =
        binomial(link = "cloglog"))`` reports, also inside
        ``sandwich::vcovHC``. The two agree for the logit link only;
        point estimates are the same.
    Returns
    -------
    EconometricResults
        Fitted model with ``.summary()``, ``.predict()``, diagnostics, etc.
        ``model_info['auc']`` is the area under the ROC curve of the
        fitted probabilities, weighted by the fit's weights when there are
        any (Stata ``lroc`` after a ``[fw=]`` or ``[iw=]`` fit gives the
        same number).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()  # binary `union` outcome
    >>> result = sp.cloglog("union ~ education + experience", data=df)
    >>> print(result.summary())  # doctest: +SKIP
    >>> bool(result.model_info['link'] == 'cloglog')
    True
    """
    return _fit_binary(
        formula=formula,
        data=data,
        y=y,
        x=x,
        link="cloglog",
        robust=robust,
        cluster=cluster,
        weights=weights,
        marginal_effects=marginal_effects,
        odds_ratio=False,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
        at_values=at_values,
        perfect_prediction=perfect_prediction,
        weights_as=weights_as,
        information=information,
    )


def _public_predict_signature() -> inspect.Signature:
    """``result.predict``'s signature without the arguments the fit binds."""
    params = list(inspect.signature(_bound_result_predict).parameters.values())[3:]
    return inspect.Signature([q for q in params if not q.name.startswith("_")])


_PREDICT_SIGNATURE = _public_predict_signature()
