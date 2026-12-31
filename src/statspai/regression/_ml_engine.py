"""Newton maximiser, linear restrictions and result assembly for new
maximum-likelihood estimators of the discrete-choice family.

``newton_maximise`` takes the closed-form derivatives of a log-likelihood
and climbs with step halving; where the Hessian is not negative definite it
uses the Hessian with its eigenvalues replaced by minus their absolute
values, which is an ascent direction. Linear restrictions ``C b = q`` are
imposed by reparametrising ``b = b0 + N g`` (``N`` spans the null space of
``C``), so a constrained fit is an unconstrained one in ``g``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..core._vcov import ml_vcov
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._optim_helpers import require_two_clusters, se_from_vcov

#: ``theta -> (log-likelihood, per-observation scores, Hessian)``
Derivatives = Callable[[np.ndarray], Tuple[float, np.ndarray, np.ndarray]]


class NewtonFit(NamedTuple):
    """What :func:`newton_maximise` returns."""

    theta: np.ndarray
    ll: float
    scores: np.ndarray
    hessian: np.ndarray
    n_iter: int
    converged: bool


def _ascent_step(H: np.ndarray, g: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Newton step and whether ``-H`` was positive definite."""
    neg = -0.5 * (H + H.T)
    # scale to a unit diagonal: the test of definiteness and the step then
    # do not depend on the units of the regressors
    d = np.sqrt(np.maximum(np.abs(np.diag(neg)), 1e-300))
    A = neg / np.outer(d, d)
    try:
        L = np.linalg.cholesky(A)
        return np.linalg.solve(L.T, np.linalg.solve(L, g / d)) / d, True
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(A)
        w = np.maximum(np.abs(w), 1e-6 * max(1.0, float(np.abs(w).max())))
        return (U @ ((U.T @ (g / d)) / w)) / d, False


def newton_maximise(
    derivatives: Derivatives,
    theta0: np.ndarray,
    *,
    maxiter: int = 200,
    tol: float = 1e-8,
    who: str = "ml",
    boundary: Optional[Callable[[np.ndarray], bool]] = None,
) -> NewtonFit:
    """Maximise a log-likelihood by Newton-Raphson with step halving.

    Convergence is Stata's scaled-gradient rule ``g'(-H)^{-1} g < tol`` at a
    point where ``-H`` is positive definite; up to three more steps then
    take the estimate to rounding error. ``boundary(theta)`` true stops the
    search unconverged: the maximum lies on the edge of the parameter space.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    ll, S, H = derivatives(theta)
    if not np.isfinite(ll):
        raise NumericalInstability(
            f"{who}: the log-likelihood is not finite at the starting values.",
            recovery_hint="Rescale the regressors, or pass start=.",
        )
    converged, polish, it = False, 0, 0
    for it in range(1, maxiter + 1):
        g = S.sum(axis=0)
        if not g.size:
            converged = True
            break
        step, concave = _ascent_step(H, g)
        crit = float(g @ step)
        if concave and crit < tol:
            converged = True
            if crit < 1e-22 or polish >= 3:
                break
            polish += 1
        t, moved = 1.0, False
        for _ in range(50):
            cand = theta + t * step
            with np.errstate(all="ignore"):
                new = derivatives(cand)
            if (
                np.isfinite(new[0])
                and np.all(np.isfinite(new[2]))
                and new[0] >= ll - 1e-12 * max(1.0, abs(ll))
            ):
                moved = True
                break
            t *= 0.5
        if not moved:
            break
        theta, (ll, S, H) = cand, new
        if boundary is not None and boundary(theta):
            converged = False
            break
    return NewtonFit(theta, float(ll), S, H, it, converged)


def warn_not_converged(who: str, n_iter: int, stacklevel: int = 3) -> None:
    """The warning every estimator of this module family gives."""
    warnings.warn(
        f"{who}: Newton-Raphson stopped after {n_iter} iteration(s) without "
        "meeting the convergence criterion; the estimates are not an optimum. "
        "model_info['converged'] is False.",
        ConvergenceWarning,
        stacklevel=stacklevel,
    )


def linear_restrictions(
    constraints: Any, names: Sequence[str], who: str
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    """``b = b0 + N g`` for the linear ``constraints`` on ``names``.

    ``constraints`` follows the grammar of :func:`sp.test` (``"x1 = x2"``,
    ``"[2]x1 = [3]x1"``, ``"x1 + x2 = 1"``, a list of them) or is the pair
    ``(R, r)`` of ``R b = r``. Returns ``(b0, N, labels, R, r)`` with the
    redundant rows of ``R`` dropped.
    """
    k = len(names)
    labels: List[str]
    if (
        isinstance(constraints, tuple)
        and len(constraints) == 2
        and not isinstance(constraints[0], str)
    ):
        R = np.atleast_2d(np.asarray(constraints[0], dtype=float))
        r = np.atleast_1d(np.asarray(constraints[1], dtype=float))
        if R.shape != (r.size, k):
            raise MethodIncompatibility(
                f"{who}: constraints=(R, r) needs R with {k} columns and as "
                f"many rows as r; got R {R.shape} and r of length {r.size}.",
                recovery_hint=f"The columns of R follow {list(names)[:6]} ...",
            )
        labels = [f"R[{i}] b = {v:g}" for i, v in enumerate(r)]
    else:
        from ..postestimation.hypothesis import _parse_hypothesis

        items = [constraints] if isinstance(constraints, str) else list(constraints)
        if not items:
            raise MethodIncompatibility(
                f"{who}: constraints= is empty.",
                recovery_hint="Pass None for an unconstrained fit.",
            )
        zero = pd.Series(np.zeros(k), index=list(names))
        R, r = _parse_hypothesis(items, zero)
        labels = [str(c) for c in items]
    rows: List[int] = []
    for i in range(R.shape[0]):
        if _matrix_rank(R[rows + [i]]) > len(rows):
            rows.append(i)
    if not rows:
        raise MethodIncompatibility(
            f"{who}: the constraints involve no coefficient.",
            recovery_hint="Each constraint restricts at least one coefficient.",
        )
    Rk, rk = R[rows], r[rows]
    b0 = _pinv(Rk) @ rk
    if not np.allclose(R @ b0, r, atol=1e-8 * max(1.0, float(np.abs(r).max()))):
        raise MethodIncompatibility(
            f"{who}: the constraints contradict each other.",
            recovery_hint="Two constraints fix the same combination of "
            "coefficients to different values.",
        )
    _, _, vt = np.linalg.svd(Rk)
    return b0, vt[len(rows) :].T, labels, Rk, rk


def restricted_derivatives(
    derivatives: Derivatives, b0: np.ndarray, N: np.ndarray
) -> Derivatives:
    """Derivatives in ``g`` of a log-likelihood evaluated at ``b0 + N g``."""

    def inner(g: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        ll, S, H = derivatives(b0 + N @ g)
        return ll, S @ N, N.T @ H @ N

    return inner


def information_inverse(H: np.ndarray, who: str) -> np.ndarray:
    """``(-H)^{-1}``; refuses a Hessian that is not negative definite."""
    neg = -0.5 * (H + H.T)
    if neg.size == 0:
        return np.zeros_like(neg)
    d = np.sqrt(np.maximum(np.abs(np.diag(neg)), 1e-300))
    A = neg / np.outer(d, d)
    w = np.linalg.eigvalsh(A)
    if not np.all(np.isfinite(w)) or w.min() <= 1e-11 * max(1.0, float(w.max())):
        raise NumericalInstability(
            f"{who}: the information matrix is singular at the estimate; a "
            "parameter is not identified by these data.",
            recovery_hint="Drop a regressor that does not vary in the needed "
            "direction, or simplify the model.",
            diagnostics={"smallest_scaled_eigenvalue": float(w.min())},
        )
    return np.asarray(np.linalg.inv(A) / np.outer(d, d))


def ml_covariance(
    fit: NewtonFit, kind: str, clusters: Optional[np.ndarray], who: str
) -> np.ndarray:
    """Covariance of a :class:`NewtonFit` under Stata's ML conventions
    (``core._vcov.ml_vcov``)."""
    bread = information_inverse(fit.hessian, who)
    if clusters is not None:
        require_two_clusters(clusters, who)
    return np.asarray(
        ml_vcov(
            bread,
            fit.scores if kind != "nonrobust" else None,
            kind=kind,
            clusters=clusters,
        )
    )


def group_constant(values: np.ndarray, starts: np.ndarray, who: str) -> np.ndarray:
    """One cluster label per contiguous group; refuses a group in two clusters."""
    codes = pd.factorize(values)[0]
    if codes.size and np.any(
        np.maximum.reduceat(codes, starts) != np.minimum.reduceat(codes, starts)
    ):
        raise MethodIncompatibility(
            f"{who}: a case spans more than one cluster; cases must be nested "
            "within clusters.",
            recovery_hint="Cluster on a variable that is constant within case.",
        )
    return np.asarray(values[starts])


def check_enough(n: int, k: int, who: str, unit: str = "observations") -> None:
    """Refuse a fit with no more units than parameters."""
    if n <= k:
        raise DataInsufficient(
            f"{who}: {n} {unit} for {k} parameters.",
            recovery_hint="Use fewer regressors or a larger sample.",
            diagnostics={"n": n, "n_params": k},
        )


def likelihood_result(
    *,
    names: Sequence[str],
    theta: np.ndarray,
    vcov: np.ndarray,
    model_info: Dict[str, Any],
    data_info: Dict[str, Any],
    ll: float,
    ll_null: float,
    df_lr: int,
    n_params: int,
    n_bic: int,
    alpha: float,
    extra_diagnostics: Optional[Dict[str, Any]] = None,
) -> EconometricResults:
    """:class:`EconometricResults` with the keys every fit of this family has
    (``ll``, ``ll_null``, ``lr_chi2``, ``pseudo_r2``, ``aic``, ``bic`` ...)."""
    lr = float(2.0 * (ll - ll_null))
    p_lr = float(stats.chi2.sf(lr, df_lr)) if df_lr > 0 else float("nan")
    r2 = 1.0 - ll / ll_null if ll_null != 0 else float("nan")
    aic = -2.0 * ll + 2.0 * n_params
    bic = -2.0 * ll + np.log(n_bic) * n_params
    info = {
        **model_info,
        "log_likelihood": float(ll),
        "log_likelihood_0": float(ll_null),
        "ll": float(ll),
        "ll_null": float(ll_null),
        "lr_chi2": lr,
        "lr_df": int(df_lr),
        "lr_pvalue": p_lr,
        "pseudo_r2": float(r2),
        "aic": float(aic),
        "bic": float(bic),
        "alpha": alpha,
    }
    diagnostics = {
        "Pseudo R-squared": float(r2),
        "Log-Likelihood": float(ll),
        "Log-Lik. (null)": float(ll_null),
        "LR chi2": lr,
        "Prob > chi2": p_lr,
        "AIC": float(aic),
        "BIC": float(bic),
        **(extra_diagnostics or {}),
    }
    labels = list(names)
    return EconometricResults(
        params=pd.Series(np.asarray(theta, dtype=float), index=labels),
        std_errors=pd.Series(se_from_vcov(vcov), index=labels),
        model_info=info,
        data_info={
            "var_cov": np.asarray(vcov, dtype=float),
            "var_names": labels,
            "n_params": int(n_params),
            "inference": "z",
            **data_info,
        },
        diagnostics=diagnostics,
    )
