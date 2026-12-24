"""Mean-variance adaptive quadrature for one random intercept (Stata's default
``intmethod(mvaghermite)``).

The nodes of a group are ``u = sigma (m_j + s_j x_k)`` with ``m_j`` and
``s_j`` the posterior mean and standard deviation of the standardised effect,
computed by the same rule and iterated to a fixed point. As in Stata the
likelihood is differentiated with the nodes held where they are, and the nodes
move after every Newton step. The rule is not exact, so the estimates are the
point where those two steps agree, not the maximiser of a fixed function;
both coincide as the number of points grows.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, NamedTuple, Optional, Tuple

import numpy as np
from scipy import special

from ..exceptions import ConvergenceWarning, MethodIncompatibility
from . import _glmm_ri as _ri

_LOG_2PI = float(np.log(2.0 * np.pi))


class Pieces(NamedTuple):
    """The conditional model at one parameter vector."""

    eta_fixed: np.ndarray
    sigma2: float
    curv_score: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
    loglik_vec: Callable[[np.ndarray], np.ndarray]


class MVFit(NamedTuple):
    theta: np.ndarray
    nll: float
    cov: Optional[np.ndarray]
    converged: bool


def check_intmethod(
    intmethod: Any,
    n_points: int,
    function: str,
    single_intercept: bool,
    plain_vce: bool,
    observed: bool,
) -> bool:
    """Whether the mean-variance rule was asked for; refuses what it lacks."""
    if intmethod not in ("mcaghermite", "mvaghermite"):
        raise MethodIncompatibility(
            f"{function}(): intmethod must be 'mcaghermite' or 'mvaghermite'; "
            f"got {intmethod!r} (nAGQ=1 is the Laplace approximation).",
            diagnostics={"intmethod": intmethod},
        )
    if intmethod == "mcaghermite" or n_points == 1:
        return False
    if not (single_intercept and plain_vce and observed):
        raise MethodIncompatibility(
            f"{function}(): intmethod='mvaghermite' is available for one random "
            "intercept with vce='oim' and curvature='observed'.",
            recovery_hint="Drop intmethod= (mode-curvature nodes); both rules "
            "approach the same integral as nAGQ grows.",
            diagnostics={"intmethod": intmethod},
        )
    return True


def fit(
    pieces: Callable[[np.ndarray], Pieces],
    theta0: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    n_points: int,
    function: str,
    max_iter: int = 100,
) -> MVFit:
    """Newton from ``theta0`` (the mode-curvature estimates)."""
    from .glmm import _numerical_gradient, _numerical_hessian, _numerical_oim_cov

    x, w = np.polynomial.hermite_e.hermegauss(n_points)
    log_w = np.log(w) + 0.5 * x**2

    def group_logs(p: Pieces, v: np.ndarray, log_s: np.ndarray) -> np.ndarray:
        """Log of every term of every group's sum, (groups, points)."""
        sigma = np.sqrt(p.sigma2)
        out = np.empty_like(v)
        for k in range(v.shape[1]):
            rows = p.loglik_vec(p.eta_fixed + sigma * v[gidx, k])
            out[:, k] = np.bincount(gidx, weights=rows, minlength=n_groups)
        total: np.ndarray = out - 0.5 * v**2 - 0.5 * _LOG_2PI
        total = total + log_s[:, None] + log_w
        return total

    def adapt(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = pieces(theta)
        sigma = np.sqrt(p.sigma2)
        u, H, _ = _ri.ri_mode(
            p.eta_fixed,
            gidx,
            n_groups,
            p.sigma2,
            p.curv_score,
            np.zeros(n_groups),
            loglik_vec=p.loglik_vec,
        )
        m, s = u / sigma, 1.0 / (np.sqrt(H) * sigma)
        for _ in range(200):
            v = m[:, None] + s[:, None] * x
            prob = special.softmax(group_logs(p, v, np.log(s)), axis=1)
            m_new = np.sum(prob * v, axis=1)
            s_new = np.sqrt(np.sum(prob * (v - m_new[:, None]) ** 2, axis=1))
            if not np.all(s_new > 0):
                break  # keep the last nodes with a spread
            change = max(np.max(np.abs(m_new - m)), np.max(np.abs(s_new - s)))
            m, s = m_new, s_new
            if change < 1e-12:
                break
        return m[:, None] + s[:, None] * x, np.log(s)

    def frozen(theta: np.ndarray) -> Callable[[np.ndarray], float]:
        v, log_s = adapt(theta)

        def nll(th: np.ndarray) -> float:
            p = pieces(th)
            if not (np.isfinite(p.sigma2) and p.sigma2 > 0):
                return 1e12
            terms = group_logs(p, v, log_s)
            return -float(np.sum(special.logsumexp(terms, axis=1)))

        return nll

    theta = np.asarray(theta0, dtype=float).copy()
    converged = False
    for _ in range(max_iter):
        nll = frozen(theta)
        # the O(h^2) term of the central difference is extrapolated away
        g = (
            4.0 * _numerical_gradient(nll, theta, 1e-4)
            - _numerical_gradient(nll, theta, 2e-4)
        ) / 3.0
        try:
            step = np.linalg.solve(_numerical_hessian(nll, theta), g)
        except np.linalg.LinAlgError:
            break
        size = float(np.max(np.abs(step)))
        if not np.isfinite(size):
            break
        theta = theta - step * min(1.0, 1.0 / size)
        if size < 1e-8:
            converged = True
            break
    if not converged:
        warnings.warn(
            ConvergenceWarning(
                f"{function}: the mean-variance adaptive iterations did not "
                "settle; use more quadrature points or "
                "intmethod='mcaghermite'.",
                recovery_hint="Raise nAGQ or drop intmethod=.",
            ),
            stacklevel=4,
        )
    nll = frozen(theta)
    return MVFit(theta, nll(theta), _numerical_oim_cov(nll, theta), converged)
