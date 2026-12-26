"""
Analytic gradient of the random-intercept GLMM marginal likelihood.

For a single scalar random intercept (``q = 1``) the Laplace and adaptive
Gauss-Hermite (AGHQ) approximations of each group's integral are

    log L_g = logsumexp_k t_gk,
    t_gk    = sum_i l_i(a_i + u_gk) - u_gk^2 / (2 v) - log(2 pi v) / 2
              + x_k^2 + log w_k + log(2) / 2 + log s_g,
    u_gk    = u_g + sqrt(2) s_g x_k,      s_g = H_g^(-1/2),

with ``a = X b + offset``, ``v`` the random-intercept variance, ``u_g``
the conditional mode and ``H_g`` the curvature of the log integrand
there.  The Laplace approximation is the one-node rule ``x = 0``,
``w = sqrt(pi)``.  The nodes move with the parameters through ``u_g`` and
``H_g``; the implicit-function theorem gives

    du_g/da_i = -W_i / Hobs_g,        du_g/dv = u_g / (v^2 Hobs_g),
    dH_g/da_i = C'_i + S'_g du_g/da_i,
    dH_g/dv   = -1 / v^2 + S'_g du_g/dv,

where ``W`` is the observed information on eta, ``Hobs_g = sum W + 1/v``,
``C`` the curvature used to scale the nodes (observed or Fisher weight),
``C'`` its derivative in eta and ``S'_g`` the group sum of ``C'``.  The
gradient of ``log L_g`` is then the posterior-weighted (softmax of
``t_gk``) direct derivative plus the node-movement terms.  It is the
exact derivative of the same objective :func:`.glmm._glmm_nll_ri`
evaluates, so quasi-Newton runs on it and Hessians differenced from it
need one gradient per parameter instead of ``O(k^2)`` likelihoods.

``C'`` and the derivatives in the packed dispersion parameter are taken
per observation by five-point differences of the family's own closed
forms, which keeps every family on one code path; the per-observation
functions are O(1), so those differences are accurate to ~1e-12.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy import special

from . import _glmm_ri as _ri
from ._core import _n_cov_params, _unpack_G

_LOG_2PI = float(np.log(2.0 * np.pi))
_SQRT2 = float(np.sqrt(2.0))
_H_ETA = 1e-3  # five-point stencil step on eta (O(h^4) truncation)
_H_DISP = 1e-3  # same, on the packed dispersion


def _five_point(fn: Callable[[float], Any], h: float) -> Any:
    """Five-point central difference ``f'(0)`` of ``fn(delta)``."""
    return (8.0 * (fn(h) - fn(-h)) - (fn(2.0 * h) - fn(-2.0 * h))) / (12.0 * h)


def ri_nll_and_grad(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    off: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    p_fixed: int,
    cov_type: str,
    family: Any,
    u_cache: np.ndarray,
    nAGQ: int,
    gh_nodes: Optional[np.ndarray],
    gh_log_weights: Optional[np.ndarray],
    observed: bool = True,
) -> Tuple[float, np.ndarray]:
    """Negative marginal log-likelihood and its gradient in ``theta``.

    Same arguments and parameter layout as :func:`.glmm._glmm_nll_ri`
    (``[beta, covariance parameter, packed dispersion]``).  Returns
    ``(1e12, zeros)`` where that function returns its ``1e12`` sentinel.
    """
    theta = np.asarray(theta, dtype=float)
    k_all = theta.size
    bad = (1e12, np.zeros(k_all))
    beta = theta[:p_fixed]
    n_cov = _n_cov_params(1, cov_type)
    v = float(_unpack_G(theta[p_fixed : p_fixed + n_cov], 1, cov_type)[0, 0])
    # A trial step can send the log variance far out on data with no group
    # variance; 1 / v**2 then leaves the range of a double (OverflowError).
    if not 1e-100 < v < 1e100:
        return bad
    # dv / d(covariance parameter): G = exp(2 t) (Cholesky) or exp(t).
    dv_dt = 2.0 * v if cov_type == "unstructured" else v
    n_disp = int(family.n_disp_params)
    disp_packed = theta[p_fixed + n_cov :]
    disp = family.parse_dispersion(disp_packed) if n_disp else None
    a = X @ beta + off
    inv_v = 1.0 / v

    def point(eta: np.ndarray, d: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
        mu = family.inv_link(eta)
        return (
            np.asarray(family.log_lik_vec(y, mu, w, d), dtype=float),
            np.asarray(family.score_eta(y, mu, w, d), dtype=float),
        )

    def curv(eta: np.ndarray, d: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
        mu = family.inv_link(eta)
        W = np.asarray(family.obs_weight(y, mu, w, d), dtype=float)
        C = W if observed else np.asarray(family.irls_weight(mu, w, d), dtype=float)
        return W, C

    def curv_score(eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _, C = curv(eta, disp)
        return C, point(eta, disp)[1]

    u, H, _ = _ri.ri_mode(
        a,
        gidx,
        n_groups,
        v,
        curv_score,
        u_cache,
        loglik_vec=lambda eta: point(eta, disp)[0],
    )
    u_cache[:] = u
    if not np.all(H > 0) or not np.all(np.isfinite(u)):
        return bad

    eta_hat = a + u[gidx]
    W_hat, C_hat = curv(eta_hat, disp)
    H_obs = np.bincount(gidx, weights=W_hat, minlength=n_groups) + inv_v
    if not np.all(H_obs > 0):
        return bad
    C_prime = _five_point(lambda dl: curv(eta_hat + dl, disp)[1], _H_ETA)
    S_prime = np.bincount(gidx, weights=C_prime, minlength=n_groups)
    sig = 1.0 / np.sqrt(H)
    log_sig = np.log(sig)

    if nAGQ > 1 and gh_nodes is not None and gh_log_weights is not None:
        nodes = np.asarray(gh_nodes, dtype=float)
        log_w = np.asarray(gh_log_weights, dtype=float)
    else:  # Laplace = one node at 0 with weight sqrt(pi)
        nodes = np.zeros(1)
        log_w = np.array([0.5 * np.log(np.pi)])
    K = nodes.size
    log_v = np.log(v)

    t = np.empty((n_groups, K))
    D = np.empty((n_groups, K))
    u_nodes = np.empty((n_groups, K))
    s_nodes = []
    dl_disp_nodes = []
    for k in range(K):
        u_k = u + _SQRT2 * sig * nodes[k]
        eta_k = a + u_k[gidx]
        ll_k, s_k = point(eta_k, disp)
        t[:, k] = (
            np.bincount(gidx, weights=ll_k, minlength=n_groups)
            - 0.5 * (_LOG_2PI + log_v)
            - 0.5 * u_k**2 * inv_v
            + nodes[k] ** 2
            + log_w[k]
            + 0.5 * np.log(2.0)
            + log_sig
        )
        D[:, k] = np.bincount(gidx, weights=s_k, minlength=n_groups) - u_k * inv_v
        u_nodes[:, k] = u_k
        s_nodes.append(s_k)
        if n_disp:
            dl = _five_point(
                lambda h, e=eta_k: point(e, family.parse_dispersion(disp_packed + h))[
                    0
                ],
                _H_DISP,
            )
            dl_disp_nodes.append(np.bincount(gidx, weights=dl, minlength=n_groups))
    if not np.all(np.isfinite(t)):
        return bad
    log_L = special.logsumexp(t, axis=1)
    p = np.exp(t - log_L[:, None])

    A = np.sum(p * D, axis=1)
    B = _SQRT2 * np.sum(p * D * nodes[None, :], axis=1)
    # d log L / dH through s_g (node scale) and log s_g.
    E = -0.5 * B * sig**3 - 0.5 / H

    # --- linear predictor a_i (hence beta) ---------------------------------
    R1 = np.zeros_like(a)
    for k in range(K):
        R1 += p[gidx, k] * s_nodes[k]
    du_da = -W_hat / H_obs[gidx]
    dH_da = C_prime + S_prime[gidx] * du_da
    r = R1 + A[gidx] * du_da + E[gidx] * dH_da
    grad = np.empty(k_all)
    grad[:p_fixed] = X.T @ r

    # --- random-intercept variance v -------------------------------------
    du_dv = u / (v**2 * H_obs)
    dH_dv = -(inv_v**2) + S_prime * du_dv
    direct_v = np.sum(p * (-0.5 * inv_v + 0.5 * u_nodes**2 * inv_v**2), axis=1)
    dlogL_dv = float(np.sum(direct_v + A * du_dv + E * dH_dv))
    grad[p_fixed] = dlogL_dv * dv_dt

    # --- packed dispersion ------------------------------------------------
    if n_disp:

        def at_hat(h: float) -> np.ndarray:
            d_h = family.parse_dispersion(disp_packed + h)
            return np.concatenate([point(eta_hat, d_h)[1], curv(eta_hat, d_h)[1]])

        both = _five_point(at_hat, _H_DISP)
        ds_dr, dC_dr = both[: a.size], both[a.size :]
        du_dr = np.bincount(gidx, weights=ds_dr, minlength=n_groups) / H_obs
        dH_dr = np.bincount(gidx, weights=dC_dr, minlength=n_groups) + S_prime * du_dr
        direct_r = np.sum(p * np.column_stack(dl_disp_nodes), axis=1)
        grad[p_fixed + n_cov] = float(np.sum(direct_r + A * du_dr + E * dH_dr))

    ll = float(np.sum(log_L))
    if not np.isfinite(ll) or not np.all(np.isfinite(grad)):
        return bad
    return -ll, -grad


# ---------------------------------------------------------------------------
# Second-order tools on an analytic gradient
# ---------------------------------------------------------------------------


def parameter_steps(X: np.ndarray, n_rest: int, base: float) -> np.ndarray:
    """Difference steps scaled so each one moves eta by about ``base``.

    A fixed step on ``beta_j`` moves the linear predictor by ``step * x_j``:
    on a regressor such as age squared (values ~1e3) a step of 1e-3 shifts
    eta by ~1, far outside the quadratic region, and the differenced
    Hessian loses positive definiteness.  The step on ``beta_j`` is
    ``base / rms(x_j)``; covariance and dispersion parameters are on the
    log scale and take ``base``.
    """
    rms = np.sqrt(np.mean(np.asarray(X, dtype=float) ** 2, axis=0))
    rms = np.where(rms > 0, rms, 1.0)
    return np.concatenate([base / rms, np.full(n_rest, base)])


def hessian_from_gradient(
    grad: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    steps: np.ndarray,
    richardson: bool = True,
) -> np.ndarray:
    """Symmetrised Jacobian of ``grad`` by central differences.

    With ``richardson`` the columns are ``(4 J(h) - J(2h)) / 3``, which
    removes the O(h^2) truncation term.
    """
    theta = np.asarray(theta, dtype=float)
    k = theta.size
    J = np.empty((k, k))
    for j in range(k):
        h = float(steps[j])
        e = np.zeros(k)
        e[j] = h
        d1 = (grad(theta + e) - grad(theta - e)) / (2.0 * h)
        if richardson:
            d2 = (grad(theta + 2.0 * e) - grad(theta - 2.0 * e)) / (4.0 * h)
            J[:, j] = (4.0 * d1 - d2) / 3.0
        else:
            J[:, j] = d1
    return 0.5 * (J + J.T)


def newton_polish(
    fun_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    theta: np.ndarray,
    steps: np.ndarray,
    max_steps: int = 30,
    xtol: float = 1e-6,
) -> Tuple[np.ndarray, bool]:
    """Newton steps on the analytic gradient (cf. ``glmm._newton_polish``).

    The Hessian (one differenced gradient per parameter) is reused across
    steps while they contract by at least half each time and refreshed
    otherwise; from a quasi-Newton optimum the reused Hessian converges
    in a few gradient evaluations.  Each step is backtracked so the
    objective never increases.  Returns ``(theta, converged)``;
    ``converged`` is ``False`` when the Hessian is not positive definite,
    and ``theta`` is then the last point at which it was.
    """
    theta = np.asarray(theta, dtype=float).copy()

    def grad(th: np.ndarray) -> np.ndarray:
        return fun_grad(th)[1]

    f0, g = fun_grad(theta)
    last_pd = theta.copy()
    H: Optional[np.ndarray] = None
    prev_move = np.inf
    for _ in range(max_steps):
        if H is None:
            H = hessian_from_gradient(grad, theta, steps, richardson=False)
            try:
                np.linalg.cholesky(H)
            except np.linalg.LinAlgError:
                return last_pd, False
            last_pd = theta.copy()
            prev_move = np.inf
        step = np.linalg.solve(H, g)
        t = 1.0
        accepted = False
        for _ in range(30):
            cand = theta - t * step
            f1, g1 = fun_grad(cand)
            if np.isfinite(f1) and f1 <= f0 + 1e-12 * max(abs(f0), 1.0):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            # No decrease along the Newton direction: at the noise floor.
            return theta, True
        theta, f0, g = cand, f1, g1
        # Converged once the move is a negligible fraction of a difference
        # step (steps are scaled to move eta equally in every direction).
        move = float(np.max(np.abs(t * step) / steps))
        if move < xtol:
            return theta, True
        if t < 1.0 or move > 0.5 * prev_move:
            H = None  # not contracting: refresh the Hessian
        prev_move = move
    return theta, True


def oim_cov_from_gradient(
    grad: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    steps: np.ndarray,
) -> Optional[np.ndarray]:
    """Inverse observed information from the differenced analytic gradient.

    Returns ``None`` when the Hessian is not positive definite.
    """
    H = hessian_from_gradient(grad, theta, steps, richardson=True)
    k = H.shape[0]
    try:
        L = np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return None
    Linv = np.linalg.solve(L, np.eye(k))
    return np.asarray(Linv.T @ Linv)


#: Overdispersion below which a negative binomial is taken for a Poisson when
#: standard errors are computed. The likelihood differs by order alpha.
ZERO_OVERDISPERSION = 1e-6


def oim_cov_dispersion_held(
    nll: Callable[[np.ndarray], float],
    fun_grad: Optional[Callable[[np.ndarray], Tuple[float, np.ndarray]]],
    theta: np.ndarray,
    steps: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Inverse observed information with the last parameter held.

    For a dispersion at its boundary: the likelihood is flat in its logarithm,
    the other parameters keep the information they have in the model without
    it, and its row and column are zero.
    """
    from .glmm import _numerical_oim_cov

    theta = np.asarray(theta, dtype=float)
    tail = theta[-1:]
    if fun_grad is not None and steps is not None:
        exact = fun_grad

        def grad(th: np.ndarray) -> np.ndarray:
            return np.asarray(exact(np.concatenate([th, tail]))[1][:-1])

        free = oim_cov_from_gradient(grad, theta[:-1], steps[:-1])
    else:
        free = _numerical_oim_cov(
            lambda th: nll(np.concatenate([th, tail])), theta[:-1]
        )
    if free is None:
        return None
    out = np.zeros((theta.size, theta.size))
    out[:-1, :-1] = free
    return out
