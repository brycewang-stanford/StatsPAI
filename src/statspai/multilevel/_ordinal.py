"""
Random-effects ordinal logit (``meologit``).

Model
-----
For ordinal outcome ``y_ij ∈ {1, ..., K}`` (K ≥ 3), latent threshold
formulation:

    P(y_ij ≤ k | u_j) = F(κ_k − x_ij' β − z_ij' u_j),  k = 1, ..., K-1
    P(y_ij = k | u_j) = F(κ_k − η_ij) − F(κ_{k-1} − η_ij)

with κ_0 = -∞, κ_K = +∞, F = standard logistic CDF, and random effects
``u_j ~ N(0, G)``.  No intercept enters β — its identification is
absorbed by the threshold parameters.

Estimation
----------
Laplace approximation (default) and adaptive Gauss-Hermite quadrature
(``nAGQ > 1``; with random slopes the ``nAGQ ** q`` rule of
:mod:`._glmm_multi`).  The curvature of the log integrand at the
conditional mode is, by default, the observed information per observation

    W_i(η) = s_i(η)² + [f'(b_i) − f'(a_i)] / p_i,
    a_i = κ_{y_i} − η,  b_i = κ_{y_i − 1} − η,  s_i = [f(b_i) − f(a_i)] / p_i,

with ``f(t) = F(t)(1 − F(t))`` the logistic pdf and ``f' = f (1 − 2F)``.
It is non-negative because the cumulative-logit likelihood is log-concave
in η.  This is the Laplace approximation proper and what Stata
``meologit`` (``intmethod(laplace)`` / ``mcaghermite``) and
``ordinal::clmm`` compute.  ``curvature='expected'`` substitutes the
Fisher information ``Σ_k [f(κ_{k-1} − η) − f(κ_k − η)]² / P_k``.

The fixed-effect and threshold standard errors are the inverse numerical
Hessian of the approximated marginal log-likelihood over the full
parameter vector (β, thresholds, covariance parameters) — ``vce(oim)``.

Threshold parameters are reparameterised as

    κ_1 = δ_1,         κ_k = δ_1 + Σ_{j=2..k} exp(δ_j)   (k ≥ 2)

so the optimiser sees an unconstrained vector and the strict ordering
``κ_1 < κ_2 < ... < κ_{K-1}`` is enforced automatically.

References
----------
McCullagh, P. (1980).  Regression Models for Ordinal Data.
Hartzel, J., Agresti, A., & Caffo, B. (2001).  Multinomial logit RE models.
Hedeker & Gibbons (1996).  MIXOR. [@mccullagh1980regression]
"""

from __future__ import annotations

import contextvars
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import minimize

from .._input_validation import offset_rule
from ..core._call_record import records_call
from ..core._reframe import NARROW, reframe
from ..core._units import unscale_matrix
from ..exceptions import MethodIncompatibility
from . import _glmm_ri as _ri
from ._core import (
    _block_units,
    _cov_param_units,
    _GroupBlock,
    _independent_regressors,
    _initial_theta,
    _n_cov_params,
    _prepare_frame,
    _rescale_blocks,
    _unpack_G,
)
from ._formula import formula_interface, require_column_call
from ._glmm_robust import check_vce, refuse_crossed_robust
from ._ordinal_model import (
    encode_outcome,
    fit_ordinal_multilevel,
    ordinal_robust,
    threshold_labels,
)
from ._ranef_system import RanefTerm, build_system
from .glmm import (
    _DAMP_AFTER,
    MEGLMResult,
    _gh_nodes,
    _halve_until_descent,
    _newton_polish,
    _numerical_oim_cov,
)

_LOG_2PI = float(np.log(2.0 * np.pi))
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Threshold parameterisation
# ---------------------------------------------------------------------------


def _unpack_thresholds(delta: np.ndarray) -> np.ndarray:
    """Map unconstrained δ ∈ R^{K-1} to ordered κ_1 < ... < κ_{K-1}."""
    if delta.size == 1:
        return delta.copy()
    kappa = np.empty_like(delta)
    kappa[0] = delta[0]
    kappa[1:] = delta[0] + np.cumsum(np.exp(delta[1:]))
    return kappa


def _initial_delta(y_codes: np.ndarray, K: int) -> np.ndarray:
    """Starting thresholds from marginal cumulative empirical logits."""
    delta = np.zeros(K - 1)
    n = max(len(y_codes), 1)
    cum = 0
    cuts: List[float] = []
    for k in range(1, K):
        cum += int(np.sum(y_codes == k))
        p = (cum + 0.5) / (n + 1.0)
        cuts.append(float(np.log(p / (1.0 - p))))
    delta[0] = cuts[0]
    for j in range(1, K - 1):
        gap = max(cuts[j] - cuts[j - 1], 1e-3)
        delta[j] = float(np.log(gap))
    return delta


# ---------------------------------------------------------------------------
# Per-observation per-group ordinal log-lik primitives
# ---------------------------------------------------------------------------


def _logistic_cdf(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic CDF."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


#: Link of the cumulative model being fitted: "logit" (meologit) or
#: "probit" (meoprobit).  Set for the duration of one fit by ``meologit``.
_ORD_LINK: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_ORD_LINK", default="logit"
)


def _cdf(x: np.ndarray) -> np.ndarray:
    if _ORD_LINK.get() == "probit":
        return np.asarray(special.ndtr(x))
    return _logistic_cdf(x)


def _pdf(x: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Density at ``x`` given ``F = _cdf(x)``."""
    if _ORD_LINK.get() == "probit":
        return np.asarray(np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi))
    return np.asarray(F * (1.0 - F))


def _dpdf(x: np.ndarray, F: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Derivative of the density at ``x``."""
    if _ORD_LINK.get() == "probit":
        return np.asarray(-x * f)
    return np.asarray(f * (1.0 - 2.0 * F))


def _ordinal_pieces(
    y_codes: np.ndarray,
    eta: np.ndarray,
    kappa: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-observation pieces required for log-likelihood + Newton step.

    Parameters
    ----------
    y_codes
        Observed category in 1..K.
    eta
        Linear predictor without thresholds.
    kappa
        Ordered thresholds κ_1 < ... < κ_{K-1}.

    Returns
    -------
    p_obs : (n,)              probability of the observed category
    score_eta : (n,)          ∂log p / ∂η_i
    fisher_w : (n,)           Fisher information per obs on η
    log_p_obs : (n,)          log p_obs (clipped for numerical safety)
    """
    n = eta.shape[0]
    K = kappa.shape[0] + 1

    # Compute upper / lower CDF arguments for the observed categories.
    # κ_0 = -inf, κ_K = +inf.
    upper_kappa = np.where(y_codes == K, np.inf, kappa[np.minimum(y_codes - 1, K - 2)])
    lower_kappa = np.where(y_codes == 1, -np.inf, kappa[np.maximum(y_codes - 2, 0)])

    a = upper_kappa - eta  # for k < K
    b = lower_kappa - eta  # for k > 1

    a0 = np.where(np.isinf(a), 0.0, a)
    b0 = np.where(np.isinf(b), 0.0, b)
    F_a = np.where(np.isinf(a) & (a > 0), 1.0, _cdf(a0))
    F_b = np.where(np.isinf(b) & (b < 0), 0.0, _cdf(b0))

    p_obs = np.clip(F_a - F_b, _EPS, 1.0)

    # f(t) = F(t)(1 - F(t)) for the logit.  Treat ±inf with f → 0.
    f_a = np.where(np.isinf(a), 0.0, _pdf(a0, F_a))
    f_b = np.where(np.isinf(b), 0.0, _pdf(b0, F_b))

    score_eta = (f_b - f_a) / p_obs

    # Fisher information per obs.  Sum over ALL categories k = 1..K, not
    # only the observed one — that's the expected info under the model.
    # Need full per-obs cumulative CDFs at the K-1 thresholds.
    # Vectorised: F_k = F(κ_k - η_i) shape (n, K-1).
    eta_col = eta[:, None]
    cdf_args = kappa[None, :] - eta_col  # (n, K-1)
    Fk = _cdf(cdf_args)  # (n, K-1)
    fk = _pdf(cdf_args, Fk)  # (n, K-1)
    # P_k for k=1..K, and Δf_k = f_{k-1}(t) - f_k(t).
    # Build (n, K) probabilities with sentinel 0/1 at the boundaries.
    F_full = np.concatenate(
        [np.zeros((n, 1)), Fk, np.ones((n, 1))], axis=1
    )  # (n, K+1) where col0=0, colK=1
    # P_k = F_full[:, k] - F_full[:, k-1] for k=1..K (1-indexed), so columns 1..K
    Pk_all = np.diff(F_full, axis=1)  # (n, K)
    Pk_all = np.clip(Pk_all, _EPS, 1.0)

    # f columns boundary-padded: f_0 = 0, f_K = 0
    fk_full = np.concatenate(
        [np.zeros((n, 1)), fk, np.zeros((n, 1))], axis=1
    )  # (n, K+1)
    df_k = fk_full[:, :-1] - fk_full[:, 1:]  # (n, K) is f_{k-1}-f_k
    fisher_w = np.sum(df_k**2 / Pk_all, axis=1)

    log_p_obs = np.log(p_obs)
    return p_obs, score_eta, fisher_w, log_p_obs


def _ordinal_observed_weight(
    y_codes: np.ndarray, eta: np.ndarray, kappa: np.ndarray
) -> np.ndarray:
    """Observed information ``−∂² log P(y_i | η_i) / ∂η_i²`` per observation."""
    K = kappa.shape[0] + 1
    upper_kappa = np.where(y_codes == K, np.inf, kappa[np.minimum(y_codes - 1, K - 2)])
    lower_kappa = np.where(y_codes == 1, -np.inf, kappa[np.maximum(y_codes - 2, 0)])
    a = upper_kappa - eta
    b = lower_kappa - eta
    a0 = np.where(np.isinf(a), 0.0, a)
    b0 = np.where(np.isinf(b), 0.0, b)
    F_a = np.where(np.isinf(a) & (a > 0), 1.0, _cdf(a0))
    F_b = np.where(np.isinf(b) & (b < 0), 0.0, _cdf(b0))
    p_obs = np.clip(F_a - F_b, _EPS, 1.0)
    f_a = np.where(np.isinf(a), 0.0, _pdf(a0, F_a))
    f_b = np.where(np.isinf(b), 0.0, _pdf(b0, F_b))
    fp_a = _dpdf(a0, F_a, f_a)
    fp_b = _dpdf(b0, F_b, f_b)
    score = (f_b - f_a) / p_obs
    return score**2 + (fp_b - fp_a) / p_obs


def _ordinal_log_lik(y_codes: np.ndarray, eta: np.ndarray, kappa: np.ndarray) -> float:
    _, _, _, log_p = _ordinal_pieces(y_codes, eta, kappa)
    return float(np.sum(log_p))


# ---------------------------------------------------------------------------
# Inner mode-finder for u_j — Newton with Fisher-scoring weight
# ---------------------------------------------------------------------------


def _ordinal_find_mode(
    block: _GroupBlock,
    y_codes: np.ndarray,
    beta: np.ndarray,
    kappa: np.ndarray,
    G: np.ndarray,
    Ginv: np.ndarray,
    offset: np.ndarray,
    u0: np.ndarray,
    max_inner: int = 50,
    tol: float = 1e-10,
    observed: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """Newton for the conditional mode; see ``glmm._find_mode`` for the
    extra quadratic-convergence step and the meaning of ``observed``."""

    def _curv(eta: np.ndarray, fisher_w: np.ndarray) -> np.ndarray:
        if observed:
            return _ordinal_observed_weight(y_codes, eta, kappa)
        return fisher_w

    def _objective(v: np.ndarray) -> float:
        eta_v = block.X @ beta + block.Z @ v + offset
        ll = _ordinal_log_lik(y_codes, eta_v, kappa)
        return float(0.5 * v @ Ginv @ v - ll)

    u = u0.copy()
    converged = False
    damp = False
    for it in range(max_inner):
        eta = block.X @ beta + block.Z @ u + offset
        _, score_eta, fisher_w, _ = _ordinal_pieces(y_codes, eta, kappa)
        W = _curv(eta, fisher_w)
        grad = block.Z.T @ score_eta - Ginv @ u
        H = block.Z.T @ (W[:, None] * block.Z) + Ginv
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        step_norm = float(np.linalg.norm(step))
        u_norm = float(np.linalg.norm(u)) + 1e-12
        if step_norm > 5.0 * max(u_norm, 1.0):
            step = step * (5.0 * max(u_norm, 1.0) / step_norm)
            damp = True
            step_norm = float(np.linalg.norm(step))
        damp = damp or it >= _DAMP_AFTER
        if damp and not converged:
            step = _halve_until_descent(_objective, u, step)
            step_norm = float(np.linalg.norm(step))
        u = u + step
        if converged:
            break  # the extra quadratic-convergence step has been taken
        if step_norm < tol * (1 + u_norm):
            converged = True

    eta = block.X @ beta + block.Z @ u + offset
    _, _, fisher_w, _ = _ordinal_pieces(y_codes, eta, kappa)
    W = _curv(eta, fisher_w)
    H = block.Z.T @ (W[:, None] * block.Z) + Ginv
    sign, logdet_H = np.linalg.slogdet(H)
    if sign <= 0:
        logdet_H = np.inf
        converged = False
    return u, H, logdet_H, converged


# ---------------------------------------------------------------------------
# Outer NLL (Laplace + AGHQ)
# ---------------------------------------------------------------------------


def _ordinal_nll(
    theta: np.ndarray,
    blocks: List[_GroupBlock],
    y_codes_list: List[np.ndarray],
    offsets_list: List[np.ndarray],
    p_fixed: int,
    q_random: int,
    K: int,
    cov_type: str,
    u_cache: List[np.ndarray],
    nAGQ: int,
    gh_nodes: Optional[np.ndarray],
    gh_log_weights: Optional[np.ndarray],
    observed: bool = True,
) -> float:
    n_thr = K - 1
    beta = theta[:p_fixed]
    delta = theta[p_fixed : p_fixed + n_thr]
    cov_params = theta[p_fixed + n_thr :]
    kappa = _unpack_thresholds(delta)

    G = _unpack_G(cov_params, q_random, cov_type)
    try:
        sign, logdet_G = np.linalg.slogdet(G)
        if sign <= 0:
            return 1e12
        Ginv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return 1e12

    use_aghq = nAGQ > 1
    if use_aghq and q_random != 1:
        # Several random effects go through :mod:`._glmm_multi`.
        raise MethodIncompatibility(
            "_ordinal_nll(): the per-block AGHQ path takes one random effect.",
            diagnostics={"nAGQ": nAGQ, "q_random": q_random},
        )

    nll = 0.0
    for j, block in enumerate(blocks):
        off = offsets_list[j]
        y_c = y_codes_list[j]
        u_hat, H_j, logdet_H, _ = _ordinal_find_mode(
            block, y_c, beta, kappa, G, Ginv, off, u_cache[j], observed=observed
        )
        u_cache[j] = u_hat

        if use_aghq:
            if gh_nodes is None or gh_log_weights is None:
                return 1e12
            aghq_nodes = gh_nodes
            aghq_log_weights = gh_log_weights
            sigma2 = float(G[0, 0])
            sigma_hat = 1.0 / np.sqrt(max(float(H_j[0, 0]), _EPS))
            u_grid = float(u_hat[0]) + np.sqrt(2.0) * sigma_hat * aghq_nodes
            log_lik_vals = np.empty(aghq_nodes.shape[0])
            for k, u_k in enumerate(u_grid):
                eta_k = block.X @ beta + block.Z[:, 0] * u_k + off
                log_lik_vals[k] = _ordinal_log_lik(y_c, eta_k, kappa)
            log_prior = -0.5 * (
                _LOG_2PI + np.log(max(sigma2, _EPS))
            ) - 0.5 * u_grid**2 / max(sigma2, _EPS)
            log_terms = (
                log_lik_vals
                + log_prior
                + aghq_nodes**2
                + aghq_log_weights
                + 0.5 * (np.log(2.0) + 2.0 * np.log(sigma_hat))
            )
            ll_j = float(special.logsumexp(log_terms))
        else:
            eta = block.X @ beta + block.Z @ u_hat + off
            ll_data = _ordinal_log_lik(y_c, eta, kappa)
            quad = float(u_hat @ Ginv @ u_hat)
            ll_j = ll_data - 0.5 * logdet_G - 0.5 * quad - 0.5 * logdet_H
        nll -= ll_j
    return float(nll)


def _ordinal_nll_ri(
    theta: np.ndarray,
    X: np.ndarray,
    y_codes: np.ndarray,
    off: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    p_fixed: int,
    K: int,
    cov_type: str,
    u_cache: np.ndarray,
    nAGQ: int,
    gh_nodes: Optional[np.ndarray],
    gh_log_weights: Optional[np.ndarray],
    observed: bool = True,
) -> float:
    """:func:`_ordinal_nll` for a single random intercept, vectorised over
    groups (see :mod:`._glmm_ri`).  Same parameter layout."""
    n_thr = K - 1
    beta = theta[:p_fixed]
    kappa = _unpack_thresholds(theta[p_fixed : p_fixed + n_thr])
    G = _unpack_G(theta[p_fixed + n_thr :], 1, cov_type)
    sigma2 = float(G[0, 0])
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return 1e12
    eta_fixed = (X @ beta if p_fixed else np.zeros(len(y_codes))) + off

    def curv_score(eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _, score, fisher_w, _ = _ordinal_pieces(y_codes, eta, kappa)
        if observed:
            return _ordinal_observed_weight(y_codes, eta, kappa), score
        return fisher_w, score

    def loglik_vec(eta: np.ndarray) -> np.ndarray:
        return _ordinal_pieces(y_codes, eta, kappa)[3]

    ll = _ri.ri_marginal_loglik(
        eta_fixed,
        gidx,
        n_groups,
        sigma2,
        curv_score,
        loglik_vec,
        u_cache,
        gh_nodes if nAGQ > 1 else None,
        gh_log_weights if nAGQ > 1 else None,
    )
    if not np.isfinite(ll):
        return 1e12
    return -ll


# ---------------------------------------------------------------------------
# GLM-only warm-start for β + thresholds
# ---------------------------------------------------------------------------


def _ordinal_glm_init(
    X: np.ndarray,
    y_codes: np.ndarray,
    K: int,
    off: np.ndarray,
    maxiter: int = 30,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Plain ordinal logit (no random effects) for warm start."""
    p = X.shape[1]
    beta = np.zeros(p)
    delta = _initial_delta(y_codes, K)
    # the cut-points move with the level of the offset
    delta[0] += float(np.mean(off))
    theta = np.concatenate([beta, delta])

    def _nll(th: np.ndarray) -> float:
        b = th[:p]
        d = th[p:]
        kap = _unpack_thresholds(d)
        eta = X @ b + off
        return -_ordinal_log_lik(y_codes, eta, kap)

    res = minimize(
        _nll,
        theta,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    return res.x[:p], res.x[p:]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _meologit_impl(
    data: pd.DataFrame,
    y: str,
    x_fixed: Sequence[str],
    group: str,
    x_random: Optional[Sequence[str]] = None,
    cov_type: str = "unstructured",
    offset: Optional[str] = None,
    nAGQ: int = 1,
    maxiter: int = 300,
    tol: float = 1e-6,
    alpha: float = 0.05,
    curvature: str = "observed",
    vce: str = "oim",
    cluster: Optional[str] = None,
    mean_variance: bool = False,
) -> MEGLMResult:
    """Body of :func:`meologit` (the link is read from ``_ORD_LINK``)."""
    if cov_type not in ("unstructured", "diagonal", "identity"):
        raise ValueError(f"unknown cov_type {cov_type!r}")
    nAGQ = int(nAGQ)
    if nAGQ < 1:
        raise ValueError(f"nAGQ must be >= 1, got {nAGQ}")
    if curvature not in ("observed", "expected"):
        raise MethodIncompatibility(
            f"curvature must be 'observed' or 'expected'; got {curvature!r}"
        )
    observed = curvature == "observed"
    x_fixed = list(x_fixed)
    x_random_cols: List[str] = list(x_random) if x_random is not None else []
    if nAGQ > 1 and nAGQ ** (1 + len(x_random_cols)) > 20000:
        raise ValueError(
            f"meologit(): nAGQ={nAGQ} with {1 + len(x_random_cols)} random "
            "effects needs more than 20000 quadrature nodes per group; use "
            "fewer points or nAGQ=1."
        )

    extra_cols = [offset] if offset else []
    groups = [group] + ([cluster] if cluster and cluster != group else [])
    df = _prepare_frame(data, y, x_fixed + extra_cols, groups, x_random_cols)
    x_fixed = _independent_regressors(
        df, x_fixed, "meoprobit" if _ORD_LINK.get() == "probit" else "meologit"
    )

    # Encode y as 1..K integer codes preserving sort order.
    codes, levels = encode_outcome(df[y], y)
    K = len(levels)
    df = df.copy()
    df[y] = codes

    # Build per-group blocks.  meologit has NO intercept in β: drop it from X.
    p_fixed = len(x_fixed)  # no intercept
    q_random = 1 + len(x_random_cols)
    n_cov_pars = _n_cov_params(q_random, cov_type)

    blocks: List[_GroupBlock] = []
    y_codes_list: List[np.ndarray] = []
    offsets_list: List[np.ndarray] = []
    fixed_names = list(x_fixed)
    random_names = ["_cons"] + list(x_random_cols)

    # The cut-points take up a shift of a regressor. Beside them, a calendar
    # year is nearly a second constant: the search stopped 10% short of its
    # slope, and at zero with a Unix timestamp.
    centre = reframe(df[x_fixed].to_numpy(dtype=float), "absorbed", NARROW).centre

    grouped = df.groupby(group, sort=False)
    # Positions, not index labels: get_indexer fails on repeated labels.
    where = grouped.indices
    for key, sub in grouped:
        idx = np.asarray(where.get(key, np.zeros(0, dtype=np.intp)), dtype=np.intp)
        y_c = sub[y].to_numpy(dtype=int)
        if x_fixed:
            X_j = sub[list(x_fixed)].to_numpy(dtype=float)
            if centre.any():
                X_j = X_j - centre
        else:
            X_j = np.zeros((len(sub), 0))
        if x_random_cols:
            Z_j = sub[["__intercept__"] + list(x_random_cols)].to_numpy(dtype=float)
        else:
            Z_j = sub[["__intercept__"]].to_numpy(dtype=float)
        blocks.append(
            _GroupBlock(
                key=key, y=y_c.astype(float), X=X_j, Z=Z_j, n=len(sub), row_idx=idx
            )
        )
        y_codes_list.append(y_c)
        if offset:
            offsets_list.append(sub[offset].to_numpy(dtype=float))
        else:
            offsets_list.append(np.zeros(len(sub)))

    # Fixed finite-difference steps: X and Z near unit size (see meglm).
    s_x, s_z = _block_units(blocks, q_random, cov_type)
    _rescale_blocks(blocks, 1.0 / s_x, 1.0 / s_z)
    # Warm-start (β, δ) via plain ordinal logit.
    X_all = np.vstack([b.X for b in blocks]) if p_fixed else np.zeros((len(df), 0))
    y_all = np.concatenate(y_codes_list)
    off_all = np.concatenate(offsets_list)
    beta0, delta0 = _ordinal_glm_init(X_all, y_all, K, off_all)

    theta_cov0 = _initial_theta(q_random, cov_type, s2_init=0.3)
    theta0 = np.concatenate([beta0, delta0, theta_cov0])

    u_cache = [np.zeros(q_random) for _ in blocks]
    gh_nodes, gh_log_weights = (None, None)
    if nAGQ > 1:
        nodes, weights = _gh_nodes(nAGQ)
        gh_nodes = nodes
        gh_log_weights = np.log(weights)

    nll_args = (
        blocks,
        y_codes_list,
        offsets_list,
        p_fixed,
        q_random,
        K,
        cov_type,
        u_cache,
        nAGQ,
        gh_nodes,
        gh_log_weights,
        observed,
    )
    if q_random == 1:
        gidx = np.repeat(np.arange(len(blocks)), [b.n for b in blocks])
        u_arr = np.zeros(len(blocks))
        ri_args = (
            X_all,
            y_all,
            off_all,
            gidx,
            len(blocks),
            p_fixed,
            K,
            cov_type,
            u_arr,
            nAGQ,
            gh_nodes,
            gh_log_weights,
            observed,
        )

        def _nll_at(th: np.ndarray) -> float:
            return _ordinal_nll_ri(th, *ri_args)

    elif nAGQ > 1:
        # Several random effects: vectorised K**q adaptive quadrature.
        from ._glmm_multi import multi_aghq_loglik

        u_arr = None
        Z_all = np.vstack([b.Z for b in blocks])
        gidx_m = np.repeat(np.arange(len(blocks)), [b.n for b in blocks])
        u_multi = np.zeros((len(blocks), q_random))
        m_nodes, m_weights = _gh_nodes(nAGQ)
        m_log_weights = np.log(m_weights)
        n_thr_m = K - 1

        def _nll_at(th: np.ndarray) -> float:
            beta_t = th[:p_fixed]
            kappa_t = _unpack_thresholds(th[p_fixed : p_fixed + n_thr_m])
            G_t = _unpack_G(th[p_fixed + n_thr_m :], q_random, cov_type)

            def curv_score(eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                _, score, fisher_w, _ = _ordinal_pieces(y_all, eta, kappa_t)
                if observed:
                    return _ordinal_observed_weight(y_all, eta, kappa_t), score
                return fisher_w, score

            def loglik_vec(eta: np.ndarray) -> np.ndarray:
                m = eta.shape[1]
                log_p = _ordinal_pieces(np.repeat(y_all, m), eta.ravel(), kappa_t)[3]
                return np.asarray(log_p.reshape(-1, m))

            eta_fixed = (X_all @ beta_t if p_fixed else np.zeros(len(y_all))) + off_all
            ll = multi_aghq_loglik(
                eta_fixed,
                Z_all,
                gidx_m,
                len(blocks),
                G_t,
                curv_score,
                loglik_vec,
                u_multi,
                m_nodes,
                m_log_weights,
            )
            return -ll if np.isfinite(ll) else 1e12

    else:
        u_arr = None

        def _nll_at(th: np.ndarray) -> float:
            return _ordinal_nll(th, *nll_args)

    res = minimize(
        _nll_at,
        theta0,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    outer_converged = bool(res.success)

    theta_hat, polish_ok = _newton_polish(_nll_at, res.x)
    if polish_ok:
        outer_converged = True
    fun_hat = float(_nll_at(theta_hat))
    if mean_variance:
        from . import _glmm_mv as _mv

        n_cut = K - 1

        def _pieces(th: np.ndarray) -> Any:
            kappa_t = _unpack_thresholds(th[p_fixed : p_fixed + n_cut])

            def curv(eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                score = _ordinal_pieces(y_all, eta, kappa_t)[1]
                return _ordinal_observed_weight(y_all, eta, kappa_t), score

            return _mv.Pieces(
                (X_all @ th[:p_fixed] if p_fixed else np.zeros(len(y_all))) + off_all,
                float(_unpack_G(th[p_fixed + n_cut :], 1, cov_type)[0, 0]),
                curv,
                lambda eta: _ordinal_pieces(y_all, eta, kappa_t)[3],
            )

        mv_fit = _mv.fit(_pieces, theta_hat, gidx, len(blocks), nAGQ, "meologit")
        theta_hat, fun_hat, cov_full, outer_converged = mv_fit
    else:
        cov_full = _numerical_oim_cov(_nll_at, theta_hat)
    if u_arr is not None:
        u_cache = [np.array([v]) for v in u_arr]

    n_thr = K - 1
    # Back to the units of the data.
    D_cov, shift_cov = _cov_param_units(s_z, q_random, cov_type)
    D = np.concatenate([1.0 / s_x, np.ones(n_thr), D_cov])
    theta_hat = D * theta_hat
    theta_hat[p_fixed + n_thr :] += shift_cov
    if cov_full is not None:
        cov_full = unscale_matrix(cov_full, D)
    _rescale_blocks(blocks, s_x, s_z)
    u_cache = [u / s_z for u in u_cache]
    beta_hat = theta_hat[:p_fixed]
    delta_hat = theta_hat[p_fixed : p_fixed + n_thr]
    cov_hat = theta_hat[p_fixed + n_thr :]
    kappa_hat = _unpack_thresholds(delta_hat)
    G_hat = _unpack_G(cov_hat, q_random, cov_type)
    Ginv = np.linalg.inv(G_hat)

    # d kappa / d delta for the threshold delta method.
    J_kappa = np.zeros((n_thr, n_thr))
    J_kappa[:, 0] = 1.0
    for k in range(1, n_thr):
        J_kappa[k:, k] = np.exp(delta_hat[k])

    # Final pass: BLUPs + observed information for fixed-effect SEs.
    blup_rows: List[Dict[str, float]] = []
    blup_dict: Dict[Any, np.ndarray] = {}
    keys: List[Any] = []
    info = np.zeros((p_fixed, p_fixed)) if p_fixed else np.zeros((0, 0))
    inner_failures = 0
    for j, (block, y_c, off) in enumerate(zip(blocks, y_codes_list, offsets_list)):
        u_hat, H_j, _, inner_ok = _ordinal_find_mode(
            block,
            y_c,
            beta_hat,
            kappa_hat,
            G_hat,
            Ginv,
            off,
            u_cache[j],
            observed=observed,
        )
        if not inner_ok:
            inner_failures += 1
        eta = block.X @ beta_hat + block.Z @ u_hat + off
        _, _, fisher_w, _ = _ordinal_pieces(y_c, eta, kappa_hat)
        if p_fixed:
            XtWX = block.X.T @ (fisher_w[:, None] * block.X)
            XtWZ = block.X.T @ (fisher_w[:, None] * block.Z)
            ZtWX = block.Z.T @ (fisher_w[:, None] * block.X)
            info += XtWX - XtWZ @ np.linalg.solve(H_j, ZtWX)

        blup_dict[block.key] = u_hat
        blup_rows.append(dict(zip(random_names, u_hat)))
        keys.append(block.key)

    if p_fixed:
        try:
            cov_beta_conditional = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov_beta_conditional = np.full((p_fixed, p_fixed), np.nan)
    else:
        cov_beta_conditional = np.zeros((0, 0))
    cluster_name: Optional[str] = None
    n_clusters: Optional[int] = None
    if vce != "oim":
        cluster_name = cluster if vce == "cluster" else group
        if cov_full is None or not np.all(np.isfinite(cov_full)):
            raise MethodIncompatibility(
                f"meologit(): vce={vce!r} needs a positive definite observed "
                "information, which this fit does not have (a variance "
                "component at zero or a correlation at one?).",
                recovery_hint="Use vce='oim', or drop the degenerate random effect.",
                diagnostics={"vce": vce},
            )
        cov_full, n_clusters = ordinal_robust(
            df,
            group=group,
            cluster=str(cluster_name),
            X=df[x_fixed].to_numpy(dtype=float) - centre,
            codes=codes,
            K=K,
            off=df[offset].to_numpy(dtype=float) if offset else np.zeros(len(df)),
            slopes=x_random_cols,
            cov_type=cov_type,
            n_cov=n_cov_pars,
            observed=observed,
            link=_ORD_LINK.get(),
            n_points=nAGQ,
            theta=theta_hat,
            cov_full=cov_full,
            loglik=-fun_hat,
        )
    if centre.any():  # cut-points for the regressors as given
        kappa_hat = kappa_hat + centre @ beta_hat
        delta_hat[0] = kappa_hat[0]
        if cov_full is not None:
            T = np.eye(len(theta_hat))
            T[p_fixed, :p_fixed] = centre
            cov_full = T @ cov_full @ T.T
    threshold_se = np.full(n_thr, np.nan)
    if cov_full is not None and np.all(np.isfinite(cov_full)):
        cov_beta = cov_full[:p_fixed, :p_fixed]
        cov_delta = cov_full[p_fixed : p_fixed + n_thr, p_fixed : p_fixed + n_thr]
        cov_kappa = J_kappa @ cov_delta @ J_kappa.T
        threshold_se = np.sqrt(np.maximum(np.diag(cov_kappa), 0.0))
        vce_method = vce
    else:
        cov_beta = cov_beta_conditional
        vce_method = "conditional_information"
        warnings.warn(
            "meologit observed-information Hessian is not positive definite "
            "at the optimum; fixed-effect standard errors fall back to the "
            "conditional (variance-components-fixed) information and may be "
            "understated; threshold standard errors are unavailable.",
            RuntimeWarning,
            stacklevel=2,
        )
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))

    if inner_failures > 0:
        warnings.warn(
            f"meologit inner Newton failed to converge for "
            f"{inner_failures}/{len(blocks)} clusters.",
            RuntimeWarning,
            stacklevel=2,
        )

    random_effects_df = pd.DataFrame(blup_rows, index=keys)
    random_effects_df.index.name = group

    vc: Dict[str, float] = {}
    for i, name in enumerate(random_names):
        vc[f"var({name})"] = float(G_hat[i, i])
    if cov_type == "unstructured" and q_random >= 2:
        for i in range(q_random):
            for j in range(i):
                denom = np.sqrt(G_hat[i, i] * G_hat[j, j])
                corr = G_hat[i, j] / denom if denom > 0 else np.nan
                vc[f"cov({random_names[j]},{random_names[i]})"] = float(G_hat[i, j])
                vc[f"corr({random_names[j]},{random_names[i]})"] = float(corr)

    # Standard errors of the variance components: the delta method on the
    # covariance-parameter block of the inverse observed information, as
    # for sp.meglm (Stata meologit reports them through _diparm).
    vc_se: Dict[str, float] = {}
    if cov_full is not None and np.all(np.isfinite(cov_full)):
        from ._core import variance_component_se

        start = p_fixed + n_thr
        vc_se_arr = variance_component_se(
            theta_hat[start:],
            cov_full[start:, start:],
            q_random,
            cov_type,
            lambda tail: [],
        )
        if vc_se_arr is not None:
            vc_se = dict(zip(vc, (float(v) for v in vc_se_arr)))

    threshold_names = threshold_labels(levels)
    term = RanefTerm(
        level=group,
        key_cols=[group],
        names=list(random_names),
        labels=list(keys),
        G=G_hat,
        b=random_effects_df.to_numpy(dtype=float),
    )
    X_df = df[x_fixed].to_numpy(dtype=float)
    eta_df = X_df @ beta_hat + np.einsum("nq,nq->n", term.z(df), term.b[term.codes(df)])
    if offset:
        eta_df = eta_df + df[offset].to_numpy(dtype=float)
    W_df = _ordinal_observed_weight(codes, eta_df, kappa_hat)
    method = "laplace" if nAGQ == 1 else f"AGHQ(nAGQ={nAGQ})"
    if mean_variance:
        method = f"mean-variance AGHQ(nAGQ={nAGQ})"

    return MEGLMResult(
        fixed_effects=(
            pd.Series(beta_hat, index=fixed_names)
            if p_fixed
            else pd.Series(dtype=float)
        ),
        random_effects=random_effects_df,
        variance_components=vc,
        blups=blup_dict,
        n_obs=len(df),
        n_groups=len(blocks),
        log_likelihood=float(-fun_hat),
        family="ordinal",
        link=_ORD_LINK.get(),
        _se_fixed=(
            pd.Series(se_beta, index=fixed_names) if p_fixed else pd.Series(dtype=float)
        ),
        _cov_fixed=cov_beta,
        _cov_fixed_conditional=cov_beta_conditional,
        _cov_full=cov_full,
        _vce_method=vce_method,
        _G=G_hat,
        _x_fixed=x_fixed,
        _x_random=x_random_cols,
        _group_col=group,
        _fixed_names=fixed_names,
        _random_names=random_names,
        _y_name=y,
        _converged=outer_converged and inner_failures == 0,
        _method=method,
        _cov_type=cov_type,
        _alpha=alpha,
        _n_cov_params=n_cov_pars,
        variance_components_se=vc_se,
        _offset_name=offset,
        thresholds=pd.Series(kappa_hat, index=threshold_names),
        thresholds_se=pd.Series(threshold_se, index=threshold_names),
        _vce=vce,
        _cluster=cluster_name,
        _n_clusters=n_clusters,
        _outcome_levels=list(levels),
        _system=build_system(df, [term], X_df, W_df),
    )


@records_call("meologit")
@formula_interface
@offset_rule("meologit", offsets=("offset",), drop=False)
def meologit(
    data: pd.DataFrame,
    y: str,
    x_fixed: Optional[Sequence[str]] = None,
    group: "str | Sequence[str] | None" = None,
    x_random: "Sequence[str] | Dict[str, Sequence[str]] | None" = None,
    cov_type: "str | Dict[str, str]" = "unstructured",
    offset: Optional[str] = None,
    nAGQ: int = 1,
    maxiter: int = 300,
    tol: float = 1e-6,
    alpha: float = 0.05,
    curvature: str = "observed",
    link: str = "logit",
    vce: str = "oim",
    cluster: Optional[str] = None,
    crossed: bool = False,
    noconstant: "bool | Sequence[str]" = False,
    scale_covariates: Optional[Sequence[str]] = None,
    threshold_covariates: Optional[Sequence[str]] = None,
    intmethod: Literal["mcaghermite", "mvaghermite"] = "mcaghermite",
) -> MEGLMResult:
    """
    Random-effects ordinal logit (Stata ``meologit``, R ``ordinal::clmm``).

    ``P(y <= k | u) = F(kappa_k - x'b - z'u)`` with logistic ``F``
    (``link='probit'``: standard normal, Stata ``meoprobit``).  No
    intercept enters the coefficients: the K-1 cutpoints take its role.

    Parameters
    ----------
    data : DataFrame
        Long-format data.
    y : str
        Ordered outcome with K >= 3 categories: numeric (sorted values) or
        an ordered categorical (unused categories are dropped); strings
        are refused, their order is not known.  Or an lme4 formula that
        replaces ``x_fixed``, ``group``, ``x_random``, ``cov_type``,
        ``crossed`` and ``noconstant``: ``sp.meologit(df, "y ~ x + C(f) +
        (1 | g)")``.
    x_fixed : list of str
        Regressors.
    group : str or list of str
        Grouping column, or nested levels outermost first (``crossed=True``:
        crossed factors).
    x_random, cov_type, noconstant
        Random slopes and covariance structure, as in :func:`meglm`.
    offset : str, optional
        Column added to the linear predictor.
    nAGQ : int, default 1
        1: Laplace approximation (Stata ``intmethod(laplace)``, ``clmm``'s
        default).  k: adaptive Gauss-Hermite quadrature with
        mode-curvature nodes (Stata ``intmethod(mcaghermite)
        intpoints(k)``, ``clmm(nAGQ = k)``).  Stata's own default is
        ``intmethod='mvaghermite', nAGQ=7``.
    maxiter, tol, alpha
        Optimiser controls and level of the intervals.  L-BFGS-B is
        finished with Newton steps on the numerical gradient and Hessian.
    curvature : {"observed", "expected"}, default "observed"
        As in :func:`meglm`; ``"expected"`` needs one grouping level.
    link : {"logit", "probit"}, default "logit"
        See :func:`meoprobit` for the probit.
    vce : {"oim", "robust", "cluster"}, default "oim"
        ``"oim"``: inverse observed information.  ``"robust"``: sandwich
        clustered on the highest grouping level, Stata ``vce(robust)``.
        ``"cluster"``: clustered on ``cluster``.  The sandwich covers the
        cutpoints and variance components too.
    cluster : str, optional
        Cluster column (passing it selects ``vce="cluster"``).
    crossed : bool, default False
        The columns of ``group`` are crossed factors (Laplace only).
    scale_covariates : list of str, optional
        Heteroskedastic latent error, ``ln sigma_i = s_i'zeta`` without a
        constant: every term of the linear predictor and the cutpoints is
        divided by ``sigma_i``.  Stata ``gllamm, link(soprobit) s()``, R
        ``ordinal::clmm2(scale = )``.  Reported in ``scale_effects`` /
        ``scale_effects_se``.
    threshold_covariates : list of str, optional
        Cutpoints that shift with covariates, ``kappa_k + t_i'gamma_k``
        (partial proportional odds): ``gllamm, thresh()``,
        ``clmm2(nominal = )``.  Reported in ``threshold_effects`` (rows
        cutpoints, columns covariates); not also in ``x_fixed``.
    intmethod : {"mcaghermite", "mvaghermite"}, default "mcaghermite"
        Nodes at the mode and curvature or at the posterior mean and
        variance of each group, as in :func:`meglm`; the second for one
        random intercept with ``vce="oim"``.

    Returns
    -------
    MEGLMResult
        ``family='ordinal'`` with ``thresholds`` / ``thresholds_se``.

    Notes
    -----
    Cutpoint standard errors are the delta method from an ordered
    reparameterisation.  With random slopes and ``nAGQ > 1`` see
    :func:`meglm` (Notes) for how the estimates relate to Stata's.

    .. versionchanged:: 1.62.0
        Standard errors of a model with several random effects no longer depend
        on the units of the covariates (also in ``meoprobit``).

    References
    ----------
    mccullagh1980regression
    hedeker1996mixor

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(25), 12)
    >>> x = rng.normal(size=300)
    >>> u = rng.normal(0, 0.6, 25)[g]
    >>> latent = 0.9 * x + u + rng.logistic(size=300)
    >>> y = np.ones(300, dtype=int)
    >>> y[latent > -1.0] = 2
    >>> y[latent > 1.0] = 3
    >>> df = pd.DataFrame({"y": y, "x": x, "gid": g})
    >>> res = sp.meologit(df, y="y", x_fixed=["x"], group="gid")
    >>> isinstance(res, sp.MEGLMResult)
    True
    >>> res.family
    'ordinal'
    >>> bool(res.fixed_effects["x"] > 0)  # recovers the positive slope
    True
    >>> probs = res.predict(df.head(2))  # category probabilities
    >>> list(probs.columns)
    [1, 2, 3]
    """
    require_column_call("meologit", x_fixed, group)
    if link not in ("logit", "probit"):
        raise ValueError(f"meologit(): link must be 'logit' or 'probit', got {link!r}")
    func = "meoprobit" if link == "probit" else "meologit"
    vce, cluster = check_vce(vce, cluster, func)
    levels = [group] if isinstance(group, str) else list(group or [])
    if not levels or not all(isinstance(g, str) for g in levels):
        raise TypeError("`group` must be a column name string or a list of them")
    if crossed and len(levels) < 2:
        raise MethodIncompatibility(
            f"{func}(): crossed=True needs two or more group columns.",
            recovery_hint="Pass group=['a', 'b'].",
        )
    refuse_crossed_robust(crossed, vce, func)
    scale = list(scale_covariates or [])
    threshold = list(threshold_covariates or [])
    general = (
        len(levels) > 1
        or bool(scale or threshold)
        or noconstant is not False
        or isinstance(x_random, dict)
        or isinstance(cov_type, dict)
    )
    if general and curvature != "observed":
        raise MethodIncompatibility(
            f"{func}(): curvature={curvature!r} is available with one grouping "
            "level and no scale / threshold covariates only.",
            recovery_hint="Drop curvature=.",
        )
    from ._glmm_mv import check_intmethod

    mean_variance = check_intmethod(
        intmethod,
        int(nAGQ),
        func,
        not (general or x_random),
        vce == "oim",
        curvature == "observed",
    )
    token = _ORD_LINK.set(link)
    try:
        if general:
            fit: MEGLMResult = fit_ordinal_multilevel(
                data,
                y,
                list(x_fixed or []),
                levels,
                x_random,
                cov_type,
                noconstant,
                crossed,
                offset,
                int(nAGQ),
                maxiter,
                min(tol, 1e-8),
                alpha,
                link,
                vce,
                cluster,
                scale,
                threshold,
            )
            return fit
        return _meologit_impl(
            data,
            y,
            list(x_fixed or []),
            levels[0],
            cast("Optional[Sequence[str]]", x_random),
            str(cov_type),
            offset,
            nAGQ,
            maxiter,
            tol,
            alpha,
            curvature,
            vce,
            cluster,
            mean_variance,
        )
    finally:
        _ORD_LINK.reset(token)


__all__ = ["meologit"]
