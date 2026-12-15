"""
Metropolis-within-Gibbs sampler of :func:`statspai.bayes_mixed` for the
non-Gaussian families: logit (Bernoulli, or binomial with ``trials``),
Poisson and negative binomial.

``y_it | b_i ~ F(g^{-1}(x_it' beta + w_it' b_i))``, ``b_i ~ N(0, D)``. Every
iteration updates all groups' random effects at once (one random-walk
proposal per group), then the fixed effects (a random walk shaped by the
pooled model's Laplace covariance), then shifts the location between the
fixed effects and the random effects whose column they share (a normal
full conditional), then draws ``D`` from its inverse-Wishart full
conditional. The negative binomial adds a random-walk step on the log of
its size ``r = 1 / alpha`` (variance ``mu + alpha mu^2``, Stata
``menbreg``'s mean dispersion). Proposal scales are tuned in the burn-in
only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, special

from ._chains import as_array
from ._core import find_mode, log_gamma, rinvwishart, rmvnorm_prec

#: the families this sampler handles
GLMM_FAMILIES = ("logit", "poisson", "negbin")


def glm_loglik_obs(
    y: np.ndarray,
    eta: np.ndarray,
    family: str,
    trials: Optional[np.ndarray] = None,
    log_size: Optional[float] = None,
) -> np.ndarray:
    """Log likelihood of each observation, up to terms free of the
    parameters (``log C(n, y)``, ``log y!``).

    ``trials``: binomial denominators of the logit family (``None`` is
    Bernoulli). ``log_size``: ``log r`` of the negative binomial.
    """
    if family == "logit":
        if trials is None:
            return np.asarray(y * eta - np.logaddexp(0.0, eta))
        return np.asarray(y * eta - trials * np.logaddexp(0.0, eta))
    if family == "negbin":
        r = float(np.exp(log_size))  # type: ignore[arg-type]
        return np.asarray(
            special.gammaln(y + r)
            - special.gammaln(r)
            + r * float(log_size)  # type: ignore[arg-type]
            + y * eta
            - (y + r) * np.logaddexp(float(log_size), eta)  # type: ignore[arg-type]
        )
    with np.errstate(over="ignore"):
        return np.asarray(y * eta - np.exp(eta))


def _re_positions(q: int) -> List[Tuple[int, int]]:
    """(row, col) of the reported elements of D: variances, then covariances."""
    pos = [(a, a) for a in range(q)]
    pos += [(a, b) for a in range(q) for b in range(a + 1, q)]
    return pos


def sample_glmm(
    rng: np.random.Generator,
    y: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    prior: Dict[str, Any],
    family: str,
    match: List[Tuple[int, int]],
    n_iter: int,
    burnin: int,
    thin: int,
    jitter: bool,
    start: Any = None,
    keep_burn: bool = False,
    trials: Optional[np.ndarray] = None,
    store: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """One chain. Returns the kept draws (fixed effects, ``alpha`` for the
    negative binomial, then the elements of ``D``), the running moments of
    the random effects, the fixed-effect acceptance rate, the starting
    point, the burn-in draws and the state a continued chain needs."""
    from ._mixed_result import _Running

    n, k = X.shape
    q = W.shape[1]
    b0, B0inv = prior["b0"], prior["B0inv"]
    r0, R0 = prior["r0"], prior["R0"]
    nb = family == "negbin"
    if nb:
        size_sh, size_rt = prior["size_prior"]

    def loglik(eta: np.ndarray, lr: Optional[float]) -> np.ndarray:
        return glm_loglik_obs(y, eta, family, trials, lr)

    def log_prior_lr(lr: float) -> float:
        # Gamma(shape, rate) prior on r = exp(lr), times the Jacobian r
        return log_gamma(float(np.exp(lr)), size_sh, size_rt) + lr

    beta0 = np.zeros(k)
    const = np.where(np.ptp(X, axis=0) == 0)[0]
    if family in ("poisson", "negbin") and const.size:
        beta0[const[0]] = np.log(max(y.mean(), 1e-8)) / X[0, const[0]]
    state0 = start
    lr = 0.0
    scale_lr = 2.4
    acc_lr = 0
    if nb:

        def neg_pooled_nb(v: np.ndarray) -> float:
            dev = v[:k] - b0
            val = (
                loglik(X @ v[:k], float(v[k])).sum()
                - 0.5 * dev @ B0inv @ dev
                + log_prior_lr(float(v[k]))
            )
            return float(-val) if np.isfinite(val) else np.inf

        mode, cov_all = find_mode(
            neg_pooled_nb, np.append(beta0, 0.0), what="pooled negbin model"
        )
        beta, cov_beta = mode[:k], cov_all[:k, :k]
        lr, sd_lr = float(mode[k]), float(np.sqrt(cov_all[k, k]))
        if state0 is None and jitter:
            jit = rng.multivariate_normal(mode, 4.0 * cov_all, method="svd")
            beta, lr = jit[:k], float(jit[k])
    else:

        def neg_pooled(bv: np.ndarray) -> float:
            dev = bv - b0
            val = loglik(X @ bv, None).sum() - 0.5 * dev @ B0inv @ dev
            return float(-val) if np.isfinite(val) else np.inf

        beta, cov_beta = find_mode(neg_pooled, beta0, what=f"pooled {family} model")
        if state0 is None and jitter:
            beta = rng.multivariate_normal(beta, 4.0 * cov_beta, method="svd")
        sd_lr = 1.0
    chol_beta = linalg.cholesky(cov_beta, lower=True)
    scale_beta = 2.38 / np.sqrt(k)
    b = np.zeros((n_groups, q))
    D = np.eye(q) * 0.5
    scale_b = np.full(n_groups, 1.0)
    acc_b = np.zeros(n_groups)
    acc_beta = 0
    acc_beta_kept = 0
    n_post = 0  # iterations after the burn-in, for the acceptance rate
    running = _Running((n_groups, q))
    n_start = 3 if nb else 2
    if state0 is not None and len(state0) == n_start:
        # starting values: beta, D (and alpha); the random effects start at 0
        beta, D = np.array(state0[0], dtype=float), np.array(state0[1], dtype=float)
        if nb:
            lr = -float(np.log(float(state0[2])))
    elif state0 is not None:
        # a continued chain: everything the next iteration conditions on,
        # with the proposal scales tuned in the first run's burn-in
        beta, b, D, scale_b, scale_beta, acc_beta_kept, n_post = state0[:7]
        beta, b, D, scale_b = (as_array(a) for a in (beta, b, D, scale_b))
        scale_beta, acc_beta_kept, n_post = (
            float(scale_beta),
            int(acc_beta_kept),
            int(n_post),
        )
        running.n, running.s1, running.s2 = (
            int(state0[7]),
            as_array(state0[8]),
            as_array(state0[9]),
        )
        if nb:
            lr, scale_lr = float(state0[12]), float(state0[13])
    n_keep = (n_iter - burnin) // thin
    n_lead = k + (1 if nb else 0)
    pos = _re_positions(q)
    npar = n_lead + len(pos)
    out = np.empty((n_keep, npar))
    burn = np.empty((burnin if keep_burn else 0, npar))

    def lead() -> np.ndarray:
        return np.append(beta, np.exp(-lr)) if nb else beta

    first = np.concatenate([lead(), [D[i, j] for i, j in pos]])
    kept = 0
    wb = np.einsum("nq,nq->n", W, b[gidx])
    eta_fix = X @ beta
    if state0 is not None and len(state0) > 10:
        wb, eta_fix = np.array(state0[10], dtype=float), np.array(
            state0[11], dtype=float
        )
    # columns of X that carry the same variable as a random-effect column
    E = np.zeros((k, q))
    for xi, wi in match:
        E[xi, wi] = 1.0
    use = [wi for _, wi in match]

    def group_ll(eta: np.ndarray) -> np.ndarray:
        return np.bincount(gidx, weights=loglik(eta, lr), minlength=n_groups)

    for it in range(n_iter):
        # ---- random effects, all groups at once ---------------------------
        Dinv = linalg.inv(D)
        chol_D = linalg.cholesky(D, lower=True)
        step = (rng.standard_normal((n_groups, q)) @ chol_D.T) * scale_b[:, None]
        cand = b + step
        wb_c = np.einsum("nq,nq->n", W, cand[gidx])
        ll_c = group_ll(eta_fix + wb_c)
        ll_o = group_ll(eta_fix + wb)
        lp_c = -0.5 * np.einsum("gq,qr,gr->g", cand, Dinv, cand)
        lp_o = -0.5 * np.einsum("gq,qr,gr->g", b, Dinv, b)
        accept = np.log(rng.random(n_groups)) < (ll_c + lp_c) - (ll_o + lp_o)
        b = np.where(accept[:, None], cand, b)
        wb = np.where(accept[gidx], wb_c, wb)
        acc_b += accept
        # ---- fixed effects -------------------------------------------------
        cand_beta = beta + scale_beta * (chol_beta @ rng.standard_normal(k))
        eta_c = X @ cand_beta
        dev_c, dev_o = cand_beta - b0, beta - b0
        lr_ratio = (
            loglik(eta_c + wb, lr).sum()
            - loglik(eta_fix + wb, lr).sum()
            - 0.5 * dev_c @ B0inv @ dev_c
            + 0.5 * dev_o @ B0inv @ dev_o
        )
        took = bool(np.log(rng.random()) < lr_ratio)
        if took:
            beta, eta_fix = cand_beta, eta_c
            acc_beta += 1
        # ---- location shift between beta and the random effects -----------
        # beta_W + delta and b_i - delta leave the likelihood unchanged, so
        # delta has a normal full conditional
        if use:
            Du = Dinv[np.ix_(use, use)]
            Eu = E[:, use]
            P = n_groups * Du + Eu.T @ B0inv @ Eu
            # cross terms with the random-effect columns that do not shift
            r = (Dinv[use, :] @ b.sum(axis=0)) - Eu.T @ (B0inv @ (beta - b0))
            delta, _ = rmvnorm_prec(rng, r, P)
            beta = beta + Eu @ delta
            b[:, use] -= delta
            eta_fix = X @ beta
            wb = np.einsum("nq,nq->n", W, b[gidx])
        # ---- covariance of the random effects -------------------------------
        D = rinvwishart(rng, r0 + n_groups, r0 * R0 + b.T @ b)
        # ---- size of the negative binomial (log scale) ----------------------
        if nb:
            cand_lr = lr + scale_lr * sd_lr * float(rng.standard_normal())
            eta_now = eta_fix + wb
            ratio = (
                loglik(eta_now, cand_lr).sum()
                + log_prior_lr(cand_lr)
                - loglik(eta_now, lr).sum()
                - log_prior_lr(lr)
            )
            if np.log(rng.random()) < ratio:
                lr = cand_lr
                acc_lr += 1
        # ---- tune the proposals during burn-in ------------------------------
        if it < burnin and (it + 1) % 50 == 0:
            rate = acc_b / 50.0
            scale_b *= np.exp(np.clip(rate - 0.35, -0.3, 0.3))
            acc_b[:] = 0
            scale_beta *= float(np.exp(np.clip(acc_beta / 50.0 - 0.25, -0.3, 0.3)))
            acc_beta = 0
            if nb:
                scale_lr *= float(np.exp(np.clip(acc_lr / 50.0 - 0.44, -0.3, 0.3)))
                acc_lr = 0
        if it >= burnin:
            acc_beta_kept += took
            n_post += 1
            if (it - burnin) % thin == 0:
                out[kept, :n_lead] = lead()
                out[kept, n_lead:] = [D[i, j] for i, j in pos]
                running.add(b)
                if store is not None:
                    store[kept] = b
                kept += 1
        elif it < len(burn):
            burn[it, :n_lead] = lead()
            burn[it, n_lead:] = [D[i, j] for i, j in pos]
    state: Tuple[Any, ...] = (
        beta.copy(),
        b.copy(),
        D.copy(),
        scale_b.copy(),
        float(scale_beta),
        int(acc_beta_kept),
        int(n_post),
        running.n,
        running.s1.copy(),
        running.s2.copy(),
        wb.copy(),
        eta_fix.copy(),
    )
    if nb:
        state = state + (float(lr), float(scale_lr))
    return {
        "out": out,
        "running": running,
        "accept": acc_beta_kept / max(n_post, 1),
        "first": first,
        "burn": burn,
        "state": state,
    }
