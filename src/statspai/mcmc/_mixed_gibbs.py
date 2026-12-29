"""
Partially collapsed Gibbs sampler of :func:`statspai.bayes_mixed` for the
models that are a Gaussian mixed model once some latent quantities are
given:

* logit: Polya-Gamma variables ``omega`` (Polson, Scott and Windle 2013)
  turn the likelihood into a normal one with precisions ``omega``;
* Student-t errors: a gamma-distributed precision per observation;
* an error variance of its own for every group;
* an observation-level normal error in the index of a Poisson or
  binomial model: the index itself is the latent outcome;
* group-level regressors whose coefficients have a prior scaled by the
  covariance of the random effects.

Given the latent quantities the working model is
``t = X beta + w' b_i + e``, ``e ~ N(0, 1 / h)``, ``b_i ~ N(0, D)``. Every
sweep draws ``beta`` with the random effects integrated out, then ``D`` by
random-walk Metropolis on its log-Cholesky factor, again with the random
effects integrated out, then the random effects, then ``D`` from its
inverse-Wishart full conditional. Drawing ``D`` without conditioning on the
random effects is what keeps the chain moving when the variance components
are small next to what the data say about each group, where the plain
two-block sampler creeps.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
from scipy import linalg, special

from ..core._linalg import lstsq as _lstsq
from ._chains import as_array
from ._core import rinvgamma, rinvwishart, rmvnorm_prec
from ._polyagamma import rpolyagamma

#: Metropolis steps for D in every sweep
_D_STEPS = 2
_OBS_NU = 6.0


class ScaledBlock:
    """Coefficients of group-level regressors with a prior scaled by ``D``.

    ``Delta`` is ``m x q``: row ``a`` holds the effect of group regressor
    ``a`` (the first is the constant) on each random coefficient, and
    ``Delta | D ~ MN(mean, A^{-1}, D)``. ``index[a, l]`` is the column of
    the design matrix that carries ``Delta[a, l]``.
    """

    def __init__(self, index: np.ndarray, mean: np.ndarray, A: np.ndarray):
        self.index = index
        self.mean = mean
        self.A = A
        self.m, self.q = index.shape
        rows = index.reshape(-1)
        self._ix = np.ix_(rows, rows)
        self._rows = rows

    def add_prior(self, P: np.ndarray, rhs: np.ndarray, Dinv: np.ndarray) -> None:
        K = np.kron(self.A, Dinv)
        P[self._ix] += K
        rhs[self._rows] += K @ self.mean.reshape(-1)

    def cross(self, beta: np.ndarray) -> np.ndarray:
        dev = beta[self.index] - self.mean
        return np.asarray(dev.T @ self.A @ dev)


def _log_chol_to_cov(theta: np.ndarray, q: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lower factor and covariance from (log diagonal, lower off-diagonal)."""
    L = np.zeros((q, q))
    L[np.diag_indices(q)] = np.exp(theta[:q])
    if q > 1:
        L[np.tril_indices(q, -1)] = theta[q:]
    return L, L @ L.T


def _cov_to_log_chol(D: np.ndarray) -> np.ndarray:
    L = linalg.cholesky(D, lower=True)
    q = D.shape[0]
    return np.concatenate([np.log(np.diag(L)), L[np.tril_indices(q, -1)]])


def collapsed_loglik(S: np.ndarray, r: np.ndarray, L: np.ndarray) -> float:
    """Log likelihood of the random-effect covariance ``L L'`` with the
    effects integrated out, up to a constant.

    ``S`` (G x q x q) is ``W_i' H_i W_i`` and ``r`` (G x q) is
    ``W_i' H_i (t_i - X_i beta)``.
    """
    q = L.shape[0]
    C = np.eye(q) + L.T @ S @ L
    u = r @ L
    chol = np.linalg.cholesky(C)
    half = np.linalg.solve(chol, u[:, :, None])[:, :, 0]
    diag = np.diagonal(chol, axis1=1, axis2=2)
    return float(-np.log(diag).sum() + 0.5 * (half * half).sum())


class _CovStep:
    """Adaptive random walk on the log-Cholesky factor of ``D``."""

    def __init__(self, q: int, n_groups: int, r0: float, R0: np.ndarray):
        self.q = q
        self.dim = q * (q + 1) // 2
        self.r0 = r0
        self.scale0 = r0 * R0
        self.log_scale = 0.0
        self.root = np.eye(self.dim) * (np.sqrt(2.0 / max(n_groups, 4)) + 0.05)
        self.hist: List[np.ndarray] = []
        self.tried = 0
        self.taken = 0

    def state(self) -> Tuple[float, np.ndarray]:
        return float(self.log_scale), self.root.copy()

    def log_prior(
        self, L: np.ndarray, D: np.ndarray, block: Optional[ScaledBlock], beta: Any
    ) -> float:
        """Inverse-Wishart density (times the group-regressor prior when
        there is one) with the Jacobian of the log-Cholesky factor."""
        q = self.q
        logd = np.log(np.diag(L))
        Dinv = linalg.cho_solve((L, True), np.eye(q))
        nu = self.r0
        quad = float(np.sum(self.scale0 * Dinv))
        if block is not None:
            nu += block.m
            quad += float(np.sum(block.cross(beta) * Dinv))
        # |D| = prod L_jj^2; dD/dL = 2^q prod L_jj^(q - j + 1), and one more
        # power of L_jj for the log of the diagonal
        jac = float(np.sum((q - np.arange(q) + 1.0) * logd))
        return -(nu + q + 1.0) * float(logd.sum()) - 0.5 * quad + jac

    def step(
        self,
        rng: np.random.Generator,
        D: np.ndarray,
        S: np.ndarray,
        r: np.ndarray,
        block: Optional[ScaledBlock],
        beta: np.ndarray,
        adapt: bool,
    ) -> np.ndarray:
        theta = _cov_to_log_chol(D)
        L, D = _log_chol_to_cov(theta, self.q)
        cur = collapsed_loglik(S, r, L) + self.log_prior(L, D, block, beta)
        for _ in range(_D_STEPS):
            move = self.root @ rng.standard_normal(self.dim)
            prop = theta + 2.4 / np.sqrt(self.dim) * np.exp(self.log_scale) * move
            u = np.log(rng.random())
            if np.abs(prop[: self.q]).max() < 50.0:
                Lc, Dc = _log_chol_to_cov(prop, self.q)
                try:
                    new = collapsed_loglik(S, r, Lc) + self.log_prior(
                        Lc, Dc, block, beta
                    )
                except (np.linalg.LinAlgError, linalg.LinAlgError):
                    new = -np.inf
                if u < new - cur:
                    theta, cur, D = prop, new, Dc
                    self.taken += 1
            self.tried += 1
        if adapt:
            self.hist.append(theta.copy())
        return D

    def tune(self) -> None:
        """Once per block of burn-in iterations."""
        rate = self.taken / max(self.tried, 1)
        self.log_scale += float(np.clip(2.0 * (rate - 0.3), -0.5, 0.5))
        self.tried = self.taken = 0
        recent = np.asarray(self.hist[len(self.hist) // 2 :])
        if len(recent) >= 20 * self.dim:
            cov = np.atleast_2d(np.cov(recent.T))
            cov[np.diag_indices(self.dim)] += 1e-4
            self.root = linalg.cholesky(cov, lower=True)


def _laplace_index(
    y: np.ndarray, m: np.ndarray, s2: float, trials: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Mode and curvature of ``y eta - c(eta) - (eta - m)^2 / (2 s2)``.

    A function of ``(y, m, s2)`` only, never of the current index: the
    independence proposal built on it would not be one otherwise.
    """
    eta = np.log(y + 0.5) if trials is None else np.clip(m, -30.0, 30.0)
    for _ in range(12):
        if trials is None:
            mu = np.exp(np.minimum(eta, 50.0))
            w = mu
        else:
            p = special.expit(eta)
            mu, w = trials * p, trials * p * (1.0 - p)
        grad = y - mu - (eta - m) / s2
        info = w + 1.0 / s2
        step = np.clip(grad / info, -3.0, 3.0)
        eta += step
        if np.abs(step).max() < 1e-6:
            break
    if trials is None:
        w = np.exp(np.minimum(eta, 50.0))
    else:
        p = special.expit(eta)
        w = trials * p * (1.0 - p)
    return eta, 1.0 / np.sqrt(w + 1.0 / s2)


def index_loglik(
    y: np.ndarray, eta: np.ndarray, trials: Optional[np.ndarray]
) -> np.ndarray:
    """Poisson (``trials is None``) or binomial log likelihood by row."""
    if trials is None:
        with np.errstate(over="ignore"):
            return np.asarray(y * eta - np.exp(eta))
    return np.asarray(y * eta - trials * np.logaddexp(0.0, eta))


def sample_mixed(
    rng: np.random.Generator,
    y: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    prior: Dict[str, Any],
    n_iter: int,
    burnin: int,
    thin: int,
    jitter: bool,
    *,
    family: str,
    errors: str,
    start: Any = None,
    keep_burn: bool = False,
    trials: Optional[np.ndarray] = None,
    store: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """One chain.

    ``errors`` is ``'common'`` (one variance, or none for the Polya-Gamma
    logit), ``'group'`` (a variance per group), ``'t'`` or ``'index'`` (an
    observation-level normal error inside the link).
    """
    from ._mixed_result import _Running

    # rows sorted by group once, so group sums are contiguous
    order = np.argsort(gidx, kind="stable")
    y, X, W, gidx = y[order], X[order], W[order], gidx[order]
    if trials is not None:
        trials = trials[order]
    n, k = X.shape
    q = W.shape[1]
    starts = np.searchsorted(gidx, np.arange(n_groups))
    sizes = np.bincount(gidx, minlength=n_groups).astype(float)
    b0, B0inv = prior["b0"], prior["B0inv"]
    r0, R0 = prior["r0"], prior["R0"]
    a0, d0 = prior["a0"], prior["d0"]
    block: Optional[ScaledBlock] = prior.get("block")
    B0inv_b0 = B0inv @ b0
    pg = family == "logit" and errors != "index"
    has_s2 = not pg
    grouped = errors == "group"
    latent = errors == "index"
    if grouped:
        nu_g, ssq_g = prior["group_nu"], prior["group_ssq"]
    dof = float(prior.get("dof", 0.0))

    def gsum(arr: np.ndarray) -> np.ndarray:
        return np.asarray(np.add.reduceat(arr, starts, axis=0))

    running = _Running((n_groups, q))
    run_s = _Running((n_groups, 1))
    tau = np.ones(n_groups)
    cov_step = _CovStep(q, n_groups, r0, R0)
    target = np.array(y, dtype=float)
    s2 = 1.0
    log_rw = 0.0  # log scale of the non-centred moves of the index error
    beta_rw = 0.0
    if start is not None and len(start) == 3:
        beta = np.array(start[0], dtype=float)
        D = np.array(start[1], dtype=float)
        s2 = float(start[2]) if has_s2 else 1.0
        b: np.ndarray = np.zeros((n_groups, q))
        tau[:] = s2
        if latent:
            target = X @ beta
    elif start is not None:
        beta, b, D, tau, target = (as_array(v) for v in start[:5])
        s2, cov_step.log_scale, log_rw, beta_rw = (float(v) for v in start[5:9])
        cov_step.root = as_array(start[9])
        running.n, run_s.n = int(start[10]), int(start[10])
        running.s1, running.s2, run_s.s1, run_s.s2 = (as_array(v) for v in start[11:15])
    else:
        ref = y
        if pg:
            ref = 4.0 * (y - 0.5 * (1.0 if trials is None else trials))
            ref = ref if trials is None else ref / trials
        elif latent and trials is None:
            ref = np.log(y + 0.5)
        elif latent:
            ref = special.logit((y + 0.5) / (trials + 1.0))  # type: ignore[operator]
        beta = _lstsq(X, ref, rcond=None)[0]
        e = ref - X @ beta
        v = float(e @ e / max(n - k, 1))
        s2 = max(0.5 * v, 1e-8) if has_s2 else 1.0
        D = np.eye(q) * max(0.5 * v if has_s2 else 0.25, 1e-8)
        if jitter:
            s2 *= float(np.exp(rng.normal(scale=0.5))) if has_s2 else 1.0
            D = D * float(np.exp(rng.normal(scale=0.5)))
            beta = beta + rng.standard_normal(k) * 0.5 * np.sqrt(v / n) / np.maximum(
                np.sqrt((X**2).mean(axis=0)), 1e-12
            )
        b = np.zeros((n_groups, q))
        tau[:] = s2
        if latent:
            target = np.array(ref, dtype=float)

    pos = [(a, a) for a in range(q)]
    pos += [(a, c) for a in range(q) for c in range(a + 1, q)]
    report_s2 = has_s2 and not grouped
    npar = k + int(report_s2) + len(pos)
    n_keep = (n_iter - burnin) // thin
    out = np.empty((n_keep, npar))
    out_tau = np.empty((n_keep, n_groups)) if grouped else None
    burn = np.empty((burnin if keep_burn else 0, npar))

    def row() -> np.ndarray:
        return np.concatenate(
            [beta, [s2] if report_s2 else [], [D[i, j] for i, j in pos]]
        )

    first = row()
    if latent:
        # proposal of the non-centred move of beta: the pooled curvature
        mu0 = np.exp(np.clip(target, -30, 30))
        if trials is not None:
            p0 = special.expit(target)
            mu0 = trials * p0 * (1.0 - p0)
        chol_beta = linalg.cholesky(
            linalg.inv((X * mu0[:, None]).T @ X + B0inv + 1e-10 * np.eye(k)), lower=True
        )
        if start is not None and len(start) > 15:
            chol_beta = as_array(start[15])
    acc = np.zeros(4)
    kept = 0
    wb = np.einsum("nq,nq->n", W, b[gidx])
    fix = X @ beta
    for it in range(n_iter):
        Dinv = linalg.inv(D)
        Dinv = 0.5 * (Dinv + Dinv.T)
        # ---- latent quantities: working outcome and precisions ------------
        if pg:
            psi = fix + wb
            if trials is None:
                h = rpolyagamma(rng, psi)
                ht = y - 0.5
            else:
                reps = trials.astype(int)
                at = np.concatenate([[0], np.cumsum(reps)[:-1]])
                h = np.add.reduceat(rpolyagamma(rng, np.repeat(psi, reps)), at)
                ht = y - 0.5 * trials
        elif errors == "t":
            e = y - fix - wb
            lam = rng.gamma((dof + 1.0) / 2.0, 1.0, n) / ((dof + e * e / s2) / 2.0)
            h = lam / s2
            ht = h * y
        elif grouped:
            h = 1.0 / tau[gidx]
            ht = h * y
        elif latent:
            m = fix + wb
            mode, sd = _laplace_index(y, m, s2, trials)
            zt = rng.standard_normal(n) / np.sqrt(rng.chisquare(_OBS_NU, n) / _OBS_NU)
            cand = mode + sd * zt

            def lq(v: np.ndarray) -> np.ndarray:
                z = (v - mode) / sd  # noqa: B023
                return cast(
                    np.ndarray, -0.5 * (_OBS_NU + 1.0) * np.log1p(z * z / _OBS_NU)
                )

            ratio = (
                index_loglik(y, cand, trials)
                - index_loglik(y, target, trials)
                - 0.5 * ((cand - m) ** 2 - (target - m) ** 2) / s2
                + lq(target)
                - lq(cand)
            )
            target = np.where(np.log(rng.random(n)) < ratio, cand, target)
            h = np.full(n, 1.0 / s2)
            ht = h * target
        else:
            h = np.full(n, 1.0 / s2)
            ht = h * y
        # ---- beta with the random effects integrated out ------------------
        hW, hX = W * h[:, None], X * h[:, None]
        S = gsum(hW[:, :, None] * W[:, None, :])
        C = gsum(hW[:, :, None] * X[:, None, :])
        c = gsum(W * ht[:, None])
        sol = np.linalg.solve(S + Dinv, np.concatenate([C, c[:, :, None]], axis=2))
        flat = C.reshape(-1, k)
        P = B0inv + X.T @ hX - flat.T @ sol[:, :, :k].reshape(-1, k)
        rhs = B0inv_b0 + X.T @ ht - flat.T @ sol[:, :, k].reshape(-1)
        if block is not None:
            block.add_prior(P, rhs, Dinv)
        beta, _ = rmvnorm_prec(rng, rhs, 0.5 * (P + P.T))
        fix = X @ beta
        # ---- covariance with the random effects integrated out ------------
        r = c - C @ beta
        D = cov_step.step(rng, D, S, r, block, beta, it < burnin)
        # ---- random effects -----------------------------------------------
        Dinv = linalg.inv(D)
        M = S + 0.5 * (Dinv + Dinv.T)
        chol = np.linalg.cholesky(M)
        half = np.linalg.solve(chol, r[:, :, None])
        z = rng.standard_normal((n_groups, q, 1))
        b = np.linalg.solve(np.swapaxes(chol, 1, 2), half + z)[:, :, 0]
        wb = np.einsum("nq,nq->n", W, b[gidx])
        # ---- covariance, conjugate draw ------------------------------------
        scale, df = r0 * R0 + b.T @ b, r0 + n_groups
        if block is not None:
            scale, df = scale + block.cross(beta), df + block.m
        D = rinvwishart(rng, df, 0.5 * (scale + scale.T))
        # ---- error variance -------------------------------------------------
        if has_s2:
            e = target - fix - wb
            if grouped:
                tau = (nu_g * ssq_g + gsum(e * e)) / (
                    2.0 * rng.gamma((nu_g + sizes) / 2)
                )
            elif errors == "t":
                s2 = rinvgamma(
                    rng, (a0 + n) / 2.0, (d0 + float((lam * e * e).sum())) / 2.0
                )
            else:
                s2 = rinvgamma(rng, (a0 + n) / 2.0, (d0 + float(e @ e)) / 2.0)
        if latent:
            # ---- non-centred moves: the standardised errors stay fixed and
            # the index shifts with beta, or stretches with the variance
            ll = float(index_loglik(y, target, trials).sum())
            prop = beta + np.exp(beta_rw) * (chol_beta @ rng.standard_normal(k))
            shift = X @ (prop - beta)
            ll_c = float(index_loglik(y, target + shift, trials).sum())
            do, dn = beta - b0, prop - b0
            lp = 0.5 * (do @ B0inv @ do - dn @ B0inv @ dn)
            if block is not None:
                Di = linalg.inv(D)
                lp += 0.5 * float(np.sum((block.cross(beta) - block.cross(prop)) * Di))
            if np.log(rng.random()) < ll_c - ll + lp:
                beta, fix, target, ll = prop, fix + shift, target + shift, ll_c
                acc[0] += 1
            step = np.exp(log_rw) * float(rng.standard_normal())
            s2_c = s2 * float(np.exp(step))
            m = fix + wb
            tc = m + (target - m) * np.exp(0.5 * step)
            ll_c = float(index_loglik(y, tc, trials).sum())
            # inverse gamma prior of s2 times the Jacobian of log s2
            lp = -0.5 * a0 * step - 0.5 * d0 * (1.0 / s2_c - 1.0 / s2)
            if np.log(rng.random()) < ll_c - ll + lp:
                s2, target = s2_c, tc
                acc[1] += 1
        # ---- tuning ----------------------------------------------------------
        if it < burnin and (it + 1) % 50 == 0:
            cov_step.tune()
            beta_rw += float(np.clip(2.0 * (acc[0] / 50.0 - 0.25), -0.5, 0.5))
            log_rw += float(np.clip(2.0 * (acc[1] / 50.0 - 0.44), -0.5, 0.5))
            acc[:] = 0
        if it >= burnin and (it - burnin) % thin == 0:
            out[kept] = row()
            running.add(b)
            if out_tau is not None:
                out_tau[kept] = tau
                run_s.add(tau[:, None])
            if store is not None:
                store[kept] = b
            kept += 1
        elif it < len(burn):
            burn[it] = row()
    state: Tuple[Any, ...] = (
        beta.copy(),
        b.copy(),
        D.copy(),
        tau.copy(),
        target.copy(),
        float(s2),
        float(cov_step.log_scale),
        float(log_rw),
        float(beta_rw),
        cov_step.root.copy(),
        running.n,
        running.s1.copy(),
        running.s2.copy(),
        run_s.s1.copy(),
        run_s.s2.copy(),
    )
    if latent:
        state = state + (chol_beta.copy(),)
    return {
        "out": out,
        "running": running,
        "tau": out_tau,
        "tau_running": run_s,
        "accept": None,
        "first": first,
        "burn": burn,
        "state": state,
    }
