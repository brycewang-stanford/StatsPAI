"""
Linear IV with a Dirichlet process mixture of normals for the two errors:
``sp.bayes_ivreg(errors='dp')`` ([@conley2008semiparametric]; R
``bayesm::rivDP``).

``d = z' delta + e1``, ``y = beta d + x' gamma + e2`` and
``(e1, e2) ~ N(mu_i, Sigma_i)``, ``(mu_i, Sigma_i) ~ G``, ``G ~ DP``. The
error means are free, so the intercepts are the means of the mixture.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import AssumptionWarning, MethodIncompatibility
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    is_default,
    normal_prior,
    note_default_prior,
    rmvnorm_prec,
    spawn_rngs,
)
from ._mvn_core import HyperGrid, NormalMixture
from .regress import BayesRegressResult


def iv_dp_sweep(
    rng: np.random.Generator,
    mix: NormalMixture,
    theta: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    W: np.ndarray,
    Z: np.ndarray,
    prior: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    unit: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One Gibbs iteration. ``W`` holds the exogenous regressors and ``d``
    (no intercept); the mixture lives on the errors divided by ``unit``."""
    A_t, A_t_t0, A_d, A_d_d0 = prior
    e = np.column_stack([d - Z @ delta, y - W @ theta]) / unit
    mix.sweep(rng, e)
    mu, Sigma = mix.components(rng, e)
    mix.update_hyper(rng, mu, Sigma)
    m = mu[mix.z] * unit
    S = Sigma * np.outer(unit, unit)
    s11, s12, s22 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 1]
    # structural coefficients: y - W theta given the first-stage error
    with np.errstate(invalid="ignore"):
        r, w = (s12 / s11)[mix.z], (1.0 / (s22 - s12**2 / s11))[mix.z]
        r2, w2 = (s12 / s22)[mix.z], (1.0 / (s11 - s12**2 / s22))[mix.z]
    target = y - m[:, 1] - r * (d - Z @ delta - m[:, 0])
    Ww = W * w[:, None]
    theta, _ = rmvnorm_prec(rng, A_t_t0 + Ww.T @ target, A_t + Ww.T @ W)
    # first stage given the structural error, which does not involve delta
    target = d - m[:, 0] - r2 * (y - W @ theta - m[:, 1])
    Zw = Z * w2[:, None]
    delta, _ = rmvnorm_prec(rng, A_d_d0 + Zw.T @ target, A_d + Zw.T @ Z)
    return theta, delta, mu, Sigma


def fit_dp(
    ctl: ChainRun,
    formula: str,
    y: np.ndarray,
    d: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    xnames: List[str],
    znames: List[str],
    endog: str,
    prior_mean: Any,
    prior_var: Any,
    first_stage_prior_var: Any,
    sigma_prior: Optional[Tuple[float, np.ndarray]],
    alpha: float,
    alpha_prior: Optional[Tuple[float, float]],
    max_components: Optional[int],
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    info: Dict[str, Any],
    start: Tuple[np.ndarray, np.ndarray],
    shim: Any,
) -> BayesRegressResult:
    """``W`` of the caller is ``[X, d]``; constants are dropped here."""
    n = len(y)
    wnames = xnames + [endog]
    W_all = np.column_stack([X, d])
    cx = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
    cz = [j for j in range(Z.shape[1]) if np.ptp(Z[:, j]) > 0]
    cw = cx + [X.shape[1]]
    if len(cx) < X.shape[1] - 1 or len(cz) < Z.shape[1] - 1:
        raise MethodIncompatibility("sp.bayes_ivreg: more than one constant column.")
    w_mean, z_mean = W_all[:, cw].mean(axis=0), Z[:, cz].mean(axis=0)
    Wc, Zc = W_all[:, cw] - w_mean, Z[:, cz] - z_mean
    for M, what in ((Wc, "regressors"), (Zc, "instruments")):
        if _matrix_rank(M) < M.shape[1]:
            raise MethodIncompatibility(
                f"sp.bayes_ivreg: with errors='dp' the {what} must not be "
                "collinear with a constant (the error means replace the "
                "intercepts)."
            )
    t0, T0, _ = normal_prior(len(wnames), prior_mean, prior_var, wnames)
    t0, T0 = t0[cw], T0[np.ix_(cw, cw)]
    _, D0, _ = normal_prior(Z.shape[1], 0.0, first_stage_prior_var, znames)
    D0 = D0[np.ix_(cz, cz)]
    A_t, A_d = np.linalg.inv(T0), np.linalg.inv(D0)
    prior = (A_t, A_t @ t0, A_d, np.zeros(len(cz)))

    # unit of the errors: least-squares residual standard deviations
    def resid_sd(M: np.ndarray, t: np.ndarray) -> float:
        e = t - t.mean() - M @ _lstsq(M, t - t.mean(), rcond=None)[0]
        return float(np.sqrt(e @ e / (n - M.shape[1] - 1)))

    unit = np.array([resid_sd(Zc, d), resid_sd(Wc, y)])
    if sigma_prior is None:
        nu0, V0, hyper = 5.0, np.eye(2), HyperGrid()
    else:
        nu0, V0 = sigma_prior[0], sigma_prior[1] / np.outer(unit, unit)
        hyper = None
    cap = (min(n, 50) if max_components is None else int(max_components)) + 1
    if cap < 3:
        raise MethodIncompatibility(
            "sp.bayes_ivreg(errors='dp'): max_components must be at least 2."
        )
    names = wnames + ["rho", "sigma2_y", "sigma2_d"] + [f"fs:{c}" for c in znames]
    watch = [nm for nm in names if not nm.endswith("Intercept")]
    names = names + ["n_clusters"] + (["alpha"] if alpha_prior is not None else [])
    kw, kz = len(wnames), len(znames)

    def row(
        mix: NormalMixture,
        theta: np.ndarray,
        delta: np.ndarray,
        mu: np.ndarray,
        Sigma: np.ndarray,
    ) -> np.ndarray:
        mean, cov = mix.moments(mu, Sigma, (mu, mu, Sigma))
        mean, cov = mean * unit, cov * np.outer(unit, unit)
        out = np.empty(len(names))
        coef, fs = np.empty(kw), np.empty(kz)
        coef[cw], fs[cz] = theta, delta
        for j in set(range(kw - 1)) - set(cx):
            coef[j] = (mean[1] - w_mean @ theta) / X[0, j]
        for j in set(range(kz)) - set(cz):
            fs[j] = (mean[0] - z_mean @ delta) / Z[0, j]
        out[:kw] = coef
        out[kw : kw + 3] = (
            cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]),
            cov[1, 1],
            cov[0, 0],
        )
        out[kw + 3 : kw + 3 + kz] = fs
        out[kw + 3 + kz] = mix.occupied
        if alpha_prior is not None:
            out[-1] = mix.alpha
        return out

    ctl.setup(
        {
            "errors": "dp",
            "y": y,
            "d": d,
            "X": X,
            "Z": Z,
            "names": names,
            "t0": t0,
            "T0": T0,
            "D0": D0,
            "nu0": nu0,
            "V0": V0,
            "learn": hyper is not None,
            "alpha": float(alpha),
            "alpha_prior": alpha_prior,
            "cap": cap,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    pieces = []
    capped = False
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        mix = NormalMixture(
            2, cap, True, float(alpha), np.zeros(2), 0.01, nu0, V0, alpha_prior, hyper
        )
        if hyper is not None:
            mix.a = 1.0
        if ctl.continuing:
            st = ctl.prev_state(ch)
            theta, delta = st["theta"].copy(), st["delta"].copy()
            mix.set_state(st["mix"])
        else:
            theta, delta = start[0][cw].copy(), start[1][cz].copy()
            if ctl.chains > 1:
                theta += 0.1 * np.abs(theta) * rng.standard_normal(len(theta))
                delta += 0.1 * np.abs(delta) * rng.standard_normal(len(delta))
            mix.start(np.column_stack([d - Zc @ delta, y - Wc @ theta]) / unit, 3)
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        kept = 0
        for it in range(ctl.n_iter):
            theta, delta, mu, Sigma = iv_dp_sweep(
                rng, mix, theta, delta, y, d, Wc, Zc, prior, unit
            )
            if it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0:
                out[kept] = row(mix, theta, delta, mu, Sigma)
                kept += 1
            elif it < len(burn):
                burn[it] = row(mix, theta, delta, mu, Sigma)
        capped = capped or mix.capped
        pieces.append(out)
        ctl.end(
            ch,
            {"theta": theta.copy(), "delta": delta.copy(), "mix": mix.get_state()},
            burn=burn,
        )
    info["errors"] = "dp"
    res: BayesRegressResult = assemble(
        BayesRegressResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        watch=watch,
        stacklevel=5,
        model="iv",
        formula=formula,
        n_obs=n,
        sampler="Gibbs (Dirichlet process mixture of normals for both errors)",
        acceptance_rate=None,
        prior={
            "coefficients": "normal (no prior on the intercepts)",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
            "first_stage_prior_var": first_stage_prior_var,
            "errors": "Dirichlet process mixture of normals",
            "alpha": alpha if alpha_prior is None else alpha_prior,
            "base_measure": (
                "hyperprior, in residual standard deviations"
                if hyper is not None
                else f"InvWishart({nu0:g}, scale), mean precision 0.01"
            ),
        },
        _model=shim,
        _design_info=None,
    )
    info["n_clusters"] = (
        res.draws["n_clusters"].astype(int).value_counts(normalize=True).sort_index()
    )
    notes = res.diagnostics_info["warnings"]
    if capped:
        notes.append(
            f"sp.bayes_ivreg: the process reached max_components={cap - 1} "
            "occupied clusters; raise max_components=."
        )
        warnings.warn(notes[-1], AssumptionWarning, stacklevel=4)
    if is_default(prior_mean, 0.0) and is_default(prior_var, 1000.0):
        used = [wnames[j] for j in cw]
        note_default_prior(
            notes,
            used,
            res.table["mean"].loc[used].to_numpy(),
            res.table["sd"].loc[used].to_numpy(),
            t0,
            np.sqrt(np.diag(T0)),
            stacklevel=4,
        )
    object.__setattr__(
        res, "_citation_keys", ("conley2008semiparametric", "rossi2005bayesian")
    )
    return res


__all__ = ["fit_dp", "iv_dp_sweep"]
