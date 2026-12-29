"""Stochastic volatility with regressors in the mean: ``sp.stochvol(covariates=)``.

    y_t = x_t' beta + exp(h_t / 2) eps_t
    h_t = mu + phi (h_{t-1} - mu) + sigma eta_t

Each sweep runs the volatility sweep of :mod:`statspai.mcmc.sv` on the
residuals ``y_t - x_t' beta`` and then draws ``beta`` from its full
conditional given the volatility path, a normal generalised least squares
posterior with weights ``exp(-h_t)`` (the model of R
``stochvol::svsample(designmatrix=)``).
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._core import spawn_rngs
from ._results import posterior_table
from .regress import BayesRegressResult


def _sv_design(
    covariates: Any, data: Optional[pd.DataFrame], n: int, intercept: bool, index: Any
) -> Tuple[Optional[np.ndarray], List[str]]:
    """The regressor matrix and its column names (``None`` without covariates)."""
    if covariates is None:
        return None, []
    if isinstance(covariates, str):
        covariates = [covariates]
    if isinstance(covariates, pd.DataFrame):
        X = covariates.to_numpy(dtype=float)
        names = [str(c) for c in covariates.columns]
    elif (
        isinstance(covariates, (list, tuple))
        and covariates
        and all(isinstance(c, str) for c in covariates)
    ):
        if data is None:
            raise MethodIncompatibility(
                "covariates names columns, but data= was not given."
            )
        missing = [c for c in covariates if c not in data.columns]
        if missing:
            raise MethodIncompatibility(f"covariates not in data: {missing}.")
        X = data[list(covariates)].to_numpy(dtype=float)
        names = [str(c) for c in covariates]
    else:
        X = np.asarray(covariates, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2:
            raise MethodIncompatibility("covariates must be a 2-D design matrix.")
        names = [f"x{j + 1}" for j in range(X.shape[1])]
    if X.shape[0] != n:
        raise MethodIncompatibility(
            f"covariates has {X.shape[0]} rows for a series of length {n}."
        )
    if not np.isfinite(X).all():
        raise MethodIncompatibility(
            "covariates has missing or infinite values; remove them first."
        )
    if intercept:
        if "Intercept" in names:
            raise MethodIncompatibility(
                "covariates already has a column named 'Intercept'; pass "
                "demean=False to use the columns as given."
            )
        X = np.column_stack([np.ones(n), X])
        names = ["Intercept"] + names
    if _matrix_rank(X) < X.shape[1]:
        raise MethodIncompatibility(
            "The covariates are collinear (with demean=True an intercept "
            "is added: drop a constant column or pass demean=False)."
        )
    return X, names


def _draw_beta(
    rng: np.random.Generator,
    y: np.ndarray,
    X: np.ndarray,
    h: np.ndarray,
    b0: float,
    B0: float,
) -> np.ndarray:
    """``beta | h, y``: N(P^-1 (X'Wy + b0/B0), P^-1), P = X'WX + I/B0."""
    w = np.exp(-h)
    Xw = X * w[:, None]
    prec = Xw.T @ X + np.eye(X.shape[1]) / B0
    rhs = Xw.T @ y + b0 / B0
    chol = np.linalg.cholesky(prec)
    mean = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    z = rng.standard_normal(X.shape[1])
    return np.asarray(mean + np.linalg.solve(chol.T, z))


def _stochvol_regression(
    y: np.ndarray,
    X: np.ndarray,
    xnames: Sequence[str],
    index: Any,
    prior: Tuple[float, float, float, float, float],
    beta_prior: Tuple[float, float],
    ctl: Any,
    *,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Any,
    level: float,
    correct_mixture: bool = False,
) -> BayesRegressResult:
    from .sv import _sv_sweep, acceptance_info

    bb0, BB0 = (float(v) for v in beta_prior)
    if not BB0 > 0:
        raise MethodIncompatibility("The variance in beta_prior must be positive.")
    n, k = X.shape
    names = ["mu", "phi", "sigma"] + list(xnames)
    beta_ols = _lstsq(X, y, rcond=None)[0]
    tiny = 1e-12 * float(np.mean((y - X @ beta_ols) ** 2))

    def ystar_of(beta: np.ndarray) -> np.ndarray:
        e = y - X @ beta
        out: np.ndarray = np.log(e * e + tiny)
        return out

    ctl.setup(
        {
            "y": y,
            "X": X,
            "prior": prior,
            "beta_prior": (bb0, BB0),
            **({"correct_mixture": True} if correct_mixture else {}),
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=names,
        support=lambda row: bool(abs(row[1]) < 1 and row[2] > 0),
        support_text="phi must lie in (-1, 1) and sigma be positive",
        to_state=lambda row: (
            np.full(n, row[0]),
            np.array([row[0], row[1], row[2] ** 2]),
            np.array(row[3:], dtype=float),
        ),
    )
    chains, thin, run_burnin, n_iter = ctl.chains, ctl.thin, ctl.burnin, ctl.n_iter
    width = 3 + k
    accepted = np.zeros(2)
    pieces, store = [], []
    for ch in range(chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.starts[ch] is not None:
            h, theta, beta = (np.array(a, dtype=float) for a in ctl.starts[ch])
            if not np.all(np.isfinite(beta)):
                beta = beta_ols.copy()
        else:
            beta = beta_ols.copy()
            theta = np.array([float(ystar_of(beta).mean() + 1.27), 0.9, 0.05])
            if chains > 1:
                theta[0] += rng.normal()
                theta[1] = rng.uniform(0.5, 0.97)
            h = np.full(n, theta[0])
        first = np.concatenate([[theta[0], theta[1], np.sqrt(theta[2])], beta])
        out = np.empty((draws, width))
        burn = np.empty((run_burnin if ctl.keep_burnin else 0, width))
        hs = np.empty((draws, n), dtype=np.float32)
        kept = 0
        for it in range(n_iter):
            y2 = (y - X @ beta) ** 2 if correct_mixture else None
            h, theta, _ = _sv_sweep(rng, ystar_of(beta), h, theta, prior, y2, accepted)
            beta = _draw_beta(rng, y, X, h, bb0, BB0)
            row = np.concatenate([[theta[0], theta[1], np.sqrt(theta[2])], beta])
            if it >= run_burnin and (it - run_burnin) % thin == 0:
                out[kept] = row
                hs[kept] = h
                kept += 1
            elif it < len(burn):
                burn[it] = row
        pieces.append(out)
        store.append(hs)
        ctl.end(ch, (h.copy(), theta.copy(), beta.copy()), start=first, burn=burn)
    prev = ctl.prev
    hs_all = ctl.stack(
        store,
        None if prev is None else prev._extras["log_vol"],
        None if prev is None else prev.chain,
    )
    sd_path = np.exp(0.5 * hs_all)
    lo = (1.0 - level) / 2.0
    vol = pd.DataFrame(
        {
            "mean": sd_path.mean(axis=0),
            "lower": np.quantile(sd_path, lo, axis=0),
            "upper": np.quantile(sd_path, 1.0 - lo, axis=0),
        },
        index=index,
    )
    d_df = pd.DataFrame(
        ctl.stack(
            pieces,
            None if prev is None else prev.draws.to_numpy(),
            None if prev is None else prev.chain,
        ),
        columns=names,
    )
    chain_idx = ctl.chain_index()
    table, diag = posterior_table(d_df, chain_idx, chains, level)
    b_mu, B_mu, a0, b0, B_sig = prior
    res = BayesRegressResult(
        model="stochvol",
        formula="y_t = x_t' beta + exp(h_t / 2) eps_t",
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=n,
        n_draws=len(d_df),
        burnin=burnin,
        thin=thin,
        chains=chains,
        sampler=(
            "Gibbs with interweaving (normal-mixture "
            + (
                "proposals, Metropolis correction"
                if correct_mixture
                else "approximation"
            )
            + ", FFBS); beta from its GLS full conditional"
        ),
        acceptance_rate=None,
        prior={
            "mu": f"N({b_mu:g}, {B_mu:g})",
            "phi": f"(phi + 1) / 2 ~ Beta({a0:g}, {b0:g})",
            "sigma2": f"Gamma(0.5, rate {1 / (2 * B_sig):g})",
            "beta": f"N({bb0:g}, {BB0:g}) each",
        },
        level=level,
        model_info={
            "volatility": vol,
            "offset": tiny,
            "demean": False,
            "covariates": list(xnames),
            **acceptance_info(correct_mixture, accepted, chains * n_iter),
        },
        diagnostics_info=diag,
        _model=None,
        _extras={"log_vol": hs_all},
    )
    ctl.attach(res, names, res.model_info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    if diag["min_ess"] < 100:
        text = (
            "The chain mixes slowly: effective sample size "
            f"{diag['min_ess']:.0f} for '{table['ess'].idxmin()}'. Increase "
            "draws; the volatility of volatility is the slowest parameter."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=3)
    return res
