"""
Bayesian seemingly unrelated regressions by Gibbs sampling: ``sp.bayes_sur``.

``y_m = X_m beta_m + e_m`` for equations ``m = 1 .. M`` with errors
correlated across equations, ``(e_1i, ..., e_Mi) ~ N(0, Sigma)``. Normal
prior on the stacked coefficients, inverse-Wishart prior on ``Sigma``;
both full conditionals are standard (Zellner 1962 for the model; the
Gibbs sampler as in Rossi, Allenby and McCulloch 2005, section 3.5). With
the same regressors in every equation it is the multivariate regression
model.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    is_default,
    normal_prior,
    note_default_prior,
    rinvwishart,
    rmvnorm_prec,
    rows_by_position,
    spawn_rngs,
)
from .diagnostics import gelman_rubin, mcmc_summary
from .regress import BayesRegressResult


class _SURShim:
    def __init__(self, X: np.ndarray, names: List[str]):
        self.X = X
        self.k = X.shape[1]
        self.xnames = names


@records_provenance("sp.bayes_sur", record_defaults=("seed",))
def bayes_sur(
    formulas: Sequence[str],
    data: pd.DataFrame,
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Optional[BayesRegressResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesRegressResult:
    """Bayesian seemingly unrelated regressions.

    Several linear equations estimated jointly because their errors are
    correlated. The posterior of each coefficient uses the information in
    the other equations' errors, as feasible GLS does, and carries the
    uncertainty of the error covariance.

    Parameters
    ----------
    formulas : list of str
        One formula per equation, ``["y1 ~ x1 + x2", "y2 ~ x1 + z"]``.
        The same regressors in every equation give the multivariate
        regression model.
    data : DataFrame
        Rows with a missing value in any equation are dropped from all
        equations before fitting (listwise deletion), with an
        ``AssumptionWarning`` that counts them; ``n_obs`` on the result is the
        number of rows used.
    prior_mean, prior_var
        Normal prior of the stacked coefficients (equation by equation,
        in the order of ``formulas``): scalars, a vector or a matrix.
    sigma_prior : (df, scale), optional
        ``Sigma ~ InvWishart(df, scale)``, ``scale`` a number (times the
        identity) or an ``M x M`` matrix. Default ``(M + 1, 0.02)``, weak
        on any ordinary scale; R ``bayesm::rsurGibbs`` uses an identity
        scale.
        ``InvWishart(df, scale)`` has mean ``scale / (df - M - 1)``; it is
        Stata ``iwishart(M, df, scale)``, and ``sp.bayes_ivreg`` reads
        ``sigma_prior`` the same way. ``sp.bayes_mixed`` does not: its
        ``re_prior=(df, s)`` is ``InvWishart(df, df * s)``, so the same
        tuple there is a prior ``df`` times larger in scale. To carry a
        prior across, ``sigma_prior=(df, S)`` here equals
        ``re_prior=(df, S / df)`` there.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits : dict, list of dicts or array, optional
        Starting values of the coefficients (``<outcome>:<term>``), for
        every chain or one set per chain. The first step draws the error
        covariance given them, so values for the covariance terms are
        accepted (``result.params`` can be passed) and not used.
        ``result.inits`` records the starting state of each chain.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier ``bayes_sur`` fit of the same
        formulas, data and prior by ``draws`` more draws each, from where
        each chain stopped and with its own generator, with no new
        burn-in. The Gibbs sampler draws its random numbers iteration by
        iteration, so a fit of ``m`` draws continued by ``m'`` equals one
        fit of ``m + m'`` draws with the same seed, draw for draw.
    verbose : bool, default False
        Print a line to standard output when each chain starts and ends.
        Warnings are not affected.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` (shown by
        ``plot(kind='trace')``); they are never used in the summaries.

    Returns
    -------
    BayesRegressResult
        ``model='sur'``. Parameters ``<outcome>:<term>`` for the
        coefficients, then ``var(<outcome>)``, ``cov(<a>,<b>)`` and
        ``corr(<a>,<b>)`` for the error covariance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> e = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=n)
    >>> df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> df["y1"] = 1 + 0.5 * df["x"] + e[:, 0]
    >>> df["y2"] = -1 + 0.8 * df["z"] + e[:, 1]
    >>> fit = sp.bayes_sur(["y1 ~ x", "y2 ~ z"], df, draws=1000, burnin=300, seed=1)
    >>> list(fit.params.index)[:4]
    ['y1:Intercept', 'y1:x', 'y2:Intercept', 'y2:z']
    >>> bool(fit.prob("`corr(y1,y2)` > 0") > 0.99)
    True

    References
    ----------
    zellner1962efficient, rossi2005bayesian
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_sur",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if isinstance(formulas, str) or len(formulas) < 2:
        raise MethodIncompatibility(
            "formulas must be a list of at least two formulas; for one "
            "equation use sp.bayes_regress."
        )
    # the equations are lined up by row label below
    data = rows_by_position(data)
    ys: List[pd.Series] = []
    Xs: List[pd.DataFrame] = []
    for f in formulas:
        y_df, X_df = create_design_matrices(f, data)
        ys.append(
            pd.Series(np.asarray(y_df, dtype=float).reshape(-1), index=X_df.index)
        )
        Xs.append(X_df)
    idx = Xs[0].index
    for X_df in Xs[1:]:
        idx = idx.intersection(X_df.index)
    ynames = [f.split("~", 1)[0].strip() for f in formulas]
    if len(set(ynames)) != len(ynames):
        raise MethodIncompatibility(
            "sp.bayes_sur: Each equation needs a different outcome."
        )
    Y = np.column_stack([y.loc[idx].to_numpy() for y in ys])
    Xl = [np.asarray(X.loc[idx], dtype=float) for X in Xs]
    n, M = Y.shape
    ks = [X.shape[1] for X in Xl]
    K = int(sum(ks))
    names = [f"{yn}:{c}" for yn, X in zip(ynames, Xs) for c in X.columns]
    if n <= max(ks) + M:
        raise DataInsufficient(f"{n} complete observations for {K} coefficients.")
    for yn, X in zip(ynames, Xl):
        if _matrix_rank(X) < X.shape[1]:
            raise MethodIncompatibility(f"The regressors of {yn} are collinear.")
    b0, B0, A = normal_prior(K, prior_mean, prior_var, names)
    default_prior = is_default(prior_mean, 0.0) and is_default(prior_var, 1000.0)
    if sigma_prior is None:
        nu0, V0 = float(M + 1), np.eye(M) * 0.02
    else:
        nu0 = float(sigma_prior[0])
        sc = np.asarray(sigma_prior[1], dtype=float)
        V0 = np.eye(M) * float(sc) if sc.ndim == 0 else 0.5 * (sc + sc.T)
        if V0.shape != (M, M) or nu0 <= M - 1:
            raise MethodIncompatibility(
                f"sigma_prior must be (df, scale) with df > {M - 1} and scale "
                f"a positive number or an {M} x {M} matrix."
            )
    off = np.concatenate([[0], np.cumsum(ks)])
    # cross-products X_m'X_l and X_m'y_l
    XX = [[Xl[m].T @ Xl[q] for q in range(M)] for m in range(M)]
    Xy = [[Xl[m].T @ Y[:, q] for q in range(M)] for m in range(M)]
    A_b0 = A @ b0
    aux = (
        [f"var({a})" for a in ynames]
        + [f"cov({ynames[a]},{ynames[b]})" for a in range(M) for b in range(a + 1, M)]
        + [f"corr({ynames[a]},{ynames[b]})" for a in range(M) for b in range(a + 1, M)]
    )
    pairs = [(a, b) for a in range(M) for b in range(a + 1, M)]
    ctl.setup(
        {"Y": Y, "X": Xl, "names": names, "b0": b0, "B0": B0, "nu0": nu0, "V0": V0},
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=names,
        drawn_first=aux,
    )
    chains, thin, run_burnin, n_iter = ctl.chains, ctl.thin, ctl.burnin, ctl.n_iter

    def row(beta: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
        sd = np.sqrt(np.diag(Sigma))
        return np.concatenate(
            [
                beta,
                np.diag(Sigma),
                [Sigma[a, b] for a, b in pairs],
                [Sigma[a, b] / (sd[a] * sd[b]) for a, b in pairs],
            ]
        )

    pieces = []
    for ch in range(chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.starts[ch] is not None:
            beta = np.array(ctl.starts[ch], dtype=float)
        else:
            beta = np.concatenate(
                [_lstsq(Xl[m], Y[:, m], rcond=None)[0] for m in range(M)]
            )
            if chains > 1:
                beta = beta + 0.1 * np.abs(beta).max() * rng.standard_normal(K)
        # Sigma is drawn first, so its starting value is not used
        first = np.concatenate([beta, np.full(len(aux), np.nan)])
        out = np.empty((draws, K + len(aux)))
        burn = np.empty((run_burnin if ctl.keep_burnin else 0, K + len(aux)))
        kept = 0
        for it in range(n_iter):
            E = np.column_stack(
                [Y[:, m] - Xl[m] @ beta[off[m] : off[m + 1]] for m in range(M)]
            )
            Sigma = rinvwishart(rng, nu0 + n, V0 + E.T @ E)
            Si = linalg.inv(Sigma)
            P = A.copy()
            rhs = A_b0.copy()
            for m in range(M):
                for q in range(M):
                    P[off[m] : off[m + 1], off[q] : off[q + 1]] += Si[m, q] * XX[m][q]
                    rhs[off[m] : off[m + 1]] += Si[m, q] * Xy[m][q]
            beta, _ = rmvnorm_prec(rng, rhs, 0.5 * (P + P.T))
            if it >= run_burnin and (it - run_burnin) % thin == 0:
                out[kept] = row(beta, Sigma)
                kept += 1
            elif it < len(burn):
                burn[it] = row(beta, Sigma)
        pieces.append(out)
        ctl.end(ch, beta.copy(), start=first, burn=burn)
    prev = ctl.prev
    d_df = pd.DataFrame(
        ctl.stack(
            pieces,
            None if prev is None else prev.draws.to_numpy(),
            None if prev is None else prev.chain,
        ),
        columns=names + aux,
    )
    chain_idx = ctl.chain_index()
    ess = np.zeros(d_df.shape[1])
    for ch in range(chains):
        ess += mcmc_summary(d_df.loc[chain_idx == ch], quantiles=())["ess"].to_numpy()
    lo = (1.0 - level) / 2.0
    sd_all = d_df.std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mcse = sd_all.to_numpy() / np.sqrt(ess)
    table = pd.DataFrame(
        {
            "mean": d_df.mean(),
            "sd": sd_all,
            "mcse": mcse,
            "ess": ess,
            "lower": d_df.quantile(lo),
            "median": d_df.quantile(0.5),
            "upper": d_df.quantile(1.0 - lo),
            "prob_positive": (d_df > 0).mean(),
        }
    )
    diag: Dict[str, Any] = {"warnings": [], "min_ess": float(table["ess"].min())}
    try:
        gr = gelman_rubin(
            [d_df.loc[chain_idx == ch] for ch in range(chains)], split=True
        )
        diag["max_split_rhat"] = float(gr.table["psrf"].max())
    except (MethodIncompatibility, DataInsufficient):
        diag["max_split_rhat"] = float("nan")
    res = BayesRegressResult(
        model="sur",
        formula=" ; ".join(formulas),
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
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "coefficients": "normal",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
            "Sigma": f"InvWishart({nu0:g}, scale)",
            "sigma_scale": V0,
        },
        level=level,
        model_info={"equations": list(formulas), "outcomes": ynames},
        diagnostics_info=diag,
        _model=None,
    )
    ctl.attach(res, names + aux, res.model_info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    rhat = diag["max_split_rhat"]
    if diag["min_ess"] < 100:
        text = (
            "The chain mixes slowly: effective sample size "
            f"{diag['min_ess']:.0f}. Increase draws."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    elif np.isfinite(rhat) and rhat > 1.05:
        text = (
            "The chain may not have converged: split potential scale "
            f"reduction factor is {rhat:.3f}. Increase draws / burnin."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    if default_prior:
        note_default_prior(
            diag["warnings"],
            names,
            table["mean"].to_numpy()[:K],
            table["sd"].to_numpy()[:K],
            b0,
            np.sqrt(np.diag(B0)),
        )
    return res
