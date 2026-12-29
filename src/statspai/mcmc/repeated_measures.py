"""Bayesian multivariate normal model for repeated measures with an
unstructured covariance: ``sp.bayes_mvn``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import check_columns, require_finite
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    design_for,
    is_default,
    normal_prior,
    note_default_prior,
    rinvwishart,
    rmvnorm_prec,
)
from ._gibbs import run_sampler
from .regress import BayesRegressResult

_FN = "sp.bayes_mvn"
_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass
class BayesMVNResult(BayesRegressResult):
    """Posterior of a repeated-measures model fitted by :func:`bayes_mvn`.

    Everything of :class:`BayesRegressResult`. The covariance elements are
    parameters, ``Sigma[s,t]`` for occasions ``s`` and ``t``.

    Attributes
    ----------
    covariance : pd.DataFrame
        Posterior mean of the covariance matrix.
    correlation : pd.DataFrame
        Posterior mean of the correlation matrix (not the correlation of the
        posterior mean).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.multivariate_normal([0, 0, 0], 0.5 * np.eye(3) + 0.5, size=40)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(40), 3),
    ...                   "t": np.tile([0, 1, 2], 40)})
    >>> d["y"] = 1 + 0.5 * d["t"] + e.ravel()
    >>> fit = sp.bayes_mvn("y ~ t", d, id="id", time="t", draws=500,
    ...                    burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesMVNResult)
    True
    >>> fit.correlation.shape
    (3, 3)
    """

    covariance: pd.DataFrame = field(default_factory=pd.DataFrame)
    correlation: pd.DataFrame = field(default_factory=pd.DataFrame)
    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("gelfand1990illustration",)

    def _sigmas(self, index: Optional[Any] = None) -> np.ndarray:
        K, T, il = self._parts["K"], self._parts["T"], self._parts["il"]
        v = self.draws.to_numpy()[:, K:]
        v = v if index is None else v[np.asarray(index)]
        S = np.empty((len(v), T, T))
        S[:, il[0], il[1]] = v
        S[:, il[1], il[0]] = v
        return S

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the mean of every row."""
        p = self._parts
        X = p["X"] if data is None else design_for(p["info"], p["names"], data)
        b = self.draws.to_numpy()[:, : p["K"]]
        return np.asarray((b if index is None else b[np.asarray(index)]) @ X.T)

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log density of each subject's observed vector (one column per
        subject) under every draw."""
        if data is not None:
            raise MethodIncompatibility(
                "BayesMVNResult.log_lik is kept for the fitted rows only."
            )
        p = self._parts
        b = self.draws.to_numpy()[:, : p["K"]]
        b = b if index is None else b[np.asarray(index)]
        S = self._sigmas(index)
        out = np.empty((len(b), p["n"]))
        for occ, who, Y, X in p["patterns"]:
            L = np.linalg.cholesky(S[:, occ][:, :, occ])
            R = Y - np.einsum("sjk,dk->dsj", X, b)
            z = np.linalg.solve(L, np.swapaxes(R, 1, 2))
            ld = np.log(np.einsum("dii->di", L)).sum(axis=1)
            out[:, who] = (
                -0.5 * (z**2).sum(axis=1) - ld[:, None] - 0.5 * len(occ) * _LOG_2PI
            )
        return out

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Any:
        """Posterior mean of the expected outcome, or ``what='interval'``."""
        mu = self.posterior_epred(data)
        if what == "mean":
            return np.asarray(mu.mean(axis=0))
        if what != "interval":
            raise MethodIncompatibility(
                f"what must be 'mean' or 'interval'; got {what!r}."
            )
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            },
            index=self._parts["index"] if data is None else data.index,
        )


class _MVN:
    """Gibbs steps. The coefficients are drawn from the likelihood of the
    observed occasions only; the missing ones are imputed afterwards for the
    covariance step."""

    def __init__(
        self,
        patterns: List[Any],
        n: int,
        T: int,
        prior: Tuple[np.ndarray, np.ndarray],
        sigma_prior: Tuple[float, np.ndarray],
        start: np.ndarray,
    ) -> None:
        self.pat, self.n, self.T = patterns, n, T
        self.rhs0, self.P0 = prior
        self.nu0, self.S0 = sigma_prior
        self.S_start = start
        self.il = np.triu_indices(T)
        self.full = [len(p[0]) == T for p in patterns]
        # cross products that the coefficient step repeats
        self.XX = [np.einsum("sjk,slm->jlkm", X, X) for _, _, _, X in patterns]
        self.XY = [np.einsum("sjk,sl->jlk", X, Y) for _, _, Y, X in patterns]

    def start(self, rng: np.random.Generator, jitter: bool) -> Any:
        S = self.S_start
        if jitter:
            S = rinvwishart(rng, self.n + self.T + 1.0, (self.n) * S)
        return {"b": np.zeros(self.rhs0.size), "S": S}

    def step(self, rng: np.random.Generator, st: Any) -> Tuple[Any, float]:
        S = st["S"]
        P, rhs = self.P0.copy(), self.rhs0.copy()
        for (occ, _, _, _), XX, XY in zip(self.pat, self.XX, self.XY):
            Om = linalg.inv(S[np.ix_(occ, occ)], check_finite=False)
            P += np.einsum("jl,jlkm->km", Om, XX)
            rhs += np.einsum("jl,jlk->k", Om, XY)
        b, _ = rmvnorm_prec(rng, rhs, 0.5 * (P + P.T))
        A = self.S0.copy()
        for (occ, who, Y, X), full in zip(self.pat, self.full):
            R = Y - X @ b
            if full:
                A += R.T @ R
                continue
            mis = np.setdiff1d(np.arange(self.T), occ)
            Soo, Smo = S[np.ix_(occ, occ)], S[np.ix_(mis, occ)]
            B = linalg.solve(Soo, Smo.T, assume_a="pos").T
            V = S[np.ix_(mis, mis)] - B @ Smo.T
            L = linalg.cholesky(0.5 * (V + V.T), lower=True)
            E = np.empty((len(who), self.T))
            E[:, occ] = R
            E[:, mis] = R @ B.T + rng.standard_normal((len(who), mis.size)) @ L.T
            A += E.T @ E
        return {"b": b, "S": rinvwishart(rng, self.nu0 + self.n, A)}, 1.0

    def row(self, st: Any, rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([st["b"], st["S"][self.il]])


@records_provenance(_FN, record_defaults=("seed",))
def bayes_mvn(
    formula: str,
    data: pd.DataFrame,
    id: str,
    time: str,
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesMVNResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesMVNResult:
    """Bayesian multivariate normal model for repeated measures.

    The observations of a subject at ``T`` occasions are jointly normal with
    a mean given by the formula, whose coefficients are common to the
    occasions, and an unstructured ``T x T`` covariance matrix. The
    posterior counterpart of Stata ``mixed y x || id:, nocons
    residuals(unstructured, t(time))``.

    Parameters
    ----------
    formula : str
        ``"y ~ age"``; ``C(time)`` gives every occasion its own mean.
    data : DataFrame
        Long form, one row per subject and occasion.
    id : str
        Subject identifier.
    time : str
        Occasion. Its distinct values are the rows of the covariance matrix.
    prior_mean, prior_var
        Normal prior of the coefficients: scalars, a vector or a matrix.
    sigma_prior : (df, scale), optional
        ``Sigma ~ InvWishart(df, scale)``, with ``scale`` a ``T x T`` matrix
        or a number times the identity, as in :func:`statspai.bayes_sur`.
        Default ``T + 1`` degrees of freedom and 0.02 times the variance of
        the outcome on the diagonal. The WinBUGS statement
        ``Omega ~ dwish(R, df)`` for the precision is ``(df, R)`` here.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesMVNResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesMVNResult
        ``n_obs`` counts rows; ``model_info`` has the number of subjects.

    Notes
    -----
    A subject may lack some occasions, as absent rows or as rows with a
    missing outcome: they are treated as missing at random and contribute
    what was observed. Rows with a missing covariate are dropped, which
    leaves the same kind of gap.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> S = [[1.0, 0.8, 0.6], [0.8, 1.2, 0.8], [0.6, 0.8, 1.5]]
    >>> e = rng.multivariate_normal([0, 0, 0], S, size=60)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(60), 3),
    ...                   "age": np.tile([8.0, 9.0, 10.0], 60)})
    >>> d["y"] = 40 + 1.5 * d["age"] + e.ravel()
    >>> fit = sp.bayes_mvn("y ~ age", d, id="id", time="age", draws=1000,
    ...                    burnin=100, prior_var=10000, seed=1)
    >>> list(fit.params.index)[:4]
    ['Intercept', 'age', 'Sigma[8.0,8.0]', 'Sigma[8.0,9.0]']
    >>> bool(fit.correlation.iloc[0, 2] < fit.correlation.iloc[0, 1])
    True

    References
    ----------
    [@gelfand1990illustration]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    ctl = ChainRun(
        "bayes_mvn",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    check_columns(data, {"id": id, "time": time}, function=_FN)
    lhs = formula.partition("~")[0].strip()
    work = data.reset_index(drop=True)
    work = work[work[[id, time]].notna().all(axis=1)]
    y_df, X_df = create_design_matrices(formula, work)
    used = X_df.index
    y = np.asarray(y_df, dtype=float).reshape(len(used), -1)[:, 0]
    X = X_df.to_numpy(dtype=float)
    info_d = getattr(X_df, "design_info", None)
    names = ["Intercept" if c == "const" else str(c) for c in X_df.columns]
    require_finite(pd.DataFrame({lhs: y}), [lhs], function=_FN)
    g = pd.DataFrame({"id": work.loc[used, id], "t": work.loc[used, time]})
    if g.duplicated().any():
        raise MethodIncompatibility(
            f"{_FN}: {int(g.duplicated().sum())} repeated pairs of '{id}' and "
            f"'{time}'; each subject can have one row per occasion."
        )
    tv = g["t"]
    if isinstance(tv.dtype, pd.CategoricalDtype):
        tv = tv.cat.remove_unused_categories()
        levels, tc = list(tv.cat.categories), tv.cat.codes.to_numpy()
    else:
        levels = sorted(tv.unique())
        tc = tv.map({v: i for i, v in enumerate(levels)}).to_numpy()
    codes, subjects = pd.factorize(g["id"])
    n, T, K = len(subjects), len(levels), X.shape[1]
    if T < 2:
        raise DataInsufficient(
            f"{_FN}: '{time}' has {T} distinct value; use sp.bayes_regress."
        )
    if n < 2:
        raise DataInsufficient(f"{_FN}: {n} subject.")
    if _matrix_rank(X) < K:
        raise MethodIncompatibility(
            f"{_FN}: the regressors {names} are collinear.",
            recovery_hint="Drop a redundant term.",
        )
    if T > 30:
        raise MethodIncompatibility(
            f"{_FN}: {T} occasions give {T * (T + 1) // 2} covariance "
            "parameters. An unstructured matrix is for a few common occasions.",
            recovery_hint="Use sp.bayes_mixed with random effects of time.",
        )
    have = np.zeros((n, T), dtype=bool)
    have[codes, tc] = True
    pair = have.astype(float).T @ have
    if np.any(pair == 0):
        s, t = np.argwhere(pair == 0)[0]
        raise DataInsufficient(
            f"{_FN}: no subject is observed at both {levels[s]!r} and "
            f"{levels[t]!r}, so the data say nothing about their covariance.",
            recovery_hint="Use a structured model such as sp.bayes_mixed.",
        )
    pos = np.full((n, T), -1)
    pos[codes, tc] = np.arange(len(y))
    patterns = []
    key = have @ (1 << np.arange(T, dtype=np.int64))
    for k in np.unique(key):
        who = np.flatnonzero(key == k)
        occ = np.flatnonzero(have[who[0]])
        at = pos[np.ix_(who, occ)]
        patterns.append((occ, who, y[at], X[at]))

    b0, B0, P0 = normal_prior(K, prior_mean, prior_var, names)
    sy2 = float(np.var(y - X @ _lstsq(X, y, rcond=None)[0]))
    if not sy2 > 1e-20 * float(np.mean(y**2)):
        raise DataInsufficient(f"{_FN}: the formula fits the outcome exactly.")
    if sigma_prior is None:
        nu0, S0 = T + 1.0, 0.02 * float(np.var(y)) * np.eye(T)
    else:
        nu0 = float(sigma_prior[0])
        sc = np.asarray(sigma_prior[1], dtype=float)
        S0 = sc * np.eye(T) if sc.ndim == 0 else sc
        if (
            S0.shape != (T, T)
            or not nu0 > T - 1
            or not np.allclose(S0, S0.T)
            or np.linalg.eigvalsh(S0)[0] <= 0
        ):
            raise MethodIncompatibility(
                f"{_FN}: sigma_prior must be (df, scale) with df > {T - 1} and "
                f"scale a positive number or a positive definite {T} x {T} matrix."
            )
    sampler = _MVN(patterns, n, T, (P0 @ b0, P0), (nu0, S0), sy2 * np.eye(T))
    pieces, _ = run_sampler(
        ctl,
        sampler,
        {"y": y, "X": X, "id": codes, "t": tc, "prior": [b0, B0, nu0, S0]},
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )
    il = sampler.il
    all_names = names + [f"Sigma[{levels[s]},{levels[t]}]" for s, t in zip(*il)]
    res = assemble(
        BayesMVNResult,
        ctl,
        pieces,
        all_names,
        level=level,
        burnin=burnin,
        info={
            "subjects": n,
            "occasions": levels,
            "complete_subjects": int(have.all(axis=1).sum()),
            "missing_occasions": int((~have).sum()),
        },
        model="mvn",
        formula=formula,
        n_obs=len(y),
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "coefficients": "normal, as given by prior_mean and prior_var",
            "Sigma": f"InvWishart(df {nu0:g}, scale diag "
            f"{np.diag(S0).round(4).tolist()})",
        },
    )
    if is_default(prior_var, 1000.0):
        t = res.table.loc[names]
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            b0,
            np.sqrt(np.diag(B0)),
        )
    res._parts = {
        "K": K,
        "T": T,
        "n": n,
        "il": il,
        "X": X,
        "info": info_d,
        "names": names,
        "patterns": patterns,
        "index": data.index[used],
    }
    S = res._sigmas()
    sd = np.sqrt(np.einsum("dii->di", S))
    C = S / (sd[:, :, None] * sd[:, None, :])
    res.covariance = pd.DataFrame(S.mean(axis=0), index=levels, columns=levels)
    res.correlation = pd.DataFrame(C.mean(axis=0), index=levels, columns=levels)
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_mvn", "BayesMVNResult"]
