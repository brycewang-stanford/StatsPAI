"""
Multivariate and multinomial probit by Gibbs sampling.

Both models are a system of linear equations in latent normal variables
of which only signs (multivariate probit) or the largest element
(multinomial probit) are observed. The sampler draws the latent variables
from truncated normals and then treats them as the outcomes of a
seemingly unrelated regression.

The scale of the latent variables is not identified. The sampler runs on
the unrestricted error covariance, which keeps every step conjugate, and
the result reports the identified quantities: coefficients divided by the
latent standard deviation, and correlations or the covariance relative to
its first element. The prior is therefore stated for the unrestricted
parameters and only implied for the reported ones.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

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
    rtruncnorm,
    spawn_rngs,
)
from ._results import posterior_table
from .regress import BayesRegressResult, _ordered_codes


def _draw_latent(
    rng: np.random.Generator,
    w: np.ndarray,
    mu: np.ndarray,
    Si: np.ndarray,
    y: np.ndarray,
    kind: str,
) -> np.ndarray:
    """One Gibbs pass over the columns of the latent matrix ``w``."""
    m = w.shape[1]
    for j in range(m):
        others = [q for q in range(m) if q != j]
        sd = 1.0 / np.sqrt(Si[j, j])
        mean = mu[:, j] - (w[:, others] - mu[:, others]) @ Si[j, others] / Si[j, j]
        if kind == "mv":
            lower = np.where(y[:, j] > 0, 0.0, -np.inf)
            upper = np.where(y[:, j] > 0, np.inf, 0.0)
        else:
            best_other = (
                w[:, others].max(axis=1) if others else np.full(len(w), -np.inf)
            )
            chosen = y == j + 1
            base = y == 0
            lower = np.where(chosen, np.maximum(best_other, 0.0), -np.inf)
            # another alternative was chosen: stay below its utility
            upper = np.where(chosen, np.inf, np.where(base, 0.0, best_other))
        w[:, j] = rtruncnorm(rng, mean, sd, lower, upper)
    return w


def _sweep(
    rng: np.random.Generator,
    w: np.ndarray,
    beta: np.ndarray,
    Sigma: np.ndarray,
    y: np.ndarray,
    Xl: List[np.ndarray],
    XX: List[List[np.ndarray]],
    off: np.ndarray,
    prior: Tuple[np.ndarray, np.ndarray, float, np.ndarray],
    kind: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latent variables, then coefficients, then the error covariance."""
    A, A_b0, nu0, V0 = prior
    m = len(Xl)
    n = w.shape[0]
    Si = linalg.inv(Sigma)
    mu = np.column_stack([Xl[j] @ beta[off[j] : off[j + 1]] for j in range(m)])
    w = _draw_latent(rng, w, mu, Si, y, kind)
    P = A.copy()
    rhs = A_b0.copy()
    for a in range(m):
        for b in range(m):
            P[off[a] : off[a + 1], off[b] : off[b + 1]] += Si[a, b] * XX[a][b]
            rhs[off[a] : off[a + 1]] += Si[a, b] * (Xl[a].T @ w[:, b])
    beta, _ = rmvnorm_prec(rng, rhs, 0.5 * (P + P.T))
    E = w - np.column_stack([Xl[j] @ beta[off[j] : off[j + 1]] for j in range(m)])
    Sigma = rinvwishart(rng, nu0 + n, V0 + E.T @ E)
    return w, beta, Sigma


def _sigma_prior(
    sigma_prior: Optional[Tuple[float, Any]], m: int
) -> Tuple[float, np.ndarray]:
    if sigma_prior is None:
        return float(m + 3), np.eye(m) * float(m + 3)
    nu0 = float(sigma_prior[0])
    sc = np.asarray(sigma_prior[1], dtype=float)
    V0 = np.eye(m) * float(sc) if sc.ndim == 0 else 0.5 * (sc + sc.T)
    if V0.shape != (m, m) or nu0 <= m - 1:
        raise MethodIncompatibility(
            f"sigma_prior must be (df, scale) with df > {m - 1} and scale a "
            f"positive number or an {m} x {m} matrix."
        )
    return nu0, V0


def _run(
    kind: str,
    y: np.ndarray,
    Xl: List[np.ndarray],
    names: List[str],
    labels: List[str],
    prior_mean: Any,
    prior_var: Any,
    sigma_prior: Optional[Tuple[float, Any]],
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    formula: str,
    info: Dict[str, Any],
    ctl: ChainRun,
) -> BayesRegressResult:
    m = len(Xl)
    n = Xl[0].shape[0]
    ks = [X.shape[1] for X in Xl]
    K = int(sum(ks))
    off = np.concatenate([[0], np.cumsum(ks)])
    b0, B0, A = normal_prior(K, prior_mean, prior_var, names)
    default_prior = is_default(prior_mean, 0.0) and is_default(prior_var, 100.0)
    nu0, V0 = _sigma_prior(sigma_prior, m)
    prior = (A, A @ b0, nu0, V0)
    XX = [[Xl[a].T @ Xl[b] for b in range(m)] for a in range(m)]
    pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
    if kind == "mv":
        aux = [f"corr({labels[a]},{labels[b]})" for a, b in pairs]
    else:
        aux = [f"var({labels[a]})" for a in range(1, m)] + [
            f"cov({labels[a]},{labels[b]})" for a, b in pairs
        ]

    def report(beta: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
        # the identified quantities: the latent scale is normalised away
        if kind == "mv":
            sd = np.sqrt(np.diag(Sigma))
            return np.concatenate(
                [
                    beta / np.repeat(sd, ks),
                    [Sigma[a, b] / (sd[a] * sd[b]) for a, b in pairs],
                ]
            )
        s11 = Sigma[0, 0]
        return np.concatenate(
            [
                beta / np.sqrt(s11),
                np.diag(Sigma)[1:] / s11,
                [Sigma[a, b] / s11 for a, b in pairs],
            ]
        )

    def to_state(row: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # a point of the identified parameters on the latent scale with a
        # unit (first) variance
        Sigma = np.eye(m)
        if kind == "mv":
            for (a, b), val in zip(pairs, row[K:]):
                Sigma[a, b] = Sigma[b, a] = val
        else:
            Sigma[np.arange(1, m), np.arange(1, m)] = row[K : K + m - 1]
            for (a, b), val in zip(pairs, row[K + m - 1 :]):
                Sigma[a, b] = Sigma[b, a] = val
        return np.array(row[:K], dtype=float), Sigma

    def positive_definite(row: np.ndarray) -> bool:
        return bool(np.linalg.eigvalsh(to_state(row)[1]).min() > 0)

    ctl.setup(
        {
            "kind": kind,
            "y": y,
            "X": Xl,
            "names": names,
            "b0": b0,
            "B0": B0,
            "nu0": nu0,
            "V0": V0,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=names + aux,
        support=positive_definite,
        support_text="the covariance terms must give a positive definite matrix",
        to_state=to_state,
    )
    chains, thin, run_burnin, n_iter = ctl.chains, ctl.thin, ctl.burnin, ctl.n_iter
    pieces = []
    # moments of the coefficients on the scale the prior is written on
    raw_sum, raw_sq = np.zeros(K), np.zeros(K)
    for ch in range(chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.continuing:
            w, beta, Sigma, ch_sum, ch_sq = (
                np.array(a, dtype=float) for a in ctl.prev_state(ch)
            )
            raw_sum += ch_sum
            raw_sq += ch_sq
        else:
            if kind == "mv":
                w = np.where(y > 0, 0.5, -0.5).astype(float)
            else:
                w = np.full((n, m), -1.0)
                hit = y > 0
                w[np.where(hit)[0], y[hit] - 1] = 1.0
            beta = np.zeros(K)
            Sigma = np.eye(m)
            if ctl.starts[ch] is not None:
                beta, Sigma = ctl.starts[ch]
            elif chains > 1:
                beta = 0.3 * rng.standard_normal(K)
            ch_sum, ch_sq = np.zeros(K), np.zeros(K)
        first = report(beta, Sigma)
        out = np.empty((draws, K + len(aux)))
        burn = np.empty((run_burnin if ctl.keep_burnin else 0, K + len(aux)))
        kept = 0
        for it in range(n_iter):
            w, beta, Sigma = _sweep(rng, w, beta, Sigma, y, Xl, XX, off, prior, kind)
            if it >= run_burnin and (it - run_burnin) % thin == 0:
                raw_sum += beta
                raw_sq += beta * beta
                ch_sum += beta
                ch_sq += beta * beta
                out[kept] = report(beta, Sigma)
                kept += 1
            elif it < len(burn):
                burn[it] = report(beta, Sigma)
        pieces.append(out)
        ctl.end(
            ch,
            (w.copy(), beta.copy(), Sigma.copy(), ch_sum, ch_sq),
            start=first,
            burn=burn,
        )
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
    table, diag = posterior_table(d_df, chain_idx, chains, level)
    res = BayesRegressResult(
        model="mvprobit" if kind == "mv" else "mnprobit",
        formula=formula,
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
        sampler="Gibbs with data augmentation, unrestricted covariance",
        acceptance_rate=None,
        prior={
            "coefficients": "normal, on the unrestricted latent scale",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
            "Sigma": f"InvWishart({nu0:g}, scale)",
            "sigma_scale": V0,
        },
        level=level,
        model_info=info,
        diagnostics_info=diag,
        _model=None,
    )
    ctl.attach(res, names + aux, info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    if diag["min_ess"] < 100:
        text = (
            "The chain mixes slowly: effective sample size "
            f"{diag['min_ess']:.0f} for '{table['ess'].idxmin()}'. Increase "
            "draws; latent-variable samplers of probit systems are slow."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=3)
    if default_prior:
        # the prior is on the unnormalised coefficients, so those are the
        # draws to hold against it (the reported ones are divided by the
        # latent standard deviation)
        kept_n = len(d_df)
        raw_mean = raw_sum / kept_n
        raw_sd = np.sqrt(np.clip(raw_sq / kept_n - raw_mean**2, 0.0, None))
        note_default_prior(
            diag["warnings"],
            names,
            raw_mean,
            raw_sd,
            b0,
            np.sqrt(np.diag(B0)),
            stacklevel=4,
        )
    return res


@records_provenance("sp.bayes_mvprobit", record_defaults=("seed",))
def bayes_mvprobit(
    formulas: Sequence[str],
    data: pd.DataFrame,
    prior_mean: Any = 0.0,
    prior_var: Any = 100.0,
    sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesRegressResult:
    """Bayesian multivariate probit.

    Several binary outcomes, one probit equation each, with errors that
    are correlated across equations. The correlations say whether the
    outcomes move together beyond what the regressors explain.

    Parameters
    ----------
    formulas : list of str
        One formula per binary outcome, ``["y1 ~ x", "y2 ~ x + z"]``.
        Outcomes must be coded 0 and 1.
    data : DataFrame
        Rows with a missing value in any equation are dropped from all
        equations before fitting (listwise deletion), with an
        ``AssumptionWarning`` that counts them; ``n_obs`` on the result is the
        number of rows used.
    prior_mean, prior_var : float or array, default 0 and 100
        Normal prior of the stacked coefficients on the unrestricted
        latent scale.
    sigma_prior : (df, scale), optional
        Inverse-Wishart prior of the unrestricted error covariance.
        Default ``(M + 3, (M + 3) I)``, centred on unit variances and no
        correlation.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits : dict, list of dicts or array, optional
        Starting values on the reported (identified) scale: every
        coefficient and every corr(<a>,<b>), for all chains or one set
        per chain. The chain starts on the latent scale with unit
        variances there; the latent utilities start at the default.
        ``result.inits`` records the starting state of each chain.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier ``bayes_mvprobit`` fit of the
        same data, prior and settings by ``draws`` more draws each,
        from where each chain stopped and with its own generator, with
        no new burn-in. The sampler draws its random numbers iteration
        by iteration, so a fit of ``m`` draws continued by ``m'``
        equals one fit of ``m + m'`` draws with the same seed, draw for
        draw.
    verbose : bool, default False
        Print a line to standard output when each chain starts and
        ends. Warnings are not affected.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` (shown
        by ``plot(kind='trace')``); they are never used in the
        summaries.

    Returns
    -------
    BayesRegressResult
        ``model='mvprobit'``. Parameters ``<outcome>:<term>`` are probit
        coefficients (error variance one) and ``corr(a,b)`` the error
        correlations.

    Notes
    -----
    The sampler does not restrict the error covariance to a correlation
    matrix. Coefficients and covariance are drawn on an arbitrary scale
    and each draw is normalised afterwards, which is the approach of
    Rossi, Allenby and McCulloch. The prior on the reported quantities is
    the one implied by the stated prior.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x = rng.normal(size=n)
    >>> e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)
    >>> df = pd.DataFrame({"x": x, "y1": (0.5 * x + e[:, 0] > 0) * 1,
    ...                    "y2": (-0.5 * x + e[:, 1] > 0) * 1})
    >>> fit = sp.bayes_mvprobit(["y1 ~ x", "y2 ~ x"], df, draws=500, burnin=200, seed=1)
    >>> list(fit.params.index)
    ['y1:Intercept', 'y1:x', 'y2:Intercept', 'y2:x', 'corr(y1,y2)']

    References
    ----------
    rossi2005bayesian, albert1993bayesian
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_mvprobit",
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
            "binary outcome use sp.bayes_regress(model='probit')."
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
            "sp.bayes_mvprobit: Each equation needs a different outcome."
        )
    Y = np.column_stack([y.loc[idx].to_numpy() for y in ys])
    if not np.isin(Y, (0.0, 1.0)).all():
        raise MethodIncompatibility("Every outcome must be coded 0 and 1.")
    for j, yn in enumerate(ynames):
        if Y[:, j].min() == Y[:, j].max():
            raise DataInsufficient(f"Outcome {yn} does not vary.")
    Xl = [np.asarray(X.loc[idx], dtype=float) for X in Xs]
    n = Y.shape[0]
    K = sum(X.shape[1] for X in Xl)
    if n <= K:
        raise DataInsufficient(f"{n} complete observations for {K} coefficients.")
    for yn, X in zip(ynames, Xl):
        if _matrix_rank(X) < X.shape[1]:
            raise MethodIncompatibility(f"The regressors of {yn} are collinear.")
    names = [f"{yn}:{c}" for yn, X in zip(ynames, Xs) for c in X.columns]
    return _run(
        "mv",
        Y,
        Xl,
        names,
        ynames,
        prior_mean,
        prior_var,
        sigma_prior,
        draws,
        burnin,
        thin,
        chains,
        seed,
        level,
        " ; ".join(formulas),
        {"equations": list(formulas), "outcomes": ynames},
        ctl,
    )


@records_provenance("sp.bayes_mnprobit", record_defaults=("seed",))
def bayes_mnprobit(
    formula: str,
    data: pd.DataFrame,
    prior_mean: Any = 0.0,
    prior_var: Any = 100.0,
    sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
    chid: Optional[str] = None,
    alt: Optional[str] = None,
    case_vars: Optional[Sequence[str]] = None,
    base: Any = None,
    constants: bool = True,
) -> BayesRegressResult:
    """Bayesian multinomial probit.

    An unordered outcome with three or more categories. Each category has
    a latent utility that is linear in the regressors with normal errors,
    correlated across categories, and the category with the largest
    utility is observed. Unlike the multinomial logit the model does not
    impose independence of irrelevant alternatives.

    Parameters
    ----------
    formula : str
        ``"choice ~ x1 + x2"``. Without ``chid=`` / ``alt=`` the data
        have one row per decision maker, the regressors describe him and
        every non-base category gets its own coefficients. With them the
        data are in long form, ``choice`` is 1 on the chosen row, and the
        right-hand side lists attributes that vary over the alternatives
        (price), one coefficient each.
    data : DataFrame
        Rows with a missing value in the outcome or a regressor are dropped
        before fitting (listwise deletion), with an ``AssumptionWarning`` that
        counts them; ``n_obs`` on the result is the number of rows used.
    prior_mean, prior_var : float or array, default 0 and 100
        Normal prior of the stacked coefficients on the unrestricted
        latent scale.
    sigma_prior : (df, scale), optional
        Inverse-Wishart prior of the covariance of the utility
        differences. Default ``(J + 2, (J + 2) I)`` for ``J`` categories.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits : dict, list of dicts or array, optional
        Starting values on the reported (identified) scale: every
        coefficient, var(<level>) and cov(<a>,<b>), for all chains or
        one set per chain. The chain starts on the latent scale with
        the first variance one; the latent utilities start at the
        default. ``result.inits`` records the starting state of each
        chain.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier ``bayes_mnprobit`` fit of the
        same data, prior and settings by ``draws`` more draws each,
        from where each chain stopped and with its own generator, with
        no new burn-in. The sampler draws its random numbers iteration
        by iteration, so a fit of ``m`` draws continued by ``m'``
        equals one fit of ``m + m'`` draws with the same seed, draw for
        draw.
    verbose : bool, default False
        Print a line to standard output when each chain starts and
        ends. Warnings are not affected.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` (shown
        by ``plot(kind='trace')``); they are never used in the
        summaries.
    chid, alt : str, optional
        Long form (R ``bayesm::rmnpGibbs``, Stata ``cmmprobit``): the case
        identifier and the column naming the alternatives. Every case must
        list every alternative once.
    case_vars : list of str, optional
        Long form: variables that are constant within a case, one
        coefficient per alternative but the base.
    base : optional
        Long form: base alternative; the first in sorted order by default.
    constants : bool, default True
        Long form: a constant for every alternative but the base.

    Returns
    -------
    BayesRegressResult
        ``model='mnprobit'``. The first level of the outcome is the base.
        Parameters ``<level>:<term>`` are coefficients of the utility of
        that level relative to the base, in units of the standard
        deviation of the first utility difference. ``var(level)`` and
        ``cov(a,b)`` are the covariance of the utility differences
        relative to its first element. In long form the attributes'
        coefficients carry their own names, the result is a
        :class:`BayesChoiceResult` and ``predict()`` gives the choice
        probabilities (GHK simulation, 200 points per posterior draw).

    Notes
    -----
    Utilities are identified up to location and scale. Location is fixed
    by differencing against the base and scale by dividing each draw by
    the standard deviation of the first difference, the approach of
    McCulloch and Rossi (1994). The error covariance is weakly identified
    in most data: expect wide posteriors for it and a slow chain.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x = rng.normal(size=n)
    >>> u = np.column_stack([np.zeros(n), 0.8 * x, -0.5 * x]) + rng.normal(size=(n, 3))
    >>> df = pd.DataFrame({"x": x, "choice": np.array(["a", "b", "c"])[u.argmax(1)]})
    >>> fit = sp.bayes_mnprobit("choice ~ x", df, draws=500, burnin=200, seed=1)
    >>> list(fit.params.index)[:4]
    ['b:Intercept', 'b:x', 'c:Intercept', 'c:x']

    Attributes of the alternatives, data in long form:

    >>> d = pd.DataFrame({"case": np.repeat(np.arange(n), 3),
    ...                   "alt": np.tile(["a", "b", "c"], n),
    ...                   "price": rng.normal(size=3 * n)})
    >>> v = -d["price"] + rng.normal(size=3 * n)
    >>> d["pick"] = (v == v.groupby(d["case"]).transform("max")).astype(int)
    >>> fit = sp.bayes_mnprobit("pick ~ price", d, chid="case", alt="alt",
    ...                         draws=500, burnin=200, seed=1)
    >>> list(fit.params.index)[:3]
    ['price', 'b:Intercept', 'c:Intercept']

    References
    ----------
    mcculloch1994exact, rossi2005bayesian
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_mnprobit",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not isinstance(formula, str) or "~" not in formula:
        raise MethodIncompatibility(
            f"formula must look like 'choice ~ x1 + x2'; got {formula!r}."
        )
    if chid is not None or alt is not None:
        from ._mnp_long import fit_long

        return fit_long(
            data,
            formula,
            chid,
            alt,
            case_vars,
            base,
            constants,
            prior_mean,
            prior_var,
            sigma_prior,
            draws,
            burnin,
            thin,
            chains,
            seed,
            level,
            ctl,
        )
    if case_vars or base is not None or constants is not True:
        raise MethodIncompatibility(
            "sp.bayes_mnprobit: case_vars=, base= and constants= are for data "
            "in long form; pass chid= and alt= as well."
        )
    lhs = formula.split("~", 1)[0].strip()
    if lhs not in data.columns:
        raise MethodIncompatibility(
            f"The left-hand side must be a column of data; {lhs!r} is not."
        )
    work = data.loc[data[lhs].notna()].copy()
    codes, levels = _ordered_codes(work[lhs])
    work[lhs] = codes
    y_df, X_df = create_design_matrices(formula, work)
    y = np.asarray(y_df, dtype=float).reshape(-1).astype(int)
    X = np.asarray(X_df, dtype=float)
    J = len(levels)
    if J < 3:
        raise MethodIncompatibility(
            f"The outcome has {J} categories; a multinomial probit needs at "
            "least three. Use sp.bayes_regress(model='probit')."
        )
    if (np.bincount(y, minlength=J) == 0).any():
        raise DataInsufficient("An outcome category has no complete observations.")
    n, k = X.shape
    if n <= k * (J - 1):
        raise DataInsufficient(f"{n} observations for {k * (J - 1)} coefficients.")
    if _matrix_rank(X) < k:
        raise MethodIncompatibility("sp.bayes_mnprobit: The regressors are collinear.")
    labels = [str(v) for v in levels[1:]]
    names = [f"{lv}:{c}" for lv in labels for c in X_df.columns]
    return _run(
        "mn",
        y,
        [X] * (J - 1),
        names,
        labels,
        prior_mean,
        prior_var,
        sigma_prior,
        draws,
        burnin,
        thin,
        chains,
        seed,
        level,
        formula,
        {"levels": [str(v) for v in levels], "base_level": str(levels[0])},
        ctl,
    )
