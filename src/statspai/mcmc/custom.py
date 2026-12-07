"""
Random-walk Metropolis for a user-written log posterior: ``sp.bayes_custom``.

The Bayesian counterpart of :func:`statspai.mle` and of Stata ``bayesmh``
with ``llf()`` / ``llevaluator()``: the user writes the log posterior
(log likelihood plus log prior, up to a constant) of an unrestricted
parameter vector, and gets the draws with the summaries, diagnostics and
plots of every other sampler of :mod:`statspai.mcmc`.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._chains import ChainRun, as_array
from ._core import check_mcmc_args, find_mode, random_walk_metropolis, spawn_rngs
from ._results import posterior_table
from .regress import BayesRegressResult

__all__ = ["bayes_custom"]

#: iterations per block of the burn-in's proposal-scale adaptation
_ADAPT_BLOCK = 100


def _start_values(
    init: Any, param_names: Optional[Sequence[str]]
) -> Tuple[np.ndarray, List[str]]:
    if isinstance(init, Mapping):
        if param_names is not None:
            raise MethodIncompatibility(
                "sp.bayes_custom: init= is a dict, which already names the "
                "parameters; drop param_names=.",
                recovery_hint="Pass init={'b0': 0.0, ...} or init=[...] with "
                "param_names=[...], not both.",
            )
        names = [str(k) for k in init.keys()]
        theta = np.asarray([float(v) for v in init.values()], dtype=float)
    else:
        theta = np.atleast_1d(np.asarray(init, dtype=float)).ravel()
        names = (
            [f"theta{j + 1}" for j in range(theta.size)]
            if param_names is None
            else [str(n) for n in param_names]
        )
    if theta.size == 0:
        raise MethodIncompatibility(
            "sp.bayes_custom: init= is empty; there is no parameter to sample."
        )
    if len(names) != theta.size:
        raise MethodIncompatibility(
            f"sp.bayes_custom: param_names has {len(names)} name(s) but init= "
            f"has {theta.size} value(s).",
            recovery_hint="Give one name per starting value.",
        )
    if len(set(names)) != len(names):
        raise MethodIncompatibility("sp.bayes_custom: parameter names must be unique.")
    if not np.all(np.isfinite(theta)):
        raise MethodIncompatibility(
            "sp.bayes_custom: init= contains a non-finite value."
        )
    return theta, names


def _proposal(proposal_cov: Any, k: int) -> np.ndarray:
    cov: np.ndarray = np.asarray(proposal_cov, dtype=float)
    if cov.ndim == 0:
        cov = np.eye(k) * float(cov)
    elif cov.ndim == 1 and cov.shape == (k,):
        cov = np.diag(cov)
    elif cov.shape != (k, k):
        raise MethodIncompatibility(
            f"sp.bayes_custom: proposal_cov must be a number, {k} variances "
            f"or a {k} x {k} matrix."
        )
    cov = 0.5 * (cov + cov.T)
    try:
        linalg.cholesky(cov, lower=True)
    except linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "sp.bayes_custom: proposal_cov must be positive definite."
        ) from exc
    return cov


def bayes_custom(
    logpost: Callable[..., float],
    init: Any,
    data: Optional[pd.DataFrame] = None,
    *,
    param_names: Optional[Sequence[str]] = None,
    proposal_cov: Any = None,
    tune: Optional[float] = None,
    adapt: bool = True,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesRegressResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesRegressResult:
    """Sample a user-written log posterior by random-walk Metropolis.

    The analogue of Stata ``bayesmh`` with ``llf()`` or ``llevaluator()``
    and of the samplers of MATLAB-style textbook code (``mcmcrun``):
    ``logpost`` returns the log posterior density (log likelihood plus log
    prior, up to an additive constant) of an unrestricted parameter
    vector. The proposal is a multivariate normal random walk whose
    covariance is the inverse negative Hessian at the posterior mode
    (``proposal_cov`` overrides it), scaled by ``2.38 / sqrt(k)`` and, by
    default, adapted during the burn-in towards an acceptance rate of 0.44
    (one parameter) or 0.234 (several). The kept draws use the proposal
    the burn-in ended with, so they are a Markov chain with the posterior
    as stationary distribution.

    Parameters
    ----------
    logpost : callable
        ``logpost(theta, data)`` (or ``logpost(theta)`` when ``data`` is
        None) returning the log posterior as a float. Return ``-np.inf``
        outside the support; a NaN counts as ``-np.inf``.
    init : sequence of float or dict
        Starting values, which must have a finite log posterior. A dict
        ``{"name": value}`` also names the parameters. With several
        chains, chains after the first start at a normal perturbation of
        ``init`` with the proposal's covariance.
    data : pd.DataFrame, optional
        Passed to ``logpost`` as its second argument.
    param_names : sequence of str, optional
        Parameter names when ``init`` is a sequence; default ``theta1``,
        ``theta2``, ...
    proposal_cov : float, array or matrix, optional
        Covariance of the random-walk step before scaling: a number
        (times the identity), a vector of variances or a matrix. Default:
        the Laplace covariance at the posterior mode, found from ``init``.
    tune : float, optional
        Scale of the proposal; default ``2.38 / sqrt(k)``.
    adapt : bool, default True
        Adapt the scale during the burn-in, every 100 iterations.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier ``bayes_custom`` fit with the same
        ``logpost`` (the same function object), data and settings by
        ``draws`` more draws each, from where each chain stopped. The
        proposals of a run are drawn in one block, so the continued draws
        are reproducible but differ from those of one longer run.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesRegressResult
        ``model='custom'``; ``params`` are the posterior means and
        ``std_errors`` the posterior standard deviations;
        ``model_info['mode']`` holds the posterior mode when it was
        computed and ``model_info['proposal_scale']`` the final scale.

    Notes
    -----
    Parameters are unrestricted: write a positive scale as
    ``exp(log_s)`` and include the Jacobian of any transformation in the
    prior you state. ``predict`` and the marginal likelihood are not
    available: the sampler does not know a design or whether the prior in
    ``logpost`` is normalised. ``n_obs`` is the number of rows of ``data``
    (0 without it).

    Examples
    --------
    The posterior of a normal mean and log standard deviation under a
    flat prior:

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"y": rng.normal(2.0, 1.5, size=200)})
    >>> def lp(theta, d):
    ...     mu, log_s = theta
    ...     y = d["y"].to_numpy()
    ...     ss = np.sum((y - mu) ** 2)
    ...     return float(-y.size * log_s - 0.5 * ss / np.exp(2 * log_s))
    >>> fit = sp.bayes_custom(lp, {"mu": 0.0, "log_s": 0.0}, data=df,
    ...                       draws=2000, burnin=500, seed=1)
    >>> list(fit.params.index)
    ['mu', 'log_s']
    >>> bool(abs(fit.params["mu"] - df["y"].mean()) < 0.05)
    True
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_custom",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not callable(logpost):
        raise MethodIncompatibility(
            "sp.bayes_custom: logpost must be a callable returning the log "
            "posterior density.",
            recovery_hint="Pass logpost=lambda theta, data: ...",
        )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if data is not None and not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.bayes_custom: data must be a pandas DataFrame or None; got "
            f"{type(data).__name__}."
        )
    if not isinstance(adapt, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"sp.bayes_custom: adapt must be True or False; got {adapt!r}."
        )
    theta0, names = _start_values(init, param_names)
    k = theta0.size

    def lp(theta: np.ndarray) -> float:
        val = logpost(theta) if data is None else logpost(theta, data)
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "sp.bayes_custom: logpost must return one number (the log "
                f"posterior); got {type(val).__name__}."
            ) from exc
        return out if out == out else -np.inf

    lp0 = lp(theta0)
    if not np.isfinite(lp0):
        raise MethodIncompatibility(
            f"sp.bayes_custom: the log posterior at init= is {lp0}; start "
            "the chain inside the support.",
            recovery_hint="Pass starting values with a finite log posterior.",
        )
    info: Dict[str, Any] = {"logpost": getattr(logpost, "__name__", "logpost")}
    if proposal_cov is None:

        def neg(t: np.ndarray) -> float:
            v = lp(t)
            return -v if np.isfinite(v) else np.inf

        try:
            mode, cov = find_mode(neg, theta0, what="log posterior")
        except MethodIncompatibility as exc:
            raise MethodIncompatibility(
                "sp.bayes_custom: the Laplace covariance at the posterior "
                f"mode is not available ({exc}). Pass proposal_cov= (for "
                "example a diagonal of plausible posterior variances).",
                recovery_hint="sp.bayes_custom(..., proposal_cov=[0.1, 0.1])",
            ) from exc
        info["mode"] = pd.Series(mode, index=names)
    else:
        cov = _proposal(proposal_cov, k)
    scale0 = 2.38 / np.sqrt(k) if tune is None else float(tune)
    if not scale0 > 0:
        raise MethodIncompatibility("sp.bayes_custom: tune must be positive.")
    target = 0.44 if k == 1 else 0.234

    ctl.setup(
        {
            "logpost": logpost,
            # column by column: ``_chains._feed`` cannot take a DataFrame
            "data": (
                None
                if data is None
                else {
                    "columns": [str(c) for c in data.columns],
                    "values": [data[c].to_numpy() for c in data.columns],
                }
            ),
            "names": names,
            "cov": cov,
            "tune": scale0,
            "adapt": bool(adapt),
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=False,
    )
    chains, thin, run_burnin = ctl.chains, ctl.thin, ctl.burnin
    n_keep_iter = ctl.draws * thin
    chol = linalg.cholesky(cov, lower=True)
    pieces, accepts, scales = [], [], []
    for c in range(chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        state = ctl.starts[c]
        if state is not None:  # a continued chain
            cur, scale = as_array(state[0]), float(state[1])
        else:
            cur, scale = theta0.copy(), scale0
            if c > 0:
                for _ in range(100):
                    cand = theta0 + chol @ rng.standard_normal(k)
                    if np.isfinite(lp(cand)):
                        cur = cand
                        break
        start = cur.copy()
        burn_rows = []
        done = 0
        while done < run_burnin:
            m = min(_ADAPT_BLOCK, run_burnin - done)
            block, acc = random_walk_metropolis(rng, lp, cur, scale**2 * cov, m)
            burn_rows.append(block)
            cur = block[-1].copy()
            done += m
            if adapt:
                scale *= float(np.exp(np.clip(acc - target, -0.5, 0.5)))
        out, acc = random_walk_metropolis(rng, lp, cur, scale**2 * cov, n_keep_iter)
        pieces.append(out[::thin])
        accepts.append(acc)
        scales.append(scale)
        ctl.end(
            c,
            (out[-1].copy(), float(scale)),
            start=start,
            burn=np.vstack(burn_rows) if burn_rows else None,
            accept=acc,
        )
    prev = ctl.prev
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
    info["proposal_scale"] = [float(s) for s in scales]
    res = BayesRegressResult(
        model="custom",
        formula="user-written log posterior",
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=0 if data is None else int(len(data)),
        n_draws=len(d_df),
        burnin=burnin,
        thin=thin,
        chains=chains,
        sampler="random-walk Metropolis"
        + (", scale adapted in the burn-in" if adapt else ""),
        acceptance_rate=ctl.rate(
            float(np.mean(accepts)), None if prev is None else prev.acceptance_rate
        ),
        prior={"posterior": "user-written log density (prior included)"},
        level=level,
        model_info=info,
        diagnostics_info=diag,
        _model=None,
    )
    ctl.attach(res, names, info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    acc_rate = res.acceptance_rate or 0.0
    msgs = []
    if acc_rate < 0.05 or acc_rate > 0.9:
        msgs.append(f"acceptance rate {acc_rate:.2f}")
    if diag["min_ess"] < 100:
        msgs.append(f"smallest effective sample size {diag['min_ess']:.0f}")
    rhat = diag.get("max_split_rhat", float("nan"))
    if np.isfinite(rhat) and rhat > 1.05:
        msgs.append(f"split potential scale reduction factor {rhat:.3f}")
    if msgs:
        text = (
            "The chain may not have converged or mixes slowly ("
            + "; ".join(msgs)
            + "). Increase draws / burnin, or pass proposal_cov= / tune=."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    return res
