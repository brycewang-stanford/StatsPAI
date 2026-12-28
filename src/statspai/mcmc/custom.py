"""
MCMC for a user-written log posterior: ``sp.bayes_custom``.

The Bayesian counterpart of :func:`statspai.mle` and of Stata ``bayesmh`` with
``llf()`` / ``llevaluator()``: the user writes the log posterior (log
likelihood plus log prior, up to a constant) of a parameter vector, or of named
parameters with bounds and priors, and gets the draws with the summaries,
diagnostics and plots of every other sampler of :mod:`statspai.mcmc`.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._chains import ChainRun, as_array
from ._core import (
    check_mcmc_args,
    find_mode,
    random_walk_metropolis,
    refuse_idle,
    spawn_rngs,
)
from ._engines import griddy_chain, hamiltonian_chain
from ._results import posterior_table
from ._userpost import UserPosterior, check_data, data_parts, laplace
from .regress import BayesRegressResult

__all__ = ["bayes_custom"]

#: iterations per block of the burn-in's proposal-scale adaptation
_ADAPT_BLOCK = 100

_SAMPLERS = {
    "rwm": "random-walk Metropolis",
    "nuts": "No-U-Turn sampler",
    "hmc": "Hamiltonian Monte Carlo",
    "griddy": "griddy Gibbs (Metropolis corrected)",
}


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
    priors: Optional[Mapping[str, Any]] = None,
    bounds: Optional[Mapping[str, Any]] = None,
    sampler: str = "rwm",
    grad: Optional[Callable[..., Any]] = None,
    grid: Optional[Mapping[str, Any]] = None,
    grid_points: int = 33,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
) -> BayesRegressResult:
    """Sample a user-written log posterior by MCMC.

    The analogue of Stata ``bayesmh`` with ``llf()`` or ``llevaluator()``
    and of the samplers of MATLAB-style textbook code (``mcmcrun``):
    ``logpost`` returns the log posterior density (log likelihood plus log
    prior, up to an additive constant) of the parameters. With ``priors=``
    it is the log likelihood, and the stated priors are added to it; with
    ``bounds=`` or a vector-valued entry in ``init=`` the parameters reach
    ``logpost`` as a dict by name, as the parameter blocks of a Stan
    program do.

    ``sampler`` chooses the algorithm. For ``'rwm'`` the proposal is a
    multivariate normal random walk whose covariance is the inverse negative
    Hessian at the posterior mode (``proposal_cov`` overrides it), scaled by
    ``2.38 / sqrt(k)`` and, by default, adapted during the burn-in towards an
    acceptance rate of 0.44 (one parameter) or 0.234 (several). The kept draws
    use the proposal the burn-in ended with, so they are a Markov chain with
    the posterior as stationary distribution.

    Parameters
    ----------
    logpost : callable
        ``logpost(theta, data)`` (or ``logpost(theta)`` when ``data`` is
        None) returning the log posterior as a float. Return ``-np.inf``
        outside the support; a NaN counts as ``-np.inf``. ``theta`` is the
        array of parameters; it is a dict ``{name: value or array}`` when
        ``init=`` has a vector-valued entry or ``priors=`` or ``bounds=``
        is given.
    init : sequence of float or dict
        Starting values, which must have a finite log posterior. A dict
        ``{"name": value}`` also names the parameters; a value may be an
        array, ``{"b": np.zeros(3), "sigma": 1.0}``, whose elements are
        reported as ``b[1]``, ``b[2]``, ``b[3]``. With several
        chains, chains after the first start at a normal perturbation of
        ``init`` with the proposal's covariance.
    data : pd.DataFrame, optional
        Passed to ``logpost`` as its second argument.
    param_names : sequence of str, optional
        Parameter names when ``init`` is a sequence; default ``theta1``,
        ``theta2``, ... With a dict ``init``, a dict of labels for the
        elements of vector parameters, ``{"b": ["x1", "x2"]}``.
    proposal_cov : float, array or matrix, optional
        Covariance of the random-walk step before scaling: a number
        (times the identity), a vector of variances or a matrix. Default:
        the Laplace covariance at the posterior mode, found from ``init``.
        On the log (logit) scale for parameters with one bound (two).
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
    priors : dict, optional
        Priors by parameter name, as text: ``{"b": "normal(0, sd=10)",
        "sigma": "half_cauchy(0, 2.5)"}``; the prior of a vector applies to
        each element. Families: normal, t, cauchy, laplace, uniform, gamma,
        invgamma, exponential, beta, lognormal, half_normal, half_cauchy,
        half_t, flat, jeffreys; or a frozen scipy distribution. ``logpost``
        is then the log likelihood. When every parameter has a proper prior
        the marginal likelihood is available from the result.
    bounds : dict, optional
        ``{"sigma": (0, None)}``: the range of a parameter. It is sampled on
        the log or logit scale and the Jacobian is added, so ``logpost`` and
        ``priors`` refer to the natural scale. The support of a prior sets
        the bounds by itself.
    sampler : {'rwm', 'nuts', 'hmc', 'griddy'}, default 'rwm'
        ``'rwm'``: random-walk Metropolis. ``'nuts'``: the No-U-Turn
        sampler of Hoffman and Gelman (2014) with the step size and the
        covariance adapted in the burn-in; the choice for more than a few
        correlated parameters. ``'hmc'``: Hamiltonian Monte Carlo with
        trajectories of random length (mean ``pi / 2`` posterior standard
        deviations). ``'griddy'``: the griddy Gibbs sampler of Ritter and
        Tanner (1992), one parameter at a time from its conditional on a
        grid, with a Metropolis correction of the interpolation.
    grad : callable, optional
        Gradient of ``logpost`` for ``'nuts'`` and ``'hmc'``, called like
        ``logpost``; returns an array, or a dict by name. Bounds and priors
        are handled here. Without it central differences are used, ``2 k``
        evaluations of ``logpost`` per step; the draws are still those of
        the posterior, since the acceptance step uses the exact density.
    grid : dict, optional
        ``{"name": (lower, upper)}``: range of the grid of ``'griddy'``.
        Default: seven standard deviations around the mean, from the
        burn-in.
    grid_points : int, default 33
        Number of grid points of ``'griddy'``.
    target_accept : float, default 0.8
        Acceptance rate the step size of ``'nuts'`` and ``'hmc'`` is
        adapted to.
    max_treedepth : int, default 10
        ``'nuts'`` stops a trajectory after ``2 ** max_treedepth - 1`` steps.

    Returns
    -------
    BayesRegressResult
        ``model='custom'``; ``params`` are the posterior means and
        ``std_errors`` the posterior standard deviations;
        ``model_info['mode']`` holds the posterior mode when it was
        computed and ``model_info['proposal_scale']`` the final scale.

    Notes
    -----
    Without ``bounds=`` and ``priors=`` the parameters are unrestricted:
    write a positive scale as ``exp(log_s)`` and include the Jacobian of any
    transformation in the prior you state. ``predict`` is not available: the
    sampler does not know a design. ``log_marginal_likelihood`` needs a
    proper prior on every parameter in ``priors=``; otherwise the sampler
    cannot know whether the density is normalised. ``n_obs`` is the number of
    rows of ``data`` (0 without it).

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

    The same model with named parameters, priors and the No-U-Turn sampler:

    >>> def loglik(p, d):
    ...     z = (d["y"].to_numpy() - p["mu"]) / p["sigma"]
    ...     return float(-z.size * np.log(p["sigma"]) - 0.5 * z @ z)
    >>> fit = sp.bayes_custom(
    ...     loglik, {"mu": 0.0, "sigma": 1.0}, data=df, sampler="nuts",
    ...     priors={"mu": "normal(0, sd=10)", "sigma": "half_cauchy(0, 2.5)"},
    ...     draws=500, burnin=300, seed=1)
    >>> bool(fit.draws["sigma"].min() > 0)
    True

    References
    ----------
    hoffman2014nuts, ritter1992facilitating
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
    check_data("bayes_custom", data)
    sampler = _check_sampler(sampler, "bayes_custom")
    if not isinstance(adapt, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"sp.bayes_custom: adapt must be True or False; got {adapt!r}."
        )
    walk, leaps = sampler == "rwm", sampler in ("nuts", "hmc")
    refuse_idle(
        "bayes_custom",
        {
            "tune": (tune is not None and not walk, "sampler='rwm'"),
            "adapt": (not adapt and not walk, "sampler='rwm'"),
            "grid_points": (
                grid_points != 33 and sampler != "griddy",
                "sampler='griddy'",
            ),
            "target_accept": (
                target_accept != 0.8 and not leaps,
                "sampler='nuts' or 'hmc'",
            ),
            "max_treedepth": (
                max_treedepth != 10 and sampler != "nuts",
                "sampler='nuts'",
            ),
        },
    )
    named = (
        priors is not None
        or bounds is not None
        or sampler != "rwm"
        or (isinstance(init, Mapping) and any(np.ndim(v) > 0 for v in init.values()))
    )
    if named:
        post = UserPosterior(
            "bayes_custom",
            logpost,
            init,
            data,
            priors=priors,
            bounds=bounds,
            grad=grad,
            param_names=param_names,
        )
        res: BayesRegressResult = _sample_named(
            ctl,
            post,
            sampler,
            proposal_cov=proposal_cov,
            tune=tune,
            adapt=bool(adapt),
            draws=draws,
            burnin=burnin,
            thin=thin,
            chains=chains,
            seed=seed,
            level=level,
            grid=grid,
            grid_points=grid_points,
            target_accept=target_accept,
            max_treedepth=max_treedepth,
        )
        _warn_mixing(res, sampler)
        return res
    if grad is not None or grid is not None:
        raise MethodIncompatibility(
            "sp.bayes_custom: grad= is for sampler='nuts' or 'hmc' and grid= for "
            "sampler='griddy'.",
            recovery_hint="Pass sampler= as well.",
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
            "data": data_parts(data),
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
    _warn_mixing(res, "rwm")
    return res


def _check_sampler(sampler: Any, fn: str) -> str:
    out = str(sampler).lower()
    if out not in _SAMPLERS:
        raise MethodIncompatibility(
            f"sp.{fn}: sampler must be one of {list(_SAMPLERS)}; got {sampler!r}.",
            recovery_hint="'rwm' is the default; 'nuts' for many parameters.",
        )
    return out


def _warn_mixing(res: BayesRegressResult, sampler: str) -> None:
    """Warn when the chain is too short or a sampler reports trouble."""
    diag, info = res.diagnostics_info, res.model_info
    msgs = []
    acc_rate = res.acceptance_rate or 0.0
    if sampler == "rwm" and (acc_rate < 0.05 or acc_rate > 0.9):
        msgs.append(f"acceptance rate {acc_rate:.2f}")
    if diag["min_ess"] < 100:
        msgs.append(f"smallest effective sample size {diag['min_ess']:.0f}")
    rhat = diag.get("max_split_rhat", float("nan"))
    if np.isfinite(rhat) and rhat > 1.05:
        msgs.append(f"split potential scale reduction factor {rhat:.3f}")
    advice = "Increase draws / burnin, or pass proposal_cov= / tune=."
    if sampler in ("nuts", "hmc"):
        advice = "Increase draws / burnin, raise target_accept, or reparameterise."
        if info.get("divergences", 0) > 0:
            msgs.append(
                f"{info['divergences']} divergent trajectories: the sampler misses a "
                "region of high curvature"
            )
        if info.get("max_treedepth_hits", 0) > 0.05 * res.n_draws:
            msgs.append(f"{info['max_treedepth_hits']} trajectories hit max_treedepth")
    if sampler == "griddy":
        advice = "Increase draws, widen grid= or raise grid_points."
        cut = info.get("grid_truncates") or []
        if cut:
            msgs.append(f"the grid cuts off posterior mass of {cut}")
    if msgs:
        text = (
            "The chain may not have converged or mixes slowly ("
            + "; ".join(msgs)
            + "). "
            + advice
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=3)


def _grid_range(
    post: UserPosterior, grid: Optional[Mapping[str, Any]], sampler: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The user's grid ranges on the unconstrained scale."""
    lo, hi = np.full(post.k, np.nan), np.full(post.k, np.nan)
    if grid is None:
        return lo, hi, np.zeros(post.k, dtype=bool)
    if sampler != "griddy":
        raise MethodIncompatibility(
            "sp.bayes_custom: grid= is for sampler='griddy'.",
            recovery_hint="Pass sampler='griddy' as well.",
        )
    slots = {nm: sl for nm, sl, _ in post.slots} or {
        nm: slice(j, j + 1) for j, nm in enumerate(post.names)
    }
    for nm, pair in grid.items():
        if nm not in slots:
            raise MethodIncompatibility(
                f"sp.bayes_custom: grid names the unknown parameter {nm!r}; choose "
                f"from {list(slots)}."
            )
        sl = slots[nm]
        a, b = (float(v) for v in pair)
        edges = np.tile(post.theta0, (2, 1))
        edges[0, sl], edges[1, sl] = a, b
        inside = np.all((edges >= post.lower) & (edges <= post.upper))
        if not (a < b and inside and np.isfinite([a, b]).all()):
            raise MethodIncompatibility(
                f"sp.bayes_custom: grid[{nm!r}] must be a finite range inside the "
                f"bounds of the parameter; got {pair!r}."
            )
        with np.errstate(divide="ignore"):
            u = np.clip(post.to_u(edges), -40.0 - np.abs(post.u0), None)
        lo[sl], hi[sl] = u[0, sl], np.clip(u[1, sl], None, 40.0 + np.abs(post.u0[sl]))
    return lo, hi, np.isfinite(lo)


def _sample_named(
    ctl: ChainRun,
    post: UserPosterior,
    sampler: str,
    *,
    proposal_cov: Any,
    tune: Optional[float],
    adapt: bool,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    grid: Optional[Mapping[str, Any]],
    grid_points: int,
    target_accept: float,
    max_treedepth: int,
    cls: Any = BayesRegressResult,
    key: Any = None,
) -> Any:
    """``bayes_custom`` on the unconstrained scale of a UserPosterior."""
    if not 0.0 < target_accept < 1.0:
        raise MethodIncompatibility(
            f"sp.bayes_custom: target_accept must be in (0, 1); got {target_accept}."
        )
    if not isinstance(grid_points, (int, np.integer)) or grid_points < 5:
        raise MethodIncompatibility(
            f"sp.bayes_custom: grid_points must be an integer >= 5; got "
            f"{grid_points!r}."
        )
    k, lp = post.k, post.log_kernel
    if not np.isfinite(lp(post.u0)):
        raise MethodIncompatibility(
            f"sp.bayes_custom: the log posterior at init= is {lp(post.u0)}; start the "
            "chain inside the support.",
            recovery_hint="Pass starting values with a finite log posterior.",
        )
    info: Dict[str, Any] = {
        "logpost": getattr(post.logpost, "__name__", "logpost"),
        "sampler": sampler,
    }
    cov: Optional[np.ndarray] = None
    g_lo, g_hi, fixed = _grid_range(post, grid, sampler)
    if proposal_cov is not None:
        cov = _proposal(proposal_cov, k)
    elif sampler == "rwm" or (sampler == "griddy" and not fixed.all()):
        mode, cov = laplace(post, "bayes_custom")
        info["mode"] = pd.Series(post.from_u(mode), index=post.names)
        if sampler == "griddy":
            sd = np.sqrt(np.diag(cov))
            g_lo = np.where(fixed, g_lo, mode - 7.0 * sd)
            g_hi = np.where(fixed, g_hi, mode + 7.0 * sd)
    elif sampler == "griddy":
        pass
    if sampler == "griddy" and proposal_cov is not None:
        sd = np.sqrt(np.diag(_proposal(proposal_cov, k)))
        g_lo = np.where(fixed, g_lo, post.u0 - 7.0 * sd)
        g_hi = np.where(fixed, g_hi, post.u0 + 7.0 * sd)
    scale0 = 2.38 / np.sqrt(k) if tune is None else float(tune)
    if not scale0 > 0:
        raise MethodIncompatibility("sp.bayes_custom: tune must be positive.")
    ctl.setup(
        {
            "logpost": post.logpost if key is None else key,
            "data": data_parts(post.data),
            "names": post.names,
            "cov": np.zeros(0) if cov is None else cov,
            "settings": [
                sampler,
                str(post.describe()),
                str(post.lower.tolist()),
                str(post.upper.tolist()),
                str((scale0, adapt, grid_points, target_accept, max_treedepth)),
                str(grid),
            ],
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=sampler != "rwm",
    )
    n_keep = ctl.draws * ctl.thin
    spread = None if cov is None else linalg.cholesky(cov, lower=True)
    pieces, accepts, stats = [], [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng, state = ctl.rngs[c], ctl.starts[c]
        start = post.u0.copy()
        if state is None and c > 0:
            for _ in range(100):
                z = rng.standard_normal(k)
                cand = post.u0 + (z if spread is None else spread @ z)
                if np.isfinite(lp(cand)):
                    start = cand
                    break
        if sampler in ("nuts", "hmc"):
            out, last, st = hamiltonian_chain(
                sampler,
                lp,
                post.grad,
                rng,
                start,
                ctl.burnin,
                n_keep,
                target=target_accept,
                max_depth=int(max_treedepth),
                metric=cov,
                state=state,
            )
        elif sampler == "griddy":
            out, last, st = griddy_chain(
                lp,
                rng,
                start,
                ctl.burnin,
                n_keep,
                g_lo,
                g_hi,
                fixed,
                int(grid_points),
                state=state,
            )
        else:
            assert cov is not None
            out, last, st = _rwm_chain(
                lp, rng, start, ctl.burnin, n_keep, cov, scale0, adapt, state
            )
        theta = post.from_u(out)
        pieces.append(theta[ctl.burnin :][:: ctl.thin])
        accepts.append(st.pop("mean_accept"))
        stats.append(st)
        ctl.end(
            c,
            last,
            start=post.from_u(start if state is None else as_array(state[0])),
            burn=theta[: ctl.burnin] if ctl.burnin else None,
            accept=accepts[-1],
        )
    prev = ctl.prev
    d_df = pd.DataFrame(
        ctl.stack(
            pieces,
            None if prev is None else prev.draws.to_numpy(),
            None if prev is None else prev.chain,
        ),
        columns=post.names,
    )
    chain_idx = ctl.chain_index()
    table, diag = posterior_table(d_df, chain_idx, ctl.chains, level)
    for key in stats[0]:
        vals = [s[key] for s in stats]
        info[key] = (
            int(sum(vals)) if key in ("divergences", "max_treedepth_hits") else vals
        )
    if "edge_share" in info:
        share = np.mean(info.pop("edge_share"), axis=0)
        info["grid_truncates"] = [n for n, s in zip(post.names, share) if s > 0.01]
        for key in ("grid_lower", "grid_upper"):
            info[key] = [post.from_u(v) for v in info[key]]
    res = cls(
        model="custom",
        formula="user-written log posterior",
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=0 if post.data is None else int(len(post.data)),
        n_draws=len(d_df),
        burnin=burnin,
        thin=ctl.thin,
        chains=ctl.chains,
        sampler=_SAMPLERS[sampler],
        acceptance_rate=ctl.rate(
            float(np.mean(accepts)), None if prev is None else prev.acceptance_rate
        ),
        prior=post.describe(),
        level=level,
        model_info=info,
        diagnostics_info=diag,
        _model=post,
    )
    ctl.attach(res, post.names, info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    return res


def _rwm_chain(
    lp: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    start: np.ndarray,
    burnin: int,
    n_iter: int,
    cov: np.ndarray,
    scale: float,
    adapt: bool,
    state: Any,
) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    """Random-walk Metropolis with the scale adapted in the burn-in."""
    cur = start
    if state is not None:
        cur, scale, burnin = as_array(state[0]), float(state[1]), 0
    target = 0.44 if cur.size == 1 else 0.234
    rows, done = [], 0
    while done < burnin:
        m = min(_ADAPT_BLOCK, burnin - done)
        block, acc = random_walk_metropolis(rng, lp, cur, scale**2 * cov, m)
        rows.append(block)
        cur = block[-1].copy()
        done += m
        if adapt:
            scale *= float(np.exp(np.clip(acc - target, -0.5, 0.5)))
    out, acc = random_walk_metropolis(rng, lp, cur, scale**2 * cov, n_iter)
    rows.append(out)
    return (
        np.vstack(rows),
        (out[-1].copy(), float(scale)),
        {"mean_accept": float(acc), "proposal_scale": float(scale)},
    )
