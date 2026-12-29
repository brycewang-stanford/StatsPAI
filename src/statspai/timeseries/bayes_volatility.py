"""Bayesian ARCH and GARCH: ``sp.bayes_garch``.

The likelihood of a GARCH model is a recursion in a handful of parameters,
so the posterior is sampled directly: by a Metropolis mixture fitted to the
posterior, or by the griddy Gibbs sampler of Ritter and Tanner, which draws
each parameter from its full conditional tabulated on a grid.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility, StatsPAIWarning
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, spawn_rngs
from ..mcmc._engines import griddy_chain
from ..mcmc._sv_regression import _sv_design
from ..mcmc._ts_common import (
    BayesTimeSeriesResult,
    band,
    check_level,
    choice,
    read_series,
    run_marginal,
)
from ..output._lineage import records_provenance
from ._bayes_garch_model import GarchModel

FN = "sp.bayes_garch"


def _pair(value: Any, name: str) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    try:
        m, v = (float(x) for x in value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{FN}: {name} must be (mean, variance); got {value!r}.",
            recovery_hint=f"Pass {name}=(0, 10), or None for a flat prior.",
        ) from exc
    if not v > 0 or not np.isfinite([m, v]).all():
        raise MethodIncompatibility(
            f"{FN}: the variance in {name} must be positive and finite.",
            recovery_hint=f"Pass {name}=(0, 10).",
        )
    return m, v


def _griddy(
    ctl: ChainRun, mdl: GarchModel, parts: Dict[str, Any], points: int, **kw: Any
) -> Tuple[List[np.ndarray], float, Dict[str, float]]:
    """The griddy Gibbs chains on the reported scale."""
    ctl.setup(
        parts,
        make_rngs=lambda c: spawn_rngs(kw["seed"], c),
        exact=True,
        init_names=mdl.names,
        support=lambda row: bool(np.isfinite(mdl.log_posterior(row))),
        support_text="omega, alpha and beta must be positive, inside bounds= "
        "and, with stationary=True, the persistence below one",
        **kw,
    )
    mode, cov = mdl.mode()
    at = mdl.from_u(mode[None, :])[0]
    # standard deviations on the reported scale, by the delta method
    grad = np.r_[mdl.unit, at[mdl.k :]]
    if mdl.dist != "normal":
        grad[-1] -= mdl.nu_lower
    sd = np.abs(grad) * np.sqrt(np.diag(cov))
    lo = np.maximum(mdl.lo, at - 7.0 * sd)
    hi = np.minimum(mdl.hi, at + 7.0 * sd)
    fixed = np.array([nm in mdl.bounds for nm in mdl.names])
    lo[fixed], hi[fixed] = mdl.lo[fixed], mdl.hi[fixed]
    floor = np.where(np.isfinite(mdl.lo), mdl.lo, -np.inf)

    def target(th: np.ndarray) -> float:
        return mdl.log_posterior(th)

    pieces, rates, edges = [], [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        state = ctl.starts[c] if ctl.continuing else None
        cur = at.copy() if ctl.starts[c] is None else np.asarray(ctl.starts[c])
        if ctl.continuing:
            cur = np.asarray(state[0])  # type: ignore[index]
        elif ctl.chains > 1 and ctl.starts[c] is None:
            for _ in range(20):
                trial = np.clip(at + sd * rng.standard_normal(at.size), lo, hi)
                if np.isfinite(target(trial)):
                    cur = trial
                    break
        got, end, info = griddy_chain(
            target,
            rng,
            np.array(cur, dtype=float),
            ctl.burnin,
            ctl.draws * ctl.thin,
            np.maximum(lo, floor),
            hi,
            fixed,
            points,
            state,
        )
        kept = got[len(got) - ctl.draws * ctl.thin :]
        pieces.append(kept[:: ctl.thin])
        rates.append(float(info["mean_accept"]))
        # an end of the grid at the edge of the support hides nothing
        edges.append(np.where(info["grid_lower"] > mdl.lo, info["edge_share"], 0.0))
        ctl.end(
            c,
            end,
            start=np.array(cur, dtype=float),
            burn=got[: ctl.burnin] if ctl.keep_burnin else None,
        )
    share = np.mean(edges, axis=0)
    open_end = {
        nm: float(s) for nm, s, f in zip(mdl.names, share, fixed) if s > 0.01 and not f
    }
    return pieces, float(np.mean(rates)), open_end


def _forecast(
    mdl: GarchModel,
    draws: np.ndarray,
    horizon: int,
    rng: np.random.Generator,
    level: float,
) -> pd.DataFrame:
    """Posterior predictive of the next ``horizon`` values."""
    take = np.linspace(0, len(draws) - 1, min(len(draws), 4000)).astype(int)
    sims = np.empty((take.size, horizon))
    var = np.empty((take.size, horizon))
    p, q = mdl.p, mdl.q
    for i, th in enumerate(draws[take]):
        b, omega, alpha, beta, nu = mdl.split(th)
        e, h = mdl.path(th)
        past_e2 = list((e * e)[-q:]) if q else []
        past_h = list(h[-p:]) if p else []
        level_y = float(b[0]) if mdl.k else 0.0
        for s in range(horizon):
            v = omega
            v += sum(a * past_e2[-1 - j] for j, a in enumerate(alpha))
            v += sum(g * past_h[-1 - j] for j, g in enumerate(beta))
            if mdl.dist == "normal":
                z = rng.standard_normal()
            else:
                z = rng.standard_t(nu)
                if mdl.dist == "t":
                    z *= np.sqrt((nu - 2.0) / nu)
            shock = np.sqrt(v) * z
            sims[i, s], var[i, s] = level_y + shock, v
            past_e2.append(shock * shock)
            past_h.append(v)
    lo = (1.0 - level) / 2.0
    q_ = np.quantile(sims, [lo, 1.0 - lo], axis=0)
    return pd.DataFrame(
        {
            "mean": sims.mean(axis=0),
            "sd": sims.std(axis=0, ddof=1),
            "lower": q_[0],
            "upper": q_[1],
            "volatility": np.median(np.sqrt(var), axis=0),
        },
        index=pd.RangeIndex(1, horizon + 1, name="step"),
    )


@records_provenance(FN, record_defaults=("seed",))
def bayes_garch(
    y: Union[str, np.ndarray, pd.Series],
    data: Optional[pd.DataFrame] = None,
    p: int = 1,
    q: int = 1,
    covariates: Any = None,
    mean: bool = True,
    dist: str = "normal",
    arch_weights: Optional[Sequence[float]] = None,
    presample: str = "stata",
    stationary: Optional[bool] = None,
    mean_prior: Tuple[float, float] = (0.0, 1e8),
    omega_prior: Optional[Tuple[float, float]] = None,
    arch_prior: Optional[Tuple[float, float]] = None,
    nu_prior: float = 0.01,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    sampler: str = "metropolis",
    grid_points: int = 33,
    horizon: int = 0,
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
) -> BayesTimeSeriesResult:
    """Bayesian ARCH(q) and GARCH(p, q), with normal or Student t shocks.

    ``y_t = x_t' b + e_t``, ``e_t = sqrt(h_t) z_t`` and
    ``h_t = omega + sum_i alpha_i e_{t-i}^2 + sum_j beta_j h_{t-j}``. The
    posterior covers the persistence, the degrees of freedom and every date's
    volatility, so it needs no large-sample approximation near the boundary
    of the parameter space. With the flat priors used by default the
    posterior mode of the reported parameters is the maximum likelihood
    estimate of :func:`statspai.garch`.

    Parameters
    ----------
    y : array, Series or str
        The series (returns, or the dependent variable of a regression with
        GARCH errors), or a column name of ``data``.
    data : DataFrame, optional
        Missing values in the series or the covariates are refused.
    p, q : int, default 1
        Number of lagged variances (GARCH terms) and of lagged squared
        shocks (ARCH terms), as in :func:`statspai.garch`. ``p=0`` is
        ARCH(q).
    covariates : list of str, DataFrame or array, optional
        Regressors of the mean. Lags of ``y`` have to be built as columns.
    mean : bool, default True
        Include an intercept in the mean, named ``mu``.
    dist : {'normal', 't', 't_scale'}, default 'normal'
        Distribution of ``z_t``. ``'t'``: Student t scaled to unit variance,
        ``nu > 2``. ``'t_scale'``: an unscaled Student t, so ``h_t`` is a
        squared scale and any ``nu > 0`` is allowed, infinite variance
        included.
    arch_weights : sequence of float, optional
        Fixed lag weights ``w_i``: ``alpha_i = arch * w_i`` with the single
        parameter ``arch``, for instance ``(1/2, 1/3, 1/6)`` for an ARCH(3)
        with linearly declining weights. Needs ``q`` values.
    presample : {'stata', 'conditional', 'zero'}, default 'stata'
        ``'stata'`` and ``'conditional'`` start the recursion at
        ``mean(e^2)``; ``'conditional'`` leaves the first ``max(p, q)``
        observations out of the likelihood, which for an ARCH model is the
        likelihood given the first ``q`` values. ``'zero'`` sets the squared
        errors and the variances before the sample to zero, as R
        ``bayesGARCH`` does.
    stationary : bool, optional
        Restrict ``sum alpha + sum beta < 1``. Default ``True``, except with
        ``dist='t_scale'``, where that sum is not the persistence of a
        variance.
    mean_prior : (mean, variance), default (0, 1e8)
        Independent normal prior of the coefficients of the mean.
    omega_prior : (mean, variance), optional
        Normal prior truncated to positive values. Default flat.
    arch_prior : (mean, variance), optional
        Normal prior truncated to positive values of every ``alpha`` and
        ``beta`` (R ``bayesGARCH``). Default flat over the admissible region.
    nu_prior : float, default 0.01
        Rate of the exponential prior of ``nu - 2`` (of ``nu`` with
        ``'t_scale'``).
    bounds : dict, optional
        ``{parameter: (lower, upper)}``: truncate the prior of these
        parameters to an interval. With ``sampler='griddy'`` this is also
        the range of the grid.
    sampler : {'metropolis', 'griddy'}, default 'metropolis'
        ``'metropolis'``: independence and random-walk proposals fitted to
        the posterior during the burn-in. ``'griddy'``: griddy Gibbs, one
        parameter at a time from its tabulated full conditional, with a
        Metropolis step that removes the grid error; many more likelihood
        evaluations per draw.
    grid_points : int, default 33
        Points per parameter for ``sampler='griddy'``.
    horizon : int, default 0
        Number of periods to forecast (not with ``covariates``). The
        posterior predictive goes to ``result.forecasts``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits, continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`. ``inits`` needs a value for
        every parameter.

    Returns
    -------
    BayesTimeSeriesResult
        ``model='garch'`` with parameters ``mu``, the covariates,
        ``omega``, ``alpha[i]`` (or ``arch``), ``beta[j]`` and ``nu``.
        ``states`` is the posterior of ``sqrt(h_t)`` at every date.
        ``model_info['persistence']`` summarises ``sum alpha + sum beta``.
        ``log_marginal_likelihood()`` needs proper priors: give
        ``omega_prior``, and either leave ``arch_prior`` out (uniform on the
        stationary region) or set ``stationary=False`` with it.

    Notes
    -----
    A flat prior on ``omega`` is improper but the posterior is proper as
    soon as a few observations enter the likelihood. Under a flat prior the
    posterior mean of a coefficient near zero is above its mode, so it is
    larger than the maximum likelihood estimate in short series.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     y[t] = np.sqrt(0.5 + 0.4 * y[t - 1] ** 2) * rng.normal()
    >>> fit = sp.bayes_garch(y, p=0, q=1, draws=1000, burnin=400, seed=1)
    >>> list(fit.params.index)
    ['mu', 'omega', 'alpha[1]']
    >>> bool(0.2 < fit.params["alpha[1]"] < 0.7)
    True
    >>> fit.states.shape
    (400, 3)

    References
    ----------
    [@bauwens1998bayesian], [@ardia2010bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    dist = choice(dist, ("normal", "t", "t_scale"), "dist", FN)
    presample = choice(presample, ("stata", "conditional", "zero"), "presample", FN)
    sampler = choice(sampler, ("metropolis", "griddy"), "sampler", FN)
    for nm, val in (("p", p), ("q", q), ("horizon", horizon)):
        if not isinstance(val, (int, np.integer)) or val < 0:
            raise MethodIncompatibility(
                f"{FN}: {nm} must be a non-negative integer; got {val!r}.",
                recovery_hint="p=0, q=1 is ARCH(1); p=1, q=1 is GARCH(1, 1).",
            )
    if q == 0:
        raise MethodIncompatibility(
            f"{FN}: q must be at least 1; without a squared shock the lagged "
            "variance has nothing to respond to and is not identified.",
            recovery_hint="Use q=1, or sp.bayes_arima for a constant variance.",
        )
    if not isinstance(grid_points, (int, np.integer)) or grid_points < 5:
        raise MethodIncompatibility(
            f"{FN}: grid_points must be an integer of at least 5.",
            recovery_hint="33 is a usual choice.",
        )
    if not nu_prior > 0:
        raise MethodIncompatibility(
            f"{FN}: nu_prior is the rate of an exponential prior and must be "
            f"positive; got {nu_prior!r}.",
            recovery_hint="nu_prior=0.01 is vague.",
        )
    if dist == "normal" and nu_prior != 0.01:
        raise MethodIncompatibility(
            f"{FN}: nu_prior is the prior of the degrees of freedom, which "
            "dist='normal' does not have.",
            recovery_hint="Use dist='t' or drop nu_prior.",
        )
    ctl = ChainRun(
        "bayes_garch",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    vals, index, name = read_series(y, data, FN, 20)
    n = vals.size
    X, xnames = _sv_design(covariates, data, n, False, index)
    if X is None:
        X, xnames = np.empty((n, 0)), []
    if mean:
        X, xnames = np.column_stack([np.ones(n), X]), ["mu", *xnames]
        if _matrix_rank(X) < X.shape[1]:
            raise MethodIncompatibility(
                f"{FN}: the covariates are collinear with the intercept.",
                recovery_hint="Drop the constant column or pass mean=False.",
            )
    if horizon and covariates is not None:
        raise MethodIncompatibility(
            f"{FN}: horizon= needs future values of the covariates, which are "
            "not known.",
            recovery_hint="Drop horizon=, or simulate from result.draws.",
        )
    weights = None
    if arch_weights is not None:
        weights = np.asarray(arch_weights, dtype=float).ravel()
        if weights.size != q or (weights < 0).any() or not weights.sum() > 0:
            raise MethodIncompatibility(
                f"{FN}: arch_weights needs {q} non-negative values (one per ARCH "
                f"lag); got {list(np.ravel(arch_weights))}.",
                recovery_hint="For q=3 use (1/2, 1/3, 1/6).",
            )
    if stationary is None:
        stationary = dist != "t_scale"
    mp = _pair(mean_prior, "mean_prior") or (0.0, 1e8)
    op, ap = _pair(omega_prior, "omega_prior"), _pair(arch_prior, "arch_prior")
    limits: Dict[str, Tuple[float, float]] = {}
    for key, pair in dict(bounds or {}).items():
        lo, hi = float(pair[0]), float(pair[1])
        if not lo < hi:
            raise MethodIncompatibility(
                f"{FN}: bounds[{key!r}] must be (lower, upper) with lower < upper.",
                recovery_hint="For instance bounds={'omega': (0.1, 1.0)}.",
            )
        limits[str(key)] = (lo, hi)
    skip = max(p, q) if presample == "conditional" else 0
    try:
        mdl = GarchModel(
            vals,
            np.ascontiguousarray(X),
            xnames,
            int(p),
            int(q),
            dist=dist,
            skip=skip,
            stationary=bool(stationary),
            zero=presample == "zero",
            weights=weights,
            mean_prior=mp,
            omega_prior=op,
            arch_prior=ap,
            nu_prior=float(nu_prior),
            bounds=limits,
        )
    except ValueError as exc:
        raise MethodIncompatibility(
            f"{FN}: bounds names a parameter that is not in the model "
            f"({list(limits)}).",
            recovery_hint="Use the names of result.params, e.g. 'alpha[1]'.",
        ) from exc
    if n < 3 * len(mdl.names):
        read_series(vals, None, FN, 3 * len(mdl.names))
    parts: Dict[str, Any] = {
        "y": vals,
        "X": X,
        "spec": [p, q, dist, presample, str(stationary), sampler, int(grid_points)],
        "prior": [mp, op, ap, float(nu_prior), limits],
        "weights": weights,
    }
    kw = dict(thin=thin, chains=chains, draws=draws, burnin=burnin, seed=seed)
    notes: List[str] = []
    if sampler == "metropolis":
        pieces, rate = run_marginal(
            ctl,
            mdl,
            parts,
            default_burnin=2000,
            support_text="omega, alpha and beta must be positive, inside "
            "bounds= and, with stationary=True, the persistence below one",
            **kw,  # type: ignore[arg-type]
        )
        label = "Metropolis mixture fitted to the posterior"
    else:
        pieces, rate, open_end = _griddy(
            ctl, mdl, parts, int(grid_points), default_burnin=2000, **kw
        )
        label = f"griddy Gibbs on {int(grid_points)} points"
        if open_end:
            text = (
                "griddy Gibbs: the full conditional of "
                + ", ".join(open_end)
                + " is not negligible at an end of its grid; set bounds= wider."
            )
            notes.append(text)
            warnings.warn(text, StatsPAIWarning, stacklevel=2)
    stated = {
        "mean": f"N({mp[0]:g}, {mp[1]:g}) each",
        "omega": "flat on (0, inf)" if op is None else f"N({op[0]:g}, {op[1]:g})+",
        "arch": (
            "flat over the admissible region"
            if ap is None
            else f"N({ap[0]:g}, {ap[1]:g})+ each"
        ),
    }
    if dist != "normal":
        stated["nu"] = f"{mdl.nu_lower:g} + Exp({nu_prior:g})"
    if limits:
        stated["bounds"] = str(limits)
    info: Dict[str, Any] = {
        "order": (int(p), int(q)),
        "dist": dist,
        "presample": presample,
        "stationary": bool(stationary),
        "series": name,
        "n_likelihood": int(n - skip),
        "arch_weights": None if weights is None else weights.tolist(),
    }
    order = f"ARCH({q})" if p == 0 else f"GARCH({p}, {q})"
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        pieces,
        mdl.names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="garch",
        formula=f"{name} ~ {order}" + ("" if dist == "normal" else f", {dist} shocks"),
        n_obs=n,
        sampler=label,
        acceptance_rate=rate,
        prior=stated,
        _model=mdl,
    )
    res.diagnostics_info["warnings"].extend(notes)
    arr = res.draws.to_numpy()
    take = np.linspace(0, len(arr) - 1, min(len(arr), 4000)).astype(int)
    res.states = band(
        np.sqrt(np.stack([mdl.path(th)[1] for th in arr[take]])), level, index
    )
    total = np.array([a.sum() + b.sum() for _, _, a, b, _ in map(mdl.split, arr)])
    info["persistence"] = {
        "mean": float(total.mean()),
        "sd": float(total.std(ddof=1)),
        "lower": float(np.quantile(total, (1 - level) / 2)),
        "upper": float(np.quantile(total, (1 + level) / 2)),
    }
    if horizon:
        rng = np.random.default_rng(None if seed is None else [int(seed), 1])
        res.forecasts = _forecast(mdl, arr, int(horizon), rng, level)
    return res


__all__ = ["bayes_garch"]
