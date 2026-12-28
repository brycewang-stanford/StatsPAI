"""Bayesian unobserved-components models: ``sp.bayes_ucm``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, spawn_rngs
from ..mcmc._ts_common import (
    BayesTimeSeriesResult,
    band,
    check_level,
    choice,
    read_series,
    run_marginal,
)
from ..output._lineage import records_provenance
from ._bayes_ucm_core import (
    TRENDS,
    TrendVolatility,
    UcmModel,
    VariancePrior,
    state_names,
)

FN = "sp.bayes_ucm"


def _normal_pair(value: Any, size: int, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Means and variances, one per element, from ``(mean, variance)``."""
    try:
        mean, var = value
        m = np.broadcast_to(np.asarray(mean, dtype=float), (size,)).copy()
        v = np.broadcast_to(np.asarray(var, dtype=float), (size,)).copy()
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{FN}: {name} must be (mean, variance), each one number or {size}; "
            f"got {value!r}.",
            recovery_hint=f"For instance {name}=(0.0, 10.0).",
        ) from exc
    if not np.isfinite(m).all() or not np.isfinite(v).all() or (v <= 0).any():
        raise MethodIncompatibility(
            f"{FN}: {name} needs finite means and positive variances.",
            recovery_hint=f"For instance {name}=(0.0, 10.0).",
        )
    return m, v


def _component_table(
    paths: Dict[str, np.ndarray], level: float, index: Any
) -> pd.DataFrame:
    """``<component>``, ``<component>_lower`` and ``<component>_upper``."""
    cols = {}
    for nm, arr in paths.items():
        tab = band(arr, level, index)
        cols[nm] = tab["mean"]
        cols[f"{nm}_lower"], cols[f"{nm}_upper"] = tab["lower"], tab["upper"]
    return pd.DataFrame(cols, index=index)


@records_provenance(FN, record_defaults=("seed",))
def bayes_ucm(
    y: Union[str, np.ndarray, pd.Series],
    data: Optional[pd.DataFrame] = None,
    *,
    trend: str = "rwalk",
    cycle: Optional[str] = None,
    irregular: Optional[bool] = None,
    volatility: str = "constant",
    variance_prior: Optional[Dict[str, Any]] = None,
    phi_prior: Any = None,
    drift_prior: Optional[Tuple[float, float]] = None,
    initial_prior: Any = None,
    cycle_initial: str = "stationary",
    volatility_prior: Optional[Dict[str, Any]] = None,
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
    """Bayesian unobserved-components model: trend, cycle and irregular.

    ``y_t = tau_t + c_t + e_t``. With constant variances the components are
    integrated out by the Kalman filter, the variances and the
    autoregressive coefficients are drawn from their exact marginal
    posterior by Metropolis, and the components afterwards by the simulation
    smoother. ``volatility='sv'`` is the local level model in which the
    variances of both shocks follow random walks in logs (UC-SV).

    Parameters
    ----------
    y : str or 1-d array
        The series in time order, or its column in ``data``.
    data : DataFrame, optional
        Needed when ``y`` is a column name.
    trend : {'rwalk', 'rwdrift', 'smooth', 'lltrend'}, default 'rwalk'
        ``'rwalk'``: ``tau_t = tau_{t-1} + eta_t``; ``'rwdrift'``: with a
        constant drift; ``'smooth'``: ``tau_t = 2 tau_{t-1} - tau_{t-2} +
        eta_t``, the trend of the Hodrick-Prescott filter; ``'lltrend'``:
        random walk with a random-walk slope.
    cycle : {None, 'ar1', 'ar2'}, optional
        A stationary autoregressive cycle.
    irregular : bool, optional
        White noise around the components. Default: only without a cycle.
    volatility : {'constant', 'sv'}, default 'constant'
        ``'sv'`` needs ``trend='rwalk'`` and no cycle.
    variance_prior : dict, optional
        Priors of the variances by component: ``'irregular'``, ``'trend'``,
        ``'slope'``, ``'cycle'``. Each is ``('invgamma', shape, scale)``,
        ``('uniform', low, high)`` on the variance, or ``('halfnormal', s)``
        on the standard deviation. Default half-normal with twice the
        standard deviation of the first differences.
    phi_prior : (mean, variance), optional
        Normal prior of the cycle coefficients, truncated to the stationary
        region. Default mean 0 (``(1.3, -0.5)`` for an AR(2)) and variance 1.
    drift_prior : (mean, variance), optional
        Default 0 and 100 times the variance of the first differences.
    initial_prior : (mean, variance), optional
        Normal prior of the trend before the sample; for ``'smooth'`` of
        ``(tau_0, tau_{-1})`` and for ``'lltrend'`` of ``(tau_0, slope_0)``,
        where pairs of values are accepted. Default: the first value of the
        series and 100 times the sample variance (a slope: 0 and 100 times
        the variance of the first differences).
    cycle_initial : {'stationary', 'zero'}, default 'stationary'
        Distribution of the cycle before the sample.
    volatility_prior : dict, optional
        For ``volatility='sv'``: ``initial_mean`` (irregular, trend),
        ``initial_var`` of the log variances before the sample and
        ``scale_var``, the variance ``V`` in ``omega ~ N(0, V)`` for the
        standard deviation of their innovations. Default log of half the
        variance of the first differences, 10 and 0.04.
    horizon : int, default 0
        Forecast this many periods (``.forecasts``).
    draws, burnin, thin, chains, seed, level, inits
        As in :func:`statspai.bayes_regress`. ``inits`` only with constant
        variances.
    continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesTimeSeriesResult
        ``params`` has ``sigma_irregular``, ``sigma_trend``,
        ``sigma_slope``, ``sigma_cycle``, ``phi[j]`` and ``drift``, or
        ``omega_irregular`` and ``omega_trend`` with stochastic volatility.
        ``states`` has the components by date with their bands, and then
        also the two standard deviations. ``log_marginal_likelihood()``
        compares specifications with constant variances and an AR prior
        of the same form.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> level = np.cumsum(0.3 * rng.normal(size=150))
    >>> y = level + rng.normal(size=150)
    >>> fit = sp.bayes_ucm(y, draws=1000, burnin=500, seed=1)
    >>> bool(np.corrcoef(fit.states["trend"], level)[0, 1] > 0.8)
    True

    References
    ----------
    [@stock2007why], [@grant2017bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    trend = choice(trend, TRENDS, "trend", FN)
    volatility = choice(volatility, ("constant", "sv"), "volatility", FN)
    cycle_initial = choice(
        cycle_initial, ("stationary", "zero"), "cycle_initial", FN
    )  # fmt: skip
    if cycle is not None:
        cycle = choice(cycle, ("ar1", "ar2"), "cycle", FN)
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 0:
        raise MethodIncompatibility(
            f"{FN}: horizon must be a non-negative integer; got {horizon!r}.",
            recovery_hint="horizon=8 forecasts eight periods.",
        )
    vals, index, name = read_series(y, data, FN, 10)
    dv = float(np.var(np.diff(vals), ddof=1))
    if irregular is None:
        irregular = cycle is None
    if volatility == "sv":
        return _fit_sv(
            vals, index, name, dv,
            trend=trend, cycle=cycle, irregular=irregular,
            given={
                "variance_prior": variance_prior, "phi_prior": phi_prior,
                "drift_prior": drift_prior, "inits": inits,
            },
            initial_prior=initial_prior, volatility_prior=volatility_prior,
            horizon=int(horizon), draws=draws, burnin=burnin, thin=thin,
            chains=chains, seed=seed, level=level, continue_from=continue_from,
            verbose=verbose, keep_burnin=keep_burnin,
        )  # fmt: skip
    if volatility_prior is not None:
        raise MethodIncompatibility(
            f"{FN}: volatility_prior needs volatility='sv'.",
            recovery_hint="Set the constant variances with variance_prior=.",
        )
    unused = {
        "phi_prior": cycle is None and phi_prior is not None,
        "cycle_initial": cycle is None and cycle_initial != "stationary",
        "drift_prior": trend != "rwdrift" and drift_prior is not None,
    }
    wrong = [k for k, v in unused.items() if v]
    if wrong:
        raise MethodIncompatibility(
            f"{FN}: {wrong} do not apply to trend={trend!r}, cycle={cycle!r}.",
            recovery_hint="phi_prior and cycle_initial need cycle='ar1' or 'ar2', "
            "drift_prior needs trend='rwdrift'.",
        )
    sd = float(np.sqrt(dv))
    parts = (["irregular"] if irregular else []) + ["trend"]
    parts += (["slope"] if trend == "lltrend" else []) + (["cycle"] if cycle else [])
    given = dict(variance_prior or {})
    unknown = [k for k in given if k not in parts]
    if unknown:
        raise MethodIncompatibility(
            f"{FN}: variance_prior names {unknown}, which are not in the model.",
            recovery_hint=f"The components are {parts}.",
        )
    priors = {
        p: VariancePrior(given.get(p, ("halfnormal", 2.0 * sd)), FN, p) for p in parts
    }
    na = {None: 0, "ar1": 1, "ar2": 2}[cycle]
    if phi_prior is None:
        phi_prior = ((1.3, -0.5) if na == 2 else 0.0, 1.0)
    php = _normal_pair(phi_prior, na, "phi_prior")
    drp = _normal_pair(
        (0.0, 100.0 * dv) if drift_prior is None else drift_prior, 1, "drift_prior"
    )
    kt = 1 if trend in ("rwalk", "rwdrift") else 2
    if initial_prior is None:
        wide = 100.0 * float(np.var(vals, ddof=1))
        initial_prior = (
            ((vals[0], 0.0), (wide, 100.0 * dv))
            if trend == "lltrend"
            else (vals[0], wide)
        )
    ini = _normal_pair(initial_prior, kt, "initial_prior")
    ctl = ChainRun(
        "bayes_ucm",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    mdl = UcmModel(
        vals,
        trend,
        cycle,
        bool(irregular),
        priors,
        php,
        (float(drp[0][0]), float(drp[1][0])),
        ini,
        cycle_initial,
    )
    pieces, rate = run_marginal(
        ctl,
        mdl,
        {
            "y": vals,
            "spec": [trend, str(cycle), bool(irregular), cycle_initial],
            "prior": [{k: str(v) for k, v in priors.items()}, php, drp, ini],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
        support_text="the sigma positive and inside their priors and the cycle "
        "stationary",
    )
    stated = {f"sigma_{k}": str(v) for k, v in priors.items()}
    if na:
        stated["phi"] = f"N({php[0].tolist()}, {php[1].tolist()}), stationary"
    if trend == "rwdrift":
        stated["drift"] = f"N({drp[0][0]:g}, {drp[1][0]:g})"
    stated["initial trend"] = f"N({ini[0].tolist()}, {ini[1].tolist()})"
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        pieces,
        mdl.names,
        level=level,
        burnin=burnin,
        info={
            "trend": trend,
            "cycle": cycle,
            "irregular": bool(irregular),
            "volatility": "constant",
            "series": name,
        },
        stacklevel=4,
        model="ucm",
        formula=_formula(name, trend, cycle, bool(irregular)),
        n_obs=vals.size,
        sampler="Metropolis on the marginal posterior, simulation smoother",
        acceptance_rate=rate,
        prior=stated,
        _model=mdl,
    )
    arr = res.draws.to_numpy()
    take = np.linspace(0, len(arr) - 1, min(len(arr), 4000)).astype(int)
    rng = np.random.default_rng(None if seed is None else [int(seed), 1])
    got = [mdl.draw_states(rng, arr[i], int(horizon)) for i in take]
    states = np.stack([g[0] for g in got])
    paths = {nm: states[:, :, at] for nm, at in state_names(mdl)}
    res.states = _component_table(paths, level, index)
    if horizon:
        res.forecasts = _forecast_table(np.stack([g[1] for g in got]), level)
    return res


def _formula(name: str, trend: str, cycle: Optional[str], irregular: bool) -> str:
    parts = [trend, *([f"{cycle} cycle"] if cycle else [])]
    return f"{name} ~ " + " + ".join(parts + (["irregular"] if irregular else []))


def _forecast_table(ahead: np.ndarray, level: float) -> pd.DataFrame:
    tab = band(ahead, level, pd.RangeIndex(1, ahead.shape[1] + 1, name="step"))
    tab.insert(1, "sd", ahead.std(axis=0, ddof=1))
    return tab


def _fit_sv(
    vals: np.ndarray,
    index: Any,
    name: str,
    dv: float,
    *,
    trend: str,
    cycle: Optional[str],
    irregular: bool,
    given: Dict[str, Any],
    initial_prior: Any,
    volatility_prior: Optional[Dict[str, Any]],
    horizon: int,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    continue_from: Any,
    verbose: bool,
    keep_burnin: bool,
) -> BayesTimeSeriesResult:
    """The UC-SV model."""
    if trend != "rwalk" or cycle is not None or not irregular:
        raise MethodIncompatibility(
            f"{FN}: volatility='sv' is the local level model: trend='rwalk', an "
            "irregular and no cycle.",
            recovery_hint="Drop cycle= and set trend='rwalk'.",
        )
    wrong = [k for k, v in given.items() if v is not None]
    if wrong:
        raise MethodIncompatibility(
            f"{FN}: {wrong} do not apply to volatility='sv'.",
            recovery_hint="Use volatility_prior= and initial_prior=.",
        )
    hyper: Dict[str, Any] = {
        "initial_mean": float(np.log(0.5 * dv)),
        "initial_var": 10.0,
        "scale_var": 0.04,
    }
    unknown = [k for k in (volatility_prior or {}) if k not in hyper]
    hyper.update(volatility_prior or {})
    ok = not unknown and all(
        np.ndim(hyper[k]) == 0 and float(hyper[k]) > 0
        for k in ("initial_var", "scale_var")
    )
    if not ok:
        raise MethodIncompatibility(
            f"{FN}: volatility_prior={volatility_prior!r} is not valid.",
            recovery_hint="Its entries are initial_mean (one value or one for the "
            "irregular and one for the trend), initial_var and scale_var > 0.",
        )
    lm, _ = _normal_pair((hyper["initial_mean"], 1.0), 2, "initial_mean")
    if initial_prior is None:
        initial_prior = (vals[0], 100.0 * float(np.var(vals, ddof=1)))
    ini = _normal_pair(initial_prior, 1, "initial_prior")
    lv, V = float(hyper["initial_var"]), float(hyper["scale_var"])
    ctl = ChainRun(
        "bayes_ucm",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    ctl.setup(
        {"y": vals, "spec": ["sv"], "prior": [lm, lv, V, ini]},
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    T = vals.size
    smp = TrendVolatility(vals, (float(ini[0][0]), float(ini[1][0])), lm, lv, V)
    names = ["omega_irregular", "omega_trend"]
    pieces: List[np.ndarray] = []
    kept_paths: Dict[str, List[np.ndarray]] = {
        k: [] for k in ("trend", "sd_irregular", "sd_trend")
    }
    ahead = []
    every = max(1, draws * ctl.chains // 4000)
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        if ctl.starts[c] is not None:
            h, w = (np.array(v, dtype=float) for v in ctl.starts[c])
        else:
            h, w = np.full((T, 2), np.log(0.5 * dv)), np.full(2, np.sqrt(V))
            if ctl.chains > 1:
                h += rng.standard_normal(2)
                w = w * np.exp(0.5 * rng.standard_normal(2))
        out = np.empty((draws, 2))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, 2))
        k = 0
        for it in range(ctl.n_iter):
            tau = smp.sweep(rng, h, w)
            if it < len(burn):
                burn[it] = w
            if it < ctl.burnin or (it - ctl.burnin) % ctl.thin:
                continue
            out[k] = w
            if k % every == 0:
                kept_paths["trend"].append(tau)
                kept_paths["sd_irregular"].append(np.exp(0.5 * h[:, 0]))
                kept_paths["sd_trend"].append(np.exp(0.5 * h[:, 1]))
                if horizon:
                    ahead.append((tau[-1], h[-1].copy(), w.copy()))
            k += 1
        pieces.append(out)
        ctl.end(c, (h.copy(), w.copy()), burn=burn)
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info={
            "trend": "rwalk",
            "cycle": None,
            "irregular": True,
            "volatility": "sv",
            "series": name,
        },
        stacklevel=5,
        model="ucm",
        formula=f"{name} ~ rwalk + irregular, stochastic volatility",
        n_obs=T,
        sampler="Gibbs with exact draws of the log variances in blocks",
        acceptance_rate=None,
        prior={
            "omega": f"+-omega ~ N(0, {V:g}) each",
            "log variances at 0": f"N({lm.tolist()}, {lv:g})",
            "initial trend": f"N({ini[0][0]:g}, {ini[1][0]:g})",
        },
        _model=None,
    )
    res.states = _component_table(
        {k: np.stack(v) for k, v in kept_paths.items()}, level, index
    )
    if horizon:
        rng = np.random.default_rng(None if seed is None else [int(seed), 1])
        m = len(ahead)
        tau_h = np.array([a[0] for a in ahead])
        hh, ww = np.array([a[1] for a in ahead]), np.array([a[2] for a in ahead])
        fut = np.empty((m, horizon))
        for s in range(horizon):
            hh = hh + ww * rng.standard_normal((m, 2))
            tau_h = tau_h + np.exp(0.5 * hh[:, 1]) * rng.standard_normal(m)
            fut[:, s] = tau_h + np.exp(0.5 * hh[:, 0]) * rng.standard_normal(m)
        res.forecasts = _forecast_table(fut, level)
    return res


__all__ = ["bayes_ucm"]
