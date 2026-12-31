"""
Bayesian nonlinear regression: ``sp.bayes_nl``.

The model of :func:`statspai.nls`, ``y = m(x, theta) + e``, written with the
parameters in braces, under a prior for every parameter. Sampling is on the
unconstrained scale of :mod:`statspai.mcmc._userpost`, so a growth rate
with a uniform prior on (0.5, 1) stays inside it by construction.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._chains import ChainRun
from ._core import check_mcmc_args, refuse_idle
from ._priors import Prior
from ._userpost import UserPosterior
from .custom import _check_sampler, _sample_named, _warn_mixing
from .regress import BayesRegressResult

__all__ = ["bayes_nl", "BayesNLResult"]

_SCALES = ("sigma", "sigma2", "tau")


class BayesNLResult(BayesRegressResult):
    """Posterior of a nonlinear regression (:func:`bayes_nl`).

    A :class:`BayesRegressResult` whose predictions evaluate the regression
    function: ``predict``, ``posterior_epred``, ``posterior_predict`` and
    ``log_lik`` take new data with the columns of the formula.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": np.linspace(0, 4, 40)})
    >>> df["y"] = 2 * np.exp(-0.7 * df["x"]) + 0.1 * rng.normal(size=40)
    >>> fit = sp.bayes_nl("y ~ {a} * exp(-{k} * x)", df, seed=1, draws=1000,
    ...                   burnin=500,
    ...                   priors={"a": "normal(0, sd=10)", "k": "uniform(0, 5)"})
    >>> isinstance(fit, sp.BayesNLResult)
    True
    >>> fit.predict(pd.DataFrame({"x": [0.0, 1.0]})).shape
    (2,)
    """

    _citation_keys = ("metropolis1953equation", "hastings1970monte")

    def _mean(self, data: Optional[pd.DataFrame], index: Any = None) -> np.ndarray:
        frame = self._frame if data is None else data
        fitted = self._extras["fitted"](frame)
        k = self._extras["n_mean"]
        out = np.array([fitted(row[:k]) for row in self._draw_rows(index)])
        return np.broadcast_to(out.reshape(len(out), -1), (len(out), len(frame)))

    def _sd(self, index: Any = None) -> np.ndarray:
        d = self._draw_rows(index)[:, self._extras["n_mean"]]
        return np.asarray(_to_sigma(self._extras["scale"], d)[:, None])

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the regression function: one row per draw."""
        return np.asarray(self._mean(data, index))

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the expected outcome, the regression function."""
        return np.asarray(self._mean(data, index))

    def posterior_predict(
        self,
        data: Optional[pd.DataFrame] = None,
        draws: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Draws of new outcomes: the regression function plus noise."""
        index = None
        if draws is not None:
            total = len(self.draws)
            if not 1 <= int(draws) <= total:
                raise MethodIncompatibility(
                    f"draws must be between 1 and {total}; got {draws}."
                )
            index = np.unique(np.linspace(0, total - 1, int(draws)).round().astype(int))
        mu = self._mean(data, index)
        rng = np.random.default_rng(seed)
        df = self._extras["dof"]
        noise = (
            rng.standard_normal(mu.shape)
            if df is None
            else rng.standard_t(df, size=mu.shape)
        )
        return np.asarray(mu + self._sd(index) * noise)

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Pointwise log-likelihood, for :func:`statspai.loo`."""
        frame = self._frame if data is None else data
        y = frame[self._extras["outcome"]].to_numpy(dtype=float)
        s = self._sd(index)
        z = (y - self._mean(data, index)) / s
        df = self._extras["dof"]
        base = stats.norm.logpdf(z) if df is None else stats.t.logpdf(z, df)
        return np.asarray(base - np.log(s))

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Posterior of the regression function at the rows of ``data``:
        its ``'mean'``, ``'interval'`` (mean and credible interval) or
        ``'draws'``."""
        mu = self._mean(data)
        if what in ("mean", "linear"):
            return np.asarray(mu.mean(axis=0))
        if what == "draws":
            return np.asarray(mu)
        if what == "interval":
            lo = 0.5 * (1.0 - (self.level if level is None else level))
            return pd.DataFrame(
                {
                    "mean": mu.mean(axis=0),
                    "lower": np.quantile(mu, lo, axis=0),
                    "upper": np.quantile(mu, 1.0 - lo, axis=0),
                }
            )
        raise MethodIncompatibility("what must be 'mean', 'interval' or 'draws'.")

    def _refit(self, data: pd.DataFrame) -> Any:
        return bayes_nl(self.formula, data, **self._call)


def _to_sigma(scale: str, v: Any) -> Any:
    """Standard deviation from the scale parameter in use."""
    if scale == "sigma":
        return v
    return np.sqrt(v) if scale == "sigma2" else 1.0 / np.sqrt(v)


def _from_sigma(scale: str, s: float) -> float:
    return s if scale == "sigma" else (s * s if scale == "sigma2" else 1.0 / (s * s))


def _starting(
    names: List[str],
    priors: Mapping[str, Prior],
    given: Mapping[str, float],
    resid: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Least squares inside the prior's support, from the prior centres."""
    start = np.array([given.get(n, priors[n].center()) for n in names], dtype=float)
    lo = np.array([priors[n].lower for n in names])
    hi = np.array([priors[n].upper for n in names])
    if set(names) <= set(given):
        return start

    def f(v: np.ndarray) -> np.ndarray:
        r = resid(v)
        return np.where(np.isfinite(r), r, 1e10)

    best, best_cost = start, float(np.sum(f(start) ** 2))
    rng = np.random.default_rng(20261214)
    for trial in range(8):
        x0 = start.copy()
        if trial:  # other draws from the prior, for a bad centre
            for j, n in enumerate(names):
                if n not in given and priors[n].proper:
                    v = float(np.clip(priors[n].rvs(rng), -1e3, 1e3))
                    x0[j] = v if lo[j] < v < hi[j] else start[j]
        try:
            fit = optimize.least_squares(f, x0, bounds=(lo, hi), x_scale="jac")
        except (ValueError, np.linalg.LinAlgError):
            continue
        cost = float(2.0 * fit.cost)
        if cost < best_cost * (1.0 - 1e-9):
            best, best_cost = np.asarray(fit.x), cost
    # strictly inside the support
    width = np.where(np.isfinite(hi - lo), hi - lo, np.maximum(np.abs(best), 1.0))
    return np.clip(best, lo + 1e-3 * width, hi - 1e-3 * width)


@records_provenance("sp.bayes_nl", record_defaults=("seed",))
@accepts_frames
def bayes_nl(
    formula: str,
    data: pd.DataFrame,
    priors: Mapping[str, Any],
    *,
    errors: str = "normal",
    dof: float = 5.0,
    start: Optional[Mapping[str, float]] = None,
    sampler: str = "rwm",
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesRegressResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesNLResult:
    """Bayesian nonlinear regression.

    ``y = m(x, theta) + e`` with the regression function written as in
    :func:`statspai.nls` and Stata ``nl``: the parameters stand in braces.

    Parameters
    ----------
    formula : str
        ``"y ~ {a} - {b} * {g}^x"``. Operators ``+ - * / ^``, comparisons and
        the functions ``ln``, ``exp``, ``sqrt``, ``normal``, ``cond`` ... of
        :func:`statspai.nls`.
    data : DataFrame
        Rows with a missing value in the outcome or the regression function
        are dropped.
    priors : dict
        One prior per parameter of the formula, as text: ``{"a":
        "normal(0, var=1e6)", "g": "uniform(0.5, 1)"}`` (the families of
        :func:`statspai.bayes_custom`). There is no default: a nonlinear
        parameter under a flat prior can have an improper posterior. The
        scale of the errors is ``"sigma"`` (standard deviation),
        ``"sigma2"`` (variance) or ``"tau"`` (precision), whichever has an
        entry; without one, ``sigma`` is half Student-t with 3 degrees of
        freedom and scale ``2.5 sd(y)``.
    errors : {'normal', 't'}, default 'normal'
        Distribution of the errors.
    dof : float, default 5
        Degrees of freedom for ``errors='t'``.
    start : dict, optional
        Starting values by parameter. Default: the least-squares fit inside
        the support of the priors.
    sampler : {'rwm', 'nuts', 'hmc', 'griddy'}, default 'rwm'
        As in :func:`statspai.bayes_custom`. The random walk is shaped by the
        curvature at the posterior mode; ``'nuts'`` is slower per draw and
        mixes better when the posterior is strongly curved.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesNLResult, optional
        Extend the chains of an earlier fit of the same model.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesNLResult
        Draws, summaries and diagnostics as from
        :func:`statspai.bayes_regress`, with ``predict``,
        ``posterior_predict``, ``log_lik`` (hence :func:`statspai.loo`) and,
        under proper priors, ``log_marginal_likelihood``.

    Examples
    --------
    A growth curve that levels off (Carlin and Gelfand's dugongs have this
    form):

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"age": np.linspace(1, 30, 60)})
    >>> df["size"] = 2.6 - 1.0 * 0.85 ** df["age"] + 0.1 * rng.normal(size=60)
    >>> fit = sp.bayes_nl(
    ...     "size ~ {a} - {b} * {g}^age", df, seed=1, draws=2000,
    ...     priors={"a": "normal(0, var=1e6)", "b": "normal(0, var=1e6)",
    ...             "g": "uniform(0.5, 1)", "tau": "gamma(0.001, rate=0.001)"})
    >>> list(fit.params.index)
    ['a', 'b', 'g', 'tau']
    >>> bool(0.5 < fit.draws["g"].min() and fit.draws["g"].max() < 1)
    True

    References
    ----------
    metropolis1953equation, hastings1970monte
    """
    from ..regression.nls import _formula_function

    call = dict(
        priors=priors,
        errors=errors,
        dof=dof,
        start=start,
        sampler=sampler,
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        level=level,
    )
    check_mcmc_args(draws, burnin, thin, chains)
    sampler = _check_sampler(sampler, "bayes_nl")
    ctl = ChainRun(
        "bayes_nl",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.bayes_nl: data must be a pandas DataFrame; got {type(data).__name__}.",
            recovery_hint="Pass data=df.",
        )
    if errors not in ("normal", "t"):
        raise MethodIncompatibility(
            f"sp.bayes_nl: errors must be 'normal' or 't'; got {errors!r}."
        )
    refuse_idle("bayes_nl", {"dof": (dof != 5.0 and errors != "t", "errors='t'")})
    if not dof > 0:
        raise MethodIncompatibility(f"sp.bayes_nl: dof must be positive; got {dof}.")
    if not isinstance(priors, Mapping):
        raise MethodIncompatibility(
            "sp.bayes_nl: priors must be a dict {parameter: prior}.",
            recovery_hint="For example priors={'a': 'normal(0, sd=10)'}.",
        )
    begin: Dict[str, float] = {str(k): float(v) for k, v in (start or {}).items()}
    outcome, names, fitted_all = _formula_function(formula, data, begin)
    check_columns(data, {"outcome": outcome})
    clash = [n for n in names if n in _SCALES]
    if clash:
        raise MethodIncompatibility(
            f"sp.bayes_nl: {clash} name the scale of the errors; rename the parameters "
            "of the formula.",
            recovery_hint="Use another letter for the parameter, {scale}.",
        )
    scales = [s for s in _SCALES if s in priors]
    missing = [n for n in names if n not in priors]
    extra = [p for p in priors if p not in names and p not in _SCALES]
    if missing or extra or len(scales) > 1:
        what = (
            f"no prior for {missing}"
            if missing
            else (
                f"priors for unknown parameters {extra}"
                if extra
                else f"priors for {scales}, which are one parameter"
            )
        )
        raise MethodIncompatibility(
            f"sp.bayes_nl: {what}. The formula has the parameters {names}.",
            recovery_hint="Give one prior per parameter in braces, and at most one "
            "of 'sigma', 'sigma2', 'tau'.",
        )
    scale = scales[0] if scales else "sigma"
    parsed = {n: Prior.parse(priors[n]) for n in names}

    # rows: the outcome and the regression function at a point of the support
    point = np.array([begin.get(n, parsed[n].center()) for n in names])
    y_all = data[outcome].to_numpy(dtype=float)
    m_all = np.broadcast_to(fitted_all(point), y_all.shape)
    ok = np.isfinite(y_all) & ~np.isnan(m_all)
    frame = data.loc[ok]
    n = len(frame)
    if n <= len(names) + 1:
        raise DataInsufficient(
            f"sp.bayes_nl: {n} complete rows for {len(names)} parameters and a scale.",
            recovery_hint="Check missing values in the columns of the formula.",
        )

    def fitted_for(d: pd.DataFrame) -> Callable[[np.ndarray], np.ndarray]:
        # new data need the regressors only
        full = d if outcome in d.columns else d.assign(**{outcome: np.nan})
        out: Callable[[np.ndarray], np.ndarray]
        out = _formula_function(formula, full, dict(begin))[2]
        return out

    y = frame[outcome].to_numpy(dtype=float)
    fitted = fitted_for(frame)
    sd_y = float(np.std(y, ddof=1))
    if not sd_y > 0:
        raise DataInsufficient(
            "sp.bayes_nl: the outcome does not vary.",
            recovery_hint="Check the outcome column.",
        )
    parsed[scale] = Prior.parse(
        priors[scale] if scales else f"half_t(3, {2.5 * sd_y:.6g})"
    )
    theta0 = _starting(names, parsed, begin, lambda v: y - fitted(v))
    e0 = y - fitted(theta0)
    s0 = float(np.sqrt(max(float(np.mean(e0**2)), 1e-12 * sd_y**2)))
    init: Dict[str, float] = {nm: float(v) for nm, v in zip(names, theta0)}
    s_val = _from_sigma(scale, s0)
    pr = parsed[scale]
    if not pr.lower < s_val < pr.upper:
        s_val = pr.center()
    init[scale] = begin.get(scale, s_val)

    def loglik(p: Mapping[str, float]) -> float:
        e = y - fitted(np.array([p[nm] for nm in names]))
        v = p[scale]
        # log variance and quadratic form in the parameter used
        log_s = np.log(_to_sigma(scale, v))
        q = float(e @ e) if errors == "normal" else 0.0
        if errors == "normal":
            prec = {"sigma": 1.0 / (v * v), "sigma2": 1.0 / v, "tau": v}[scale]
            return float(-n * (log_s + 0.5 * np.log(2.0 * np.pi)) - 0.5 * q * prec)
        z2 = (e / np.exp(log_s)) ** 2
        const = (
            special.gammaln(0.5 * (dof + 1.0))
            - special.gammaln(0.5 * dof)
            - 0.5 * np.log(dof * np.pi)
        )
        return float(n * (const - log_s) - 0.5 * (dof + 1.0) * np.log1p(z2 / dof).sum())

    post = UserPosterior("bayes_nl", loglik, init, None, priors=parsed)
    res: BayesNLResult = _sample_named(
        ctl,
        post,
        sampler,
        proposal_cov=None,
        tune=None,
        adapt=True,
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        level=level,
        grid=None,
        grid_points=33,
        target_accept=0.8,
        max_treedepth=10,
        cls=BayesNLResult,
        key={
            "formula": formula,
            "y": y,
            "mean": np.array(
                [np.broadcast_to(fitted(v), (n,)) for v in (theta0, point)]
            ),
            "errors": [errors, str(float(dof))],
        },
    )
    res.model = "nonlinear"
    res.formula = formula
    res.n_obs = n
    res._frame = frame
    res._call = call
    res._extras.update(
        {
            "fitted": fitted_for,
            "n_mean": len(names),
            "scale": scale,
            "dof": None if errors == "normal" else float(dof),
            "outcome": outcome,
        }
    )
    res.model_info["errors"] = errors if errors == "normal" else f"t({dof:g})"
    res.model_info["start"] = init
    _warn_mixing(res, sampler)
    return res
