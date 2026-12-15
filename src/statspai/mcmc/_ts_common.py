"""Result class and chain driver shared by the Bayesian time-series models.

Two kinds of sampler end here.

* Models whose latent states integrate out in closed form (ARCH / GARCH,
  unobserved components with constant variances, stochastic frontiers,
  cointegration under a flat prior) define a :class:`MarginalModel`: a log
  posterior kernel of a few parameters. :func:`run_marginal` samples it by
  the Metropolis mixture of :mod:`statspai.mcmc._core`, re-fitted once to
  the burn-in draws, and the states are drawn afterwards given the
  parameters.
* Gibbs samplers build their rows themselves and only use
  :class:`BayesTimeSeriesResult` through :func:`assemble`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._chains import ChainRun
from ._core import metropolis_mixture, numerical_hessian, spawn_rngs
from .regress import BayesRegressResult

#: title of the summary, by ``model``
TITLES = {
    "garch": "Bayesian GARCH",
    "tar": "Bayesian threshold autoregression",
    "mswitch": "Bayesian Markov-switching regression",
    "ucm": "Bayesian unobserved-components model",
    "dfm": "Bayesian dynamic factor model",
    "vecm": "Bayesian vector error correction model",
    "frontier": "Bayesian stochastic frontier",
}

#: verified ``paper.bib`` keys, by ``model``
CITATIONS: Dict[str, Tuple[str, ...]] = {
    "garch": ("bauwens1998bayesian", "ardia2010bayesian"),
    "tar": ("geweke1993bayesianthreshold",),
    "mswitch": ("chib1996calculating",),
    "ucm": ("stock2007why", "grant2017bayesian"),
    "dfm": ("chan2009efficient",),
    "vecm": ("koop2010efficient", "bauwens1999bayesian"),
    "frontier": ("vandenbroeck1994stochastic", "koop1997bayesian"),
}


@dataclass(repr=False)
class BayesTimeSeriesResult(BayesRegressResult):
    """Posterior of a Bayesian time-series model.

    Returned by :func:`bayes_garch`, :func:`bayes_tar`,
    :func:`bayes_mswitch`, :func:`bayes_ucm` and :func:`bayes_dfm`. It has
    everything of :class:`BayesRegressResult` (``params``, ``std_errors``,
    ``table``, ``draws``, ``conf_int()``, ``prob()``, ``diagnostics()``,
    ``plot()``) plus the latent path of the model.

    Attributes
    ----------
    states : pd.DataFrame or None
        Posterior summary of the latent path, one row per date: the
        volatility, the probability of each regime, the trend and cycle or
        the factors, with their credible bands.
    forecasts : pd.DataFrame or None
        Posterior predictive mean, standard deviation and interval when the
        model was fitted with ``horizon=``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = rng.normal(size=200) * np.repeat([1.0, 2.0], 100)
    >>> fit = sp.bayes_garch(y, p=0, q=1, draws=300, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesTimeSeriesResult)
    True
    >>> list(fit.states.columns)
    ['mean', 'lower', 'upper']
    """

    states: Optional[pd.DataFrame] = field(default=None, repr=False)
    forecasts: Optional[pd.DataFrame] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_citation_keys", CITATIONS.get(self.model, ()))

    @property
    def method(self) -> str:
        """Name of the model and its sampler, for the payload."""
        return f"{TITLES.get(self.model, self.model)} ({self.sampler})"

    def summary(self) -> str:
        """Text table of the posterior."""
        lines = super().summary().split("\n")
        lines[0] = f"{TITLES.get(self.model, self.model)}    {self.formula}"
        return "\n".join(lines)

    def diagnostics(self) -> Dict[str, Any]:
        """Convergence diagnostics of the retained draws.

        Refused when the draws are independent (the threshold model under
        its conjugate prior): there is no chain to check.
        """
        if self.model_info.get("independent"):
            raise MethodIncompatibility(
                "These draws are independent, from a posterior in closed form; "
                "there is no Markov chain to diagnose."
            )
        return super().diagnostics()


class _PriorFlag:
    """What the marginal-likelihood code asks of a prior."""

    def __init__(self, proper: bool) -> None:
        self.proper = proper


class MarginalModel:
    """A posterior kernel over an unconstrained vector ``u``.

    Subclasses set ``names`` and ``proper`` and define ``to_u`` and
    ``from_u`` (row by row on 2-D arrays), ``log_kernel`` and ``start``.
    """

    names: List[str]
    proper: bool = True

    @property
    def prior(self) -> Any:
        return _PriorFlag(self.proper)

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def from_u(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_kernel(self, u: np.ndarray) -> float:
        raise NotImplementedError

    def start(self) -> np.ndarray:
        raise NotImplementedError

    def _neg(self, u: np.ndarray) -> float:
        v = self.log_kernel(u)
        return -v if np.isfinite(v) else 1e300

    def mode(self) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mode in ``u`` and the Laplace covariance there.

        A Hessian that is not positive definite (a flat or kinked direction)
        is repaired by raising its small eigenvalues: the covariance only
        scales the proposals, so this costs speed and never correctness.
        """
        from scipy import optimize

        start = self.start()
        best = optimize.minimize(
            self._neg,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 400 * start.size},
        )
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            polished = optimize.minimize(self._neg, best.x, method="BFGS")
        if polished.fun < best.fun:
            best = polished
        mode = np.asarray(best.x, dtype=float)
        if not best.fun < 1e299:
            raise MethodIncompatibility(
                "The posterior density is zero at the starting values; no mode "
                "was found.",
                recovery_hint="Check the bounds and priors against the data.",
            )
        with np.errstate(all="ignore"):
            hess = numerical_hessian(self._neg, mode)
        hess = 0.5 * (hess + hess.T)
        bad = ~np.isfinite(hess) | (np.abs(hess) > 1e10)
        if bad.any():  # a neighbour outside the support
            hess = np.where(bad, 0.0, hess)
        vals, vecs = np.linalg.eigh(hess)
        vals = np.where(vals > 1e-3, vals, 1.0)
        return mode, np.asarray((vecs / vals) @ vecs.T)


def _usable(cov: np.ndarray) -> bool:
    try:
        linalg.cholesky(cov, lower=True)
    except linalg.LinAlgError:
        return False
    return bool(np.isfinite(cov).all())


def run_marginal(
    ctl: ChainRun,
    mdl: MarginalModel,
    parts: Mapping[str, Any],
    *,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Any,
    default_burnin: int,
    support_text: str,
) -> Tuple[List[np.ndarray], float]:
    """Sample ``mdl``: the kept rows of every chain on the reported scale and
    the acceptance rate of all proposals.

    The proposals come from the Laplace approximation in the first half of
    the burn-in and from its draws afterwards. They are fixed from then on,
    so the kept draws are from an ordinary Markov chain.
    """

    def in_support(row: np.ndarray) -> bool:
        with np.errstate(all="ignore"):
            u = mdl.to_u(row[None, :])[0]
            return bool(np.isfinite(u).all() and np.isfinite(mdl.log_kernel(u)))

    ctl.setup(
        parts,
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=default_burnin,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=False,
        init_names=mdl.names,
        support=in_support,
        support_text=support_text,
        to_state=lambda row: mdl.to_u(row[None, :])[0],
    )
    laplace = None if ctl.continuing else mdl.mode()
    pieces, rates = [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        if ctl.continuing:
            cur, centre, cov = (np.array(v, dtype=float) for v in ctl.starts[c])
        else:
            assert laplace is not None
            centre, cov = laplace
            if ctl.starts[c] is not None:
                cur = np.array(ctl.starts[c], dtype=float)
            else:
                cur = centre.copy()
                if ctl.chains > 1:
                    chol = linalg.cholesky(cov, lower=True)
                    for _ in range(20):
                        trial = centre + chol @ rng.standard_normal(centre.size)
                        if np.isfinite(mdl.log_kernel(trial)):
                            cur = trial
                            break
        first = mdl.from_u(cur[None, :])[0]
        k = cur.size
        scale = 2.38 / np.sqrt(k)
        burn_rows = []
        left = ctl.burnin
        if left >= 200:
            for share in (0.4, 0.6):
                m = int(round(share * ctl.burnin)) if share < 0.5 else left
                got, _, _ = metropolis_mixture(
                    rng, mdl.log_kernel, cur, centre, cov, scale, m
                )
                cur, left = got[-1].copy(), left - m
                burn_rows.append(got)
                part = got[m // 4 :]
                new = np.atleast_2d(np.cov(part, rowvar=False))
                if len(np.unique(part[:, 0])) > 10 * k and _usable(new):
                    centre, cov = part.mean(axis=0), new
        elif left:
            got, _, _ = metropolis_mixture(
                rng, mdl.log_kernel, cur, centre, cov, scale, left
            )
            cur = got[-1].copy()
            burn_rows.append(got)
        out, _, _ = metropolis_mixture(
            rng, mdl.log_kernel, cur, centre, cov, scale, draws * ctl.thin
        )
        moved = np.any(np.diff(np.vstack([cur[None, :], out]), axis=0) != 0.0, axis=1)
        rates.append(float(moved.mean()))
        pieces.append(mdl.from_u(out[:: ctl.thin]))
        ctl.end(
            c,
            (out[-1].copy(), centre, cov),
            start=first,
            burn=(
                mdl.from_u(np.vstack(burn_rows))
                if ctl.keep_burnin and burn_rows
                else None
            ),
            accept=rates[-1],
        )
    prev = ctl.prev
    rate = ctl.rate(
        float(np.mean(rates)), None if prev is None else prev.acceptance_rate
    )
    return pieces, float(rate if rate is not None else np.nan)


def read_series(
    y: Union[str, np.ndarray, pd.Series], data: Any, fn: str, minimum: int
) -> Tuple[np.ndarray, Any, str]:
    """The values, index and name of one series in time order.

    A gap cannot be skipped in a time series, so missing values are refused.
    """
    if isinstance(y, str):
        if data is None:
            raise MethodIncompatibility(
                f"{fn}: y={y!r} names a column, but data= was not given.",
                recovery_hint="Pass data=<DataFrame>, or pass y as an array.",
            )
        check_columns(data, {"y": y}, function=fn)
        series = data[y]
        if data.columns.duplicated().any() and isinstance(series, pd.DataFrame):
            raise MethodIncompatibility(
                f"{fn}: data has more than one column named {y!r}.",
                recovery_hint="Rename the columns so that the names are unique.",
            )
    elif isinstance(y, pd.Series):
        series = y
    else:
        arr = np.asarray(y, dtype=float)
        if arr.ndim > 2 or (arr.ndim == 2 and arr.shape[1] != 1):
            raise MethodIncompatibility(
                f"{fn}: y must be one series; got shape {arr.shape}.",
                recovery_hint="Fit each series on its own.",
            )
        series = pd.Series(arr.reshape(-1))
    from ..timeseries._forecast_common import require_time_order

    require_time_order(series.index, fn=fn)
    vals = series.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise MethodIncompatibility(
            f"{fn}: the series has missing or infinite values.",
            recovery_hint="Fill the gaps or use a sample without them; a date "
            "cannot be skipped.",
        )
    if vals.size < minimum:
        raise DataInsufficient(
            f"{fn}: {vals.size} observations; at least {minimum} are needed.",
            recovery_hint="Use a longer series or a smaller model.",
        )
    if np.ptp(vals) <= 1e-12 * float(np.abs(vals).max(initial=0.0)):
        raise MethodIncompatibility(
            f"{fn}: the series is constant.", recovery_hint="Check the column."
        )
    name = y if isinstance(y, str) else (getattr(y, "name", None) or "y")
    return vals, series.index, str(name)


def band(paths: np.ndarray, level: float, index: Any) -> pd.DataFrame:
    """Posterior mean and equal-tailed band of paths, draws in rows."""
    lo = (1.0 - level) / 2.0
    q = np.quantile(paths, [lo, 1.0 - lo], axis=0)
    return pd.DataFrame(
        {"mean": paths.mean(axis=0), "lower": q[0], "upper": q[1]}, index=index
    )


def check_level(level: float, fn: str) -> None:
    """``level`` in (0, 1)."""
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(
            f"{fn}: level must be in (0, 1); got {level}.",
            recovery_hint="level=0.95 gives 95 percent credible intervals.",
        )


def choice(value: Any, allowed: Sequence[str], name: str, fn: str) -> str:
    """``value`` if it is one of ``allowed``, spelled with underscores or
    hyphens."""
    got = str(value).lower()
    for cand in allowed:
        if got.replace("_", "-") == cand.replace("_", "-"):
            return cand
    raise MethodIncompatibility(
        f"{fn}: {name}={value!r} is not one of {list(allowed)}.",
        recovery_hint=f"Use {name}={allowed[0]!r}.",
    )


__all__ = [
    "BayesTimeSeriesResult",
    "MarginalModel",
    "run_marginal",
    "read_series",
    "band",
    "check_level",
    "choice",
]
