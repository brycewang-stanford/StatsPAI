"""
Particle filter for a user-written state-space model: ``sp.smc_filter``.

The bootstrap filter of Gordon, Salmond and Smith (1993) and the auxiliary
particle filter of Pitt and Shephard (1999) for any model that can simulate
its transition and evaluate its observation density.
:func:`statspai.particle_filter` is the special case of a scalar effect
observed with a known standard error at each batch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, MethodIncompatibility, NumericalInstability
from ..output._lineage import records_provenance
from ._core import check_conf_level

__all__ = ["smc_filter", "SMCFilterResult"]


@dataclass
class SMCFilterResult(ResultProtocolMixin):
    """Output of :func:`smc_filter`.

    Attributes
    ----------
    filtered : pd.DataFrame
        Mean, standard deviation and credible interval of each state given
        the observations up to its period; one row per period and state.
    log_likelihood : float
        Log of the estimated likelihood. The likelihood estimate itself is
        unbiased; its logarithm is slightly too low on average.
    log_likelihood_t : np.ndarray
        Contribution of each period.
    ess : np.ndarray
        Effective sample size of the particles at each period, before
        resampling.
    resampled : np.ndarray
        Whether the particles were resampled after each period.
    particles, weights : np.ndarray
        Particles and weights of the last period.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.array([0.2, -0.1, 0.4, 0.9])
    >>> out = sp.smc_filter(
    ...     y,
    ...     init=lambda rng, n: rng.normal(0.0, 1.0, n),
    ...     transition=lambda rng, x, t: 0.9 * x + 0.4 * rng.normal(size=x.shape),
    ...     log_obs=lambda y_t, x, t: -0.5 * ((y_t - x[:, 0]) / 0.5) ** 2,
    ...     seed=0)
    >>> isinstance(out, sp.SMCFilterResult)
    True
    >>> out.ess.shape
    (4,)
    """

    filtered: pd.DataFrame
    log_likelihood: float
    log_likelihood_t: np.ndarray
    ess: np.ndarray
    resampled: np.ndarray
    particles: np.ndarray
    weights: np.ndarray
    method: str
    n_particles: int
    n_obs: int
    level: float
    warnings: List[str] = field(default_factory=list)
    _paths: Any = field(default=None, repr=False)

    def mean(self, state: int = 0) -> np.ndarray:
        """Filtered mean of one state by period."""
        sel = self.filtered["state"] == self.filtered["state"].unique()[state]
        return np.asarray(self.filtered.loc[sel, "mean"].to_numpy())

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        check_conf_level(conf_level, self.level)
        return self.filtered.rename(columns={"mean": "estimate", "sd": "std_error"})

    def trajectories(self, size: int, seed: Optional[int] = None) -> np.ndarray:
        """Draws of whole state paths given all observations, by tracing the
        ancestors of the final particles (``size`` x periods x states).

        Early periods rest on few distinct ancestors when the series is
        long; needs ``keep_paths=True``.
        """
        if self._paths is None:
            raise MethodIncompatibility(
                "trajectories() needs smc_filter(..., keep_paths=True).",
                recovery_hint="Refit with keep_paths=True.",
            )
        xs, anc = self._paths
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.n_particles, size=size, p=self.weights)
        out = np.empty((size, len(xs), xs[0].shape[1]))
        for t in range(len(xs) - 1, -1, -1):
            out[:, t] = xs[t][idx]
            idx = anc[t][idx]
        return out

    def summary(self) -> str:
        lines = [
            f"Particle filter ({self.method})",
            f"Periods: {self.n_obs}    Particles: {self.n_particles}    "
            f"Resampled: {int(self.resampled.sum())} times",
            f"Log likelihood: {self.log_likelihood:.4f}    Effective particles: "
            f"min {np.nanmin(self.ess):.0f}, median {np.nanmedian(self.ess):.0f}",
            "",
            self.filtered.tail(5).to_string(
                index=False, float_format=lambda v: f"{v:.5g}"
            ),
        ]
        lines += [f"Note: {w}" for w in self.warnings]
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _resample(rng: np.random.Generator, w: np.ndarray, how: str) -> np.ndarray:
    """Ancestor indices with expected counts ``n w``."""
    n = w.size
    if how == "multinomial":
        return np.asarray(rng.choice(n, size=n, p=w))
    if how == "residual":
        whole = np.floor(n * w).astype(int)
        left = n - int(whole.sum())
        idx = np.repeat(np.arange(n), whole)
        if left:
            rest = n * w - whole
            idx = np.append(idx, rng.choice(n, size=left, p=rest / rest.sum()))
        return np.asarray(idx)
    u = rng.random(n) if how == "stratified" else rng.random()
    cum = np.cumsum(w)
    cum[-1] = 1.0
    return np.asarray(np.searchsorted(cum, (np.arange(n) + u) / n).clip(max=n - 1))


def _fail(text: str, hint: str = "") -> MethodIncompatibility:
    hint = hint or "sp.describe_function('smc_filter') lists the accepted values."
    return MethodIncompatibility(f"sp.smc_filter: {text}", recovery_hint=hint)


def _states(x: Any, n: int, who: str) -> np.ndarray:
    out = np.asarray(x, dtype=float)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] != n:
        raise _fail(
            f"{who} must return an array with one row per particle ({n}); got shape "
            f"{np.shape(x)}.",
            "A scalar state may be a vector of length n_particles.",
        )
    return out


def _log_weights(v: Any, n: int, who: str) -> np.ndarray:
    out = np.asarray(v, dtype=float)
    if out.ndim == 2 and out.shape[1] == 1:
        out = out[:, 0]
    if out.shape != (n,):
        raise _fail(
            f"{who} must return one log density per particle ({n}); got shape "
            f"{np.shape(v)}.",
            "The particles arrive as a matrix: use x[:, 0] for a scalar state.",
        )
    return np.where(np.isnan(out), -np.inf, out)


@records_provenance("sp.smc_filter", record_defaults=("seed",))
def smc_filter(
    y: Any,
    init: Callable[..., Any],
    transition: Callable[..., Any],
    log_obs: Callable[..., Any],
    *,
    method: str = "bootstrap",
    look_ahead: Optional[Callable[..., Any]] = None,
    n_particles: int = 2000,
    resampling: str = "systematic",
    ess_threshold: float = 0.5,
    state_names: Optional[Sequence[str]] = None,
    keep_paths: bool = False,
    level: float = 0.95,
    seed: Optional[int] = None,
) -> SMCFilterResult:
    """Particle filter for a general state-space model.

    The model is ``x_0 ~ init``, ``x_t ~ p(x_t | x_{t-1})`` and
    ``y_t ~ p(y_t | x_t)``, with any state dimension, nonlinearity and
    distribution. The filter returns the state estimates and an unbiased
    estimate of the likelihood.

    Parameters
    ----------
    y : array, DataFrame or Series
        Observations in time order, one row per period (several columns for
        a multivariate series). A period with a missing value is predicted
        and not updated.
    init : callable
        ``init(rng, n)`` draws ``n`` states of the first observed period
        from its prior: an array ``(n,)`` or ``(n, d)``.
    transition : callable
        ``transition(rng, x, t)`` draws the states of period ``t`` (1, 2,
        ...) given the ``(n, d)`` matrix ``x`` of the period before.
    log_obs : callable
        ``log_obs(y_t, x, t)`` returns the log density of ``y_t`` (a number,
        or a vector for a multivariate series) at each row of ``x``. Include
        the constants if the likelihood is to be compared across models.
    method : {'bootstrap', 'auxiliary'}, default 'bootstrap'
        ``'auxiliary'`` selects the ancestors by how well their predicted
        position explains the next observation before moving them, which
        helps when the observations are informative.
    look_ahead : callable, optional
        ``look_ahead(x, t)`` returns the point at which the auxiliary filter
        evaluates ``y_t``, usually the mean of the transition from ``x``.
        Needed for ``method='auxiliary'``.
    n_particles : int, default 2000
    resampling : {'systematic', 'stratified', 'residual', 'multinomial'}, \
default 'systematic'
    ess_threshold : float, default 0.5
        Resample when the effective sample size is below this share of the
        particles (bootstrap filter). 1 resamples every period.
    state_names : sequence of str, optional
        Default ``x`` for a scalar state, ``x1``, ``x2``, ... otherwise.
    keep_paths : bool, default False
        Keep every period's particles for ``trajectories()``.
    level : float, default 0.95
        Mass of the credible intervals.
    seed : int, optional

    Returns
    -------
    SMCFilterResult

    Notes
    -----
    For a linear Gaussian model :func:`statspai.statespace` computes the
    same quantities exactly; compare with it before trusting a filter with
    few particles. The number of particles needed grows quickly with the
    dimension of the state. With ``seed`` fixed the likelihood estimate is a
    deterministic but not a smooth function of the parameters.

    Examples
    --------
    A stochastic volatility model:

    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> h = np.zeros(300)
    >>> for t in range(1, 300):
    ...     h[t] = 0.95 * h[t - 1] + 0.3 * rng.normal()
    >>> y = np.exp(h / 2) * rng.normal(size=300)
    >>> out = sp.smc_filter(
    ...     y,
    ...     init=lambda rng, n: rng.normal(0, 0.3 / np.sqrt(1 - 0.95**2), n),
    ...     transition=lambda rng, x, t: 0.95 * x + 0.3 * rng.normal(size=x.shape),
    ...     log_obs=lambda y_t, x, t: -0.5 * (
    ...         np.log(2 * np.pi) + x[:, 0] + y_t**2 * np.exp(-x[:, 0])),
    ...     state_names=["log_variance"], seed=0)
    >>> bool(np.corrcoef(out.mean(), h)[0, 1] > 0.5)
    True

    References
    ----------
    gordon1993novel, pitt1999filtering
    """
    if method not in ("bootstrap", "auxiliary"):
        raise _fail(f"method must be 'bootstrap' or 'auxiliary'; got {method!r}.")
    if (method == "auxiliary") != (look_ahead is not None):
        raise _fail(
            "look_ahead= goes with method='auxiliary', which needs it.",
            "Pass look_ahead=lambda x, t: <mean of the next state>.",
        )
    hows = ("systematic", "stratified", "residual", "multinomial")
    if resampling not in hows:
        raise _fail(f"resampling must be one of {list(hows)}; got {resampling!r}.")
    if not isinstance(n_particles, (int, np.integer)) or n_particles < 10:
        raise _fail(f"n_particles must be an integer >= 10; got {n_particles!r}.")
    if not 0.0 < ess_threshold <= 1.0:
        raise _fail(f"ess_threshold must be in (0, 1]; got {ess_threshold}.")
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    for nm, f in (("init", init), ("transition", transition), ("log_obs", log_obs)):
        if not callable(f):
            raise _fail(f"{nm} must be a function.")
    obs = np.asarray(y, dtype=float)
    if obs.ndim not in (1, 2) or obs.shape[0] == 0:
        raise _fail("y must be a series or a matrix with one row per period.")
    rng = np.random.default_rng(seed)
    n, periods = int(n_particles), obs.shape[0]
    x = _states(init(rng, n), n, "init")
    d = x.shape[1]
    names = (
        list(map(str, state_names))
        if state_names is not None
        else (["x"] if d == 1 else [f"x{j + 1}" for j in range(d)])
    )
    if len(names) != d:
        raise _fail(f"state_names has {len(names)} names for {d} states.")
    lw = np.full(n, -np.log(n))  # normalised log weights
    ll = np.zeros(periods)
    ess = np.full(periods, np.nan)
    hit = np.zeros(periods, dtype=bool)
    rows: List[np.ndarray] = []
    xs: List[np.ndarray] = []
    anc: List[np.ndarray] = []
    lo = 0.5 * (1.0 - level)
    same = np.arange(n)
    pending: Optional[np.ndarray] = None
    for t in range(periods):
        seen = bool(np.all(np.isfinite(obs[t])))
        parent = same
        first = np.zeros(n)
        if t > 0:
            if method == "auxiliary" and seen:
                assert look_ahead is not None
                point = _states(look_ahead(x, t), n, "look_ahead")
                g = _log_weights(log_obs(obs[t], point, t), n, "log_obs")
                # a fifth of the ancestors come from the plain weights, which bounds
                # the second-stage weights where the point estimate misleads
                w0 = np.exp(lw)
                a = np.exp(lw + g - np.max(lw + g)) if np.any(g > -np.inf) else w0
                prob = 0.8 * a / a.sum() + 0.2 * w0 / w0.sum()
                parent = _resample(rng, prob / prob.sum(), resampling)
                first = lw[parent] - np.log(prob[parent])
                x, lw = x[parent], np.full(n, -np.log(n))
                hit[t] = True
            elif pending is not None:
                parent, pending = pending, None
                x = x[parent]
                lw = np.full(n, -np.log(n))
            x = _states(transition(rng, x, t), n, "transition")
        if seen:
            lw = lw + first + _log_weights(log_obs(obs[t], x, t), n, "log_obs")
            ll[t] = float(special.logsumexp(lw))
            if not np.isfinite(ll[t]):
                raise NumericalInstability(
                    f"sp.smc_filter: every particle has zero density at period {t}.",
                    recovery_hint="Raise n_particles, widen the transition or the "
                    "initial distribution, or use method='auxiliary'.",
                )
            lw = lw - ll[t]
        w = np.exp(lw)
        w /= w.sum()
        ess[t] = 1.0 / float(w @ w)
        mean = w @ x
        sd = np.sqrt(np.maximum(w @ (x - mean) ** 2, 0.0))
        for j in range(d):
            order = np.argsort(x[:, j])
            cum = np.cumsum(w[order]) - 0.5 * w[order]
            q = np.interp([lo, 0.5, 1.0 - lo], cum, x[order, j])
            rows.append(np.array([t, j, mean[j], sd[j], q[0], q[1], q[2]]))
        if keep_paths:
            xs.append(x.copy())
            anc.append(parent)
        if method == "bootstrap" and ess[t] < ess_threshold * n and t < periods - 1:
            pending = _resample(rng, w, resampling)
            hit[t] = True
    arr = np.array(rows)
    filtered = pd.DataFrame(
        arr[:, 2:], columns=["mean", "sd", "lower", "median", "upper"]
    )
    filtered.insert(0, "state", [names[int(j)] for j in arr[:, 1]])
    filtered.insert(0, "t", arr[:, 0].astype(int))
    notes: List[str] = []
    worst = int(np.nanargmin(ess))
    if ess[worst] < 10:
        notes.append(
            f"only {ess[worst]:.1f} effective particles at period {worst}: the "
            "estimates around it are unreliable. Raise n_particles or use "
            "method='auxiliary'."
        )
        warnings.warn("sp.smc_filter: " + notes[0], ConvergenceWarning, stacklevel=2)
    return SMCFilterResult(
        filtered=filtered,
        log_likelihood=float(ll.sum()),
        log_likelihood_t=ll,
        ess=ess,
        resampled=hit,
        particles=x,
        weights=np.exp(lw) / np.exp(lw).sum(),
        method=method,
        n_particles=n,
        n_obs=periods,
        level=level,
        warnings=notes,
        _paths=(xs, anc) if keep_paths else None,
    )
