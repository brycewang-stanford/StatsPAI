"""Hidden Markov models with normal or Poisson observations: ``sp.hmm``.

The state follows a Markov chain and the observation depends on the state
alone. Estimation is by the EM algorithm of Baum et al. (1970) from several
starting points, polished by a direct search of the likelihood, whose
curvature gives the standard errors.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import (
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from ._forecast_common import future_index, read_series
from ._hmm_core import (
    Emission,
    EMState,
    backward,
    forward,
    run_em,
    starting_values,
    stationary,
    viterbi,
)
from ._nlts_common import CoefMixin, check_choice, check_int

__all__ = ["hmm", "HMMResult"]

_FN = "hmm"
#: transition probabilities below this are treated as zero in the curvature
_ZERO = 1e-6


@dataclass
class HMMResult(CoefMixin):
    """Fitted hidden Markov model.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``mean[1]`` ..., ``sigma[1]`` ... (normal) or ``rate[1]`` ...
        (Poisson), then the transition probabilities ``p[1->1]``, ``p[1->2]``
        ... States are numbered by increasing mean. A transition probability
        estimated as zero has no standard error.
    vcov : pandas.DataFrame
    transition : pandas.DataFrame
        ``transition.loc[i, j]``: probability of moving from state ``i`` to
        ``j``.
    stationary : pandas.Series
        Long-run share of time in each state.
    initial : pandas.Series
        Distribution of the first state.
    durations : pandas.Series
        Expected length of a stay, ``1 / (1 - p_ii)``.
    filtered, smoothed : pandas.DataFrame
        Probability of each state given the observations so far, and given
        all of them.
    states : pandas.Series
        Most probable state sequence (Viterbi).
    log_likelihood, aic, bic : float
    n : int
    n_params : int
        Free parameters counted by ``aic`` and ``bic``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.r_[rng.poisson(2, 60), rng.poisson(9, 60)]
    >>> res = sp.hmm(y, 2, family="poisson")
    >>> res.states.iloc[[0, -1]].tolist()
    [1, 2]
    """

    params: pd.Series
    std_errors: pd.Series
    transition: pd.DataFrame
    stationary: pd.Series
    initial: pd.Series
    filtered: pd.DataFrame = field(repr=False)
    smoothed: pd.DataFrame = field(repr=False)
    states: pd.Series = field(repr=False)
    log_likelihood: float
    aic: float
    bic: float
    n: int
    n_states: int
    n_params: int
    family: str
    converged: bool
    vcov: pd.DataFrame = field(repr=False)
    model_info: Dict[str, Any] = field(default_factory=dict, repr=False)
    _index: Optional[pd.Index] = field(default=None, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "baum1970maximization",
        "rabiner1989tutorial",
        "viterbi1967error",
    )

    @property
    def durations(self) -> pd.Series:
        """Expected number of periods in a state once entered."""
        stay = np.diag(self.transition.to_numpy())
        with np.errstate(divide="ignore"):
            return pd.Series(1.0 / (1.0 - stay), index=self.transition.index)

    def _moments(self) -> Tuple[np.ndarray, np.ndarray]:
        k = self.n_states
        mean = self.params.iloc[:k].to_numpy(float)
        if self.family == "poisson":
            return mean, mean
        return mean, self.params.iloc[k : 2 * k].to_numpy(float) ** 2

    def forecast(self, horizon: int = 10) -> pd.DataFrame:
        """State probabilities, mean and standard deviation of the coming
        observations, given the sample (parameters taken as known)."""
        horizon = check_int(horizon, "horizon", f"{_FN}.forecast", 1)
        P, p = self.transition.to_numpy(), self.filtered.iloc[-1].to_numpy()
        mean, var = self._moments()
        rows = []
        for _ in range(horizon):
            p = p @ P
            m = float(p @ mean)
            rows.append([*p, m, float(np.sqrt(p @ (var + mean**2) - m**2))])
        cols = [f"state {j}" for j in self.transition.index] + ["mean", "sd"]
        return pd.DataFrame(
            rows, columns=cols, index=future_index(self._index, self.n, horizon)
        )

    def summary(self) -> str:
        """Plain-text table of the estimates."""
        word = "Poisson" if self.family == "poisson" else "normal"
        lines = [
            f"Hidden Markov model: {self.n_states} states, {word} observations, "
            f"n = {self.n}",
            f"Log likelihood {self.log_likelihood:.4f}   AIC {self.aic:.4f}   "
            f"BIC {self.bic:.4f}",
            *self.coef_lines(),
            "Long-run shares: "
            + ", ".join(f"{k}: {v:.3f}" for k, v in self.stationary.items()),
            "Expected stays:  "
            + ", ".join(f"{k}: {v:.1f}" for k, v in self.durations.items()),
        ]
        if not self.converged:
            lines.append("The search did not converge.")
        return "\n".join(lines)


class _Space:
    """Working coordinates: means (or log rates), log standard deviations and
    the logits of the transition probabilities relative to the largest of each
    row. Probabilities that are zero at ``base`` are held there."""

    def __init__(self, base: EMState, emission: Emission, tied: bool) -> None:
        self.em, self.tied = emission, tied
        self.k = base.P.shape[0]
        self.delta = base.delta
        self.ref = base.P.argmax(axis=1)
        self.free = base.P > _ZERO
        self.free[np.arange(self.k), self.ref] = False

    def pack(self, par: np.ndarray, P: np.ndarray) -> np.ndarray:
        if self.em.kind == "poisson":
            head = np.log(np.maximum(par[0], 1e-12))
        else:
            sd = par[1][:1] if self.em.common else par[1]
            head = np.r_[par[0], np.log(sd)]
        base = P[np.arange(self.k), self.ref][:, None]
        with np.errstate(divide="ignore"):
            return np.asarray(np.r_[head, np.log(P / base)[self.free]])

    def unpack(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k = self.k
        if self.em.kind == "poisson":
            par, pos = np.exp(u[:k])[None, :], k
        else:
            m = 1 if self.em.common else k
            sd = np.exp(u[k : k + m])
            par, pos = np.vstack([u[:k], np.broadcast_to(sd, (k,))]), k + m
        z = np.full((k, k), -np.inf)
        z[np.arange(k), self.ref] = 0.0
        z[self.free] = u[pos:]
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        return par, P / P.sum(axis=1, keepdims=True)

    def initial(self, P: np.ndarray) -> np.ndarray:
        return stationary(P) if self.tied else self.delta

    def natural(self, u: np.ndarray) -> np.ndarray:
        """Reported parameters: emission, then the transition matrix by row."""
        par, P = self.unpack(u)
        return np.asarray(np.r_[par.ravel(), P.ravel()])


@records_call("hmm")
def hmm(
    y: Any,
    n_states: int = 2,
    *,
    data: Optional[pd.DataFrame] = None,
    family: str = "gaussian",
    variance: str = "state",
    initial: str = "free",
    n_starts: int = 20,
    seed: int = 0,
    tol: float = 1e-10,
    maxiter: int = 2000,
) -> HMMResult:
    """Hidden Markov model for a series with normal or Poisson observations.

    The observation in period ``t`` is drawn from a distribution that depends
    on an unobserved state, which moves between ``n_states`` values as a Markov
    chain. Suited to counts that are overdispersed and serially dependent
    (earthquakes per year), and to returns with calm and turbulent spells.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series in time order, or the name of a column of ``data``. Missing
        values inside it are allowed: such a period carries no information on
        its state.
    n_states : int, default 2
        Number of states; compare fits by ``.bic``.
    data : pandas.DataFrame, optional
    family : {"gaussian", "poisson"}, default "gaussian"
    variance : {"state", "common"}, default "state"
        Normal observations: a standard deviation for each state, or one for
        all.
    initial : {"free", "stationary"}, default "free"
        Distribution of the first state: estimated (it ends up at one state,
        the convention of ``depmixS4`` and ``HiddenMarkov`` in R), or the
        stationary distribution of the chain.
    n_starts : int, default 20
        Starting points of the EM algorithm. The likelihood has several
        maxima; the best is returned.
    seed : int, default 0
        Seed of the random starting points.
    tol : float, default 1e-10
        EM stops when the relative gain in the log likelihood is below it.
    maxiter : int, default 2000
        Largest number of EM iterations from the best start.

    Returns
    -------
    HMMResult
        ``.params``, ``.std_errors``, ``.transition``, ``.states`` (Viterbi),
        ``.smoothed``, ``.filtered``, ``.forecast()``.

    Warns
    -----
    ConvergenceWarning
        When the search stops before the likelihood is flat.

    Notes
    -----
    Standard errors come from the observed information in unconstrained
    coordinates (logarithms of rates and standard deviations, logits of
    probabilities), mapped to the parameters shown by the delta method. They
    take the distribution of the first state and any transition probability
    estimated as zero as known.

    A normal model with state-specific variances has an unbounded likelihood:
    a state can shrink onto equal values. Starts that go there are discarded,
    and the model is refused when all do.

    For a normal model with ``initial="stationary"`` the likelihood is that of
    ``sp.mswitch`` without autoregressive terms.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> calm = np.repeat([0, 1, 0, 1], 100) == 0
    >>> r = np.where(calm, 0.1 + rng.normal(size=400), -0.5 + 3 * rng.normal(size=400))
    >>> res = sp.hmm(r, 2)
    >>> sorted(res.params[["sigma[1]", "sigma[2]"]].round().tolist())
    [1.0, 3.0]

    References
    ----------
    [@baum1970maximization], [@rabiner1989tutorial], [@viterbi1967error]
    """
    k = check_int(n_states, "n_states", _FN, 2)
    check_choice(family, "family", _FN, ("gaussian", "poisson"))
    check_choice(variance, "variance", _FN, ("state", "common"))
    check_choice(initial, "initial", _FN, ("free", "stationary"))
    n_starts = check_int(n_starts, "n_starts", _FN, 1)
    maxiter = check_int(maxiter, "maxiter", _FN, 1)
    series, index, _ = read_series(y, data, fn=_FN, allow_missing=True)
    seen = series[np.isfinite(series)]
    emission = Emission(family, variance == "common")
    tied = initial == "stationary"
    n_par = k * (1 if family == "poisson" else 2) + k * (k - 1)
    if family == "gaussian" and emission.common:
        n_par -= k - 1
    n_par += 0 if tied else k - 1
    if seen.size < 2 * n_par or np.unique(seen).size < k + 1:
        raise DataInsufficient(
            f"{_FN}: {seen.size} observations with {np.unique(seen).size} distinct "
            f"values for {n_par} parameters.",
            recovery_hint="Fewer states, or a longer series.",
            diagnostics={"n": int(seen.size), "n_params": n_par},
        )
    if family == "poisson" and (np.any(seen < 0) or np.any(seen != np.round(seen))):
        raise MethodIncompatibility(
            f"{_FN}: family='poisson' needs counts (whole numbers, not negative).",
            recovery_hint="family='gaussian' for a continuous series.",
        )

    # normal model in unit spread, so that nothing depends on the units
    shift, scale = 0.0, 1.0
    if family == "gaussian":
        shift, scale = float(seen.mean()), float(seen.std())
    z = (series - shift) / scale
    floor = 1e-4
    rng = np.random.default_rng(seed)
    runs: List[EMState] = []
    for start in starting_values(z, emission, k, n_starts, floor, rng):
        got = run_em(z, emission, start, floor, tied, 1e-6, 60)
        if got is not None and not _collapsed(got, emission, floor):
            runs.append(got)
    runs.sort(key=lambda r: -r.loglik)
    best: Optional[EMState] = None
    for r in runs[:4]:
        got = run_em(
            z, emission, (r.par, r.P, r.delta), floor, tied, float(tol), maxiter
        )
        if got is None or _collapsed(got, emission, floor):
            continue
        if best is None or got.loglik > best.loglik:
            best = got
    if best is not None and not tied:
        # the likelihood is linear in the initial distribution, so its maximum
        # is at one state, and EM cannot leave a state once it is there
        for j in np.flatnonzero(best.delta < 0.5):
            got = run_em(
                z, emission, (best.par, best.P, np.eye(k)[j]), floor, tied, tol, maxiter
            )
            if got is not None and not _collapsed(got, emission, floor):
                best = got if got.loglik > best.loglik else best
    if best is None:
        raise ConvergenceFailure(
            f"{_FN}: from every start a state shrank onto a single value, where "
            "the likelihood is unbounded.",
            recovery_hint="Fewer states, or variance='common'.",
        )
    fit, space, u, flat = _polish(z, emission, best, tied)
    if not flat:
        warnings.warn(
            f"{_FN}: the search stopped before the likelihood was flat; the "
            "estimates may not be at a maximum. Fewer states may fit cleanly.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return _assemble(
        z, emission, fit, space, u, flat, (shift, scale), n_par, index, seen.size
    )


def _collapsed(st: EMState, emission: Emission, floor: float) -> bool:
    return emission.kind == "gaussian" and bool(st.par[1].min() <= 20.0 * floor)


def _polish(
    z: np.ndarray, emission: Emission, best: EMState, tied: bool
) -> Tuple[EMState, _Space, np.ndarray, bool]:
    """Quasi-Newton search from the EM solution, in unconstrained
    coordinates; EM closes the last digits very slowly."""
    from scipy import optimize

    from ._arima_helpers import near_stationary_point
    from ._smooth_derivs import polish

    space = _Space(best, emission, tied)

    def objective(u: np.ndarray) -> float:
        par, P = space.unpack(u)
        if not np.isfinite(par).all() or not np.isfinite(P).all():
            return 1e10
        ll = forward(emission.log_density(z, par), P, space.initial(P))[0]
        return -ll / z.size if np.isfinite(ll) else 1e10

    u = space.pack(best.par, best.P)
    start = objective(u)
    for _ in range(3):
        res = optimize.minimize(
            objective,
            u,
            method="L-BFGS-B",
            jac="3-point",
            options={"gtol": 1e-9, "ftol": 1e-16, "maxiter": 500},
        )
        if not res.fun < start:
            break
        gain, u, start = start - float(res.fun), np.asarray(res.x), float(res.fun)
        if gain < 1e-13:
            break
    size = float(z.size)

    def negative(v: np.ndarray) -> float:
        return objective(v) * size

    for _ in range(space.k + 1):
        u = polish(
            negative,
            negative,
            lambda v: np.array([-negative(v)]),
            u,
            np.full(u.size, 1e3),
        )
        par, P = space.unpack(u)
        if tied:
            break
        # the likelihood is linear in the initial distribution: its maximum is
        # at a single state, which EM only approaches
        dens = emission.log_density(z, par)
        by_state = [forward(dens, P, e)[0] for e in np.eye(space.k)]
        vertex = np.eye(space.k)[int(np.argmax(by_state))]
        if np.array_equal(vertex, space.delta):
            break
        space.delta = vertex
    delta = space.initial(P)
    ll = forward(emission.log_density(z, par), P, delta)[0]
    flat = near_stationary_point(objective, u, 2e-6)
    return EMState(par, P, delta, ll, best.iterations, flat), space, u, flat


def _assemble(
    z: np.ndarray,
    emission: Emission,
    fit: EMState,
    space: _Space,
    u: np.ndarray,
    flat: bool,
    units: Tuple[float, float],
    n_par: int,
    index: Optional[pd.Index],
    n_seen: int,
) -> HMMResult:
    from ._smooth_derivs import information

    k = space.k
    shift, scale = units

    def negative(v: np.ndarray) -> float:
        par, P = space.unpack(v)
        return -float(forward(emission.log_density(z, par), P, space.initial(P))[0])

    # first steps of 1e-3 in coordinates of order one (the data are
    # standardised), then a fraction of the distance the curvature gives
    H = information(negative, u, np.full(u.size, 1e3))
    step = 1e-5 * np.maximum(np.abs(u), 1.0)
    J = np.column_stack(
        [
            (space.natural(u + h * e) - space.natural(u - h * e)) / (2 * h)
            for h, e in zip(step, np.eye(u.size))
        ]
    )
    try:
        V = np.linalg.inv(H)
        ok = bool(np.isfinite(V).all() and np.linalg.eigvalsh(H).min() > 0)
    except np.linalg.LinAlgError:
        ok = False
    cov = J @ V @ J.T if ok else np.full((J.shape[0], J.shape[0]), np.nan)

    rank = np.argsort(fit.par[0], kind="stable")
    if emission.kind == "gaussian" and np.ptp(fit.par[0]) < 1e-12:
        rank = np.argsort(fit.par[1], kind="stable")
    m = fit.par.shape[0]
    pick = np.concatenate(
        [rank + r * k for r in range(m)] + [m * k + i * k + rank for i in rank]
    )
    factor = np.r_[np.full(m * k, scale), np.ones(k * k)]
    value = space.natural(u)
    value[: m * k] *= scale
    value[:k] += shift
    labels = range(1, k + 1)
    heads = ["rate"] if emission.kind == "poisson" else ["mean", "sigma"]
    names = [f"{h}[{j}]" for h in heads for j in labels]
    names += [f"p[{i}->{j}]" for i in labels for j in labels]
    cov = (cov * np.outer(factor, factor))[np.ix_(pick, pick)]
    P = fit.P[np.ix_(rank, rank)]
    P = np.where(P < _ZERO, 0.0, P)
    P = P / P.sum(axis=1, keepdims=True)
    est = value[pick]
    est[m * k :] = P.ravel()
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(cov))
    se[m * k :][P.ravel() == 0.0] = np.nan
    se[m * k :][P.ravel() == 1.0] = np.nan

    logb = emission.log_density(z, fit.par)
    _, alpha, sc, b = forward(logb, fit.P, fit.delta)
    gamma = backward(alpha, sc, b, fit.P)[0]
    with np.errstate(divide="ignore"):
        path, joint = viterbi(logb, np.log(fit.P), np.log(fit.delta))
    place = np.empty(k, dtype=int)
    place[rank] = np.arange(1, k + 1)
    n = z.size
    idx = index if index is not None else pd.RangeIndex(n)
    cols = pd.Index(labels, name="state")
    jacobian = n_seen * float(np.log(scale))
    ll = fit.loglik - jacobian
    return HMMResult(
        params=pd.Series(est, index=names),
        std_errors=pd.Series(se, index=names),
        transition=pd.DataFrame(P, index=cols, columns=cols),
        stationary=pd.Series(stationary(P), index=cols),
        initial=pd.Series(fit.delta[rank], index=cols),
        filtered=pd.DataFrame(alpha[:, rank], index=idx, columns=cols),
        smoothed=pd.DataFrame(gamma[:, rank], index=idx, columns=cols),
        states=pd.Series(place[path], index=idx, name="state"),
        log_likelihood=ll,
        aic=-2 * ll + 2 * n_par,
        bic=-2 * ll + n_par * float(np.log(n_seen)),
        n=n,
        n_states=k,
        n_params=n_par,
        family=emission.kind,
        converged=flat,
        vcov=pd.DataFrame(cov, index=names, columns=names),
        model_info={
            "initial": "stationary" if space.tied else "free",
            "em_iterations": fit.iterations,
            "path_log_probability": joint - jacobian,
            "n_observed": n_seen,
        },
        _index=index,
    )
