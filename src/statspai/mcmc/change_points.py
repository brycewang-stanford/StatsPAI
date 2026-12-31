"""
Bayesian change-point models in closed form: ``sp.bayes_changepoint``.

The series is cut into regimes with their own parameter. Under a conjugate
prior the parameter of a regime integrates out, and the sum over all
configurations of the change-points runs by recursion (Barry and Hartigan
1992; Fearnhead 2006), so the posterior of the change-points, the number of
them and the regime parameters are exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._core import check_conf_level

__all__ = ["bayes_changepoint", "BayesChangepointResult"]

_PARAM = {"poisson": "rate", "binomial": "p", "normal": "mean"}


def _fail(text: str, hint: str = "") -> MethodIncompatibility:
    hint = (
        hint or "sp.describe_function('bayes_changepoint') lists the accepted values."
    )
    return MethodIncompatibility(f"sp.bayes_changepoint: {text}", recovery_hint=hint)


class _Segments:
    """Sufficient statistics and marginal likelihood of every stretch
    ``s <= i < t`` of the series."""

    def __init__(
        self, model: str, y: np.ndarray, w: np.ndarray, prior: Tuple[float, ...]
    ) -> None:
        self.model, self.prior, self.n = model, prior, y.size
        zero = np.zeros(1)
        self.cy = np.concatenate([zero, np.cumsum(y)])
        self.cw = np.concatenate([zero, np.cumsum(w)])
        self.cyy = np.concatenate([zero, np.cumsum(y * y)])
        if model == "poisson":
            self.const = float(np.sum(special.xlogy(y, w) - special.gammaln(y + 1.0)))
        elif model == "binomial":
            self.const = float(
                np.sum(
                    special.gammaln(w + 1.0)
                    - special.gammaln(y + 1.0)
                    - special.gammaln(w - y + 1.0)
                )
            )
        else:
            self.const = -0.5 * y.size * float(np.log(2.0 * np.pi))

    def parameters(self, s: Any, t: Any) -> Tuple[np.ndarray, ...]:
        """Parameters of the posterior of the regime covering ``[s, t)``."""
        sy, sw = self.cy[t] - self.cy[s], self.cw[t] - self.cw[s]
        if self.model == "poisson":
            return self.prior[0] + sy, self.prior[1] + sw
        if self.model == "binomial":
            return self.prior[0] + sy, self.prior[1] + sw - sy
        m0, n0, a0, b0 = self.prior
        m = np.asarray(t) - np.asarray(s)
        ybar = sy / np.maximum(m, 1)
        ss = np.maximum(self.cyy[t] - self.cyy[s] - m * ybar**2, 0.0)
        b = b0 + 0.5 * ss + 0.5 * n0 * m / (n0 + m) * (ybar - m0) ** 2
        return (n0 * m0 + sy) / (n0 + m), n0 + m, a0 + 0.5 * m, b

    def log_marginal(self, s: Any, t: Any) -> np.ndarray:
        par = self.parameters(s, t)
        if self.model == "poisson":
            a0, b0 = self.prior
            return np.asarray(
                a0 * np.log(b0)
                - special.gammaln(a0)
                + special.gammaln(par[0])
                - par[0] * np.log(par[1])
            )
        if self.model == "binomial":
            return np.asarray(
                special.betaln(par[0], par[1]) - special.betaln(*self.prior)
            )
        _, n0, a0, b0 = self.prior
        return np.asarray(
            special.gammaln(par[2])
            - special.gammaln(a0)
            + a0 * np.log(b0)
            - par[2] * np.log(par[3])
            + 0.5 * np.log(n0 / par[1])
        )

    def distribution(self, par: Sequence[Any]) -> Any:
        """Posterior of the regime parameter as scipy distributions."""
        if self.model == "poisson":
            return stats.gamma(par[0], scale=1.0 / np.asarray(par[1]))
        if self.model == "binomial":
            return stats.beta(par[0], par[1])
        return stats.t(
            2.0 * np.asarray(par[2]), par[0], np.sqrt(par[3] / (par[2] * par[1]))
        )


@dataclass
class BayesChangepointResult(ResultProtocolMixin):
    """Exact posterior of a change-point model (:func:`bayes_changepoint`).

    Attributes
    ----------
    table : pd.DataFrame
        Posterior of the parameter of each regime, ``rate1``, ``rate2``, ...
    change_points : pd.DataFrame
        One row per change: the first period of the new regime, its most
        probable value with that probability, the posterior median and the
        equal-tailed credible interval (in the units of ``time``).
    n_changes : int
        Number of changes the two tables condition on.
    n_changes_posterior : pd.Series or None
        Posterior probability of each number of changes that was compared.
    log_marginal_likelihood : float
        For ``n_changes`` changes.

    Examples
    --------
    >>> import statspai as sp
    >>> y = [5, 4, 6, 5, 7, 4, 1, 0, 2, 1, 1, 0, 1]
    >>> fit = sp.bayes_changepoint(y, prior=(1, 0.5))
    >>> isinstance(fit, sp.BayesChangepointResult)
    True
    >>> int(fit.change_points["mode"].iloc[0])
    6
    """

    model: str
    table: pd.DataFrame
    change_points: pd.DataFrame
    n_changes: int
    n_changes_posterior: Optional[pd.Series]
    log_marginal_likelihood: float
    log_marginal_likelihoods: pd.Series
    prior: Dict[str, Any]
    level: float
    n_obs: int
    time: np.ndarray
    _seg: Any = field(default=None, repr=False)
    _fwd: Any = field(default=None, repr=False)
    _bwd: Any = field(default=None, repr=False)
    _logd: Any = field(default=None, repr=False)

    @property
    def params(self) -> pd.Series:
        """Posterior means of the regime parameters."""
        return self.table["mean"]

    @property
    def std_errors(self) -> pd.Series:
        """Posterior standard deviations."""
        return self.table["sd"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        check_conf_level(conf_level, self.level)
        out = self.table.reset_index().rename(columns={"index": "term"})
        return out.rename(columns={"mean": "estimate", "sd": "std_error"})

    def probabilities(self) -> pd.DataFrame:
        """Posterior probability that a regime starts at each period: one
        column per change, rows indexed by ``time``."""
        pmf = _start_pmf(self._fwd, self._bwd)
        cols = [f"change{j + 1}" for j in range(self.n_changes)]
        return pd.DataFrame(pmf.T, index=self.time, columns=cols)

    def regimes(self) -> pd.DataFrame:
        """Posterior probability of each regime at each period."""
        start = _start_pmf(self._fwd, self._bwd)
        reached = np.vstack([np.ones(self.n_obs), np.cumsum(start, axis=1)])
        prob = reached - np.vstack([reached[1:], np.zeros(self.n_obs)])
        cols = [f"regime{j + 1}" for j in range(self.n_changes + 1)]
        return pd.DataFrame(np.clip(prob.T, 0.0, 1.0), index=self.time, columns=cols)

    def fitted(self) -> pd.Series:
        """Posterior mean of the parameter in force at each period."""
        n, total = self.n_obs, np.zeros(self.n_obs + 1)
        for j in range(self.n_changes + 1):
            s, t, w = _segment_weights(self._fwd, self._bwd, self._logd, j)
            mean = np.asarray(
                self._seg.distribution(self._seg.parameters(s, t)).mean(), dtype=float
            )
            np.add.at(total, s, w * mean)
            np.add.at(total, t, -w * mean)
        return pd.Series(np.cumsum(total)[:n], index=self.time, name="fitted")

    def rvs(self, size: int, seed: Optional[int] = None) -> pd.DataFrame:
        """Independent draws of change-points and regime parameters."""
        rng = np.random.default_rng(seed)
        m, n = self.n_changes, self.n_obs
        cuts = np.zeros((size, m + 2), dtype=int)
        cuts[:, -1] = n
        # backwards: the start of regime j given its end
        for j in range(m, 0, -1):
            for t in np.unique(cuts[:, j + 1]):
                rows = np.flatnonzero(cuts[:, j + 1] == t)
                s = np.arange(t)
                lw = self._fwd[j, s] + self._logd(s, np.full(t, t), j == m)
                lw = lw + self._seg.log_marginal(s, np.full(t, t))
                p = np.exp(lw - special.logsumexp(lw))
                cuts[rows, j] = rng.choice(t, size=rows.size, p=p / p.sum())
        out: Dict[str, Any] = {}
        for j in range(m + 1):
            par = self._seg.parameters(cuts[:, j], cuts[:, j + 1])
            out[str(self.table.index[j])] = self._seg.distribution(par).rvs(
                random_state=rng
            )
        for j in range(1, m + 1):
            out[f"change{j}"] = self.time[cuts[:, j]]
        return pd.DataFrame(out)

    def summary(self) -> str:
        pct = f"{100 * self.level:g}%"
        show = self.table.rename(columns={"lower": f"[{pct}", "upper": "interval]"})
        lines = [
            f"Bayesian change-point model ({self.model})",
            f"Observations: {self.n_obs}    Changes: {self.n_changes}    "
            f"Log marginal likelihood: {self.log_marginal_likelihood:.4f}",
            "",
            show.to_string(float_format=lambda v: f"{v:.5g}"),
        ]
        if self.n_changes:
            lines += ["", "First period of the new regime", ""]
            lines.append(self.change_points.to_string())
        if self.n_changes_posterior is not None:
            lines += ["", "Posterior probability of the number of changes", ""]
            lines.append(
                self.n_changes_posterior.to_string(float_format=lambda v: f"{v:.4f}")
            )
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


# --------------------------------------------------------------------------
# recursions
# --------------------------------------------------------------------------


def _recursions(
    seg: _Segments, logd: Callable[..., np.ndarray], m: int
) -> Tuple[np.ndarray, np.ndarray]:
    """``fwd[j, t]``: log probability of ``y[:t]`` with regimes ``0..j-1``
    filling ``[0, t)``; ``bwd[j, s]``: of ``y[s:]`` with regimes ``j..m``
    filling ``[s, n)``."""
    n = seg.n
    fwd = np.full((m + 2, n + 1), -np.inf)
    bwd = np.full((m + 2, n + 1), -np.inf)
    fwd[0, 0] = 0.0
    bwd[m + 1, n] = 0.0
    inner = np.full((n + 1, n + 1), -np.inf)
    last = np.full((n + 1, n + 1), -np.inf)
    s, t = np.triu_indices(n + 1, 1)
    lm = seg.log_marginal(s, t)
    inner[s, t] = lm + logd(s, t, False)
    last[s, t] = lm + logd(s, t, True)
    for j in range(1, m + 2):
        step = last if j == m + 1 else inner
        fwd[j] = special.logsumexp(fwd[j - 1][:, None] + step, axis=0)
    for j in range(m, -1, -1):
        step = last if j == m else inner
        bwd[j] = special.logsumexp(bwd[j + 1][None, :] + step, axis=1)
    return fwd, bwd


def _start_pmf(fwd: np.ndarray, bwd: np.ndarray) -> np.ndarray:
    """``P(regime j starts at t)``, changes by periods."""
    m, n = fwd.shape[0] - 2, fwd.shape[1] - 1
    total = fwd[m + 1, n]
    return np.asarray(np.exp(fwd[1 : m + 1, :n] + bwd[1 : m + 1, :n] - total))


def _segment_weights(
    fwd: np.ndarray, bwd: np.ndarray, logd: Any, j: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior probability of each stretch ``[s, t)`` for regime ``j``."""
    m, n = fwd.shape[0] - 2, fwd.shape[1] - 1
    s, t = np.triu_indices(n + 1, 1)
    a, b = fwd[j][s], bwd[j + 1][t]
    ok = np.isfinite(a) & np.isfinite(b)
    s, t = s[ok], t[ok]
    lw = a[ok] + b[ok] + logd(s, t, j == m) + logd.seg.log_marginal(s, t)
    w = np.exp(lw - fwd[m + 1, n])
    keep = w > 1e-14
    return s[keep], t[keep], w[keep] / w[keep].sum()


class _Durations:
    """Log prior weight of a regime of length ``t - s``."""

    def __init__(self, seg: _Segments, beta: Optional[Tuple[float, float]]) -> None:
        self.seg, self.beta = seg, beta

    def __call__(self, s: Any, t: Any, last: bool) -> np.ndarray:
        d = np.asarray(t) - np.asarray(s)
        if self.beta is None:
            return np.zeros(d.shape)
        # Chib (1998): stay with probability p ~ Beta(a, b), integrated out
        # and the last regime absorbs: it weighs nothing
        if last:
            return np.zeros(d.shape)
        a, b = self.beta
        return np.asarray(special.betaln(a + d - 1.0, b + 1.0) - special.betaln(a, b))


def _log_configurations(n: int, m: int, beta: Any) -> float:
    """Log normaliser of the prior over sets of change-points: their number
    ``C(n - 1, m)`` under the uniform prior, the probability that all ``m``
    changes happen within ``n`` periods under the Markov prior."""
    if beta is not None:
        d = np.arange(1, n)
        step = special.betaln(beta[0] + d - 1.0, beta[1] + 1.0)
        step = np.exp(step - special.betaln(*beta))
        reach = np.ones(n)  # P(m changes within k periods), k = 1..n
        for _ in range(m):
            reach = np.r_[0.0, np.convolve(step, reach)[: n - 1]]
        return float(np.log(reach[-1]))
    return float(special.gammaln(n) - special.gammaln(m + 1.0) - special.gammaln(n - m))


def _mixture_summary(
    seg: _Segments, s: np.ndarray, t: np.ndarray, w: np.ndarray, level: float
) -> List[float]:
    """Moments and quantiles of a regime parameter over its stretches."""
    d = seg.distribution(seg.parameters(s, t))
    mean_s, var_s = np.asarray(d.mean(), float), np.asarray(d.var(), float)
    mean = float(w @ mean_s)
    var = float(w @ (var_s + (mean_s - mean) ** 2))
    lo = 0.5 * (1.0 - level)
    out = [mean, float(np.sqrt(var))]
    for q in (lo, 0.5, 1.0 - lo):
        ends = np.asarray(d.ppf(q), dtype=float)
        a, b = float(ends.min()), float(ends.max())
        if b - a <= 1e-12 * max(1.0, abs(b)):
            out.append(a)
            continue
        out.append(
            float(optimize.brentq(lambda v: float(w @ d.cdf(v)) - q, a, b, xtol=1e-12))
        )
    return out


@records_provenance("sp.bayes_changepoint")
@accepts_frames
def bayes_changepoint(
    y: Any,
    data: Optional[pd.DataFrame] = None,
    model: str = "poisson",
    *,
    n_changes: Union[int, Sequence[int]] = 1,
    prior: Optional[Sequence[float]] = None,
    change_prior: Any = "uniform",
    exposure: Any = None,
    trials: Any = None,
    time: Optional[str] = None,
    level: float = 0.95,
) -> BayesChangepointResult:
    """Exact Bayesian change-point analysis of one series.

    Parameters
    ----------
    y : str or array
        The series in time order: a column of ``data`` or the values.
    data : DataFrame, optional
    model : {'poisson', 'binomial', 'normal'}, default 'poisson'
        Counts with a piecewise constant rate, successes with a piecewise
        constant probability, or normal values whose mean and variance both
        change.
    n_changes : int or sequence of int, default 1
        Number of changes. With several values, e.g. ``range(5)``, the
        result compares them under equal prior probabilities and reports the
        most probable one.
    prior : sequence of float, optional
        Prior of every regime's parameter. ``'poisson'``: ``(shape, rate)``
        of a gamma. ``'binomial'``: ``(a, b)`` of a beta. ``'normal'``:
        ``(mean, n0, shape, scale)``, ``variance ~ InvGamma(shape, scale)``
        and ``mean | variance ~ N(mean, variance / n0)``. Default: one
        observation's worth of information centred at the whole series,
        ``(ybar, 1)`` per unit of exposure, ``(1, 1)``, and ``(ybar, 1, 1,
        var(y))``. The number of changes depends on this prior; state yours.
    change_prior : 'uniform' or (a, b), default 'uniform'
        ``'uniform'``: every set of change-points has the same probability.
        ``(a, b)``: the Markov prior of Chib (1998), in which a regime
        continues with probability ``p ~ Beta(a, b)`` and the last one until
        the end, as in R ``MCMCpack::MCMCpoissonChange``. The prior is
        conditioned on all changes happening inside the sample, so the log
        marginal likelihood exceeds Chib's by minus the log probability of
        that event.
    exposure : str or array, optional
        Exposure of each count.
    trials : str or array, optional
        Trials of each binomial observation; default 1.
    time : str or array, optional
        Labels of the periods. Rows are sorted by it. Default ``0, 1, ...``
    level : float, default 0.95

    Returns
    -------
    BayesChangepointResult

    Notes
    -----
    A change-point is the first period of the new regime; references that
    report the last period of the old one differ by one. Cost and memory
    grow with the square of the length of the series.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"year": np.arange(1901, 1961)})
    >>> df["events"] = rng.poisson(np.where(df["year"] < 1930, 4.0, 1.0))
    >>> fit = sp.bayes_changepoint("events", df, time="year", prior=(1, 0.5),
    ...                            n_changes=range(4))
    >>> fit.n_changes
    1
    >>> round(float(fit.n_changes_posterior.sum()), 6)
    1.0

    References
    ----------
    chib1998estimation, fearnhead2006exact, barry1992product
    """
    key = {"gaussian": "normal", "bernoulli": "binomial"}.get(
        str(model).lower(), str(model).lower()
    )
    if key not in _PARAM:
        raise _fail(f"model must be one of {list(_PARAM)}; got {model!r}.")
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if exposure is not None and key != "poisson":
        raise _fail("exposure= is for model='poisson'.")
    if trials is not None and key != "binomial":
        raise _fail("trials= is for model='binomial'.")

    def column(v: Any, what: str) -> np.ndarray:
        if isinstance(v, str):
            if not isinstance(data, pd.DataFrame):
                raise _fail(f"{what}={v!r} names a column, so data is needed.")
            check_columns(data, {what: v}, function="sp.bayes_changepoint")
            return np.asarray(data[v].to_numpy())
        return np.atleast_1d(np.asarray(v)).ravel()

    yy = column(y, "y").astype(float)
    n = yy.size
    second = exposure if key == "poisson" else trials
    w = np.ones(n) if second is None else column(second, "exposure").astype(float)
    when = np.arange(n) if time is None else column(time, "time")
    if w.size != n or when.size != n:
        raise _fail("y, exposure / trials and time must have the same length.")
    if not (np.isfinite(yy).all() and np.isfinite(w).all()):
        raise DataInsufficient(
            "sp.bayes_changepoint: the series has missing values.",
            recovery_hint="A change-point needs every period; drop or fill them.",
        )
    if time is not None:
        if pd.Series(when).duplicated().any() or pd.isna(when).any():
            raise _fail("time has repeated or missing values; pass one series.")
        order = np.argsort(when, kind="stable")
        yy, w, when = yy[order], w[order], when[order]
    whole = bool(np.all(yy == np.round(yy)))
    if key == "poisson" and not (whole and np.all(yy >= 0) and np.all(w > 0)):
        raise _fail("a Poisson series needs whole numbers >= 0 and exposure > 0.")
    if key == "binomial" and not (whole and np.all((yy >= 0) & (yy <= w))):
        raise _fail("a binomial series needs whole numbers between 0 and trials.")

    many = not isinstance(n_changes, (int, np.integer))
    given: Any = n_changes
    counts = [int(v) for v in given] if many else [int(given)]
    if not counts or min(counts) < 0 or len(set(counts)) != len(counts):
        raise _fail(f"n_changes must be non-negative whole numbers; got {n_changes!r}.")
    if max(counts) + 1 > n // 2:
        raise DataInsufficient(
            f"sp.bayes_changepoint: {n} periods are too few for {max(counts)} changes.",
            recovery_hint="Ask for fewer changes; every regime needs a period.",
        )
    if n > 5000:
        raise _fail(
            f"{n} periods; the exact recursions need memory of order n^2 and stop at "
            "5000.",
            "Aggregate the series to longer periods.",
        )
    beta: Optional[Tuple[float, float]] = None
    if not (isinstance(change_prior, str) and change_prior.lower() == "uniform"):
        try:
            a, b = (float(v) for v in change_prior)
        except (TypeError, ValueError):
            a = b = -1.0
        if not (a > 0 and b > 0):
            raise _fail(
                "change_prior must be 'uniform' or two positive numbers (a, b); got "
                f"{change_prior!r}."
            )
        beta = (a, b)
    pr = _regime_prior(key, prior, yy, w)
    seg = _Segments(key, yy, w, pr)
    logd = _Durations(seg, beta)
    fits: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    lml = {}
    for m in counts:
        fits[m] = _recursions(seg, logd, m)
        lml[m] = (
            float(fits[m][0][m + 1, n]) - _log_configurations(n, m, beta) + seg.const
        )
    ll = pd.Series(lml, name="log_marginal_likelihood")
    ll.index.name = "n_changes"
    best = int(ll.idxmax())
    post = None
    if len(counts) > 1:
        post = np.exp(ll - special.logsumexp(ll.to_numpy())).rename("probability")
    fwd, bwd = fits[best]
    name = _PARAM[key]
    rows = {
        f"{name}{j + 1}": _mixture_summary(
            seg, *_segment_weights(fwd, bwd, logd, j), level
        )
        for j in range(best + 1)
    }
    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["mean", "sd", "lower", "median", "upper"]
    )
    pmf = _start_pmf(fwd, bwd)
    lo = 0.5 * (1.0 - level)
    cps = []
    for j in range(best):
        cum = np.cumsum(pmf[j])
        at = [when[min(int(np.searchsorted(cum, q)), n - 1)] for q in (lo, 0.5, 1 - lo)]
        top = int(np.argmax(pmf[j]))
        cps.append([when[top], float(pmf[j][top]), at[1], at[0], at[2]])
    return BayesChangepointResult(
        model=key,
        table=table,
        change_points=pd.DataFrame(
            cps,
            index=[f"change{j + 1}" for j in range(best)],
            columns=["mode", "mode_probability", "median", "lower", "upper"],
        ),
        n_changes=best,
        n_changes_posterior=post,
        log_marginal_likelihood=float(ll[best]),
        log_marginal_likelihoods=ll,
        prior={
            "regime": pr,
            "change_points": "uniform" if beta is None else f"Markov, Beta{beta}",
        },
        level=level,
        n_obs=n,
        time=when,
        _seg=seg,
        _fwd=fwd,
        _bwd=bwd,
        _logd=logd,
    )


def _regime_prior(
    key: str, prior: Any, y: np.ndarray, w: np.ndarray
) -> Tuple[float, ...]:
    size = 4 if key == "normal" else 2
    if prior is None:
        if key == "poisson":
            rate = max(float(y.sum() / w.sum()), 1e-3)
            unit = float(w.mean())
            return rate * unit, unit
        if key == "binomial":
            return 1.0, 1.0
        v = float(np.var(y, ddof=1))
        if not v > 0:
            raise DataInsufficient(
                "sp.bayes_changepoint: the series does not vary.",
                recovery_hint="A constant series has no change; check the column.",
            )
        return float(y.mean()), 1.0, 1.0, v
    try:
        vals = tuple(float(v) for v in prior)
    except (TypeError, ValueError):
        vals = ()
    pos = vals[1:] if key == "normal" else vals
    if len(vals) != size or not all(0 < v < np.inf for v in pos):
        raise _fail(
            f"prior must be {size} numbers for model={key!r}, positive except the mean "
            f"of a normal; got {prior!r}.",
            "An improper prior leaves the number of changes undefined.",
        )
    return vals
