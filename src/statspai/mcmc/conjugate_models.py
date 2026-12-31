"""
One-parameter conjugate models in closed form: ``sp.bayes_conjugate``.

Beta-binomial, Poisson-gamma, exponential-gamma and the normal mean with a
known or an unknown variance, for one sample or one posterior per group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._core import check_conf_level

__all__ = ["bayes_conjugate", "BayesConjugateResult"]

_PARAM = {"binomial": "p", "poisson": "rate", "exponential": "rate", "normal": "mean"}
_PRIOR_NAMES = {
    "binomial": ("a", "b"),
    "poisson": ("shape", "rate"),
    "exponential": ("shape", "rate"),
    "normal": ("mean", "sd"),
    "normal_unknown": ("mean", "n0", "shape", "scale"),
}
#: Jeffreys priors
_JEFFREYS = {
    "binomial": (0.5, 0.5),
    "poisson": (0.5, 0.0),
    "exponential": (0.0, 0.0),
    "normal": (0.0, np.inf),
    "normal_unknown": (0.0, 0.0, -0.5, 0.0),
}


@dataclass
class BayesConjugateResult(ResultProtocolMixin):
    """Exact posterior of a conjugate model (:func:`bayes_conjugate`).

    Attributes
    ----------
    table : pd.DataFrame
        Posterior mean, standard deviation, median and credible interval,
        one row per parameter (and group).
    posterior : dict
        The posterior distribution of each row of ``table`` as a frozen
        scipy distribution.
    posterior_parameters : pd.DataFrame
        The updated parameters of the conjugate family.
    log_marginal_likelihood : float or None
        Log probability of the data under the prior (sum over groups); None
        under an improper prior.

    Examples
    --------
    >>> import statspai as sp
    >>> fit = sp.bayes_conjugate(7, model="binomial", trials=10, prior=(1, 1))
    >>> isinstance(fit, sp.BayesConjugateResult)
    True
    >>> round(fit.prob("p", above=0.5), 4)
    0.8867
    """

    model: str
    table: pd.DataFrame
    posterior: Dict[str, Any]
    posterior_parameters: pd.DataFrame
    log_marginal_likelihood: Optional[float]
    prior: Dict[str, float]
    level: float
    n_obs: int
    _sigma: Optional[float] = field(default=None, repr=False)

    @property
    def params(self) -> pd.Series:
        """Posterior means."""
        return self.table["mean"]

    @property
    def std_errors(self) -> pd.Series:
        """Posterior standard deviations."""
        return self.table["sd"]

    def conf_int(self) -> pd.DataFrame:
        """Equal-tailed credible intervals at ``level``."""
        return self.table[["lower", "upper"]].copy()

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        check_conf_level(conf_level, self.level)
        out = self.table.reset_index().rename(columns={"index": "term"})
        return out.rename(columns={"mean": "estimate", "sd": "std_error"})

    def prob(
        self,
        param: Optional[str] = None,
        above: float = -np.inf,
        below: float = np.inf,
    ) -> float:
        """Posterior probability that a parameter lies in
        ``(above, below)``."""
        name = param if param is not None else str(self.table.index[0])
        if name not in self.posterior:
            raise MethodIncompatibility(
                f"Unknown parameter {name!r}; choose from {list(self.posterior)}."
            )
        d = self.posterior[name]
        return float(d.cdf(below) - d.cdf(above))

    def predictive(self, group: int = 0, trials: int = 1, exposure: float = 1.0) -> Any:
        """Posterior predictive distribution of a new observation, as a
        frozen scipy distribution.

        ``group`` is the position of the group; ``trials`` the number of
        trials of a binomial outcome, ``exposure`` the exposure of a count.
        """
        p = self.posterior_parameters.iloc[group]
        if self.model == "binomial":
            return stats.betabinom(int(trials), p["a"], p["b"])
        if self.model == "poisson":
            return stats.nbinom(p["shape"], p["rate"] / (p["rate"] + exposure))
        if self.model == "exponential":
            return stats.lomax(p["shape"], scale=p["rate"])
        if self._sigma is not None:
            return stats.norm(p["mean"], float(np.hypot(p["sd"], self._sigma)))
        if "sd" in p.index:
            raise MethodIncompatibility(
                "The observations have their own standard errors; pass the one of "
                "the new observation to scipy.stats.norm yourself."
            )
        return stats.t(
            2.0 * p["shape"],
            p["mean"],
            np.sqrt(p["scale"] / p["shape"] * (1.0 + 1.0 / p["n0"])),
        )

    def rvs(self, size: int, seed: Optional[int] = None) -> pd.DataFrame:
        """Independent draws from the posterior of every parameter. Mean and
        variance of a normal sample are drawn from their marginals."""
        rng = np.random.default_rng(seed)
        return pd.DataFrame(
            {k: d.rvs(size=size, random_state=rng) for k, d in self.posterior.items()}
        )

    def summary(self) -> str:
        pct = f"{100 * self.level:g}%"
        prior = ", ".join(f"{k}={v:g}" for k, v in self.prior.items())
        show = self.table.rename(columns={"lower": f"[{pct}", "upper": "interval]"})
        lines = [
            f"Conjugate {self.model} model",
            f"Observations: {self.n_obs}    Prior: {prior}",
        ]
        if self.log_marginal_likelihood is not None:
            lines.append(f"Log marginal likelihood: {self.log_marginal_likelihood:.4f}")
        return "\n".join(
            lines + ["", show.to_string(float_format=lambda v: f"{v:.5g}")]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _fail(text: str, hint: str = "") -> MethodIncompatibility:
    hint = hint or "sp.describe_function('bayes_conjugate') lists the accepted values."
    return MethodIncompatibility(f"sp.bayes_conjugate: {text}", recovery_hint=hint)


def _read_prior(prior: Any, key: str) -> Tuple[Dict[str, float], bool]:
    """The prior's parameters by name, and whether it is proper."""
    names = _PRIOR_NAMES[key]
    if prior is None or (isinstance(prior, str) and prior.lower() == "jeffreys"):
        vals = _JEFFREYS[key]
    elif isinstance(prior, dict):
        if set(prior) != set(names):
            raise _fail(
                f"the prior needs the entries {list(names)}; got {list(prior)}."
            )
        vals = tuple(float(prior[n]) for n in names)
    else:
        try:
            vals = tuple(float(v) for v in prior)
        except (TypeError, ValueError):
            vals = ()
        if len(vals) != len(names):
            raise _fail(
                f"prior must be {len(names)} numbers ({', '.join(names)}), a dict with "
                f"these names, or 'jeffreys'; got {prior!r}."
            )
    out = dict(zip(names, vals))
    given = prior is not None and not isinstance(prior, str)
    positive = [n for n in names if n != "mean"]
    if any(not v >= 0 for n, v in out.items() if n in positive) and given:
        raise _fail(f"{positive} of the prior must not be negative; got {out}.")
    proper = all(0 < out[n] < np.inf for n in positive)
    return out, proper


def _moments(d: Any, level: float) -> List[float]:
    lo = 0.5 * (1.0 - level)
    with np.errstate(invalid="ignore"):
        return [float(d.mean()), float(d.std())] + [
            float(d.ppf(q)) for q in (lo, 0.5, 1.0 - lo)
        ]


def _column(
    value: Any, data: Optional[pd.DataFrame], what: str, size: Optional[int]
) -> np.ndarray:
    if isinstance(value, str):
        if data is None:
            raise _fail(f"{what}={value!r} names a column, so data is needed.")
        check_columns(data, {what: value}, function="sp.bayes_conjugate")
        return np.asarray(data[value].to_numpy(dtype=float))
    arr = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if size is not None and arr.size == 1:
        arr = np.full(size, arr[0])
    if size is not None and arr.size != size:
        raise _fail(f"{what} has {arr.size} values for {size} observations.")
    return arr


@records_provenance("sp.bayes_conjugate")
@accepts_frames
def bayes_conjugate(
    y: Any,
    data: Optional[pd.DataFrame] = None,
    model: str = "binomial",
    *,
    prior: Any = None,
    trials: Any = None,
    exposure: Any = None,
    sigma: Any = None,
    by: Optional[str] = None,
    level: float = 0.95,
) -> BayesConjugateResult:
    """Exact posterior of a one-sample conjugate model.

    Parameters
    ----------
    y : str, number or array
        The outcome: a column of ``data``, or the numbers themselves. For
        ``'binomial'`` 0/1 values, or successes out of ``trials``.
    data : DataFrame, optional
        Rows with a missing value in the columns used are dropped.
    model : {'binomial', 'poisson', 'exponential', 'normal'}, \
default 'binomial'
        ``'binomial'``: ``p ~ Beta(a, b)``. ``'poisson'``: counts with mean
        ``rate * exposure``, ``rate ~ Gamma(shape, rate)``.
        ``'exponential'``: durations with hazard ``rate ~ Gamma(shape,
        rate)``. ``'normal'`` with ``sigma=``: ``mean ~ N(mean, sd^2)``;
        without it: ``variance ~ InvGamma(shape, scale)`` and ``mean |
        variance ~ N(mean, variance / n0)``.
    prior : sequence, dict or 'jeffreys', optional
        The prior's parameters in the order above: ``(a, b)``; ``(shape,
        rate)``, the gamma with mean ``shape / rate``; ``(mean, sd)``; or
        ``(mean, n0, shape, scale)``. Default: the Jeffreys prior,
        ``Beta(1/2, 1/2)``, ``rate^(-1/2)``, ``1 / rate``, a flat mean, and
        ``1 / variance``.
    trials : str, number or array, optional
        Number of trials of each binomial observation; default 1.
    exposure : str, number or array, optional
        Exposure (person-years, area, expected count) of each count.
    sigma : str, number or array, optional
        Known standard deviation of a normal observation. One value per
        observation combines estimates by their standard errors (the
        fixed-effect normal-normal model).
    by : str, optional
        Column of groups; each gets its own posterior under the same prior.
    level : float, default 0.95
        Mass of the equal-tailed credible intervals.

    Returns
    -------
    BayesConjugateResult

    Examples
    --------
    Fourteen events in 20.5 person-years:

    >>> import statspai as sp
    >>> fit = sp.bayes_conjugate(14, model="poisson", exposure=20.5,
    ...                          prior=(2, 4))
    >>> round(float(fit.params["rate"]), 4)
    0.6531
    >>> fit.posterior_parameters.iloc[0].tolist()
    [16.0, 24.5]

    See Also
    --------
    bayes_custom : any other model.
    dirichlet_multinomial : more than two categories.
    """
    key = str(model).lower()
    aliases = {
        "beta-binomial": "binomial",
        "bernoulli": "binomial",
        "poisson-gamma": "poisson",
        "gamma-poisson": "poisson",
        "normal-normal": "normal",
        "gaussian": "normal",
    }
    key = aliases.get(key, key)
    if key not in _PARAM:
        raise _fail(f"model must be one of {list(_PARAM)}; got {model!r}.")
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if data is not None and not isinstance(data, pd.DataFrame):
        raise _fail(f"data must be a pandas DataFrame; got {type(data).__name__}.")
    for nm, val, owner in (
        ("trials", trials, "binomial"),
        ("exposure", exposure, "poisson"),
        ("sigma", sigma, "normal"),
    ):
        if val is not None and key != owner:
            raise _fail(f"{nm}= is for model={owner!r}; got model={key!r}.")
    yy = _column(y, data, "y", None)
    second = {"binomial": trials, "poisson": exposure, "normal": sigma}.get(key)
    known = key != "normal" or sigma is not None
    w = np.ones(yy.size) if second is None else _column(second, data, "second", yy.size)
    if by is not None:
        if data is None:
            raise _fail("by= names a column, so data is needed.")
        check_columns(data, {"by": by}, function="sp.bayes_conjugate")
        groups = data[by].to_numpy()
        if groups.size != yy.size:
            raise _fail(f"by has {groups.size} rows for {yy.size} observations.")
    else:
        groups = np.zeros(yy.size, dtype=int)
    ok = np.isfinite(yy) & np.isfinite(w) & ~pd.isna(groups)
    yy, w, groups = yy[ok], w[ok], groups[ok]
    if yy.size == 0:
        raise DataInsufficient(
            "sp.bayes_conjugate: there is no complete observation.",
            recovery_hint="Check the outcome for missing values.",
        )
    _check_support(key, yy, w, second is not None)
    pr, proper = _read_prior(prior, key if known else "normal_unknown")

    labels = [None] if by is None else list(pd.unique(pd.Series(groups).sort_values()))
    rows: Dict[str, List[float]] = {}
    posterior: Dict[str, Any] = {}
    pars, lml = [], 0.0
    for g in labels:
        sel = np.ones(yy.size, dtype=bool) if g is None else groups == g
        dists, par, ll = _update(key, known, yy[sel], w[sel], pr, proper)
        tag = "" if g is None else f"[{g}]"
        for nm, d in dists.items():
            rows[nm + tag] = _moments(d, level)
            posterior[nm + tag] = d
        pars.append(par)
        lml += ll
    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["mean", "sd", "lower", "median", "upper"]
    )
    one_sigma = sigma is not None and np.ndim(sigma) == 0 and not isinstance(sigma, str)
    return BayesConjugateResult(
        model=key,
        table=table,
        posterior=posterior,
        posterior_parameters=pd.DataFrame(
            pars, index=["all"] if by is None else [str(v) for v in labels]
        ),
        log_marginal_likelihood=float(lml) if proper else None,
        prior=pr,
        level=level,
        n_obs=int(yy.size),
        _sigma=float(sigma) if one_sigma else None,
    )


def _check_support(key: str, y: np.ndarray, w: np.ndarray, given: bool) -> None:
    whole = bool(np.all(y == np.round(y)))
    if key == "binomial" and not (
        whole and np.all(w == np.round(w)) and np.all((y >= 0) & (y <= w))
    ):
        raise _fail(
            "a binomial outcome must be whole numbers between 0 and the number of "
            "trials.",
            "Pass trials= for grouped data.",
        )
    if key == "poisson" and not (whole and np.all(y >= 0)):
        raise _fail("a Poisson outcome must be non-negative whole numbers.")
    if key == "exponential" and not np.all(y > 0):
        raise _fail("exponential durations must be positive.")
    if given and not np.all(w > 0):
        raise _fail("trials, exposure and sigma must be positive.")


def _update(
    key: str,
    known: bool,
    y: np.ndarray,
    w: np.ndarray,
    pr: Dict[str, float],
    proper: bool,
) -> Tuple[Dict[str, Any], Dict[str, float], float]:
    """Posterior distributions, parameters and log marginal likelihood."""
    n, s = y.size, float(y.sum())
    if key == "binomial":
        a, b = pr["a"] + s, pr["b"] + float(w.sum()) - s
        ll = 0.0
        if proper:
            ll = float(
                special.betaln(a, b)
                - special.betaln(pr["a"], pr["b"])
                + np.sum(
                    special.gammaln(w + 1.0)
                    - special.gammaln(y + 1.0)
                    - special.gammaln(w - y + 1.0)
                )
            )
        _need(a > 0 and b > 0)
        return {"p": stats.beta(a, b)}, {"a": a, "b": b}, ll
    if key in ("poisson", "exponential"):
        a0, b0 = pr["shape"], pr["rate"]
        events, time = (s, float(w.sum())) if key == "poisson" else (float(n), s)
        a, b = a0 + events, b0 + time
        _need(a > 0 and b > 0)
        ll = 0.0
        if proper:
            ll = float(
                a0 * np.log(b0)
                - special.gammaln(a0)
                + special.gammaln(a)
                - a * np.log(b)
            )
            if key == "poisson":
                ll += float(np.sum(special.xlogy(y, w) - special.gammaln(y + 1.0)))
        return {"rate": stats.gamma(a, scale=1.0 / b)}, {"shape": a, "rate": b}, ll
    if known:
        prec = float(np.sum(1.0 / w**2))
        p0 = 0.0 if np.isinf(pr["sd"]) else 1.0 / pr["sd"] ** 2
        mean = (p0 * pr["mean"] + float(np.sum(y / w**2))) / (p0 + prec)
        sd = float(1.0 / np.sqrt(p0 + prec))
        ll = 0.0
        if proper:
            # density of the data at any value of the mean, by Bayes' rule
            ll = float(
                np.sum(stats.norm.logpdf(y, mean, w))
                + stats.norm.logpdf(mean, pr["mean"], pr["sd"])
                - stats.norm.logpdf(mean, mean, sd)
            )
        return {"mean": stats.norm(mean, sd)}, {"mean": mean, "sd": sd}, ll
    n0, a0, b0 = pr["n0"], pr["shape"], pr["scale"]
    ybar = float(y.mean())
    ss = float(np.sum((y - ybar) ** 2))
    nn = n0 + n
    mean = (n0 * pr["mean"] + n * ybar) / nn
    a = a0 + 0.5 * n
    b = b0 + 0.5 * ss + 0.5 * n0 * n / nn * (ybar - pr["mean"]) ** 2
    _need(a > 0 and b > 0)
    ll = 0.0
    if proper:
        ll = float(
            special.gammaln(a)
            - special.gammaln(a0)
            + a0 * np.log(b0)
            - a * np.log(b)
            + 0.5 * np.log(n0 / nn)
            - 0.5 * n * np.log(2.0 * np.pi)
        )
    dists = {
        "mean": stats.t(2.0 * a, mean, np.sqrt(b / (a * nn))),
        "variance": stats.invgamma(a, scale=b),
    }
    return dists, {"mean": mean, "n0": nn, "shape": a, "scale": b}, ll


def _need(ok: bool) -> None:
    if not ok:
        raise DataInsufficient(
            "sp.bayes_conjugate: the posterior is improper for a group of these data "
            "under the default prior (no events, or too few observations).",
            recovery_hint="Pass a proper prior=.",
        )
