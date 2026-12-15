"""
Default Bayes factors for the standard tests: ``sp.bf_ttest``,
``sp.bf_correlation``, ``sp.bf_contingency``, ``sp.bf_anova`` and
``sp.bf_regression``.

The conventions (prior families, prior scales, sampling plans) are those of
the R package ``BayesFactor``. Integrals over one or two parameters are done by
quadrature instead of simulation, so most results carry no Monte Carlo error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd
from scipy import special

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from . import _jzs as J

__all__ = [
    "bf_ttest",
    "bf_correlation",
    "bf_contingency",
    "BayesFactorTestResult",
]

_T_SCALE = {"medium": np.sqrt(2) / 2, "wide": 1.0, "ultrawide": np.sqrt(2)}
_R_SCALE = {"medium": 1 / 3, "wide": 1 / np.sqrt(3), "ultrawide": 1.0}
_F_SCALE = {"medium": 0.5, "wide": np.sqrt(2) / 2, "ultrawide": 1.0}
_C_SCALE = {"medium": np.sqrt(2) / 4, "wide": 0.5, "ultrawide": np.sqrt(2) / 2}
_INF = float("inf")


@dataclass
class BayesFactorTestResult(ResultProtocolMixin):
    """Bayes factors of one test or of a set of models.

    Attributes
    ----------
    models : pd.DataFrame
        One row per alternative: ``log_bf`` and ``bf`` against ``null``, the
        relative numerical ``error``, and the posterior probability when
        every row and the null have equal prior probability.
    null : str
        The hypothesis or model in the denominator.
    effect : pd.DataFrame
        Posterior of the effect (standardised mean difference or
        correlation) under the first alternative; empty otherwise.

    Examples
    --------
    >>> import statspai as sp
    >>> x = [0.8, 1.9, -0.3, 1.1, 2.4, 0.6, 1.5, 0.2]
    >>> out = sp.bf_ttest(x)
    >>> isinstance(out, sp.BayesFactorTestResult)
    True
    >>> round(out.bf10, 3)
    5.029
    """

    test: str
    models: pd.DataFrame
    null: str
    effect: pd.DataFrame
    n_obs: int
    settings: Dict[str, Any] = field(default_factory=dict)
    statistic: Dict[str, float] = field(default_factory=dict)

    @property
    def bf10(self) -> float:
        """Bayes factor of the first alternative against the null."""
        return float(self.models["bf"].iloc[0])

    @property
    def log_bf10(self) -> float:
        return float(self.models["log_bf"].iloc[0])

    @property
    def bf01(self) -> float:
        """Bayes factor of the null against the first alternative."""
        return float(np.exp(-self.log_bf10))

    def posterior_probability(
        self, prior: Union[float, Sequence[float]] = 0.5
    ) -> pd.Series:
        """Posterior probabilities of the null and the alternatives.

        Parameters
        ----------
        prior : float or sequence, default 0.5
            Prior probability of the null, the rest shared equally by the
            alternatives; or the probabilities of the null and of every
            alternative in turn.
        """
        k = len(self.models)
        p = (
            np.append(prior, np.full(k, (1.0 - float(np.squeeze(prior))) / k))
            if np.isscalar(prior)
            else np.asarray(prior, dtype=float)
        )
        if p.shape != (k + 1,) or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-8:
            raise MethodIncompatibility(
                f"posterior_probability: prior must be a probability of the null or "
                f"{k + 1} probabilities that sum to one."
            )
        with np.errstate(divide="ignore"):
            lp = np.log(p) + np.append(0.0, self.models["log_bf"].to_numpy())
        return pd.Series(
            np.exp(lp - special.logsumexp(lp)),
            index=[self.null, *self.models.index],
            name="probability",
        )

    def bf(self, model: str, against: Optional[str] = None) -> float:
        """Bayes factor of one row against another row or the null."""

        def look(name: str) -> float:
            if name == self.null:
                return 0.0
            if name not in self.models.index:
                raise MethodIncompatibility(
                    f"bf: no model {name!r}; have {[self.null, *self.models.index]}."
                )
            return float(self.models.loc[name, "log_bf"])

        return float(np.exp(look(model) - look(against or self.null)))

    def inclusion(self) -> pd.DataFrame:
        """Evidence for each term across matched models (``bf_anova`` and
        ``bf_regression``): the models with the term and no higher-order
        interaction of it, against the same models without it, all models
        being equally likely beforehand."""
        sets = self.settings.get("term_sets")
        if not sets:
            raise MethodIncompatibility(
                "inclusion() needs a result of bf_anova or bf_regression that "
                "compares several models.",
                recovery_hint="Call bf_anova(models='hierarchical') or "
                "bf_regression(models='all').",
            )
        always = frozenset(self.settings.get("always", ()))
        logs = {frozenset(always): 0.0}
        for s, v in zip(sets, self.models["log_bf"]):
            logs[frozenset(s)] = float(v)
        rows = {}
        terms = sorted({t for s in sets for t in s} - always, key=_order)
        for t in terms:
            parts = set(t.split(":"))
            higher = {u for s in sets for u in s if parts < set(u.split(":"))}
            with_t = [s for s in logs if t in s and not (s & higher)]
            base = [s - {t} for s in with_t if (s - {t}) in logs]
            with_t = [s for s in with_t if (s - {t}) in logs]
            if not with_t:
                continue
            v = float(
                special.logsumexp([logs[s] for s in with_t])
                - special.logsumexp([logs[s] for s in base])
            )
            rows[t] = {"log_bf": v, "bf": float(np.exp(v)), "n_models": len(with_t)}
        return pd.DataFrame(rows).T

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        # Bayes factors have no interval, so conf_level changes nothing
        out = self.models.reset_index(names="term")
        return out.rename(columns={"log_bf": "estimate"})

    def summary(self) -> str:
        def show(f: pd.DataFrame) -> str:
            return str(f.to_string(float_format=lambda v: f"{v:.5g}"))

        lines = [
            f"Bayes factors: {self.test}",
            f"Observations: {self.n_obs}    Against: {self.null}",
        ]
        if self.settings.get("prior"):
            lines.append(f"Prior: {self.settings['prior']}")
        if self.statistic:
            lines.append("  ".join(f"{k} = {v:.5g}" for k, v in self.statistic.items()))
        lines += ["", show(self.models)]
        if len(self.effect):
            lines += ["", "Posterior of the effect under the alternative", ""]
            lines.append(show(self.effect))
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _order(t: str) -> Tuple[int, str]:
    return t.count(":"), t


def _fail(fn: str, text: str, hint: str = "") -> MethodIncompatibility:
    hint = hint or f"sp.describe_function('{fn}') lists the accepted values."
    return MethodIncompatibility(f"sp.{fn}: {text}", recovery_hint=hint)


def _scale(fn: str, scale: Any, table: Dict[str, float], name: str = "scale") -> float:
    if isinstance(scale, str):
        if scale in table:
            return float(table[scale])
    elif (
        np.isscalar(scale)
        and np.isfinite(float(cast(float, scale)))
        and float(cast(float, scale)) > 0
    ):
        return float(cast(float, scale))
    raise _fail(fn, f"{name} must be positive or one of {list(table)}; got {scale!r}.")


def _interval(
    fn: str, alternative: str, null_interval: Any, low: float, high: float
) -> Tuple[float, float, bool]:
    if alternative not in ("two-sided", "greater", "less"):
        raise _fail(
            fn,
            "alternative must be 'two-sided', 'greater' or 'less'; got "
            f"{alternative!r}.",
        )
    if null_interval is not None:
        if alternative != "two-sided":
            raise _fail(fn, "give alternative= or interval=, not both.")
        try:
            lo, hi = (float(v) for v in null_interval)
        except (TypeError, ValueError):
            raise _fail(fn, "interval must be a pair (low, high).") from None
        if not (low <= lo < hi <= high or (lo < hi and low == -_INF)):
            raise _fail(fn, f"interval must lie within [{low}, {high}], low < high.")
        return lo, hi, True
    if alternative == "greater":
        return 0.0, high, True
    if alternative == "less":
        return low, 0.0, True
    return low, high, False


def _col(fn: str, v: Any, data: Optional[pd.DataFrame], name: str) -> np.ndarray:
    if isinstance(v, str):
        if data is None or v not in data.columns:
            raise _fail(fn, f"{name}={v!r} is not a column of data.")
        v = data[v]
    try:
        out = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        raise _fail(fn, f"{name} must be numeric.") from None
    if out.ndim != 1:
        raise _fail(fn, f"{name} must be one column of numbers.")
    return out


def _models(rows: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    out = pd.DataFrame(rows, index=["log_bf", "error"]).T
    with np.errstate(over="ignore"):
        out.insert(1, "bf", np.exp(out["log_bf"]))
    lp = np.append(0.0, out["log_bf"].to_numpy())
    out["probability"] = np.exp(lp - special.logsumexp(lp))[1:]
    return out


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")


@records_provenance("sp.bf_ttest")
def bf_ttest(
    x: Any,
    y: Any = None,
    *,
    data: Optional[pd.DataFrame] = None,
    group: Optional[str] = None,
    paired: bool = False,
    mu: float = 0.0,
    scale: Union[str, float] = "medium",
    alternative: str = "two-sided",
    interval: Optional[Sequence[float]] = None,
    level: float = 0.95,
) -> BayesFactorTestResult:
    """Default (JZS) Bayes factor for one-sample, paired and two-sample t tests.

    The effect size ``delta = (mean - mu) / sigma`` (or the difference in
    means over the common ``sigma``) is zero under the null and has a Cauchy
    prior with the given scale under the alternative; the mean and variance
    have the prior ``1 / sigma^2``. Counterpart of ``ttestBF`` in R's
    ``BayesFactor``.

    Parameters
    ----------
    x : array or column name
        The sample, or the outcome when ``group`` is given.
    y : array or column name, optional
        Second sample.
    data : pd.DataFrame, optional
    group : str, optional
        Column of ``data`` with two values; the first in sorted order is
        sample one.
    paired : bool, default False
        Test the mean of ``x - y``.
    mu : float, default 0
        Mean under the null (one-sample and paired tests).
    scale : {'medium', 'wide', 'ultrawide'} or float, default 'medium'
        Scale of the Cauchy prior on the effect size: ``sqrt(2)/2``, 1,
        ``sqrt(2)``.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
        One-sided alternatives cut the prior at zero. The result then also
        holds the opposite side.
    interval : (low, high), optional
        Cut the prior of the effect size to this interval instead; the
        second row is its complement.
    level : float, default 0.95
        Mass of the credible interval of the effect size.

    Returns
    -------
    BayesFactorTestResult

    Notes
    -----
    Rows with a missing value are dropped (pairwise when paired).

    Examples
    --------
    Student's sleep data, as in the manual of the R package:

    >>> import statspai as sp
    >>> a = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]
    >>> b = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
    >>> out = sp.bf_ttest(a, b, paired=True)
    >>> round(out.bf10, 3)
    17.259
    >>> round(sp.bf_ttest(a, b, paired=True, alternative="less").bf10, 3)
    34.417

    References
    ----------
    rouder2009bayesian, morey2011bayes
    """
    fn = "bf_ttest"
    _check_level(level)
    r = _scale(fn, scale, _T_SCALE)
    if group is not None:
        if y is not None or paired:
            raise _fail(fn, "group= replaces y= and cannot be paired.")
        if data is None or group not in data.columns:
            raise _fail(fn, f"group={group!r} is not a column of data.")
        both = _col(fn, x, data, "x")
        g = data[group]
        values = sorted(g.dropna().unique())
        if len(values) != 2:
            raise _fail(fn, f"group must have two values; got {len(values)}.")
        one, two = both[(g == values[0]).to_numpy()], both[(g == values[1]).to_numpy()]
    else:
        one = _col(fn, x, data, "x")
        two = None if y is None else _col(fn, y, data, "y")
    if paired:
        if two is None or len(one) != len(two):
            raise _fail(fn, "paired=True needs x and y of the same length.")
        one, two = one - two, None
    if two is not None and mu != 0.0:
        raise _fail(fn, "mu is for one-sample and paired tests.")
    one = one[np.isfinite(one)]
    if two is not None:
        two = two[np.isfinite(two)]
    if min(len(one), len(one) if two is None else len(two)) < 2:
        raise DataInsufficient(
            "sp.bf_ttest: each sample needs at least two observations.",
            recovery_hint="Check for missing values.",
        )
    if two is None:
        n_eff, nu = float(len(one)), len(one) - 1.0
        diff = float(one.mean()) - mu
        var = float(one.var(ddof=1))
        n_obs = len(one)
    else:
        a, b = len(one), len(two)
        n_eff, nu = a * b / (a + b), a + b - 2.0
        diff = float(one.mean() - two.mean())
        var = float(one.var(ddof=1) * (a - 1) + two.var(ddof=1) * (b - 1)) / nu
        n_obs = a + b
    if var <= 1e-28 * max(diff * diff, 1e-300) or var == 0.0:
        raise DataInsufficient(
            "sp.bf_ttest: the observations do not vary.",
            recovery_hint="The t statistic is undefined for constant data.",
        )
    t = diff / np.sqrt(var / n_eff)
    lo, hi, cut = _interval(fn, alternative, interval, -_INF, _INF)
    full = J.jzs_t(t, nu, n_eff, r)
    rows: Dict[str, Tuple[float, float]] = {}
    xg, wg, lg, lb, er = J.t_effect_grid(t, nu, n_eff, r, lo, hi)
    if cut:
        rows[_label("effect", lo, hi)] = (lb, er)
        mass = _cauchy_mass(lo, hi, r)
        # complement: what the interval leaves of the unrestricted integral
        parts = []
        if lo > -_INF:
            parts.append(J.t_effect_grid(t, nu, n_eff, r, -_INF, lo))
        if hi < _INF:
            parts.append(J.t_effect_grid(t, nu, n_eff, r, hi, _INF))
        sides = [_cauchy_mass(-_INF, lo, r)] if lo > -_INF else []
        sides += [_cauchy_mass(hi, _INF, r)] if hi < _INF else []
        if parts and mass < 1.0:
            v = special.logsumexp([p[3] for p in parts], b=sides) - np.log(sum(sides))
            rows["not " + _label("effect", lo, hi)] = (
                float(v),
                max(p[4] for p in parts),
            )
    else:
        rows["effect != 0"] = full
    eff = J.grid_summary(xg, wg, lg, level)
    return BayesFactorTestResult(
        test="t test" + (" (paired)" if paired else ""),
        models=_models(rows),
        null="effect = 0",
        effect=pd.DataFrame(eff, index=["effect_size"]),
        n_obs=n_obs,
        settings={"prior": f"effect size ~ Cauchy(0, {r:.4g})", "scale": r},
        statistic={"t": float(t), "df": nu},
    )


def _cauchy_mass(lo: float, hi: float, r: float) -> float:
    return float((np.arctan(hi / r) - np.arctan(lo / r)) / np.pi)


def _label(name: str, lo: float, hi: float) -> str:
    if lo == 0.0 and hi in (_INF, 1.0):
        return f"{name} > 0"
    if hi == 0.0 and lo in (-_INF, -1.0):
        return f"{name} < 0"
    return f"{lo:g} < {name} < {hi:g}"


@records_provenance("sp.bf_correlation")
def bf_correlation(
    x: Any,
    y: Any,
    *,
    data: Optional[pd.DataFrame] = None,
    scale: Union[str, float] = "medium",
    alternative: str = "two-sided",
    interval: Optional[Sequence[float]] = None,
    level: float = 0.95,
) -> BayesFactorTestResult:
    """Default Bayes factor for a Pearson correlation.

    The pair is bivariate normal with prior ``1 / (sigma_x sigma_y)`` on the
    scales. Under the alternative the correlation has a beta(1/scale,
    1/scale) prior stretched to (-1, 1); ``scale=1`` is uniform.
    Counterpart of ``correlationBF`` in R's ``BayesFactor``.

    Parameters
    ----------
    x, y : array or column name
    data : pd.DataFrame, optional
    scale : {'medium', 'wide', 'ultrawide'} or float, default 'medium'
        1/3, 1/sqrt(3), 1.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
    interval : (low, high), optional
        Cut the prior to this interval; the second row is its complement.
    level : float, default 0.95

    Returns
    -------
    BayesFactorTestResult

    Examples
    --------
    >>> import statspai as sp
    >>> x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    >>> y = [1.2, 1.9, 3.5, 3.1, 5.9, 5.2, 6.8, 8.4]
    >>> out = sp.bf_correlation(x, y, scale=1.0)
    >>> out.bf10 > 100
    True
    >>> bool(out.effect["median"].iloc[0] > 0.8)
    True

    References
    ----------
    ly2016harold
    """
    fn = "bf_correlation"
    _check_level(level)
    k = _scale(fn, scale, _R_SCALE)
    a, b = _col(fn, x, data, "x"), _col(fn, y, data, "y")
    if len(a) != len(b):
        raise _fail(fn, f"x and y have {len(a)} and {len(b)} observations.")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        raise DataInsufficient(
            "sp.bf_correlation: needs three complete pairs and variation in both.",
            recovery_hint="Check for missing values and constant columns.",
        )
    r = float(np.corrcoef(a, b)[0, 1])
    if 1.0 - abs(r) < 1e-12:
        raise DataInsufficient(
            "sp.bf_correlation: x and y are exactly collinear.",
            recovery_hint="The Bayes factor is infinite or undefined.",
        )
    lo, hi, cut = _interval(fn, alternative, interval, -1.0, 1.0)
    xg, wg, lg, lb, er = J.corr_grid(r, n, k, lo, hi)
    rows = {_label("rho", lo, hi) if cut else "rho != 0": (lb, er)}
    if cut:
        e = 1.0 / k

        def mass(p: float, q: float) -> float:
            return float(
                special.betainc(e, e, 0.5 * (q + 1))
                - special.betainc(e, e, 0.5 * (p + 1))
            )

        parts = [(p, q) for p, q in ((-1.0, lo), (hi, 1.0)) if p < q]
        got = [J.corr_grid(r, n, k, p, q) for p, q in parts]
        w = [mass(p, q) for p, q in parts]
        v = special.logsumexp([g[3] for g in got], b=w) - np.log(sum(w))
        rows["not " + _label("rho", lo, hi)] = (float(v), max(g[4] for g in got))
    # nodes are atanh(rho): means of rho, quantiles carried over
    p = wg * np.exp(lg - lg.max())
    p /= p.sum()
    rho = np.tanh(xg)
    mean = float(p @ rho)
    eff = J.grid_summary(xg, wg, lg, level)
    for q in ("lower", "median", "upper"):
        eff[q] = float(np.tanh(eff[q]))
    eff["mean"], eff["sd"] = mean, float(np.sqrt(p @ (rho - mean) ** 2))
    return BayesFactorTestResult(
        test="correlation",
        models=_models(rows),
        null="rho = 0",
        effect=pd.DataFrame(eff, index=["rho"]),
        n_obs=n,
        settings={
            "prior": f"rho ~ beta({1 / k:.4g}, {1 / k:.4g}) on (-1, 1)",
            "scale": k,
        },
        statistic={"r": r},
    )


_PLANS = {
    "poisson": "no total fixed",
    "joint": "grand total fixed",
    "rows": "row totals fixed",
    "columns": "column totals fixed",
    "hypergeometric": "both margins fixed (2 x 2)",
}


@records_provenance("sp.bf_contingency")
def bf_contingency(
    x: Any,
    y: Any = None,
    *,
    data: Optional[pd.DataFrame] = None,
    sampling: str = "joint",
    prior_concentration: float = 1.0,
) -> BayesFactorTestResult:
    """Gunel-Dickey Bayes factor for independence in a contingency table.

    Counterpart of ``contingencyTableBF`` in R's ``BayesFactor``.

    Parameters
    ----------
    x : table of counts, or array / column name
        A matrix or DataFrame of counts, or the row variable.
    y : array or column name, optional
        The column variable.
    data : pd.DataFrame, optional
    sampling : {'poisson', 'joint', 'rows', 'columns', 'hypergeometric'}, \
default 'joint'
        What the design fixed: nothing, the grand total, the row totals (a
        comparison of groups), the column totals, or both margins (2 x 2
        tables only). R calls them ``poisson``, ``jointMulti``,
        ``indepMulti`` and ``hypergeom``.
    prior_concentration : float, default 1
        Parameter of the Dirichlet (or gamma) prior of every cell.

    Returns
    -------
    BayesFactorTestResult

    Examples
    --------
    >>> import statspai as sp
    >>> out = sp.bf_contingency([[30, 10], [18, 22]], sampling="rows")
    >>> out.null
    'independence'
    >>> bool(out.bf10 > 3)
    True

    References
    ----------
    gunel1974bayes, jamil2017default
    """
    fn = "bf_contingency"
    if sampling not in _PLANS:
        raise _fail(fn, f"sampling must be one of {list(_PLANS)}; got {sampling!r}.")
    a = float(prior_concentration)
    if not a > 0 or not np.isfinite(a):
        raise _fail(fn, f"prior_concentration must be positive; got {a}.")
    if y is None:
        try:
            tab = np.asarray(x, dtype=float)
        except (TypeError, ValueError):
            raise _fail(fn, "without y, x must be a table of counts.") from None
        if tab.ndim != 2:
            raise _fail(fn, "without y, x must be a table of counts.")
    else:
        pair = []
        for nm, v in (("x", x), ("y", y)):
            if isinstance(v, str):
                if data is None or v not in data.columns:
                    raise _fail(fn, f"{nm}={v!r} is not a column of data.")
                v = data[v]
            pair.append(pd.Series(np.asarray(v)))
        if len(pair[0]) != len(pair[1]):
            raise _fail(fn, "x and y differ in length.")
        tab = pd.crosstab(pair[0], pair[1]).to_numpy(dtype=float)
    if np.any(~np.isfinite(tab)) or np.any(tab < 0) or np.any(tab != np.round(tab)):
        raise _fail(fn, "the table must hold non-negative whole counts.")
    if min(tab.shape) < 2 or tab.sum() == 0:
        raise DataInsufficient(
            "sp.bf_contingency: needs at least two rows and two columns with data.",
            recovery_hint=f"The table is {tab.shape[0]} x {tab.shape[1]}.",
        )
    if sampling == "hypergeometric" and tab.shape != (2, 2):
        raise _fail(fn, "sampling='hypergeometric' is for 2 x 2 tables.")
    nr, nc = tab.shape
    if sampling != "hypergeometric" and (
        nc * a - (nc - 1) <= 0 or nr * a - (nr - 1) <= 0
    ):
        raise _fail(
            fn,
            f"prior_concentration={a:g} gives the margins an improper prior.",
            "Use a value above (k - 1) / k, with k the larger dimension.",
        )
    v = J.contingency(tab, sampling, a)
    return BayesFactorTestResult(
        test=f"contingency table ({nr} x {nc})",
        models=_models({"dependence": (v, 0.0)}),
        null="independence",
        effect=pd.DataFrame(),
        n_obs=int(tab.sum()),
        settings={
            "prior": f"Gunel-Dickey, a = {a:g}, {_PLANS[sampling]}",
            "sampling": sampling,
            "prior_concentration": a,
        },
    )
