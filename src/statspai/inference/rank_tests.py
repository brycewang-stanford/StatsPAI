"""Tests for comparing distributions: ranks, medians, variances and means.

* :func:`ranksum` -- Wilcoxon rank-sum (Mann-Whitney) test of two groups
  (Stata ``ranksum``, R ``wilcox.test``).
* :func:`signrank` -- Wilcoxon matched-pairs signed-rank test (Stata
  ``signrank``).
* :func:`kwallis` -- Kruskal-Wallis test of several groups (Stata
  ``kwallis``, R ``kruskal.test``).
* :func:`spearman` -- Spearman's rank correlation (Stata ``spearman``).
* :func:`ktau` -- Kendall's tau-a and tau-b with the score test (Stata
  ``ktau``).
* :func:`ksmirnov` -- two-sample Kolmogorov-Smirnov test (Stata
  ``ksmirnov``).
* :func:`median_test` -- the median test (Stata ``median``).
* :func:`robvar` -- Levene's test of equal variances and the two
  Brown-Forsythe variants (Stata ``robvar``).
* :func:`oneway` -- one-way analysis of variance with Bartlett's test and
  pairwise comparisons (Stata ``oneway``).

Every p-value is the large-sample one the Stata command prints, unless
``exact=`` asks for the exact one (:func:`ranksum`, :func:`signrank`); the
statistics are corrected for ties as stated in each function. The rows
with a missing value in a variable the test uses are left out.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)

__all__ = [
    "ClassicTestResult",
    "ranksum",
    "signrank",
    "kwallis",
    "spearman",
    "ktau",
    "ksmirnov",
    "median_test",
    "robvar",
    "oneway",
]


@dataclass
class ClassicTestResult(ResultProtocolMixin):
    """Result of one of the tests of this module.

    Attributes
    ----------
    method : str
        The test.
    statistic : float
        The test statistic named in ``statistic_name``.
    pvalue : float
        Its p-value (two-sided where the test has sides).
    df : float or tuple, optional
        Degrees of freedom of the reference distribution.
    n_obs : int
        Rows used.
    estimates : dict
        The other numbers the test reports (rank sums, variances, the
        correlation, ...), by name.
    table : pandas.DataFrame, optional
        The table by group, where the test has one.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 5, 6, 7, 8],
    ...                    "g": [0, 0, 0, 0, 1, 1, 1, 1]})
    >>> res = sp.ranksum(df, "y", by="g")
    >>> type(res).__name__, res.statistic_name, res.n_obs
    ('ClassicTestResult', 'z', 8)
    >>> sorted(res.estimates)[:2]
    ['adjusted_variance', 'correction']
    """

    method: str
    statistic: float
    pvalue: float
    statistic_name: str = "z"
    df: Any = None
    n_obs: int = 0
    estimates: Dict[str, Any] = field(default_factory=dict)
    table: Optional[pd.DataFrame] = None

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    #: Stata's names for numbers kept under another key in ``estimates``
    _ESTIMATE_ALIASES: ClassVar[Dict[str, str]] = {"rho": "icc"}

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal lookup fails: the numbers of ``estimates``
        # read as attributes (``sp.loneway(...).icc``, ``.rho`` as Stata's
        # r(rho)).
        if name.startswith("_"):
            raise AttributeError(name)
        estimates = self.__dict__.get("estimates") or {}
        # A number stored under its own name wins over the alias
        # (``sp.spearman(...).rho`` is rho, ``sp.loneway(...).rho`` the icc).
        key = (
            name if name in estimates else type(self)._ESTIMATE_ALIASES.get(name, name)
        )
        if key in estimates:
            return estimates[key]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}; "
            f"estimates holds {sorted(estimates)}"
        )

    def summary(self) -> str:
        lines = [self.method, "-" * len(self.method)]
        if self.table is not None:
            lines += [self.table.to_string(), ""]
        for key, value in self.estimates.items():
            if isinstance(value, (pd.DataFrame, pd.Series)):
                lines += [f"{key}:", value.to_string()]
            else:
                lines.append(f"{key:>24s} = {value:.6g}" if isinstance(value, float)
                             else f"{key:>24s} = {value}")  # fmt: skip
        shown = self.statistic_name
        if self.df is not None:
            shown += f"({self.df})" if not isinstance(self.df, tuple) else str(self.df)
        lines.append(f"{shown:>24s} = {self.statistic:.4f}")
        lines.append(f"{'p-value':>24s} = {self.pvalue:.4f}")
        lines.append(f"{'N':>24s} = {self.n_obs}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


# ------------------------------------------------------------------ helpers
def _frame(data: Any, who: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{who}: data must be a DataFrame.",
            recovery_hint=f"sp.{who}(df, ...)",
        )
    return data


def _column(
    data: pd.DataFrame,
    name: Any,
    who: str,
    numeric: bool = True,
    *,
    argument: Optional[str] = None,
) -> pd.Series:
    if name not in data.columns:
        raise ColumnNotFound.from_missing(
            {argument: name} if argument else [name],
            data.columns,
            message=f"{who}: column {name!r} is not in data.",
            extra_diagnostics={"columns": [str(c) for c in data.columns][:20]},
        )
    col = data[name]
    if numeric and not pd.api.types.is_numeric_dtype(col):
        raise MethodIncompatibility(
            f"{who}: column {name!r} is not numeric.",
            recovery_hint="Encode it as a number first.",
        )
    return col


def _groups(
    data: pd.DataFrame, y: str, by: str, who: str, exactly: Optional[int] = None
) -> Tuple[List[Any], List[np.ndarray]]:
    """The values of ``y`` by level of ``by``, levels in sorted order."""
    data = _frame(data, who)
    col = _column(data, y, who, argument="y").astype(float)
    grp = _column(data, by, who, numeric=False, argument="by")
    keep = col.notna() & grp.notna()
    col, grp = col[keep], grp[keep]
    levels = sorted(pd.unique(grp))
    if exactly is not None and len(levels) != exactly:
        raise MethodIncompatibility(
            f"{who}: {by!r} must have exactly {exactly} groups, it has "
            f"{len(levels)}.",
            recovery_hint="Filter the data to the two groups to compare.",
        )
    if len(levels) < 2:
        raise DataInsufficient(
            f"{who}: {by!r} has fewer than two groups with data.",
            recovery_hint="Check the grouping column.",
        )
    return levels, [col[grp == lv].to_numpy(dtype=float) for lv in levels]


def _reject_infinite(parts: List[np.ndarray], y: Any, who: str) -> None:
    """Means and variances are not defined with an infinite value."""
    n_inf = int(sum(np.isinf(p).sum() for p in parts))
    if n_inf:
        raise DataInsufficient(
            f"{who}: {y!r} holds {n_inf} infinite value(s), for which means "
            "and variances are not defined.",
            recovery_hint="Set them to missing (they are then dropped) or "
            "remove those rows.",
        )


def _percentile(x: np.ndarray, p: float) -> float:
    """Stata's percentile: with ``h = n p / 100``, the mean of the h-th and
    (h + 1)-th order statistics when h is an integer, else the next one."""
    x = np.sort(x)
    n = x.size
    h = n * p / 100.0
    k = int(np.floor(h + 1e-12))
    if abs(h - k) < 1e-12:
        return float((x[max(k, 1) - 1] + x[min(k + 1, n) - 1]) / 2.0)
    return float(x[min(k + 1, n) - 1])


def _with_totals(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["total"] = out.sum(axis=1)
    out.loc["total"] = out.sum(axis=0)
    return out


def _tie_sizes(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.unique(values, return_counts=True)[1], dtype=float)


#: rows up to which the exact null distribution is worked out
_MAX_EXACT = 400


def _use_exact(exact: Any, sizes: Sequence[int], ties: bool, who: str) -> bool:
    """``exact='auto'`` is R's rule: small samples whose ranks have no ties."""
    if exact == "auto" and not isinstance(exact, bool):
        return max(sizes) < 50 and not ties
    if not isinstance(exact, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"{who}: exact={exact!r} is not True, False or 'auto'.",
            recovery_hint="exact='auto' is the default of R's wilcox.test.",
        )
    if exact and sum(sizes) > _MAX_EXACT:
        raise MethodIncompatibility(
            f"{who}: exact=True with {sum(sizes)} observations; the exact "
            f"distribution is worked out up to {_MAX_EXACT}.",
            recovery_hint="Use exact=False: the normal approximation is accurate "
            "in samples of this size.",
        )
    return bool(exact)


def _exact_pvalues(
    ranks: np.ndarray, observed: float, size: Optional[int] = None
) -> Tuple[float, float, float]:
    """``(two-sided, lower, upper)`` permutation p-values of a sum of ranks.

    ``size=None``: each rank is in the sum or not, independently (signed ranks);
    otherwise every subset of ``size`` ranks is equally likely (rank sum). Ranks
    are doubled when ties make them half-integers, so that the sums are counted
    without rounding. The two-sided value is twice the smaller tail, as in R and
    Stata.
    """
    scale = 1 if np.all(ranks == np.round(ranks)) else 2
    r = np.round(ranks * scale).astype(int)
    target = int(round(observed * scale))
    total = int(r.sum())
    if size is None:
        prob = np.zeros(total + 1)
        prob[0] = 1.0
        for v in r:
            prob[v:] = 0.5 * prob[v:] + 0.5 * prob[: total + 1 - v]
            prob[:v] *= 0.5
    else:
        # P(the rows seen so far put j ranks with this sum in the group)
        n = r.size
        table = np.zeros((size + 1, total + 1))
        table[0, 0] = 1.0
        for i, v in enumerate(r):
            left = n - i  # sequential sampling: row i enters with (size - j) / left
            j = np.arange(size + 1)[:, None]
            enter = np.clip((size - j) / left, 0.0, 1.0)
            moved = table * enter
            table = table * (1.0 - enter)
            table[1:, v:] += moved[:-1, : total + 1 - v]
        prob = table[size]
    lower = float(prob[: target + 1].sum())
    upper = float(prob[target:].sum())
    return min(1.0, 2.0 * min(lower, upper)), min(1.0, lower), min(1.0, upper)


# ------------------------------------------------------------------ ranksum
def ranksum(
    data: pd.DataFrame,
    y: str,
    by: str,
    *,
    exact: Union[bool, Literal["auto"]] = False,
    correction: bool = False,
) -> ClassicTestResult:
    """Wilcoxon rank-sum (Mann-Whitney) test that two groups have the same
    distribution.

    The statistic is the sum of the ranks of the first group (the lower
    value of ``by``) in the pooled sample, ties ranked by their mean rank.
    Its variance under the null is ``n1 n2 (N + 1) / 12`` less the
    correction for ties ``n1 n2 sum(t^3 - t) / (12 N (N - 1))``, and
    ``z = (T - n1 (N + 1) / 2) / sd`` is referred to the standard normal
    without a continuity correction (Stata ``ranksum``, R
    ``wilcox.test(exact = FALSE, correct = FALSE)``).

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        The variable to compare.
    by : str
        Grouping column with exactly two values.
    exact : bool or 'auto', default False
        ``True`` takes the p-value from the exact distribution of the rank
        sum over all assignments of the observed ranks to the two groups,
        as Stata's ``ranksum, exact``; without ties that is R's
        ``exact = TRUE``. ``'auto'`` is R's default rule: exact when both
        groups have fewer than 50 observations and no two values are equal.
        Up to 400 observations.
    correction : bool, default False
        Continuity correction of the normal approximation: half a unit is
        taken off ``|T - E(T)|``. It plays no part in an exact p-value.
        ``exact='auto', correction=True`` is R's ``wilcox.test(y ~ g)``.

    Returns
    -------
    ClassicTestResult
        ``statistic`` is z. ``estimates`` holds the rank sums, the
        variances and ``porder``, the estimate of P(y1 > y2) + P(y1 = y2)/2;
        ``estimates['w']`` is the statistic W that R prints. With an exact
        p-value, ``p_lower`` and ``p_upper`` are the one-sided ones.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 3, 5, 7, 2, 4, 6, 9, 11],
    ...                    "g": [0, 0, 0, 0, 1, 1, 1, 1, 1]})
    >>> res = sp.ranksum(df, "y", by="g")
    >>> round(res.statistic, 3)
    -0.98
    >>> round(sp.ranksum(df, "y", by="g", exact=True).pvalue, 4)
    0.4127
    """
    levels, (a, b) = _groups(data, y, by, "ranksum", exactly=2)
    n1, n2 = a.size, b.size
    n = n1 + n2
    pooled = np.concatenate([a, b])
    ranks = stats.rankdata(pooled)
    t1 = float(ranks[:n1].sum())
    expected = n1 * (n + 1) / 2.0
    unadjusted = n1 * n2 * (n + 1) / 12.0
    ties = _tie_sizes(pooled)
    adjustment = -n1 * n2 * float(np.sum(ties**3 - ties)) / (12.0 * n * (n - 1))
    variance = unadjusted + adjustment
    if variance <= 0:
        raise DataInsufficient(
            "ranksum: every value is the same, so the ranks carry no " "information.",
            recovery_hint="Check the variable.",
        )
    centred = t1 - expected
    if correction:
        centred -= 0.5 * float(np.sign(centred))
    z = centred / np.sqrt(variance)
    pvalue = float(2 * stats.norm.sf(abs(z)))
    estimates = {
        "unadjusted_variance": unadjusted,
        "tie_adjustment": adjustment,
        "adjusted_variance": variance,
        "porder": float((t1 - n1 * (n1 + 1) / 2.0) / (n1 * n2)),
        "w": t1 - n1 * (n1 + 1) / 2.0,
        "correction": bool(correction),
        "exact": _use_exact(exact, (n1, n2), bool(np.any(ties > 1)), "ranksum"),
    }
    if estimates["exact"]:
        pvalue, estimates["p_lower"], estimates["p_upper"] = _exact_pvalues(
            ranks, t1, n1
        )
    table = pd.DataFrame(
        {
            "obs": [n1, n2, n],
            "rank_sum": [t1, float(ranks[n1:].sum()), n * (n + 1) / 2.0],
            "expected": [expected, n2 * (n + 1) / 2.0, n * (n + 1) / 2.0],
        },
        index=[levels[0], levels[1], "combined"],
    )
    return ClassicTestResult(
        method="Two-sample Wilcoxon rank-sum (Mann-Whitney) test",
        statistic=float(z),
        pvalue=pvalue,
        statistic_name="z",
        n_obs=n,
        estimates=estimates,
        table=table,
    )


# ----------------------------------------------------------------- signrank
def signrank(
    data: pd.DataFrame,
    y: str,
    other: Optional[str] = None,
    value: float = 0.0,
    correction: bool = False,
    *,
    exact: Union[bool, Literal["auto"]] = False,
    zeros: Literal["rank", "drop"] = "rank",
) -> ClassicTestResult:
    """Wilcoxon matched-pairs signed-rank test.

    The differences ``y - other`` (or ``y - value``) are ranked by absolute
    size, ties and zeros included, and the ranks of the positive ones are
    summed. Under the null of a distribution symmetric about zero the sum
    has mean ``n (n + 1) / 4`` less the share of the zeros and variance
    ``n (n + 1) (2n + 1) / 24``, less ``sum(t^3 - t) / 48`` for ties among
    the nonzero differences and ``n0 (n0 + 1) (2 n0 + 1) / 24`` for the
    ``n0`` zeros (Stata ``signrank``).

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    other : str, optional
        The paired variable. Without it ``y`` is compared with ``value``.
    value : float, default 0
    correction : bool, default False
        Apply a continuity correction: half a unit is taken off
        ``|T+ - E(T+)|`` before it is divided by the standard deviation,
        as R's ``wilcox.test(..., exact = FALSE, correct = TRUE)`` does.
        The default is Stata's ``signrank``, which has no correction. It
        plays no part in an exact p-value.
    exact : bool or 'auto', default False
        ``True`` takes the p-value from the exact distribution of the rank
        sum over all signs of the observed ranks, as Stata's ``signrank,
        exact``; without ties and zeros that is R's ``exact = TRUE``.
        ``'auto'`` is R's default rule: exact with fewer than 50 differences
        and no ties or zeros. Up to 400 observations.
    zeros : {'rank', 'drop'}, default 'rank'
        ``'rank'`` ranks the zero differences with the others and adjusts the
        mean and the variance for them, as Stata does. ``'drop'`` leaves them
        out before ranking, as R's ``wilcox.test`` does.
        ``correction=True, exact='auto', zeros='drop'`` is R's
        ``wilcox.test(x, y, paired = TRUE)``.

    Returns
    -------
    ClassicTestResult
        ``statistic`` is z; ``estimates['correction']`` and
        ``estimates['exact']`` record what was applied, and
        ``estimates['v']`` is the statistic V that R prints. With an exact
        p-value, ``p_lower`` and ``p_upper`` are the one-sided ones.

    Notes
    -----
    The
    Hodges-Lehmann estimate and its interval are in
    ``sp.rosenbaum_bounds(treated, control, gamma_grid=[1], estimates=True)``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"before": [10.0, 12, 9, 14, 11, 13],
    ...                    "after": [12.0, 15, 9, 13, 15, 18]})
    >>> res = sp.signrank(df, "after", other="before")
    >>> res.n_obs
    6
    """
    data = _frame(data, "signrank")
    a = _column(data, y, "signrank", argument="y").astype(float)
    b = (
        _column(data, other, "signrank", argument="other").astype(float)
        if other is not None
        else pd.Series(float(value), index=a.index)
    )
    d = (a - b).dropna().to_numpy(dtype=float)
    if zeros not in ("rank", "drop"):
        raise MethodIncompatibility(
            f"signrank: zeros={zeros!r} is not 'rank' or 'drop'.",
            recovery_hint="'rank' is Stata's rule, 'drop' R's.",
        )
    any_zero = bool(np.any(d == 0))
    if zeros == "drop":
        d = d[d != 0]
    n = d.size
    if n < 2:
        raise DataInsufficient(
            "signrank: fewer than two pairs.", recovery_hint="Check the columns."
        )
    ranks = stats.rankdata(np.abs(d))
    positive = float(ranks[d > 0].sum())
    negative = float(ranks[d < 0].sum())
    zero = float(ranks[d == 0].sum())
    n0 = int(np.sum(d == 0))
    expected = (n * (n + 1) / 2.0 - zero) / 2.0
    unadjusted = n * (n + 1) * (2 * n + 1) / 24.0
    ties = _tie_sizes(np.abs(d[d != 0]))
    tie_adjustment = -float(np.sum(ties**3 - ties)) / 48.0
    zero_adjustment = -n0 * (n0 + 1) * (2 * n0 + 1) / 24.0
    variance = unadjusted + tie_adjustment + zero_adjustment
    if variance <= 0:
        raise DataInsufficient(
            "signrank: every difference is zero.", recovery_hint="Check the columns."
        )
    centred = positive - expected
    if correction:
        centred -= 0.5 * float(np.sign(centred))
    z = centred / np.sqrt(variance)
    pvalue = float(2 * stats.norm.sf(abs(z)))
    estimates = {
        "unadjusted_variance": unadjusted,
        "tie_adjustment": tie_adjustment,
        "zero_adjustment": zero_adjustment,
        "adjusted_variance": variance,
        "v": positive,
        "correction": bool(correction),
        "exact": _use_exact(
            exact, (n,), any_zero or bool(np.any(ties > 1)), "signrank"
        ),
    }
    if estimates["exact"]:
        pvalue, estimates["p_lower"], estimates["p_upper"] = _exact_pvalues(
            ranks[d != 0], positive
        )
    table = pd.DataFrame(
        {
            "obs": [int(np.sum(d > 0)), int(np.sum(d < 0)), n0, n],
            "rank_sum": [positive, negative, zero, n * (n + 1) / 2.0],
            "expected": [expected, expected, zero, n * (n + 1) / 2.0],
        },
        index=["positive", "negative", "zero", "all"],
    )
    return ClassicTestResult(
        method="Wilcoxon signed-rank test",
        statistic=float(z),
        pvalue=pvalue,
        statistic_name="z",
        n_obs=n,
        estimates=estimates,
        table=table,
    )


# ------------------------------------------------------------------ kwallis
def kwallis(data: pd.DataFrame, y: str, by: str) -> ClassicTestResult:
    """Kruskal-Wallis test that several groups have the same distribution.

    ``H = 12 / (N (N + 1)) sum(R_j^2 / n_j) - 3 (N + 1)`` with ``R_j`` the
    rank sum of group j, referred to chi-squared with ``k - 1`` degrees of
    freedom. The statistic corrected for ties divides H by
    ``1 - sum(t^3 - t) / (N^3 - N)``; it is the one R's ``kruskal.test``
    reports and the second one Stata's ``kwallis`` prints.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    by : str
        Grouping column.

    Returns
    -------
    ClassicTestResult
        ``statistic`` / ``pvalue`` are the tie-corrected ones;
        ``estimates['chi2_unadjusted']`` and ``['p_unadjusted']`` the
        others.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 5, 6, 7, 8, 9],
    ...                    "g": [1, 1, 1, 2, 2, 2, 3, 3, 3]})
    >>> round(sp.kwallis(df, "y", by="g").statistic, 3)
    7.2
    """
    levels, parts = _groups(data, y, by, "kwallis")
    pooled = np.concatenate(parts)
    n = pooled.size
    ranks = stats.rankdata(pooled)
    sums, sizes, start = [], [], 0
    for part in parts:
        sums.append(float(ranks[start : start + part.size].sum()))
        sizes.append(part.size)
        start += part.size
    h = 12.0 / (n * (n + 1)) * sum(r**2 / m for r, m in zip(sums, sizes)) - 3 * (n + 1)
    ties = _tie_sizes(pooled)
    correction = 1.0 - float(np.sum(ties**3 - ties)) / (n**3 - n)
    if correction <= 0:
        raise DataInsufficient(
            "kwallis: every value is the same.", recovery_hint="Check the variable."
        )
    h_ties = h / correction
    df = len(levels) - 1
    return ClassicTestResult(
        method="Kruskal-Wallis equality-of-populations rank test",
        statistic=float(h_ties),
        pvalue=float(stats.chi2.sf(h_ties, df)),
        statistic_name="chi2",
        df=df,
        n_obs=n,
        estimates={
            "chi2_unadjusted": float(h),
            "p_unadjusted": float(stats.chi2.sf(h, df)),
        },
        table=pd.DataFrame({"obs": sizes, "rank_sum": sums}, index=levels),
    )


# ----------------------------------------------------------------- spearman
def _pair(
    data: pd.DataFrame, x: str, y: str, who: str
) -> Tuple[np.ndarray, np.ndarray]:
    data = _frame(data, who)
    a = _column(data, x, who, argument="x").astype(float)
    b = _column(data, y, who, argument="y").astype(float)
    keep = a.notna() & b.notna()
    if int(keep.sum()) < 3:
        raise DataInsufficient(
            f"{who}: fewer than three complete pairs.",
            recovery_hint="Check the columns for missing values.",
        )
    return a[keep].to_numpy(), b[keep].to_numpy()


def _centred_power_sums(r: np.ndarray) -> Tuple[float, float, float]:
    """Second, third and fourth power sums of the centred ranks."""
    c = r - r.mean()
    return float(np.sum(c**2)), float(np.sum(c**3)), float(np.sum(c**4))


def _spearman_beta_tails(rx: np.ndarray, ry: np.ndarray) -> Tuple[float, float]:
    """Lower and upper tail of ``T = sum(x_i y_i)`` from a fitted beta.

    A four-parameter beta distribution is fitted to the exact first four
    moments of ``T`` over the permutations of one of the (mid-)ranks
    against the other, and the tails are read off it: the approximation of
    Stata 18's ``spearman`` ([R] spearman, Methods and formulas). The
    moments of Stuart, Ord and Arnold are symmetric sums over distinct
    indices; with centred ranks (first power sum zero) each is a polynomial
    in the power sums, so they cost O(n).
    """
    n = rx.size
    p2, p3, p4 = _centred_power_sums(rx)
    q2, q3, q4 = _centred_power_sums(ry)
    n1, n2, n3 = n - 1.0, n - 2.0, n - 3.0
    var = p2 * q2 / n1
    # E T^3: terms x_i^3; x_i^2 x_j; x_i x_j x_k
    m3 = p3 * q3 * (1.0 / n + 3.0 / (n * n1) + 4.0 / (n * n1 * n2))
    # E T^4: x_i^4; x_i^3 x_j; x_i^2 x_j^2; x_i^2 x_j x_k; x_i x_j x_k x_l
    s22 = (p2**2 - p4) * (q2**2 - q4) / 4.0
    s211 = (2 * p4 - p2**2) * (2 * q4 - q2**2) / 4.0
    s1111 = (p2**2 - 2 * p4) * (q2**2 - 2 * q4) / 64.0
    m4 = (
        p4 * q4 * (1.0 / n + 4.0 / (n * n1))
        + 12.0 * s22 / (n * n1)
        + 24.0 * s211 / (n * n1 * n2)
        + 576.0 * s1111 / (n * n1 * n2 * n3)
    )
    skew, kurt = m3 / var**1.5, m4 / var**2
    r = 6.0 * (kurt - skew**2 - 1.0) / (6.0 + 3.0 * skew**2 - 2.0 * kurt)
    d2 = 1.0 - 24.0 * (r + 1.0) / (
        (r + 2.0) * (r + 3.0) * kurt - 3.0 * (r - 6.0) * (r + 1.0)
    )
    d = float(np.sqrt(max(d2, 0.0)))
    small, large = r * (1.0 - d) / 2.0, r * (1.0 + d) / 2.0
    a, b = (small, large) if skew > 0 else (large, small)
    if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
        raise NumericalInstability(
            "spearman: no beta distribution matches the first four moments of "
            "the permutation distribution of these ranks.",
            recovery_hint="Use pvalue='t', or permutation inference.",
            diagnostics={"skewness": skew, "kurtosis": kurt, "n": n},
        )
    width = float(np.sqrt(var * (a + b + 1.0) / (a * b)))
    lo, hi = -a * width, b * width
    t_obs = float(np.sum((rx - rx.mean()) * (ry - ry.mean())))
    s = min(max((t_obs - lo) / (hi - lo), 0.0), 1.0)
    return float(stats.beta.cdf(s, a, b)), float(stats.beta.sf(s, a, b))


def spearman(
    data: pd.DataFrame, x: str, y: str, pvalue: str = "t"
) -> ClassicTestResult:
    """Spearman's rank correlation and the test that it is zero.

    The correlation of the ranks (ties get their mean rank). The default
    p-value refers ``t = rho sqrt((n - 2) / (1 - rho^2))`` to Student's t
    with ``n - 2`` degrees of freedom, as R's ``cor.test(method =
    "spearman", exact = FALSE)``, SciPy's ``spearmanr`` and Stata 17 and
    earlier do. Stata 18's ``spearman`` reports a different one, from a
    beta distribution fitted to four moments of rho: ``pvalue="beta"``.
    rho itself is the same in all of them.

    Parameters
    ----------
    data : pandas.DataFrame
    x, y : str
    pvalue : {'t', 'beta'}, default 't'
        Reference distribution of the p-value. ``'t'``: Student's t (Stata
        18's ``r(p_tdist)``). ``'beta'``: the default ``r(p)`` of Stata 18.
        The first four moments of ``sum(rank_x * rank_y)`` over all
        permutations are computed exactly (ties included) and a
        four-parameter beta distribution is fitted to them; the two-sided
        p-value is twice the smaller tail. Needs at least four pairs.

    Returns
    -------
    ClassicTestResult
        ``statistic`` is rho itself; ``estimates`` holds ``rho`` (Stata's
        ``r(rho)``, also readable as ``.rho``) and ``t``, the t statistic;
        with ``pvalue='beta'`` also ``p_lower`` and ``p_upper`` (Stata's
        ``r(p_l)`` and ``r(p_u)``) and ``p_tdist``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [2.0, 1, 4, 3, 5]})
    >>> round(sp.spearman(df, "x", "y").statistic, 2)
    0.8
    >>> round(sp.spearman(df, "x", "y", pvalue="beta").pvalue, 4)
    0.1077
    """
    if pvalue not in ("t", "beta"):
        raise MethodIncompatibility(
            f"spearman: pvalue must be 't' or 'beta'; got {pvalue!r}.",
            recovery_hint="pvalue='beta' is the default p-value of Stata 18.",
        )
    a, b = _pair(data, x, y, "spearman")
    n = a.size
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        raise DataInsufficient(
            "spearman: one of the variables is constant, so the rank "
            "correlation is undefined.",
        )
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    if abs(rho) >= 1:
        t, p = float("inf"), 0.0
    else:
        t = rho * np.sqrt((n - 2) / (1 - rho**2))
        p = float(2 * stats.t.sf(abs(t), n - 2))
    estimates = {"rho": rho, "t": float(t)}
    if pvalue == "beta":
        if n < 4:
            raise DataInsufficient(
                "spearman: pvalue='beta' needs at least four complete pairs.",
                recovery_hint="Use pvalue='t'.",
            )
        p_l, p_u = _spearman_beta_tails(ra, rb)
        estimates.update({"p_lower": p_l, "p_upper": p_u, "p_tdist": p})
        p = min(1.0, 2.0 * min(p_l, p_u))
    return ClassicTestResult(
        method="Spearman's rank correlation",
        statistic=rho,
        pvalue=p,
        statistic_name="rho",
        df=n - 2,
        n_obs=n,
        estimates=estimates,
    )


# --------------------------------------------------------------------- ktau
def ktau(data: pd.DataFrame, x: str, y: str) -> ClassicTestResult:
    """Kendall's rank correlations tau-a and tau-b and the score test.

    The score ``S`` is the number of concordant pairs less the number of
    discordant ones; ``tau-a = S / (n (n - 1) / 2)`` and tau-b divides S by
    the geometric mean of the numbers of pairs not tied on x and not tied
    on y. The variance of S under independence is corrected for ties
    (Kendall 1975), and ``z = (|S| - 1) / sd`` carries a continuity
    correction, as in Stata's ``ktau``.

    Parameters
    ----------
    data : pandas.DataFrame
    x, y : str

    Returns
    -------
    ClassicTestResult
        ``statistic`` is tau-b; ``estimates`` holds ``tau_a``, ``tau_b``
        (Stata's ``r(tau_a)`` and ``r(tau_b)``), ``score``, ``se_score``
        and ``z``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [2.0, 1, 4, 3, 5]})
    >>> round(sp.ktau(df, "x", "y").statistic, 2)
    0.6
    """
    a, b = _pair(data, x, y, "ktau")
    n = a.size
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    # concordant minus discordant pairs from the cumulated table
    below = np.cumsum(np.cumsum(table, axis=0), axis=1)
    conc = np.zeros_like(table)
    conc[1:, 1:] = below[:-1, :-1]
    left = np.cumsum(np.cumsum(table[:, ::-1], axis=0), axis=1)[:, ::-1]
    disc = np.zeros_like(table)
    disc[1:, :-1] = left[:-1, 1:]
    score = float((table * conc).sum() - (table * disc).sum())
    pairs = n * (n - 1) / 2.0
    t = table.sum(axis=1)
    u = table.sum(axis=0)
    tied_x = float(np.sum(t * (t - 1)) / 2.0)
    tied_y = float(np.sum(u * (u - 1)) / 2.0)
    denominator = np.sqrt((pairs - tied_x) * (pairs - tied_y))
    if denominator <= 0:
        raise DataInsufficient(
            "ktau: one of the variables does not vary.",
            recovery_hint="Check the columns.",
        )
    variance = (
        n * (n - 1) * (2 * n + 5)
        - np.sum(t * (t - 1) * (2 * t + 5))
        - np.sum(u * (u - 1) * (2 * u + 5))
    ) / 18.0
    if n > 2:
        variance += (np.sum(t * (t - 1) * (t - 2)) * np.sum(u * (u - 1) * (u - 2))) / (
            9.0 * n * (n - 1) * (n - 2)
        )
    variance += np.sum(t * (t - 1)) * np.sum(u * (u - 1)) / (2.0 * n * (n - 1))
    se = float(np.sqrt(variance))
    z = float(np.sign(score) * (abs(score) - 1) / se) if score != 0 else 0.0
    tau_b = float(score / denominator)
    return ClassicTestResult(
        method="Kendall's rank correlation",
        statistic=tau_b,
        pvalue=float(min(1.0, 2 * stats.norm.sf(abs(z)))),
        statistic_name="tau_b",
        n_obs=n,
        estimates={
            "tau_a": float(score / pairs),
            "tau_b": tau_b,
            "score": score,
            "se_score": se,
            "z": z,
        },
    )


# ----------------------------------------------------------------- ksmirnov
def ksmirnov(
    data: pd.DataFrame,
    y: str,
    by: Optional[str] = None,
    exact: bool = False,
    cdf: Any = None,
    cdf_params: Optional[Sequence[float]] = None,
) -> ClassicTestResult:
    """Kolmogorov-Smirnov test: two samples, or one against a distribution.

    ``D`` is the largest difference between the two empirical distribution
    functions. The one-sided p-values are ``exp(-2 m n / (m + n) D^2)`` and
    the combined one is the limiting Kolmogorov distribution evaluated at
    ``D sqrt(m n / (m + n))``; both are large-sample approximations, as
    printed by Stata's ``ksmirnov``. ``exact=True`` adds the exact
    p-value of the combined statistic, Stata's ``ksmirnov, exact``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    by : str, optional
        Grouping column with exactly two values (two-sample test). Give
        either ``by`` or ``cdf``.
    exact : bool, default False
        Also compute the exact two-sided p-value of the combined ``D``. One
        sample: the exact distribution of ``D`` for ``n`` observations
        (R ``ks.test(..., exact = TRUE)``; Stata has none). Two samples: the
        share of the ``C(m + n, m)`` assignments of the pooled values to
        the two groups whose ``D`` is at least the observed one. It is
        reported as ``pvalue`` (the large-sample one stays in ``table`` and
        in ``estimates['p_asymptotic']``). Meant for small samples, where
        the limiting distribution is a poor guide; it assumes no ties, and
        with ties it is conservative.
    cdf : str, callable or scipy.stats distribution, optional
        One-sample test of ``y`` against this distribution function, as
        Stata's ``ksmirnov y = normal((y - m) / s)`` and R's ``ks.test(y,
        "pnorm", m, s)``: ``"normal"`` or ``"uniform"`` (parameters in
        ``cdf_params``), a frozen distribution (``scipy.stats.t(5)``), or
        a function returning ``F(x)`` for an array.

        .. versionadded:: 1.48
    cdf_params : pair of float, optional
        ``(mean, sd)`` for ``cdf="normal"`` (default ``(0, 1)``), ``(low,
        high)`` for ``cdf="uniform"`` (default ``(0, 1)``). Parameters
        estimated from the same data make the p-values conservative (the
        test does not adjust for it; Stata's ``ksmirnov`` and R's
        ``ks.test`` do not either).

    Returns
    -------
    ClassicTestResult
        ``statistic`` is the combined D. ``table`` has one row per
        direction: the first group's distribution function above the
        second's (its values tend to be smaller) and below it. With
        ``exact=True`` the table has a ``p_exact`` column (combined row
        only) and ``estimates['p_exact']`` holds the same number. One
        sample: the rows are ``y`` (``D+ = max(F_n - F)``, the sample's
        distribution function above the stated one), ``Cumulative``
        (``D- = min(F_n(x-) - F)``, negative) and ``combined``; the
        one-sided p-values are ``exp(-2 n D^2)`` and the combined one the
        limiting Kolmogorov distribution at ``D sqrt(n)``.

    Notes
    -----
    Stata's one-sample ``ksmirnov`` puts ``n 10^7 / (n + 10^7)`` in place
    of ``n`` in the p-values and sums five terms of the Kolmogorov series,
    so its p-values can differ from these in the sixth digit (the ``D``
    statistics agree).

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 5, 6, 7, 8],
    ...                    "g": [0, 0, 0, 0, 1, 1, 1, 1]})
    >>> sp.ksmirnov(df, "y", by="g").statistic
    1.0
    >>> # One sample against N(4.5, 2.5): Stata ksmirnov y = normal((y-4.5)/2.5)
    >>> round(sp.ksmirnov(df, "y", cdf="normal", cdf_params=(4.5, 2.5)).statistic, 4)
    0.1007
    """
    if cdf is not None:
        if by is not None:
            raise MethodIncompatibility(
                "ksmirnov: give by= (two samples) or cdf= (one sample), not " "both.",
                recovery_hint="Drop one of the two arguments.",
            )
        from ._ksmirnov_onesample import one_sample

        x = _column(data, y, "ksmirnov").astype(float).dropna().to_numpy()
        res = one_sample(x, str(y), cdf, cdf_params, exact)
        return ClassicTestResult(
            method="One-sample Kolmogorov-Smirnov test",
            statistic=res["statistic"],
            pvalue=res["pvalue"],
            statistic_name="D",
            n_obs=int(x.size),
            estimates=res["estimates"],
            table=res["table"],
        )
    if by is None:
        raise MethodIncompatibility(
            "ksmirnov: pass by= for the two-sample test or cdf= for the "
            "one-sample test.",
            recovery_hint="sp.ksmirnov(df, 'y', cdf='normal', " "cdf_params=(0, 1))",
        )
    if cdf_params is not None:
        raise MethodIncompatibility(
            "ksmirnov: cdf_params= goes with cdf=.",
            recovery_hint="Drop cdf_params=.",
        )
    levels, (a, b) = _groups(data, y, by, "ksmirnov", exactly=2)
    m, n = a.size, b.size
    grid = np.unique(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), grid, side="right") / m
    fb = np.searchsorted(np.sort(b), grid, side="right") / n
    d_plus = float(max(np.max(fa - fb), 0.0))
    d_minus = float(min(np.min(fa - fb), 0.0))
    d = max(d_plus, -d_minus)
    scale = m * n / (m + n)
    table = pd.DataFrame(
        {
            "D": [d_plus, d_minus, d],
            "pvalue": [
                float(np.exp(-2 * scale * d_plus**2)),
                float(np.exp(-2 * scale * d_minus**2)),
                float(stats.kstwobign.sf(d * np.sqrt(scale))),
            ],
        },
        index=[levels[0], levels[1], "combined"],
    )
    p_asymptotic = float(table.loc["combined", "pvalue"])
    estimates: dict = {"unique_values": int(grid.size)}
    pvalue = p_asymptotic
    if exact:
        # Depends on the data only through (m, n, D) when there are no ties.
        pvalue = float(
            stats.ks_2samp(a, b, alternative="two-sided", method="exact").pvalue
        )
        table["p_exact"] = [np.nan, np.nan, pvalue]
        estimates.update(p_exact=pvalue, p_asymptotic=p_asymptotic)
        if grid.size < m + n:
            warnings.warn(
                f"ksmirnov(exact=True): {m + n - grid.size} tied values; the "
                "exact p-value assumes a continuous distribution and is "
                "conservative with ties.",
                UserWarning,
                stacklevel=2,
            )
    return ClassicTestResult(
        method="Two-sample Kolmogorov-Smirnov test",
        statistic=d,
        pvalue=pvalue,
        statistic_name="D",
        n_obs=m + n,
        estimates=estimates,
        table=table,
    )


# -------------------------------------------------------------- median test
def median_test(data: pd.DataFrame, y: str, by: str) -> ClassicTestResult:
    """Median test: do the groups have the same share of values above the
    overall median?

    Each observation is classed as greater than the median of the pooled
    sample or not, and Pearson's chi-squared test of independence is
    applied to the resulting table. With two groups the continuity
    corrected statistic is reported as well (Stata ``median``).

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    by : str

    Returns
    -------
    ClassicTestResult
        ``table`` is the 2 x k table of counts.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 5, 6, 7, 8],
    ...                    "g": [0, 0, 0, 0, 1, 1, 1, 1]})
    >>> sp.median_test(df, "y", by="g").statistic
    8.0
    """
    levels, parts = _groups(data, y, by, "median_test")
    pooled = np.concatenate(parts)
    median = float(np.median(pooled))
    counts = np.array(
        [
            [int(np.sum(p <= median)) for p in parts],
            [int(np.sum(p > median)) for p in parts],
        ]
    )
    if (counts.sum(axis=1) == 0).any():
        raise DataInsufficient(
            "median_test: no value lies above the median.",
            recovery_hint="The variable is (almost) constant.",
        )
    chi2, p, df, _ = stats.chi2_contingency(counts, correction=False)
    estimates: Dict[str, Any] = {"median": median}
    if len(levels) == 2:
        corrected = stats.chi2_contingency(counts, correction=True)
        estimates["chi2_corrected"] = float(corrected[0])
        estimates["p_corrected"] = float(corrected[1])
    return ClassicTestResult(
        method="Median test",
        statistic=float(chi2),
        pvalue=float(p),
        statistic_name="chi2",
        df=int(df),
        n_obs=int(pooled.size),
        estimates=estimates,
        table=_with_totals(
            pd.DataFrame(counts, index=["not above", "above"], columns=levels)
        ),
    )


# ------------------------------------------------------------------- robvar
def _levene(parts: List[np.ndarray], centre: Any) -> float:
    z = [np.abs(p - centre(p)) for p in parts]
    n = sum(p.size for p in parts)
    k = len(parts)
    grand = np.concatenate(z).mean()
    between = sum(p.size * (zz.mean() - grand) ** 2 for p, zz in zip(parts, z))
    within = sum(float(np.sum((zz - zz.mean()) ** 2)) for zz in z)
    return float((n - k) / (k - 1) * between / within)


def robvar(data: pd.DataFrame, y: str, by: str) -> ClassicTestResult:
    """Robust tests of equal variances across groups.

    ``W0`` is Levene's F statistic on the absolute deviations from the
    group means; ``W50`` replaces the mean by the median and ``W10`` by
    the 10 percent trimmed mean, here the mean of the values between the
    group's 10th and 90th percentiles (Brown and Forsythe). Each is referred to
    F with ``k - 1`` and ``N - k`` degrees of freedom (Stata ``robvar``).

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    by : str

    Returns
    -------
    ClassicTestResult
        ``statistic`` / ``pvalue`` are those of W0; ``estimates`` holds
        ``W50``, ``W10`` and their p-values.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 10, 20, 30, 40],
    ...                    "g": [0, 0, 0, 0, 1, 1, 1, 1]})
    >>> round(sp.robvar(df, "y", by="g").statistic, 3)
    9.624
    """
    levels, parts = _groups(data, y, by, "robvar")
    if min(p.size for p in parts) < 2:
        raise DataInsufficient(
            "robvar: a group has fewer than two observations.",
            recovery_hint="Drop or merge the small group.",
        )
    _reject_infinite(parts, y, "robvar")
    if all(np.ptp(p) == 0 for p in parts):
        raise DataInsufficient(
            f"robvar: {y!r} takes a single value within every group, so "
            "there are no deviations whose spread could be compared.",
            recovery_hint="Check that the outcome is not constant.",
        )
    n = sum(p.size for p in parts)
    k = len(parts)

    def trimmed(p: np.ndarray) -> float:
        # the mean of the values from the 10th to the 90th percentile of
        # the group, the bounds included (the definition in robvar.ado)
        lo, hi = _percentile(p, 10), _percentile(p, 90)
        return float(p[(p >= lo) & (p <= hi)].mean())

    w0 = _levene(parts, np.mean)
    w50 = _levene(parts, np.median)
    w10 = _levene(parts, trimmed)
    df = (k - 1, n - k)
    table = pd.DataFrame(
        {
            "mean": [p.mean() for p in parts],
            "sd": [p.std(ddof=1) for p in parts],
            "freq": [p.size for p in parts],
        },
        index=levels,
    )
    pooled = np.concatenate(parts)
    table.loc["total"] = [pooled.mean(), pooled.std(ddof=1), n]
    return ClassicTestResult(
        method="Robust tests of equal variances (Levene, Brown-Forsythe)",
        statistic=w0,
        pvalue=float(stats.f.sf(w0, *df)),
        statistic_name="W0",
        df=df,
        n_obs=n,
        estimates={
            "W50": w50,
            "p_W50": float(stats.f.sf(w50, *df)),
            "W10": w10,
            "p_W10": float(stats.f.sf(w10, *df)),
        },
        table=table,
    )


# ------------------------------------------------------------------- oneway
def oneway(
    data: pd.DataFrame, y: str, by: str, compare: Optional[str] = None
) -> ClassicTestResult:
    """One-way analysis of variance.

    The F test that the group means are equal, Bartlett's test that the
    group variances are equal and, on request, every pairwise difference
    of means with a p-value adjusted for the number of comparisons (Stata
    ``oneway``, R ``aov`` / ``bartlett.test``).

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    by : str
    compare : {None, 'bonferroni', 'sidak', 'scheffe', 'tukey'}
        Adjustment of the pairwise comparisons. Each difference is the
        mean of the row group less the mean of the column group, tested
        with the pooled within-group variance. ``'tukey'`` refers
        ``sqrt(2) |t|`` to the studentized range with ``k`` groups and
        ``N - k`` degrees of freedom (Tukey-Kramer with unequal group
        sizes; R's ``TukeyHSD(aov(y ~ factor(g)))``, Stata's ``pwmean y,
        over(g) mcompare(tukey)``).

    Returns
    -------
    ClassicTestResult
        ``statistic`` is F with ``df = (k - 1, N - k)``. ``estimates``
        holds the sums of squares, mean squares, ``bartlett_chi2`` /
        ``bartlett_p`` and, with ``compare``, the tables
        ``differences`` and ``pvalues``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 2, 3, 4, 5, 6, 7, 8, 9],
    ...                    "g": [1, 1, 1, 2, 2, 2, 3, 3, 3]})
    >>> sp.oneway(df, "y", by="g").statistic
    27.0
    """
    if compare not in (None, "bonferroni", "sidak", "scheffe", "tukey"):
        raise MethodIncompatibility(
            f"oneway: unknown compare {compare!r}.",
            recovery_hint="Use 'bonferroni', 'sidak', 'scheffe' or 'tukey'.",
        )
    levels, parts = _groups(data, y, by, "oneway")
    k = len(parts)
    n = sum(p.size for p in parts)
    if n <= k:
        raise DataInsufficient(
            "oneway: no within-group degrees of freedom.",
            recovery_hint="Each group needs more than one observation overall.",
        )
    _reject_infinite(parts, y, "oneway")
    pooled = np.concatenate(parts)
    if np.unique(pooled).size < 2:
        raise DataInsufficient(
            f"oneway: {y!r} takes a single value, so there is no variation "
            "to split between and within groups.",
        )
    means = np.array([p.mean() for p in parts])
    sizes = np.array([p.size for p in parts], dtype=float)
    ss_between = float(np.sum(sizes * (means - pooled.mean()) ** 2))
    ss_within = float(sum(np.sum((p - p.mean()) ** 2) for p in parts))
    ms_between, ms_within = ss_between / (k - 1), ss_within / (n - k)
    f = ms_between / ms_within if ms_within > 0 else float("inf")
    estimates: Dict[str, Any] = {
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_between + ss_within,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "ms_total": (ss_between + ss_within) / (n - 1),
        "df_between": k - 1,
        "df_within": n - k,
        "r2": ss_between / (ss_between + ss_within),
        "rmse": float(np.sqrt(ms_within)),
    }
    variances = np.array([p.var(ddof=1) if p.size > 1 else np.nan for p in parts])
    if np.all(sizes > 1) and np.all(variances > 0):
        dof = sizes - 1
        pooled_var = float(np.sum(dof * variances) / np.sum(dof))
        m = np.sum(dof) * np.log(pooled_var) - np.sum(dof * np.log(variances))
        c = 1 + (np.sum(1 / dof) - 1 / np.sum(dof)) / (3 * (k - 1))
        estimates["bartlett_chi2"] = float(m / c)
        estimates["bartlett_p"] = float(stats.chi2.sf(m / c, k - 1))
    if compare is not None:
        diff = pd.DataFrame(np.nan, index=levels, columns=levels)
        pval = pd.DataFrame(np.nan, index=levels, columns=levels)
        pairs = k * (k - 1) / 2
        for i in range(k):
            for j in range(i):
                d = means[i] - means[j]
                t = d / np.sqrt(ms_within * (1 / sizes[i] + 1 / sizes[j]))
                p = 2 * stats.t.sf(abs(t), n - k)
                if compare == "bonferroni":
                    p = min(1.0, p * pairs)
                elif compare == "sidak":
                    # 1 - (1 - p)^m cancels to 0 below p ~ 1e-17; the
                    # log1p / expm1 form keeps full precision
                    p = float(-np.expm1(pairs * np.log1p(-p)))
                elif compare == "tukey":
                    from ..postestimation._tukey import tukey_pvalues

                    p = tukey_pvalues([t], k, n - k)[0]
                else:
                    p = float(stats.f.sf(t**2 / (k - 1), k - 1, n - k))
                diff.iloc[i, j], pval.iloc[i, j] = d, p
        estimates["differences"] = diff
        estimates["pvalues"] = pval
    table = pd.DataFrame(
        {
            "mean": means,
            "sd": np.sqrt(variances),
            "freq": sizes.astype(int),
        },
        index=levels,
    )
    table.loc["total"] = [pooled.mean(), pooled.std(ddof=1), n]
    return ClassicTestResult(
        method="One-way analysis of variance",
        statistic=float(f),
        pvalue=float(stats.f.sf(f, k - 1, n - k)),
        statistic_name="F",
        df=(k - 1, n - k),
        n_obs=n,
        estimates=estimates,
        table=table,
    )
