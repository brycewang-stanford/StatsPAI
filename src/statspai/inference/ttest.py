"""Student / Welch t tests on means: one sample, two samples, paired.

The estimand is a mean or a difference of two means. Stata's ``ttest`` and
R's ``t.test`` are the references; the conventions that differ between them
are parameters here rather than defaults to guess:

* The two-sample test pools the variances unless ``unequal=True`` (Stata's
  default; R's is the reverse).
* With unequal variances the degrees of freedom are Satterthwaite's, which
  is also what R's ``t.test`` reports and calls Welch's. Stata's ``welch``
  option is a different approximation (Welch 1947), selected by
  ``welch=True``.
* A ``by=`` difference is the mean of the group with the smaller value
  minus the mean of the group with the larger one, as in Stata.
  ``reverse=True`` gives the other sign (treated minus control for a 0/1
  column).
* The pooled test accepts a group of one observation next to a group of
  two or more, as R's ``t.test(var.equal = TRUE)`` does: the single
  observation adds nothing to the pooled variance and the degrees of
  freedom stay ``n1 + n2 - 2``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, MethodIncompatibility

__all__ = ["ttest", "TTestResult"]


class TTestResult(ResultProtocolMixin):
    """Outcome of :func:`ttest`.

    Attributes
    ----------
    estimate : float
        The sample mean (one sample), the mean of the differences (paired),
        or the difference between the two group means.
    se, statistic, df : float
        Standard error of ``estimate``, the t statistic for
        ``H0: estimate == null`` and its degrees of freedom.
    pvalue : float
        Two-sided p-value. ``pvalue_less`` and ``pvalue_greater`` are the
        one-sided ones (``Ha: diff < null`` and ``Ha: diff > null``).
    ci : tuple of float
        ``1 - alpha`` confidence interval for ``estimate``.
    groups : pandas.DataFrame
        One row per sample (and ``combined`` for two unpaired samples) with
        ``n``, ``mean``, ``se``, ``sd``, ``ci_lower`` and ``ci_upper``.
    method : str
        Which test was run.
    params, std_errors : pandas.Series
        ``estimate`` and ``se`` as one-row Series labelled by the estimand,
        the interface every other result has; ``nobs`` is ``n_obs``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"g": np.repeat([0, 1], 50)})
    >>> df["y"] = 1.0 + 0.5 * df.g + rng.normal(size=100)
    >>> res = sp.ttest(df, "y", by="g", unequal=True)
    >>> type(res).__name__
    'TTestResult'
    >>> list(res.groups.index)
    [0, 1, 'combined']
    >>> bool(res.ci[0] < res.estimate < res.ci[1])
    True
    >>> bool(res.params.iloc[0] == res.estimate), res.nobs
    (True, 100)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        method: str,
        estimate: float,
        se: float,
        statistic: float,
        df: float,
        pvalue: float,
        pvalue_less: float,
        pvalue_greater: float,
        ci: Tuple[float, float],
        null: float,
        alpha: float,
        n_obs: int,
        groups: pd.DataFrame,
    ) -> None:
        self.method = method
        self.estimand = "difference in means" if len(groups) > 1 else "mean"
        self.estimate = estimate
        self.se = se
        self.statistic = statistic
        self.df = df
        self.pvalue = pvalue
        self.pvalue_less = pvalue_less
        self.pvalue_greater = pvalue_greater
        self.ci = ci
        self.null = null
        self.alpha = alpha
        self.n_obs = n_obs
        self.groups = groups
        #: "t", or "z" when the result comes from :func:`ztest` / :func:`prtest`
        self.statistic_name = "t"
        #: :func:`prtest` only: the standard error under the null, which
        #: the statistic uses (``se`` is the one of the interval)
        self.se_null: Optional[float] = None

    @property
    def params(self) -> pd.Series:
        """``estimate`` as a one-row Series (the name every other result uses).

        The row is labelled by ``estimand``: ``'mean'`` (one sample) or
        ``'difference in means'`` (two samples, paired or not).
        """
        return pd.Series([self.estimate], index=[self.estimand], dtype=float)

    @property
    def std_errors(self) -> pd.Series:
        """``se`` as a one-row Series aligned with :attr:`params`."""
        return pd.Series([self.se], index=[self.estimand], dtype=float)

    @property
    def nobs(self) -> int:
        """Number of observations used (``n_obs``)."""
        return int(self.n_obs)

    def group(self, level: Any) -> pd.Series:
        """The row of ``groups`` for one level of ``by``.

        Since 1.48 ``groups`` is indexed by the levels as they are in the
        data (next to ``'combined'``), so ``groups.loc[1]`` works too; this
        also accepts the level as text (``res.group("1")``), the index of
        earlier releases.
        """
        if level in self.groups.index:
            row: pd.Series = self.groups.loc[level]
            return row

        def text(v: Any) -> str:
            if isinstance(v, (float, np.floating)) and float(v).is_integer():
                return str(int(v))
            return str(v)

        for key in self.groups.index:
            if text(key) == text(level):
                row = self.groups.loc[key]
                return row
        raise KeyError(
            f"{level!r} is not a group of this test; groups are "
            f"{list(self.groups.index)}"
        )

    def summary(self) -> str:
        level = 100 * (1 - self.alpha)
        table = self.groups.rename(
            columns={
                "n": "Obs",
                "mean": "Mean",
                "se": "Std. err.",
                "sd": "Std. dev.",
                "ci_lower": f"[{level:g}% conf.",
                "ci_upper": "interval]",
            }
        )
        lines = [
            self.method,
            "=" * len(self.method),
            table.to_string(float_format=lambda v: f"{v:.6g}"),
            "",
            f"{self.estimand} = {self.estimate:.6g}   (se {self.se:.6g})",
            (
                f"z = {self.statistic:.4f}"
                if self.statistic_name == "z"
                else f"t = {self.statistic:.4f},  degrees of freedom = {self.df:.6g}"
            ),
            f"H0: {self.estimand} = {self.null:g}",
            f"  Ha: <  p = {self.pvalue_less:.4f}",
            f"  Ha: != p = {self.pvalue:.4f}",
            f"  Ha: >  p = {self.pvalue_greater:.4f}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"TTestResult({self.method}: estimate={self.estimate:.6g}, "
            f"{self.statistic_name}={self.statistic:.4f}, df={self.df:.6g}, "
            f"p={self.pvalue:.4g})"
        )


def _row(x: np.ndarray, alpha: float) -> Dict[str, float]:
    n = x.size
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    half = stats.t.ppf(1 - alpha / 2, n - 1) * se if n > 1 else np.nan
    return {
        "n": n,
        "mean": mean,
        "se": se,
        "sd": sd,
        "ci_lower": mean - half,
        "ci_upper": mean + half,
    }


def _summary_samples(
    y: Optional[str],
    by: Optional[str],
    other: Optional[str],
    n: object,
    mean: object,
    sd: object,
    alpha: float,
) -> Dict[str, Dict[str, float]]:
    """One or two samples given as ``n`` / ``mean`` / ``sd``, as table rows."""
    if y is not None or by is not None or other is not None:
        raise MethodIncompatibility(
            "ttest: y / by / other name columns of data; pass data, or the "
            "summary statistics n=, mean= and sd=.",
            recovery_hint="sp.ttest(df, 'y', ...) or sp.ttest(n=10, mean=88, "
            "sd=1.1, mu=85).",
        )
    parts = []
    for value in (n, mean, sd):
        if value is None:
            raise MethodIncompatibility(
                "ttest: give data and y, or all of n=, mean= and sd=.",
                recovery_hint="sp.ttest(n=10, mean=88, sd=1.1, mu=85).",
            )
        seq = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
        parts.append([float(v) for v in seq])
    ns, means, sds = parts
    if len(ns) not in (1, 2) or not len(ns) == len(means) == len(sds):
        raise MethodIncompatibility(
            "ttest: n, mean and sd must each describe the same one or two " "samples.",
            recovery_hint="Pass scalars for one sample, pairs for two.",
        )
    rows: Dict[str, Dict[str, float]] = {}
    for i, (ni, mi, si) in enumerate(zip(ns, means, sds), start=1):
        if ni < 2 or ni != int(ni) or not si > 0:
            raise MethodIncompatibility(
                "ttest: n must be an integer of at least 2 and sd positive; "
                f"got n={ni!r}, sd={si!r}.",
                recovery_hint="sd is the sample standard deviation.",
            )
        se = si / np.sqrt(ni)
        half = stats.t.ppf(1 - alpha / 2, ni - 1) * se
        rows["x" if len(ns) == 1 else f"x{i}"] = {
            "n": int(ni), "mean": mi, "se": float(se), "sd": si,
            "ci_lower": float(mi - half), "ci_upper": float(mi + half),
        }  # fmt: skip
    return rows


def _plain(level: Any) -> Any:
    """A group level as a Python scalar (``np.int64(1)`` -> ``1``)."""
    return level.item() if isinstance(level, np.generic) else level


def _column(data: pd.DataFrame, name: str, argument: str = "y") -> pd.Series:
    if name not in data.columns:
        raise ColumnNotFound.from_missing(
            {argument: name},
            data.columns,
            message=f"ttest: column {name!r} is not in data.",
            extra_diagnostics={"columns": [str(c) for c in data.columns][:20]},
        )
    col = data[name]
    if not pd.api.types.is_numeric_dtype(col):
        raise MethodIncompatibility(
            f"ttest: column {name!r} is not numeric.",
            recovery_hint="Encode it as a number first, or use sp.tab for "
            "categorical variables.",
        )
    out = col.astype(float)
    n_inf = int(np.isinf(out.to_numpy()).sum())
    if n_inf:
        raise MethodIncompatibility(
            f"ttest: column {name!r} holds {n_inf} infinite value(s); a mean "
            "and a variance are not defined with them.",
            recovery_hint="Set them to missing (they are then dropped) or "
            "remove those rows.",
        )
    return out


def ttest(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    by: Optional[str] = None,
    *,
    other: Optional[str] = None,
    mu: float = 0.0,
    paired: bool = True,
    unequal: bool = False,
    welch: bool = False,
    reverse: bool = False,
    alpha: float = 0.05,
    n: Union[None, int, Sequence[int]] = None,
    mean: Union[None, float, Sequence[float]] = None,
    sd: Union[None, float, Sequence[float]] = None,
) -> TTestResult:
    """t test on a mean, a paired difference, or a difference of two means.

    Equivalent to Stata's ``ttest`` and R's ``t.test``.

    ======================================  ===============================
    Call                                    Stata
    ======================================  ===============================
    ``sp.ttest(df, "y", mu=5)``             ``ttest y == 5``
    ``sp.ttest(df, "y", by="g")``           ``ttest y, by(g)``
    ``sp.ttest(df, "y", other="x")``        ``ttest y == x``
    ``sp.ttest(df, "y", other="x",          ``ttest y == x, unpaired``
    paired=False)``
    ``sp.ttest(n=10, mean=88, sd=1.1,       ``ttesti 10 88 1.1 85``
    mu=85)``
    ======================================  ===============================

    Parameters
    ----------
    data : pandas.DataFrame, Series or array
        A Series or one-dimensional array is tested against ``mu`` as it
        is, with no ``y``.
    y : str
        The variable whose mean is tested.
    by : str, optional
        Grouping column with exactly two distinct non-missing values. The
        estimate is the mean of ``y`` in the group with the smaller value
        minus the mean in the group with the larger one (``reverse=True``
        for the other sign).
    other : str, optional
        A second variable. With ``paired=True`` (default) the test is on the
        mean of ``y - other`` over rows where both are observed; with
        ``paired=False`` the two columns are independent samples, each using
        its own non-missing rows.
    mu : float, default 0.0
        The null value: of the mean for one sample, of the difference
        otherwise.
    paired : bool, default True
        Only used with ``other=``.
    unequal : bool, default False
        Two unpaired samples: do not pool the variances. The degrees of
        freedom are Satterthwaite's (R's ``t.test`` default).
    welch : bool, default False
        Two unpaired samples: unequal variances with Welch's (1947) degrees
        of freedom instead of Satterthwaite's, as Stata's ``welch`` option.
        Implies ``unequal=True``.
    reverse : bool, default False
        Two unpaired samples: report the second sample minus the first.
        With ``by=`` on a 0/1 column that is treated minus control, where
        the default is control minus treated. The statistic changes sign
        and the two one-sided p-values swap; the two-sided p-value and
        the rows of ``groups`` are unchanged.
    alpha : float, default 0.05
        ``1 - alpha`` is the confidence level of the intervals.
    n, mean, sd : number or pair of numbers, optional
        Summary statistics in place of ``data``: observations, sample mean
        and sample standard deviation (divisor ``n - 1``) of one sample, or
        pairs for two independent samples (Stata's ``ttesti``).

    Returns
    -------
    TTestResult

    Raises
    ------
    MethodIncompatibility
        When ``by`` does not have exactly two groups, when ``by`` and
        ``other`` are both given, when ``reverse=True`` is given without
        two unpaired samples, or when a sample has fewer than two
        observations. The pooled two-sample test (``unequal=False``) is
        the exception: one of the two groups may have a single
        observation, as in R's ``t.test(var.equal = TRUE)``. That group
        has no standard deviation of its own (NaN in ``groups``) and
        the pooled variance comes from the other group.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"g": np.repeat([0, 1], 50)})
    >>> df["y"] = 1.0 + 0.5 * df.g + rng.normal(size=100)
    >>> res = sp.ttest(df, "y", by="g", unequal=True)
    >>> bool(res.pvalue < 0.05)
    True
    >>> one = sp.ttest(df, "y", mu=1.0)
    >>> one.method
    'One-sample t test'
    >>> # treated minus control instead of group 0 minus group 1
    >>> rev = sp.ttest(df, "y", by="g", reverse=True)
    >>> bool(rev.estimate == -sp.ttest(df, "y", by="g").estimate)
    True
    """
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"ttest: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="alpha is 1 minus the confidence level, e.g. 0.05.",
        )
    if by is not None and other is not None:
        raise MethodIncompatibility(
            "ttest: pass by= (one variable, two groups) or other= (two "
            "variables), not both.",
            recovery_hint="Drop one of the two arguments.",
        )
    unequal = bool(unequal or welch)
    if isinstance(data, (pd.Series, np.ndarray, list, tuple)):
        # one series: its mean against mu
        values = np.asarray(data, dtype=float)
        if values.ndim != 1 or y is not None or by is not None or other is not None:
            raise MethodIncompatibility(
                "ttest: a bare series can only be tested against mu=.",
                recovery_hint="Pass a DataFrame and name the columns.",
            )
        name = getattr(data, "name", None)
        y = "x" if name is None else str(name)
        data = pd.DataFrame({y: values})
    summary = data is None
    if summary:
        samples = _summary_samples(y, by, other, n, mean, sd, alpha)
    elif n is not None or mean is not None or sd is not None:
        raise MethodIncompatibility(
            "ttest: n=, mean= and sd= are summary statistics, used in place "
            "of data.",
            recovery_hint="Drop them, or drop data.",
        )
    elif y is None:
        raise MethodIncompatibility(
            "ttest: y= names the variable to test.",
            recovery_hint="Pass the column name.",
        )
    if not summary:
        check_columns(data, {"y": y, "by": by, "other": other}, function="ttest")
    yv = _column(data, cast(str, y)) if not summary else None

    def too_small(label: str) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"ttest: {label} has fewer than two non-missing observations, so "
            "its variance is not defined.",
            recovery_hint="Check the sample and the grouping column.",
        )

    # largest magnitude among the values tested: a standard error is "zero"
    # relative to it (a constant difference of two varying columns leaves
    # rounding error of that order, not an exact 0)
    scale = 0.0
    two_unpaired = (
        len(samples) == 2 if summary else by is not None or (other and not paired)
    )
    if reverse and not two_unpaired:
        raise MethodIncompatibility(
            "ttest: reverse=True swaps the two samples of an unpaired "
            "two-sample test; this call has one sample or a paired difference.",
            recovery_hint="Drop reverse=, or for a paired test swap y and other.",
        )
    # ---------------------------------------------- one sample / paired
    if summary and len(samples) == 1:
        ((label, base),) = samples.items()
        rows = {label: base}
        est, se, dof = base["mean"], base["se"], float(base["n"] - 1)
        n_obs = int(base["n"])
        method = "One-sample t test"
        groups = pd.DataFrame.from_dict(rows, orient="index")
    elif by is None and not summary and (other is None or paired):
        if other is None:
            x = yv.dropna().to_numpy()
            method, labels = "One-sample t test", {y: x}
        else:
            ov = _column(data, other, "other")
            keep = yv.notna() & ov.notna()
            x = (yv[keep] - ov[keep]).to_numpy()
            method = "Paired t test"
            labels = {y: yv[keep].to_numpy(), other: ov[keep].to_numpy(), "diff": x}
        if x.size < 2:
            raise too_small(y)
        scale = max(float(np.max(np.abs(v))) for v in labels.values())
        rows = {k: _row(v, alpha) for k, v in labels.items()}
        base = rows["diff"] if other is not None else rows[y]
        est, se, dof = base["mean"], base["se"], float(x.size - 1)
        n_obs = int(x.size)
        groups = pd.DataFrame.from_dict(rows, orient="index")
    # ---------------------------------------------- two unpaired samples
    else:
        if summary:
            names = list(samples)
            ra, rb = samples[names[0]], samples[names[1]]
            a = b = np.empty(0)
        elif by is not None:
            gv = data[by]
            keep = yv.notna() & gv.notna()
            levels = sorted(pd.unique(gv[keep]))
            if len(levels) != 2:
                raise MethodIncompatibility(
                    f"ttest: by={by!r} must have exactly two groups; found "
                    f"{len(levels)}.",
                    recovery_hint="Restrict the data to two groups, or use "
                    "sp.regress with C(group) for several.",
                    diagnostics={"n_groups": len(levels)},
                )
            a = yv[keep & (gv == levels[0])].to_numpy()
            b = yv[keep & (gv == levels[1])].to_numpy()
            # the levels as they are in the data (``groups.loc[1]``)
            names = [_plain(levels[0]), _plain(levels[1])]
        else:
            a = yv.dropna().to_numpy()
            # the label as given: an integer column label stays an integer
            b = _column(data, cast(str, other), "other").dropna().to_numpy()
            names = [cast(str, y), cast(str, other)]
        if not summary:
            # The pooled variance needs n1 + n2 - 2 >= 1, not two
            # observations in each group: a single observation has no
            # variance of its own and contributes none (R's t.test with
            # var.equal = TRUE). Unequal variances need both.
            least = 1 if not unequal and a.size + b.size > 2 else 2
            if a.size < least:
                raise too_small(names[0])
            if b.size < least:
                raise too_small(names[1])
            ra, rb = _row(a, alpha), _row(b, alpha)
            scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
        na, nb = int(ra["n"]), int(rb["n"])
        va = ra["sd"] ** 2 if na > 1 else 0.0
        vb = rb["sd"] ** 2 if nb > 1 else 0.0
        est = ra["mean"] - rb["mean"]
        if reverse:
            est = -est
        if unequal:
            qa, qb = va / na, vb / nb
            se = float(np.sqrt(qa + qb))
            if welch:
                dof = -2.0 + (qa + qb) ** 2 / (qa**2 / (na + 1) + qb**2 / (nb + 1))
                kind = "unequal variances (Welch's degrees of freedom)"
            else:
                dof = (qa + qb) ** 2 / (qa**2 / (na - 1) + qb**2 / (nb - 1))
                kind = "unequal variances (Satterthwaite's degrees of freedom)"
        else:
            dof = float(na + nb - 2)
            pooled = ((na - 1) * va + (nb - 1) * vb) / dof
            se = float(np.sqrt(pooled * (1 / na + 1 / nb)))
            kind = "equal variances"
        method = f"Two-sample t test with {kind}"
        n_obs = int(na + nb)
        table = {names[0]: ra, names[1]: rb}
        if not summary:
            table["combined"] = _row(np.concatenate([a, b]), alpha)
        groups = pd.DataFrame.from_dict(table, orient="index")

    groups["n"] = groups["n"].astype(int)
    if not se > 1e-10 * scale:
        raise MethodIncompatibility(
            "ttest: the standard error is zero (no variation in the sample), "
            "so the t statistic is not defined.",
            recovery_hint="Check that the variable is not constant.",
        )
    statistic = (est - mu) / se
    less = float(stats.t.cdf(statistic, dof))
    greater = float(stats.t.sf(statistic, dof))
    half = float(stats.t.ppf(1 - alpha / 2, dof)) * se
    return TTestResult(
        method=method,
        estimate=float(est),
        se=float(se),
        statistic=float(statistic),
        df=float(dof),
        pvalue=float(2 * min(less, greater)),
        pvalue_less=less,
        pvalue_greater=greater,
        ci=(float(est - half), float(est + half)),
        null=float(mu),
        alpha=float(alpha),
        n_obs=n_obs,
        groups=groups,
    )
