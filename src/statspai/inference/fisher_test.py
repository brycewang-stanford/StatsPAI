"""Fisher's exact test of independence on an r x c table of counts.

:func:`fisher_test` is the classical conditional test of R's
``fisher.test`` and Stata's ``tabulate ..., exact``: the margins are fixed
and the p-value sums the hypergeometric probabilities of every table with
those margins that is no more likely than the observed one. It is not the
randomization-inference :func:`statspai.fisher_exact`, which tests a sharp
null for a treatment effect.

For a 2 x 2 table the result also carries the one-sided p-values, the
conditional maximum-likelihood odds ratio and its exact interval, as R
reports them.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .._deferred import optimize, stats
from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from .rank_tests import ClassicTestResult

__all__ = ["fisher_test"]

#: Two tables are equally likely when their probabilities agree to this
#: relative error (R ``fisher.test`` uses ``1 + 1e-7``).
_REL_ERR = 1e-7
#: Refuse tables whose enumeration would hold more partial states.
_MAX_STATES = 2_000_000


def _counts(
    data: Any, row: Optional[str], col: Optional[str]
) -> Tuple[np.ndarray, List[Any], List[Any]]:
    if row is not None or col is not None:
        if row is None or col is None:
            raise MethodIncompatibility(
                "fisher_test: pass both row= and col= to tabulate data, or "
                "neither to pass a table of counts.",
                recovery_hint="sp.fisher_test(df, 'treated', 'outcome')",
            )
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                "fisher_test: row= and col= name columns of a DataFrame.",
                recovery_hint="Pass the raw data as a DataFrame.",
            )
        check_columns(data, {"row": row, "col": col}, function="fisher_test")
        ct = pd.crosstab(data[row], data[col])
        return ct.to_numpy(), list(ct.index), list(ct.columns)
    if isinstance(data, pd.DataFrame):
        arr = data.to_numpy()
        rows, cols = list(data.index), list(data.columns)
    else:
        arr = np.asarray(data)
        rows = list(range(arr.shape[0])) if arr.ndim == 2 else []
        cols = list(range(arr.shape[1])) if arr.ndim == 2 else []
    return arr, rows, cols


def _validated(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise MethodIncompatibility(
            f"fisher_test: the table must be two-dimensional, got shape "
            f"{arr.shape}.",
            recovery_hint="Pass a list of rows, e.g. [[3, 1], [1, 3]].",
        )
    try:
        flt = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            "fisher_test: the table must hold counts.",
            recovery_hint="To tabulate raw data pass row= and col=.",
        ) from exc
    if not np.all(np.isfinite(flt)) or np.any(flt < 0) or np.any(flt != np.round(flt)):
        raise MethodIncompatibility(
            "fisher_test: every cell must be a non-negative integer count.",
            recovery_hint="To tabulate raw data pass row= and col=.",
        )
    out: np.ndarray = flt.astype(np.int64)
    out = out[out.sum(axis=1) > 0][:, out.sum(axis=0) > 0]
    if out.shape[0] < 2 or out.shape[1] < 2:
        raise DataInsufficient(
            "fisher_test: after dropping empty rows and columns the table "
            f"is {out.shape[0]} x {out.shape[1]}; at least 2 x 2 is needed.",
            recovery_hint="Both variables need two or more observed values.",
        )
    return out


def _compositions(total: int, caps: Tuple[int, ...]) -> Iterator[Tuple[int, ...]]:
    """Vectors ``x`` with ``sum(x) == total`` and ``0 <= x_i <= caps_i``."""
    if len(caps) == 1:
        if total <= caps[0]:
            yield (total,)
        return
    rest = sum(caps[1:])
    for first in range(max(0, total - rest), min(caps[0], total) + 1):
        for tail in _compositions(total - first, caps[1:]):
            yield (first,) + tail


def _rxc_pvalue(obs: np.ndarray) -> Tuple[float, float]:
    """Exact two-sided p-value and the probability of the observed table.

    Columns are filled one at a time; the state is the vector of row sums
    still to place. Paths reaching a state are kept as distinct values of
    ``sum log(x!)`` with their multiplicities, so tables of equal
    probability are counted together.
    """
    if obs.shape[0] > obs.shape[1]:
        obs = obs.T
    r = obs.sum(axis=1)
    c = obs.sum(axis=0)
    n = int(obs.sum())
    log_const = float(gammaln(r + 1).sum() + gammaln(c + 1).sum() - gammaln(n + 1))
    cost_obs = float(gammaln(obs + 1).sum())
    states: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {
        tuple(int(v) for v in r): (np.zeros(1), np.ones(1))
    }
    for cj in c:
        grown: Dict[Tuple[int, ...], List[Tuple[np.ndarray, np.ndarray]]] = {}
        for st, (costs, mult) in states.items():
            for vec in _compositions(int(cj), st):
                add = float(gammaln(np.asarray(vec) + 1.0).sum())
                key = tuple(s - v for s, v in zip(st, vec))
                grown.setdefault(key, []).append((costs + add, mult))
        if len(grown) > _MAX_STATES:
            raise MethodIncompatibility(
                "fisher_test: the table is too large to enumerate exactly.",
                recovery_hint=(
                    "Use the chi-squared test (sp.tab) or scipy's Monte "
                    "Carlo fisher_exact for a table this large."
                ),
                diagnostics={"states": len(grown)},
            )
        states = {}
        for key, parts in grown.items():
            costs = np.concatenate([p[0] for p in parts])
            mult = np.concatenate([p[1] for p in parts])
            # Merge equal probabilities; keep an unrounded representative.
            _, first, inv = np.unique(
                np.round(costs, 9), return_index=True, return_inverse=True
            )
            states[key] = (costs[first], np.bincount(inv.ravel(), weights=mult))
    costs, mult = states[tuple([0] * len(r))]
    keep = costs >= cost_obs - _REL_ERR
    pvalue = float(np.sum(mult[keep] * np.exp(log_const - costs[keep])))
    return min(pvalue, 1.0), float(np.exp(log_const - cost_obs))


# ---------------------------------------------------------------- 2 x 2
def _odds_ratio_2x2(
    obs: np.ndarray, alpha: float, alternative: str
) -> Dict[str, float]:
    """Conditional MLE of the odds ratio and its exact interval (R)."""
    m = int(obs[:, 0].sum())
    nn = int(obs[:, 1].sum())
    k = int(obs[0, :].sum())
    x = int(obs[0, 0])
    lo, hi = max(0, k - nn), min(k, m)
    support = np.arange(lo, hi + 1)
    logdc = stats.hypergeom.logpmf(support, m + nn, m, k)

    def dens(ncp: float) -> np.ndarray:
        d = logdc + np.log(ncp) * support
        d = np.exp(d - d.max())
        out: np.ndarray = d / d.sum()
        return out

    def mean(ncp: float) -> float:
        return float(np.sum(support * dens(ncp)))

    def cdf(ncp: float, upper: bool) -> float:
        d = dens(ncp)
        return float(d[support >= x].sum() if upper else d[support <= x].sum())

    def root(f: Any, target: float) -> float:
        """``t`` in (0, inf) with ``f(t) == target``, ``f`` increasing,
        searched on (0, 1] or through ``1 / t`` as R's ``fisher.test``."""
        start = f(1.0)
        if start == target:
            return 1.0
        if start > target:
            return float(
                optimize.brentq(
                    lambda t: f(t) - target, 1e-300, 1.0, xtol=1e-300, rtol=1e-13
                )
            )
        inv = optimize.brentq(
            lambda t: f(1.0 / t) - target,
            np.finfo(float).eps,
            1.0,
            xtol=1e-300,
            rtol=1e-13,
        )
        return float(1.0 / inv)

    if x == lo:
        est = 0.0
    elif x == hi:
        est = float("inf")
    else:
        est = root(mean, float(x))  # the conditional mean rises with ncp

    def upper_limit(a: float) -> float:
        # P(X <= x; t) falls with t: solve -P = -a.
        if x == hi:
            return float("inf")
        return root(lambda t: -cdf(t, upper=False), -a)

    def lower_limit(a: float) -> float:
        # P(X >= x; t) rises with t.
        if x == lo:
            return 0.0
        return root(lambda t: cdf(t, upper=True), a)

    if alternative == "less":
        ci = (0.0, upper_limit(alpha))
    elif alternative == "greater":
        ci = (lower_limit(alpha), float("inf"))
    else:
        ci = (lower_limit(alpha / 2), upper_limit(alpha / 2))
    return {
        "odds_ratio": est,
        "ci_lower": ci[0],
        "ci_upper": ci[1],
        "pvalue_less": float(stats.hypergeom.cdf(x, m + nn, m, k)),
        "pvalue_greater": float(stats.hypergeom.sf(x - 1, m + nn, m, k)),
    }


def fisher_test(
    data: Any,
    row: Optional[str] = None,
    col: Optional[str] = None,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> ClassicTestResult:
    """Fisher's exact test of independence for an r x c table.

    Equivalent to R's ``fisher.test`` and Stata's ``tabulate row col,
    exact`` (``tabi`` for typed-in counts). The margins are held fixed and
    the two-sided p-value adds up the probabilities of every table with
    those margins that is no more likely than the observed one.

    Not to be confused with :func:`statspai.fisher_exact`, the
    randomization-inference test of a sharp null treatment effect.

    Parameters
    ----------
    data : array-like or pandas.DataFrame
        A table of counts (list of rows, ndarray or DataFrame), or raw data
        when ``row`` and ``col`` are given.
    row, col : str, optional
        Columns of ``data`` to cross-tabulate. Leave both out to pass a
        table of counts.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Direction of the alternative. The one-sided choices exist only for
        a 2 x 2 table, where they are about the odds ratio (``"less"``:
        odds ratio below 1).
    alpha : float, default 0.05
        ``1 - alpha`` is the confidence level of the odds-ratio interval
        (2 x 2 only).

    Returns
    -------
    ClassicTestResult
        ``pvalue`` is the p-value of the chosen alternative; ``statistic``
        is the probability of the observed table under independence
        (``statistic_name == "table probability"``). For a 2 x 2 table
        ``estimates`` also holds ``odds_ratio`` (the conditional maximum
        likelihood estimate R reports, not the sample cross-product
        ratio), ``ci_lower`` / ``ci_upper``, ``pvalue_two_sided``,
        ``pvalue_less``, ``pvalue_greater`` and ``pvalue_one_sided``
        (the smaller of the two, Stata's "1-sided Fisher's exact").

    Raises
    ------
    MethodIncompatibility
        Cells that are not non-negative integers, a one-sided alternative
        on a table larger than 2 x 2, or a table too large to enumerate.
    DataInsufficient
        Fewer than two non-empty rows or columns.

    Notes
    -----
    Two tables count as equally likely when their probabilities agree to
    a relative error of ``1e-7``, as in R. Empty rows and columns are
    dropped first. The enumeration is exact; very large tables with many
    observations are refused rather than approximated.

    References
    ----------
    fisher1935design

    Examples
    --------
    >>> import statspai as sp
    >>> # R: fisher.test(matrix(c(3, 1, 1, 3), 2)) -> p-value = 0.4857
    >>> res = sp.fisher_test([[3, 1], [1, 3]])
    >>> round(res.pvalue, 4)
    0.4857
    >>> round(res.estimates["pvalue_greater"], 4)
    0.2429
    """
    alt = str(alternative).strip().lower().replace(".", "-").replace("_", "-")
    if alt not in ("two-sided", "less", "greater"):
        raise MethodIncompatibility(
            f"fisher_test: alternative must be 'two-sided', 'less' or "
            f"'greater', got {alternative!r}.",
            recovery_hint="alternative='two-sided' is Stata's Fisher's exact.",
        )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"fisher_test: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="alpha=0.05 gives a 95% interval.",
        )
    arr, row_labels, col_labels = _counts(data, row, col)
    obs = _validated(arr)
    p_two, p_table = _rxc_pvalue(obs)
    estimates: Dict[str, Any] = {"pvalue_two_sided": p_two}
    if obs.shape == (2, 2):
        estimates.update(_odds_ratio_2x2(obs, alpha, alt))
        estimates["pvalue_one_sided"] = min(
            estimates["pvalue_less"], estimates["pvalue_greater"]
        )
    elif alt != "two-sided":
        raise MethodIncompatibility(
            "fisher_test: a one-sided alternative needs a 2 x 2 table; "
            f"this one is {obs.shape[0]} x {obs.shape[1]}.",
            recovery_hint="Use alternative='two-sided'.",
        )
    pvalue = {
        "two-sided": p_two,
        "less": estimates.get("pvalue_less", p_two),
        "greater": estimates.get("pvalue_greater", p_two),
    }[alt]
    shape_ok = len(row_labels) == arr.shape[0] and len(col_labels) == arr.shape[1]
    table = pd.DataFrame(
        np.asarray(arr, dtype=float).astype(np.int64),
        index=row_labels if shape_ok else None,
        columns=col_labels if shape_ok else None,
    )
    return ClassicTestResult(
        method="Fisher's exact test"
        + ("" if alt == "two-sided" else f" (alternative: {alt})"),
        statistic=p_table,
        pvalue=float(pvalue),
        statistic_name="table probability",
        n_obs=int(obs.sum()),
        estimates=estimates,
        table=table,
    )
