"""The reference distribution behind a reported p-value and interval.

A result stores an estimate, its standard error, a p-value and an interval
at the level the model was fitted with. An interval at *another* level has to
use the same distribution: t with the fit's degrees of freedom, or the
normal. Each estimator records those degrees of freedom in its own place
(``df_resid``, ``conventions['crit_df']``, ``df``, one per coefficient, or
nowhere), and before 1.62 ``tidy(conf_level=)`` / ``conf_int(alpha=)`` of most
result classes fell back to the normal: a 90% interval of a clustered event
study used 1.645 next to a 95% one built from t(G - 1).

:func:`reference_df` reads the distribution off the reported numbers
themselves, so that every level of one fit agrees with its default one.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np

_P_RTOL = 1e-7
_CRIT_RTOL = 1e-8


def two_sided_p(stat: float, df: float) -> float:
    """Two-sided p-value of ``stat`` under t(df); ``df=inf`` is the normal."""
    from .._deferred import stats

    if math.isinf(df):
        return float(2 * stats.norm.sf(abs(stat)))
    return float(2 * stats.t.sf(abs(stat), df))


def critical_value(alpha: float, df: float) -> float:
    """Two-sided critical value under t(df); ``df=inf`` is the normal."""
    from .._deferred import stats

    if math.isinf(df):
        return float(stats.norm.ppf(1 - alpha / 2))
    return float(stats.t.ppf(1 - alpha / 2, df))


def pick_crit_dist(crit_dist: Any, *, function: str, default: str, t_rule: str) -> str:
    """Validate ``crit_dist=`` of an estimator whose references disagree.

    Returns ``'normal'`` or ``'t'``; ``None`` is ``default``. ``t_rule`` says
    in words which degrees of freedom ``'t'`` uses, for the error message.
    """
    from ..exceptions import MethodIncompatibility

    if crit_dist is None:
        return default
    value = crit_dist.strip().lower() if isinstance(crit_dist, str) else crit_dist
    if value in ("normal", "t"):
        return str(value)
    raise MethodIncompatibility(
        f"{function}: crit_dist={crit_dist!r} is not recognised.",
        recovery_hint=f"Pass crit_dist='normal' or crit_dist='t' ({t_rule}).",
        diagnostics={"crit_dist": repr(crit_dist), "allowed": ["normal", "t"]},
    )


def _solve_df(crit: float, alpha: float) -> Optional[float]:
    """The degrees of freedom whose t critical value is ``crit``."""
    from scipy import optimize

    z = critical_value(alpha, math.inf)
    if abs(crit - z) <= _CRIT_RTOL * z:
        return math.inf
    if not z < crit < critical_value(alpha, 0.5):
        return None
    try:
        df = optimize.brentq(
            lambda d: critical_value(alpha, d) - crit, 0.5, 1e9, xtol=1e-10, rtol=1e-14
        )
    except ValueError:
        return None
    nearest = float(round(df))
    if nearest >= 1 and abs(critical_value(alpha, nearest) - crit) <= _CRIT_RTOL * crit:
        return nearest
    return float(df)


def _clean(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values:
        try:
            df = float(value)
        except (TypeError, ValueError):
            continue
        if df > 0 and not math.isnan(df):
            out.append(df)
    return out


def reference_df(
    estimate: Any,
    se: Any,
    pvalue: Any = None,
    lower: Any = None,
    upper: Any = None,
    alpha: float = 0.05,
    recorded: Iterable[Any] = (),
) -> Optional[float]:
    """Degrees of freedom of the t distribution one reported row used.

    ``math.inf`` stands for the normal. ``recorded`` holds the degrees of
    freedom the fit wrote down; one of them is returned only if the reported
    numbers agree with it. Returns ``None`` when the numbers do not determine
    the distribution, or do not come from one (a bootstrap interval, a
    uniform band, a test that is not ``estimate / se``).
    """
    try:
        est, s = float(estimate), float(se)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(est) and math.isfinite(s) and s > 0):
        return None
    stat = est / s
    try:
        p = float(pvalue)
    except (TypeError, ValueError):
        p = math.nan
    p_known = math.isfinite(p) and 1e-300 < p <= 1 and abs(stat) > 1e-6
    candidates = _clean(recorded)

    def p_agrees(df: float) -> bool:
        return abs(two_sided_p(stat, df) - p) <= _P_RTOL * p

    try:
        lo, hi = float(lower), float(upper)
    except (TypeError, ValueError):
        lo = hi = math.nan
    if math.isfinite(lo) and math.isfinite(hi):
        half = (hi - lo) / 2
        centre_gap = abs((hi + lo) / 2 - est)
        if half <= 0 or centre_gap > 1e-8 * max(half, abs(est)):
            return None
        df = _solve_df(half / s, alpha)
        if df is None:
            return None
        for cand in candidates:
            if abs(critical_value(alpha, cand) - half / s) <= _CRIT_RTOL * half / s:
                df = cand
                break
        if p_known:
            return df if p_agrees(df) else None
        # The interval alone: trust it where it is the normal one or matches
        # degrees of freedom the fit recorded.
        return df if math.isinf(df) or df in candidates else None
    if p_known:
        for cand in [math.inf, *candidates]:
            if p_agrees(cand):
                return cand
    return None


def log_scale_fit(
    estimate: Any,
    se: Any,
    pvalue: Any,
    lower: Any,
    upper: Any,
    alpha: float = 0.05,
) -> Optional[Tuple[float, float]]:
    """``(se of log(estimate), df)`` of a ratio whose inference is on the log.

    A risk, odds or hazard ratio is reported with the interval
    ``exp(log(estimate) -/+ crit * se_log)`` and the p-value of
    ``log(estimate) / se_log``, next to the delta-method standard error
    ``estimate * se_log``. Returns ``None`` unless the p-value and the
    interval both say so.
    """
    try:
        est, s, p, lo, hi = (float(v) for v in (estimate, se, pvalue, lower, upper))
    except (TypeError, ValueError):
        return None
    if not (all(math.isfinite(v) for v in (est, s, p, lo, hi)) and min(est, s, lo) > 0):
        return None
    if reference_df(est, s, p, lo, hi, alpha) is not None:
        return None  # built on the scale of the estimate
    mid, half = math.log(est), (math.log(hi) - math.log(lo)) / 2
    if half <= 0 or abs((math.log(hi) + math.log(lo)) / 2 - mid) > 1e-8 * max(
        half, abs(mid)
    ):
        return None
    for se_log in (s / est, s):
        df = _solve_df(half / se_log, alpha)
        if df is None:
            continue
        want = two_sided_p(mid / se_log, df)
        if abs(want - p) <= _P_RTOL * want:
            return se_log, df
    return None


def log_scale_interval(
    estimate: float, se_log: float, df: float, alpha: float
) -> Tuple[float, float]:
    """``exp(log(estimate) -/+ crit * se_log)`` at level ``1 - alpha``."""
    half = critical_value(alpha, df) * se_log
    mid = math.log(estimate)
    return math.exp(mid - half), math.exp(mid + half)


def reference_dfs(
    estimate: Any,
    se: Any,
    pvalue: Any = None,
    lower: Any = None,
    upper: Any = None,
    alpha: float = 0.05,
    recorded: Iterable[Any] = (),
) -> np.ndarray:
    """:func:`reference_df` row by row (``nan`` where undetermined).

    Rows that do not determine the distribution take the one the other rows
    share, when they all share one.
    """
    est = np.asarray(estimate, dtype=float).ravel()
    n = est.size
    recorded = list(recorded)

    def column(values: Any) -> np.ndarray:
        if values is None:
            return np.full(n, np.nan)
        arr = np.asarray(values, dtype=float).ravel()
        return arr if arr.size == n else np.full(n, np.nan)

    s, p, lo, hi = column(se), column(pvalue), column(lower), column(upper)
    out = np.full(n, np.nan)
    for i in range(n):
        df = reference_df(est[i], s[i], p[i], lo[i], hi[i], alpha, recorded)
        if df is not None:
            out[i] = df
    known = out[~np.isnan(out)]
    if known.size and known.size < n and np.all(known == known[0]):
        out[np.isnan(out)] = known[0]
    return out


def recorded_dfs(obj: Any) -> List[float]:
    """Degrees of freedom a result object wrote down, wherever it did."""
    found: List[Any] = []
    info = getattr(obj, "model_info", None)
    info = info if isinstance(info, dict) else {}
    conventions = info.get("conventions")
    if isinstance(conventions, dict):
        found.append(conventions.get("crit_df"))
    for source in (info, getattr(obj, "data_info", None)):
        if isinstance(source, dict):
            found += [source.get(k) for k in ("df_resid", "df_inference", "df")]
    for name in ("df_resid", "df_inference", "dof", "df"):
        try:
            found.append(getattr(obj, name, None))
        except (TypeError, ValueError, RuntimeError, LookupError):
            # a property that refuses is not a record
            continue
    return _clean(v for v in found if not isinstance(v, (bool, str, dict)))
