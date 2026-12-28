"""Generic broom-style ``tidy()`` / ``glance()`` for result objects.

``CausalResult`` and ``EconometricResults`` have their own. The ~360 domain
result classes that inherit :class:`statspai._result_serialize.ResultProtocolMixin`
get these defaults, so ``r.tidy()`` / ``r.glance()`` work on every result
(the 2026-10-19 audit found 346 result classes without them).

``tidy`` reads, in order: a coefficient vector (``params`` with standard
errors, or ``params`` as a coefficient table with estimate and standard
error columns), a headline scalar (``estimate`` / ``att`` / ``ate`` ... with its
``se``), or a test (``statistic`` with ``pvalue``). A result with none of
these has no estimate table and ``tidy`` refuses with a typed error rather
than inventing one; ``glance`` (the scalar fields, one row) always works.
"""

from __future__ import annotations

import warnings
from inspect import signature
from typing import Any, Dict, List, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd

TIDY_COLUMNS = [
    "term",
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
]

_ESTIMATE_NAMES = ("estimate", "att", "ate", "effect", "coef", "beta", "late")
_SE_NAMES = ("se", "std_error", "std_err", "stderr")
_P_NAMES = ("pvalue", "p_value", "pval")
_STAT_NAMES = ("statistic", "stat", "test_statistic", "t_stat", "z_stat")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, np.ndarray) and value.size == 1:
        return float(value.ravel()[0])
    return None


def _first_number(obj: Any, names: tuple) -> Optional[float]:
    for name in names:
        val = _number(getattr(obj, name, None))
        if val is not None:
            return val
    return None


def _as_series(values: Any, index: pd.Index) -> Optional[pd.Series]:
    if values is None:
        return None
    if isinstance(values, pd.Series):
        return values.reindex(index)
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size != len(index):
        return None
    return pd.Series(arr, index=index)


_T = TypeVar("_T")


def with_level(result: _T, alpha: float) -> _T:
    """Keep the level of the limits on a result that has no field for it."""
    result._level_alpha = float(alpha)  # type: ignore[attr-defined]
    return result


def _recorded_alpha(obj: Any) -> Optional[float]:
    """One minus the level of the limits a result stores, if it says."""
    info = getattr(obj, "model_info", None)
    info = info if isinstance(info, dict) else {}
    level = _number(getattr(obj, "level", None))
    for value in (
        # first: ``alpha`` is the adjustment matrix of a VECResult
        getattr(obj, "_level_alpha", None),
        getattr(obj, "alpha", None),
        info.get("alpha"),
        getattr(obj, "_alpha", None),
        None if level is None or level <= 0.5 else round(1 - level, 12),
    ):
        # an array is a parameter: ``alpha`` of a GARCHResult holds the ARCH
        # coefficients, and one of 0.07 is no 93% level
        alpha = None if isinstance(value, np.ndarray) else _number(value)
        if alpha is not None and 0 < alpha < 1:
            return alpha
    return None


def _fit_alpha(obj: Any) -> float:
    """Level of the intervals a result stores (0.05 unless it says)."""
    alpha = _recorded_alpha(obj)
    return 0.05 if alpha is None else alpha


def check_stored_level(
    conf_level: Optional[float], level: float, hint: str = "Refit with alpha={:.6g}."
) -> None:
    """Refuse another level for limits that exist at one level only.

    ``hint`` has a place for ``1 - conf_level`` or for ``{level}``.
    """
    if conf_level is not None and abs(float(conf_level) - level) > 1e-9:
        from .exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"the intervals of this result have level {level:g}; got "
            f"{conf_level:g}. They are not estimate -/+ crit * se.",
            recovery_hint=hint.format(1 - float(conf_level), level=float(conf_level)),
        )


def warn_wald_instead(alpha: float, fit_alpha: float, category: Any = None) -> None:
    """The stored interval is of another kind than the one returned."""
    from .exceptions import StatsPAIWarning

    warnings.warn(
        f"the {100 * (1 - alpha):g}% interval returned here is estimate -/+ crit * "
        f"se. The {100 * (1 - fit_alpha):g}% interval of the fit is of another kind "
        "(bootstrap percentiles, bias-corrected, an inverted test); refit with "
        f"alpha={alpha:.6g} for that interval at this level.",
        StatsPAIWarning,
        stacklevel=4,
    )


def _wald(
    est: Any,
    se: Any,
    pv: Any,
    lo: Any,
    hi: Any,
    conf_level: float,
    fit_alpha: float,
    recorded: Any = (),
    says: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """``estimate -/+ crit * se`` at ``conf_level``, row by row.

    ``crit`` comes from the distribution the row's own p-value and stored
    interval use (t with the fit's degrees of freedom, or the normal); the
    normal where they do not determine one. A ratio whose own p-value and
    interval are built on the log scale stays there. At the level of the fit,
    when the result ``says`` which it is, the stored limits come back.
    """
    from .core._reference_dist import (
        critical_value,
        log_scale_fit,
        log_scale_interval,
        reference_dfs,
    )

    b = np.asarray(est, dtype=float).ravel()
    s = np.asarray(se, dtype=float).ravel()
    dfs = reference_dfs(b, s, pv, lo, hi, fit_alpha, recorded)
    dfs = np.where(np.isnan(dfs), np.inf, dfs)
    crit = np.array([critical_value(1 - conf_level, d) for d in dfs])
    lower, upper = b - crit * s, b + crit * s
    if lo is None or hi is None:
        return lower, upper
    low, high = (np.asarray(v, dtype=float).ravel() for v in (lo, hi))
    if says and abs(1 - conf_level - fit_alpha) < 1e-9:
        stored = np.isfinite(low) & np.isfinite(high)
        return np.where(stored, low, lower), np.where(stored, high, upper)
    other = np.abs((low + high) / 2 - b) > 1e-6 * s
    if pv is not None:
        p = np.asarray(pv, dtype=float).ravel()
        for i in range(b.size):
            on_log = log_scale_fit(b[i], s[i], p[i], low[i], high[i], fit_alpha)
            if on_log is not None:
                lower[i], upper[i] = log_scale_interval(b[i], *on_log, 1 - conf_level)
                other[i] = False
    if other.any():
        warn_wald_instead(1 - conf_level, fit_alpha)
    return lower, upper


# Column names of a coefficient table (``params`` held as a DataFrame with
# one row per coefficient, e.g. lavaan-style path models or the state
# tables of Markov-switching models).
_FRAME_EST = ("estimate", "est", "coef", "Estimate")
_FRAME_SE = ("std_error", "se", "std_err", "bse", "Std. Error")
_FRAME_STAT = ("statistic", "z", "t", "z_stat", "t_stat")
_FRAME_P = ("p_value", "pvalue", "pval")
_FRAME_LO = ("conf_low", "ci_lower", "ci_low", "lower")
_FRAME_HI = ("conf_high", "ci_upper", "ci_high", "upper")


def _frame_column(table: pd.DataFrame, names: tuple) -> Optional[pd.Series]:
    for name in names:
        if name in table.columns:
            return pd.to_numeric(table[name], errors="coerce").astype(float)
    return None


def _frame_terms(table: pd.DataFrame) -> List[str]:
    cols = set(table.columns)
    if {"lhs", "op", "rhs"} <= cols:
        return [
            f"{lhs} {op} {rhs}".strip() if str(rhs) else f"{lhs} {op}".strip()
            for lhs, op, rhs in zip(table["lhs"], table["op"], table["rhs"])
        ]
    if "term" in cols:
        terms = [str(t) for t in table["term"]]
        if "state" in cols:
            terms = [
                t if str(st) in ("", "all", "nan", "None") else f"{st}:{t}"
                for st, t in zip(table["state"], terms)
            ]
        return terms
    return [str(i) for i in table.index]


def frame_rows(
    table: pd.DataFrame,
    conf_level: Optional[float],
    fit_alpha: float = 0.05,
    recorded: Any = (),
    says: bool = False,
) -> Optional[pd.DataFrame]:
    """Tidy rows from a coefficient table with estimate and SE columns.

    Returns ``None`` when ``table`` has no estimate or no standard-error
    column. With ``conf_level`` the interval is the Wald interval on the
    scale of the estimate, with the critical value of the distribution the
    table's own p-values use; without it, the table's own interval columns
    are used (which may be built on another scale, e.g. log or logit).
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        return None
    est = _frame_column(table, _FRAME_EST)
    se = _frame_column(table, _FRAME_SE)
    if est is None or se is None:
        return None
    nan = pd.Series(np.nan, index=table.index)
    stat = _frame_column(table, _FRAME_STAT)
    if stat is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = est / se
    pv = _frame_column(table, _FRAME_P)
    lo = _frame_column(table, _FRAME_LO)
    hi = _frame_column(table, _FRAME_HI)
    if conf_level is not None:
        lo_v, hi_v = _wald(est, se, pv, lo, hi, conf_level, fit_alpha, recorded, says)
        lo = pd.Series(lo_v, index=table.index)
        hi = pd.Series(hi_v, index=table.index)
    return pd.DataFrame(
        {
            "term": _frame_terms(table),
            "estimate": est.to_numpy(),
            "std_error": se.to_numpy(),
            "statistic": stat.to_numpy(dtype=float),
            "p_value": (pv if pv is not None else nan).to_numpy(dtype=float),
            "conf_low": (lo if lo is not None else nan).to_numpy(dtype=float),
            "conf_high": (hi if hi is not None else nan).to_numpy(dtype=float),
        },
        columns=TIDY_COLUMNS,
    )


def _method_limits(
    obj: Any, index: pd.Index, alpha: float
) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """Limits of a result that computes them in ``conf_int(alpha=)`` only."""
    method = getattr(obj, "conf_int", None)
    if not callable(method) or "alpha" not in signature(method).parameters:
        return None, None
    table = method(alpha=alpha)
    if not isinstance(table, pd.DataFrame) or table.shape[1] != 2:
        return None, None
    if not index.is_unique or not index.isin(table.index).all():
        return None, None
    table = table.loc[index].astype(float)
    return table.iloc[:, 0], table.iloc[:, 1]


def _vector_rows(obj: Any, conf_level: Optional[float]) -> Optional[pd.DataFrame]:
    from .core._reference_dist import recorded_dfs

    params = getattr(obj, "params", None)
    fit_alpha = _fit_alpha(obj)
    says = _recorded_alpha(obj) is not None
    if isinstance(params, pd.DataFrame):
        return frame_rows(params, conf_level, fit_alpha, recorded_dfs(obj), says)
    if not isinstance(params, pd.Series) or params.empty:
        return None
    se = None
    for name in ("std_errors", "bse", "se", "std_err"):
        se = _as_series(getattr(obj, name, None), params.index)
        if se is not None:
            break
    if se is None:
        return None
    est = params.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = _as_series(getattr(obj, "tvalues", None), params.index)
        if stat is None:
            stat = est / se
    pv = _as_series(getattr(obj, "pvalues", None), params.index)
    lo = _as_series(getattr(obj, "conf_int_lower", None), params.index)
    hi = _as_series(getattr(obj, "conf_int_upper", None), params.index)
    if lo is None or hi is None:
        asked = fit_alpha if conf_level is None else 1 - conf_level
        lo, hi = _method_limits(obj, params.index, asked)
        if lo is not None:
            conf_level = None  # the method's own limits at that level
        elif pv is not None and conf_level is None:
            conf_level = 1 - fit_alpha  # the p-values name the distribution
    if conf_level is not None:
        lo_v, hi_v = _wald(
            est, se, pv, lo, hi, conf_level, fit_alpha, recorded_dfs(obj), says
        )
        lo = pd.Series(lo_v, index=params.index)
        hi = pd.Series(hi_v, index=params.index)
    nan = pd.Series(np.nan, index=params.index)
    return pd.DataFrame(
        {
            "term": [str(t) for t in params.index],
            "estimate": est.to_numpy(),
            "std_error": se.to_numpy(dtype=float),
            "statistic": stat.to_numpy(dtype=float),
            "p_value": (pv if pv is not None else nan).to_numpy(dtype=float),
            "conf_low": (lo if lo is not None else nan).to_numpy(dtype=float),
            "conf_high": (hi if hi is not None else nan).to_numpy(dtype=float),
        }
    )


def _term_name(obj: Any) -> str:
    for name in ("estimand", "term", "method", "test", "name"):
        val = getattr(obj, name, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return type(obj).__name__


def _scalar_ci(obj: Any) -> tuple:
    for name in ("ci", "conf_int", "confint"):
        val = getattr(obj, name, None)
        if isinstance(val, (tuple, list, np.ndarray)) and len(val) == 2:
            lo, hi = _number(val[0]), _number(val[1])
            if lo is not None and hi is not None:
                return lo, hi
    lo = _first_number(obj, ("ci_lower", "ci_low", "conf_low", "lower"))
    hi = _first_number(obj, ("ci_upper", "ci_high", "conf_high", "upper"))
    return (
        lo if lo is not None else np.nan,
        hi if hi is not None else np.nan,
    )


def _scalar_row(obj: Any, conf_level: Optional[float]) -> Optional[pd.DataFrame]:
    est = _first_number(obj, _ESTIMATE_NAMES)
    stat = _first_number(obj, _STAT_NAMES)
    pv = _first_number(obj, _P_NAMES)
    if est is None and (stat is None or pv is None):
        return None
    se = _first_number(obj, _SE_NAMES)
    if est is not None and stat is None and se is not None and se > 0:
        stat = est / se
    if conf_level is not None and est is not None and se is not None:
        from .core._reference_dist import recorded_dfs

        lo0, hi0 = _scalar_ci(obj)
        lo_v, hi_v = _wald(
            [est],
            [se],
            None if pv is None else [pv],
            [lo0],
            [hi0],
            conf_level,
            _fit_alpha(obj),
            recorded_dfs(obj),
            _recorded_alpha(obj) is not None,
        )
        lo, hi = float(lo_v[0]), float(hi_v[0])
    elif est is not None:
        lo, hi = _scalar_ci(obj)
        if np.isfinite([lo, hi]).any():
            check_stored_level(conf_level, 1 - _fit_alpha(obj))
    else:
        lo, hi = np.nan, np.nan
    row = {
        "term": _term_name(obj),
        "estimate": est if est is not None else np.nan,
        "std_error": se if se is not None else np.nan,
        "statistic": stat if stat is not None else np.nan,
        "p_value": pv if pv is not None else np.nan,
        "conf_low": lo,
        "conf_high": hi,
    }
    return pd.DataFrame([row], columns=TIDY_COLUMNS)


def tidy(obj: Any, conf_level: Optional[float] = None) -> pd.DataFrame:
    """Estimate table with the broom columns :data:`TIDY_COLUMNS`."""
    if conf_level is not None and not 0.0 < float(conf_level) < 1.0:
        from .exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"conf_level must be in (0, 1); got {conf_level!r}.",
            recovery_hint="Pass e.g. conf_level=0.95.",
        )
    for build in (_vector_rows, _scalar_row):
        frame = build(obj, conf_level)
        if frame is not None:
            return frame
    from .exceptions import MethodIncompatibility

    name = type(obj).__name__
    raise MethodIncompatibility(
        f"{name} has no estimate table: no coefficient vector, headline "
        "estimate or test statistic to put in tidy().",
        recovery_hint=(
            "Use result.glance() for its scalar fields, result.to_dict() for "
            "everything, or result.summary()."
        ),
        diagnostics={"result_type": name},
    )


def glance(obj: Any) -> pd.DataFrame:
    """One row of the result's scalar fields (numbers, flags, short text)."""
    from ._result_serialize import result_to_dict

    row: Dict[str, Any] = {}
    for key, val in result_to_dict(obj).items():
        if str(key).startswith("_") or val is None or isinstance(val, (list, dict)):
            continue
        if isinstance(val, str) and (
            "\n" in val or len(val) > 120 or val.startswith("<")
        ):
            continue  # rendered summaries and object reprs are not fields
        row[str(key)] = val
    columns: List[str] = list(row)
    return pd.DataFrame([row], columns=columns)
