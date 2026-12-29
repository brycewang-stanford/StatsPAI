"""Method-specific pre-estimation diagnostics.

``sp.preflight(data, method, **kwargs)`` runs cheap, method-specific
shape and content checks BEFORE the agent commits to an expensive
estimator call. Different from the neighbours:

* :func:`statspai.smart.check_identification` — *design-level*
  diagnostics for an already-declared design (DID / RD / IV /
  observational). Heavier and broader.
* :func:`statspai.smart.assumption_audit` — heavyweight: re-runs
  statistical tests against the data after the model is fit.
* :func:`statspai.smart.audit` — read-only checklist of robustness
  evidence ON a fitted result.

``preflight`` answers: "if I call ``sp.{method}(data, ...)`` with these
arguments, will it work, and is the data the right shape?" — a quick
gate the agent can run first to avoid wasting tokens on bad calls.

Per-method check tables cover the curated agent-tool surface
(regress / did / callaway_santanna / rdrobust / ivreg / ebalance);
unknown methods get the universal sanity checks only (data is a
non-empty DataFrame, sample size sanity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from ..core._linalg import lstsq as _lstsq

# ====================================================================== #
#  Check primitive
# ====================================================================== #


CheckResult = Tuple[str, str, Dict[str, Any]]
"""``(status, message, evidence)`` — status in {passed, warning, failed}."""


@dataclass(frozen=True)
class _Check:
    name: str
    question: str
    fn: Callable[[pd.DataFrame, Dict[str, Any]], CheckResult]


def _passed(message: str = "OK", **evidence: Any) -> CheckResult:
    return ("passed", message, dict(evidence))


def _warning(message: str, **evidence: Any) -> CheckResult:
    return ("warning", message, dict(evidence))


def _failed(message: str, **evidence: Any) -> CheckResult:
    return ("failed", message, dict(evidence))


# ====================================================================== #
#  Universal checks (run for every method)
# ====================================================================== #


def _check_dataframe(data: pd.DataFrame, _kwargs: Dict[str, Any]) -> CheckResult:
    if not isinstance(data, pd.DataFrame):
        return _failed(
            f"data must be a pandas DataFrame; got {type(data).__name__}.",
            actual_type=type(data).__name__,
        )
    return _passed(n_rows=len(data), n_cols=len(data.columns))


def _check_non_empty(data: pd.DataFrame, _kwargs: Dict[str, Any]) -> CheckResult:
    n = len(data)
    if n == 0:
        return _failed("DataFrame is empty (0 rows).", n=0)
    return _passed(n=n)


def _make_check_min_n(
    threshold: int,
) -> Callable[[pd.DataFrame, Dict[str, Any]], CheckResult]:
    def _fn(data: pd.DataFrame, _kwargs: Dict[str, Any]) -> CheckResult:
        n = len(data)
        if n < threshold:
            return _warning(
                f"n = {n} below typical minimum {threshold} for this "
                "method; estimates may be high-variance.",
                n=n,
                threshold=threshold,
            )
        return _passed(n=n, threshold=threshold)

    return _fn


#: Spellings that name the same column. The house style is migrating from
#: the left-hand names to ``treatment`` / ``outcome`` (see
#: ``scripts/signature_house_style.py``), so a check that recognised only
#: one of each pair rejected the *canonical* spelling: preflight returned
#: FAIL for ``treatment=`` while ``treat=`` passed, which meant every MCP
#: DiD preflight failed, since the tool schema advertises ``treatment``.
_ARG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "treat": ("treat", "treatment"),
    "treatment": ("treatment", "treat"),
    "y": ("y", "outcome", "depvar"),
    "outcome": ("outcome", "y", "depvar"),
    "time": ("time", "period", "t"),
}


def _resolve_arg(kwargs: Dict[str, Any], arg_name: str) -> Any:
    """First non-None value among ``arg_name`` and its accepted aliases."""
    for name in _ARG_ALIASES.get(arg_name, (arg_name,)):
        value = kwargs.get(name)
        if value is not None:
            return value
    return None


def _column_exists(
    data: pd.DataFrame, kwargs: Dict[str, Any], arg_name: str
) -> CheckResult:
    col = _resolve_arg(kwargs, arg_name)
    if col is None:
        accepted = _ARG_ALIASES.get(arg_name, (arg_name,))
        spellings = " / ".join(repr(a) for a in accepted)
        return _failed(
            f"required argument {arg_name!r} not provided "
            f"(accepted spellings: {spellings}).",
            arg_name=arg_name,
        )
    if col not in data.columns:
        return _failed(
            f"column {col!r} (passed as {arg_name}={col!r}) not found "
            f"in DataFrame.",
            arg_name=arg_name,
            column=col,
            available=list(data.columns)[:20],
        )
    return _passed(column=col)


def _check_treat_binary(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    col = kwargs.get("treat") or kwargs.get("treatment")
    if col is None or col not in data.columns:
        return _failed(
            "treat/treatment column not specified or missing.", arg_name="treat"
        )
    series = data[col]
    # Dtype gate first: a string column with values "0" / "1" (the
    # CSV-without-dtype-enforcement footgun) would otherwise reach
    # the values-check below and emit a misleading "will be coerced"
    # warning. Estimators don't auto-coerce strings — fail fast.
    if not (
        pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)
    ):
        return _failed(
            f"treatment column {col!r} has dtype {series.dtype}; must "
            "be numeric (0/1) or boolean. String labels are not "
            "auto-coerced.",
            column=col,
            dtype=str(series.dtype),
        )
    vals = pd.unique(series.dropna())
    if len(vals) <= 1:
        return _failed(
            f"treatment {col!r} has only {len(vals)} unique value(s); "
            "needs 2 (binary 0/1).",
            column=col,
            n_unique=len(vals),
        )
    if len(vals) > 2:
        return _failed(
            f"treatment {col!r} has {len(vals)} unique values; this "
            "method requires binary (0/1). Use sp.callaway_santanna or "
            "sp.multi_treatment for non-binary cases.",
            column=col,
            n_unique=len(vals),
            unique_values=[
                v.item() if hasattr(v, "item") else v for v in list(vals)[:10]
            ],
        )
    # Two unique values: confirm they're 0/1-like.
    sorted_vals = sorted(vals)
    if not (sorted_vals[0] in (0, False) and sorted_vals[1] in (1, True)):
        return _warning(
            f"treatment {col!r} is binary but values are "
            f"{sorted_vals!r}; will be coerced to 0/1.",
            column=col,
            values=list(sorted_vals),
        )
    return _passed(column=col, values=[0, 1])


def _check_time_has_two_periods(
    data: pd.DataFrame, kwargs: Dict[str, Any]
) -> CheckResult:
    col = kwargs.get("time") or kwargs.get("t")
    if col is None or col not in data.columns:
        return _failed("time column not specified or missing.", arg_name="time")
    n_periods = data[col].nunique(dropna=True)
    if n_periods < 2:
        return _failed(
            f"time column {col!r} has {n_periods} period(s); DID needs "
            "≥ 2 (pre + post).",
            column=col,
            n_periods=n_periods,
        )
    return _passed(column=col, n_periods=int(n_periods))


def _check_running_var_continuous(
    data: pd.DataFrame, kwargs: Dict[str, Any]
) -> CheckResult:
    col = kwargs.get("x") or kwargs.get("running_var")
    if col is None or col not in data.columns:
        return _failed(
            "running variable (x / running_var) not specified or missing.",
            arg_name="x",
        )
    series = data[col]
    if not pd.api.types.is_numeric_dtype(series):
        return _failed(
            f"running variable {col!r} is not numeric (dtype={series.dtype}).",
            column=col,
            dtype=str(series.dtype),
        )
    n_unique = series.nunique(dropna=True)
    if n_unique < 30:
        return _warning(
            f"running variable {col!r} has only {n_unique} unique values; "
            "RD typically needs a continuous score (≥ 30). Consider "
            "discrete-RD (sp.rd_discrete) or check the data.",
            column=col,
            n_unique=int(n_unique),
        )
    return _passed(column=col, n_unique=int(n_unique))


def _check_id_column_for_staggered(
    data: pd.DataFrame, kwargs: Dict[str, Any]
) -> CheckResult:
    col = (
        kwargs.get("i") or kwargs.get("id") or kwargs.get("unit") or kwargs.get("group")
    )
    if col is None:
        return _failed(
            "staggered DID requires a unit identifier (i / id / unit / group).",
            arg_name="i",
        )
    if col not in data.columns:
        return _failed(
            f"unit column {col!r} not found in DataFrame.",
            column=col,
        )
    n_units = data[col].nunique(dropna=True)
    if n_units < 5:
        return _warning(
            f"only {n_units} unique units; staggered DID inference is "
            "unstable with so few units.",
            column=col,
            n_units=int(n_units),
        )
    return _passed(column=col, n_units=int(n_units))


#: Spellings of the cohort (first-treatment period) column a staggered
#: estimator takes: ``callaway_santanna`` / ``sun_abraham`` use ``g``
#: (aliases ``cohort`` / ``first_treat``), ``did_imputation`` uses
#: ``first_treat``, Stata ``csdid`` calls it ``gvar``.
_COHORT_ARGS = ("g", "gvar", "cohort", "first_treat")


def _check_cohort_coding(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    """The cohort column of a staggered design, checked against the time range.

    A staggered estimator reads timing from a cohort column, not from a
    binary treatment indicator: each unit's first treated period, with 0
    (or missing) for never-treated units. Cohorts at or before the first
    observed period are always treated and have no pre-period; cohorts
    after the last observed period are never treated within the sample.
    """
    arg = next((a for a in _COHORT_ARGS if kwargs.get(a) is not None), None)
    if arg is None:
        return _failed(
            "staggered DID requires a cohort column (first treated period, "
            "0 or missing = never treated); pass it as "
            + " / ".join(repr(a) for a in _COHORT_ARGS)
            + ".",
            arg_name="g",
        )
    col = kwargs[arg]
    if col not in data.columns:
        return _failed(
            f"cohort column {col!r} (passed as {arg}={col!r}) not found in "
            "DataFrame.",
            arg_name=arg,
            column=col,
            available=list(data.columns)[:20],
        )
    series = data[col]
    if not pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_datetime64_any_dtype(series) or isinstance(
            series.dtype, pd.PeriodDtype
        ):
            return _passed(column=col, dtype=str(series.dtype))
        return _failed(
            f"cohort column {col!r} has dtype {series.dtype}; it must hold "
            "the first treated period (numeric, 0 = never treated).",
            column=col,
            dtype=str(series.dtype),
        )
    values = pd.to_numeric(series, errors="coerce")
    never = values.isna() | (values == 0)
    negative = int((values < 0).sum())
    if negative:
        return _failed(
            f"cohort column {col!r} has {negative} negative value(s); cohorts "
            "are first treated periods, with 0 or missing for never treated.",
            column=col,
            n_negative=negative,
        )
    unit = next(
        (kwargs.get(a) for a in ("i", "id", "unit", "group") if kwargs.get(a)), None
    )
    if unit is not None and unit in data.columns:
        varies = int((values.fillna(0).groupby(data[unit]).nunique() > 1).sum())
        if varies:
            return _failed(
                f"cohort column {col!r} varies within {varies} unit(s) of "
                f"{unit!r}; it must be each unit's first treated period, "
                "constant over time (a 0/1 treatment indicator is not a "
                "cohort column).",
                column=col,
                n_units_varying=varies,
            )
    cohorts = [
        int(c) if float(c).is_integer() else float(c)
        for c in sorted(float(v) for v in values[~never].unique())
    ]
    evidence: Dict[str, Any] = {
        "column": col,
        "cohorts": cohorts[:20],
        "n_never_treated_rows": int(never.sum()),
    }
    if not cohorts:
        return _failed(
            f"cohort column {col!r} has no treated cohort (every value is 0 "
            "or missing).",
            **evidence,
        )
    time_col = _resolve_arg(kwargs, "time")
    issues: List[str] = []
    if time_col is not None and time_col in data.columns:
        t = pd.to_numeric(data[time_col], errors="coerce")
        if t.notna().any():
            t_min, t_max = float(t.min()), float(t.max())
            evidence.update(time_min=t_min, time_max=t_max)
            early = [c for c in cohorts if c <= t_min]
            late = [c for c in cohorts if c > t_max]
            if early:
                evidence["always_treated_cohorts"] = early
                issues.append(
                    f"cohort(s) {early} are treated from the first period "
                    f"({t_min:g}) and have no pre-period; they are dropped"
                )
            if late:
                evidence["cohorts_after_sample"] = late
                issues.append(
                    f"cohort(s) {late} start after the last period "
                    f"({t_max:g}); they are never treated within the sample"
                )
            if len(early) + len(late) == len(cohorts):
                return _failed(
                    f"no cohort of {col!r} is first treated inside the time "
                    f"range [{t_min:g}, {t_max:g}].",
                    **evidence,
                )
    if not never.any():
        issues.append(
            "no never-treated units (0 or missing); only not-yet-treated "
            "units can serve as controls (control_group='notyettreated')"
        )
    if issues:
        return _warning("; ".join(issues) + ".", **evidence)
    return _passed(**evidence)


def _check_covariates_exist(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    covs = kwargs.get("covariates") or []
    if not isinstance(covs, (list, tuple)):
        return _failed(
            f"covariates must be a list of column names; got "
            f"{type(covs).__name__}.",
            actual_type=type(covs).__name__,
        )
    if not covs:
        return _warning(
            "no covariates supplied; effective sample is just "
            "outcome-on-treatment regression.",
            n_covariates=0,
        )
    missing = [c for c in covs if c not in data.columns]
    if missing:
        return _failed(
            f"covariate columns missing from DataFrame: {missing}",
            missing=missing,
        )
    return _passed(n_covariates=len(covs))


def _check_formula_columns(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    formula = kwargs.get("formula") or kwargs.get("fml")
    if not formula:
        # The model can be named by its parts instead of a formula
        # (y / treatment / instrument / covariates): check those columns.
        named: List[str] = []
        for key in (
            "y",
            "outcome",
            "treatment",
            "treat",
            "endog",
            "instrument",
            "instruments",
            "covariates",
            "exog",
        ):
            v = kwargs.get(key)
            if isinstance(v, str):
                named.append(v)
            elif isinstance(v, (list, tuple)):
                named.extend(c for c in v if isinstance(c, str))
        if not named:
            return _failed(
                "formula not provided.",
                arg_name="formula",
            )
        absent = [c for c in dict.fromkeys(named) if c not in data.columns]
        if absent:
            return _failed(
                f"columns missing from DataFrame: {absent}",
                missing=absent,
            )
        return _passed(n_columns=len(dict.fromkeys(named)))
    tokens = _formula_column_names(formula, data.columns)
    missing = [t for t in tokens if t not in data.columns]
    if missing:
        return _failed(
            f"formula references columns not in DataFrame: {missing}",
            missing=missing,
            available=list(data.columns)[:20],
        )
    return _passed(n_terms=len(tokens))


#: Words that are never column names in a formula: Wilkinson / patsy
#: helpers that may appear without parentheses, and Python constants in
#: keyword values (``Treatment(reference=True)``).
_FORMULA_KEYWORDS = frozenset(
    {"C", "I", "Q", "Treatment", "Sum", "Diff", "Helmert", "Poly"}
    | {"True", "False", "None", "np", "log", "exp", "sqrt", "abs"}
    | {"i", "ref", "sw", "sw0", "csw", "csw0"}
)


def _formula_column_names(formula: str, columns: Any) -> List[str]:
    """The identifiers of a Wilkinson / fixest formula that name columns.

    Lightweight: patsy or the estimator gives the precise error if this
    misses something, so it errs towards not flagging. A name that is a
    column is always kept. Otherwise a name is not a column when it is
    called (``log1p(x)``, ``bs(x, df=3)``), when it is a keyword
    (``df=3``, ``ref=2000``), when it is dotted (``np.log``; a dotted
    column name such as ``first.treat`` is kept when it exists), or when it
    sits inside a string literal (``Treatment('a')``). ``Q("name")`` is
    checked as the column it quotes.
    """
    import re

    cols = set(map(str, columns))
    names: List[str] = [
        m.group(2) for m in re.finditer(r"\bQ\(\s*(['\"])(.*?)\1\s*\)", formula)
    ]
    text = re.sub(r"(['\"]).*?\1", " ", formula)
    for m in re.finditer(r"[^\W\d][\w.]*", text):
        tok = m.group(0).rstrip(".")
        if tok in cols:
            names.append(tok)
            continue
        rest = text[m.end() :].lstrip()
        if rest.startswith("(") or (rest.startswith("=") and not rest.startswith("==")):
            continue
        if "." in tok or text[: m.start()].rstrip().endswith("."):
            continue
        if tok in _FORMULA_KEYWORDS:
            continue
        names.append(tok)
    return list(dict.fromkeys(names))


# ---------------------------------------------------------------------- #
#  IV-specific: first-stage strength gate
# ---------------------------------------------------------------------- #
#
# Stock & Yogo (2005) "Testing for weak instruments in linear IV
# regression" gives critical values for the first-stage F-statistic
# under a given desired bias of 2SLS relative to OLS.  For one
# endogenous variable, the 10%-maximum-size critical values are:
#
#     1 instrument:  16.38
#     2 instruments: 19.93
#     3 instruments: 22.30
#
# We use a soft layered gate: F < 10 is the long-standing rule of
# thumb (Staiger & Stock 1997) for "very weak"; F < 16.38 (1 endog, 1
# IV cutoff) is the Stock-Yogo 10% max-size band.  The preflight emits
# a `warning` with explicit recovery hints to switch to LIML or
# Anderson-Rubin inference, both of which `sp.iv` already supports.
# We also flag near-zero partial-R² as separate evidence of an
# almost-irrelevant instrument.

_STOCK_YOGO_F_CRIT_10PCT = 16.38  # 1 endog, 1 IV
_STAIGER_STOCK_F_RULE = 10.0  # rule of thumb


def _as_names(v: Any) -> List[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [c for c in v if isinstance(c, str)]
    return []


def _iv_parts(
    kwargs: Dict[str, Any],
) -> "Tuple[Optional[List[str]], List[str], List[str]]":
    """(endogenous, instruments, exogenous) from a formula or named parts.

    A Wilkinson IV formula wins. Without one, the model can be named by
    its parts, as the MCP ``preflight`` tool advertises: ``treatment`` /
    ``treat`` / ``endog`` for the endogenous regressor(s), ``instrument``
    / ``instruments`` for the excluded instruments, ``covariates`` /
    ``exog`` for the included exogenous regressors. Before this, a call
    by named parts skipped the first-stage check and passed a dead
    instrument. ``endogenous`` is ``None`` when neither form is present.
    """
    formula = kwargs.get("formula") or kwargs.get("fml")
    if isinstance(formula, str) and "~" in formula:
        # Lazy import: parse_formula triggers a regression-module import
        # that we want to defer until preflight is actually run on an IV.
        from ..core.utils import parse_formula

        parsed = parse_formula(formula)
        return (
            list(parsed.get("endogenous", []) or []),
            list(parsed.get("instruments", []) or []),
            list(parsed.get("exogenous", []) or []),
        )
    endog: List[str] = []
    for key in ("treatment", "treat", "endog"):
        endog.extend(_as_names(kwargs.get(key)))
    instruments: List[str] = []
    for key in ("instrument", "instruments", "z"):
        instruments.extend(_as_names(kwargs.get(key)))
    if not endog and not instruments:
        return None, [], []
    exog: List[str] = []
    for key in ("covariates", "exog"):
        exog.extend(_as_names(kwargs.get(key)))
    dedupe = lambda xs: list(dict.fromkeys(xs))  # noqa: E731
    return dedupe(endog), dedupe(instruments), dedupe(exog)


def _check_iv_first_stage_strength(
    data: pd.DataFrame, kwargs: Dict[str, Any]
) -> CheckResult:
    """First-stage F gate for IV preflight.

    Reads the IV from a Wilkinson formula or from named parts (see
    :func:`_iv_parts`), runs the first-stage OLS for each
    endogenous variable, and reports whether the partial F-statistic
    of the instruments clears the Staiger-Stock rule of thumb (F=10)
    and the Stock-Yogo 10% max-size critical value (F=16.38 for the
    one-instrument case).  Falls back to a passed verdict if neither
    a formula nor named parts describe an IV (the universal column check
    will catch malformed formulas separately).
    """
    endog, instruments, exog = _iv_parts(kwargs)
    if endog is None:
        return _passed(skipped="no IV formula and no named treatment + instrument")
    if not endog or not instruments:
        # Not an IV formula — the formula_columns check + sp.ivreg
        # will diagnose this; preflight stays silent.
        return _passed(skipped="non-IV formula")

    needed = set(endog) | set(instruments) | set(exog)
    missing = [c for c in needed if c not in data.columns]
    if missing:
        return _passed(skipped="formula columns missing", missing=missing)

    import numpy as np

    sub = data[list(needed)].dropna()
    n = len(sub)
    if n < 30:
        return _passed(skipped="n<30; first-stage F unstable")

    results: Dict[str, Dict[str, float]] = {}
    weakest = None
    n_instr = len(instruments)
    for endog_var in endog:
        # First stage: endog_var ~ exog + instruments + intercept
        rhs_cols = list(exog) + list(instruments)
        # Filter out non-numeric columns to avoid a spurious failure
        # when the user has string-typed covariates that should be
        # passed through patsy in the actual fit.
        rhs_cols = [c for c in rhs_cols if pd.api.types.is_numeric_dtype(sub[c])]
        if not rhs_cols:
            continue
        try:
            y = sub[endog_var].astype(float).to_numpy()
            X_full = np.column_stack(
                [np.ones(n)] + [sub[c].astype(float).to_numpy() for c in rhs_cols]
            )
            X_restricted_cols = [c for c in rhs_cols if c not in instruments]
            X_restricted = np.column_stack(
                [np.ones(n)]
                + [sub[c].astype(float).to_numpy() for c in X_restricted_cols]
            )
            # Use lstsq so a near-singular design degrades gracefully.
            beta_full, *_ = _lstsq(X_full, y, rcond=None)
            beta_rest, *_ = _lstsq(X_restricted, y, rcond=None)
            rss_full = float(np.sum((y - X_full @ beta_full) ** 2))
            rss_rest = float(np.sum((y - X_restricted @ beta_rest) ** 2))
            tss = float(np.sum((y - y.mean()) ** 2))
            df_num = n_instr
            df_denom = n - X_full.shape[1]
            if rss_full > 0 and df_denom > 0:
                f_stat = ((rss_rest - rss_full) / df_num) / (rss_full / df_denom)
            else:
                f_stat = float("nan")
            partial_r2 = 1.0 - rss_full / rss_rest if rss_rest > 0 else float("nan")
            r2 = 1.0 - rss_full / tss if tss > 0 else float("nan")
        except (np.linalg.LinAlgError, ValueError):
            continue
        results[endog_var] = {
            "f_statistic": float(f_stat),
            "partial_r_squared": float(partial_r2),
            "r_squared": float(r2),
        }
        if weakest is None or f_stat < weakest[1]:
            weakest = (endog_var, float(f_stat))

    if not results:
        return _passed(skipped="first-stage F could not be computed")

    if weakest is None or not np.isfinite(weakest[1]):
        return _passed(first_stage=results)

    var, f = weakest
    evidence = {
        "first_stage": results,
        "weakest_endog": var,
        "weakest_F": f,
        "n_instruments": n_instr,
        "stock_yogo_F_10pct": _STOCK_YOGO_F_CRIT_10PCT,
        "staiger_stock_rule_F": _STAIGER_STOCK_F_RULE,
        "recovery_hints": [
            "Switch to method='liml' for Limited Information Maximum "
            "Likelihood (better small-sample behaviour under weak IV).",
            "Switch to inference='ar' (Anderson-Rubin) for tests "
            "robust to weak instruments.",
            "Use sp.anderson_rubin_ci(...) for an Anderson-Rubin "
            "confidence interval.",
        ],
    }
    if f < _STAIGER_STOCK_F_RULE:
        return _warning(
            f"Very weak first stage for '{var}': F = {f:.2f} < 10 "
            "(Staiger-Stock 1997 rule of thumb). 2SLS is biased "
            "toward OLS and HC1 SEs ignore the bias; switch to "
            "method='liml' or use sp.anderson_rubin_ci(...).",
            **evidence,
        )
    if f < _STOCK_YOGO_F_CRIT_10PCT:
        return _warning(
            f"Weak first stage for '{var}': F = {f:.2f} < 16.38 "
            "(Stock-Yogo 2005, 10% max size for 1 endog / 1 IV). "
            "Consider method='liml' or Anderson-Rubin inference.",
            **evidence,
        )
    return _passed(
        first_stage=results,
        weakest_endog=var,
        weakest_F=f,
        message=f"first-stage F = {f:.2f} clears Stock-Yogo 10% max size",
    )


# ====================================================================== #
#  Per-method check tables
# ====================================================================== #


_SENTINEL_MAGNITUDES = frozenset(
    {9.0, 99.0, 999.0, 9999.0, 99999.0, 8.0, 88.0, 888.0, 8888.0, 7.0, 77.0, 777.0}
)


def _check_sentinel_codes(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    """Numeric missing-value codes (-99, 999, ...) left in the data.

    A value counts when it has a code-like magnitude, repeats, and sits
    apart from every other value of the column by more than three
    interquartile ranges: a real 99 inside a 0-100 scale is not flagged.
    """
    import numpy as np

    found: Dict[str, Dict[str, Any]] = {}
    n = len(data)
    floor = max(5, int(0.002 * n))
    for col in data.columns:
        ser = data[col]
        if not pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser):
            continue
        vals = ser.dropna().to_numpy(dtype=float)
        if vals.size < 30:
            continue
        uniq, counts = np.unique(vals, return_counts=True)
        if uniq.size < 4:
            continue
        for v, c in zip(uniq, counts):
            if abs(v) not in _SENTINEL_MAGNITUDES or c < floor:
                continue
            rest = vals[vals != v]
            q1, q3 = np.percentile(rest, [25, 75])
            iqr = q3 - q1
            if iqr <= 0:
                continue
            gap = (rest.min() - v) if v < rest.min() else (v - rest.max())
            if gap > 3 * iqr:
                found[str(col)] = {"value": float(v), "n_rows": int(c)}
    if found:
        desc = ", ".join(
            f"{c} == {d['value']:g} ({d['n_rows']} rows)" for c, d in found.items()
        )
        return _warning(
            f"possible missing-value codes left as numbers: {desc}. Recode "
            "them to missing before estimating.",
            columns=found,
        )
    return _passed()


def _check_duplicate_rows(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    """Exact duplicate rows in data that has a continuous column.

    Two rows agreeing on a continuous measurement to the last digit are a
    repeated record, not two observations; all-categorical data can repeat
    legitimately and is not flagged.
    """
    n = len(data)
    if n < 2:
        return _passed()
    continuous = [
        c
        for c in data.columns
        if pd.api.types.is_float_dtype(data[c]) and data[c].nunique() > 0.5 * n
    ]
    if not continuous:
        return _passed()
    dup = int(data.duplicated(keep="first").sum())
    if dup:
        return _warning(
            f"{dup} exact duplicate row(s) ({dup / n:.1%} of the data): "
            "repeated records overstate the sample and bias the estimate "
            "when duplication differs by group. Drop them "
            "(data.drop_duplicates()) unless they are real observations.",
            n_duplicates=dup,
            share=dup / n,
        )
    return _passed()


def data_hygiene_warnings(data: pd.DataFrame) -> List[Dict[str, Any]]:
    """The data-level warnings of :func:`preflight`, without a method.

    Missing-value codes left as numbers and exact duplicate records, each
    as ``{"check", "message", "evidence"}``. Empty for clean data.
    """
    out: List[Dict[str, Any]] = []
    if not isinstance(data, pd.DataFrame) or data.empty:
        return out
    for chk in _HYGIENE:
        name = chk.name
        status, message, evidence = chk.fn(data, {})
        if status != "passed":
            out.append({"check": name, "message": message, "evidence": evidence})
    return out


_UNIVERSAL: Tuple[_Check, ...] = (
    _Check("data_is_dataframe", "Is `data` a pandas DataFrame?", _check_dataframe),
    _Check(
        "data_non_empty", "Does the DataFrame have at least one row?", _check_non_empty
    ),
)

# Data-level checks, reported under ``data_warnings`` so the position of a
# method's own checks in ``checks`` does not move.
_HYGIENE: Tuple[_Check, ...] = (
    _Check(
        "sentinel_codes",
        "Are numeric missing-value codes (-99, 999, ...) left in the data?",
        _check_sentinel_codes,
    ),
    _Check(
        "duplicate_rows",
        "Are there exact duplicate records?",
        _check_duplicate_rows,
    ),
)


_REGRESS_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "formula_columns_exist",
        "Are all formula identifiers present as columns?",
        _check_formula_columns,
    ),
    _Check(
        "min_n_for_regression",
        "Is n above the typical minimum for OLS (30)?",
        _make_check_min_n(30),
    ),
)


_DID_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "treat_column_exists",
        "Treatment column exists?",
        lambda d, k: _column_exists(d, k, "treat"),
    ),
    _Check(
        "time_column_exists",
        "Time column exists?",
        lambda d, k: _column_exists(d, k, "time"),
    ),
    _Check(
        "treat_is_binary", "Is the treatment column binary 0/1?", _check_treat_binary
    ),
    _Check(
        "time_has_two_periods",
        "Does the time column have at least 2 distinct periods?",
        _check_time_has_two_periods,
    ),
    _Check(
        "min_n_for_did",
        "Is n above the typical minimum for DID (50)?",
        _make_check_min_n(50),
    ),
)


# Staggered estimators read timing from a cohort column (first treated
# period), not from a binary treatment indicator, so they do not inherit
# the binary-treat checks of ``_DID_CHECKS``: before 2026-10-16 a correct
# ``preflight(method='callaway_santanna', y=, g=, t=, i=)`` returned FAIL
# for a missing ``treat``.
_DID_STAGGERED_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "time_column_exists",
        "Time column exists?",
        lambda d, k: _column_exists(d, k, "time"),
    ),
    _Check(
        "time_has_two_periods",
        "Does the time column have at least 2 distinct periods?",
        _check_time_has_two_periods,
    ),
    _Check(
        "id_column_provided",
        "Is the unit identifier provided for staggered DID?",
        _check_id_column_for_staggered,
    ),
    _Check(
        "cohort_coding",
        "Is the cohort column the first treated period (0 / missing = "
        "never treated), constant within unit, with cohorts inside the "
        "time range?",
        _check_cohort_coding,
    ),
    _Check(
        "min_n_for_did",
        "Is n above the typical minimum for DID (50)?",
        _make_check_min_n(50),
    ),
)

# ``did_analysis`` takes a treatment column and derives the design from it
# (2x2 or staggered), so it keeps the binary-treatment table plus the id.
_DID_ANALYSIS_CHECKS: Tuple[_Check, ...] = _DID_CHECKS + (
    _Check(
        "id_column_provided",
        "Is the unit identifier provided for staggered DID?",
        _check_id_column_for_staggered,
    ),
)


_RD_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "running_var_continuous",
        "Is the running variable numeric and reasonably continuous?",
        _check_running_var_continuous,
    ),
    _Check(
        "min_n_for_rd",
        "Is n above the typical minimum for RD (500)?",
        _make_check_min_n(500),
    ),
)


_IV_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "formula_columns_exist",
        "Are all formula identifiers present as columns?",
        _check_formula_columns,
    ),
    _Check(
        "min_n_for_iv",
        "Is n above the typical minimum for IV (50)?",
        _make_check_min_n(50),
    ),
    _Check(
        "first_stage_strength",
        "Is the first-stage F-statistic above the Stock-Yogo "
        "10% max-size critical value (16.38 for 1 endog / 1 IV)?",
        _check_iv_first_stage_strength,
    ),
)


#: Share of the sample with a fitted propensity outside [0.02, 0.98] above
#: which missing overlap is a failed check rather than a warning: more
#: than half of the units have no comparable unit in the other arm.
_OVERLAP_FAIL_SHARE = 0.5


def _check_overlap(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    """Common support of a binary treatment given the covariates.

    Reuses the quick logistic propensity fit of ``sp.check_identification``.
    Before this check a matching preflight returned PASS on data where the
    treatment was a deterministic function of a covariate.
    """
    treat = _resolve_arg(kwargs, "treat")
    covs = kwargs.get("covariates") or []
    if (
        treat is None
        or treat not in data.columns
        or not isinstance(covs, (list, tuple))
        or not covs
    ):
        return _passed("not checked: needs a treatment column and covariates")
    levels = set(data[treat].dropna().unique())
    if not levels <= {0, 1, 0.0, 1.0, True, False} or len(levels) < 2:
        return _passed("not checked: treatment is not binary 0/1")
    from .identification import DiagnosticFinding
    from .identification import _check_overlap as _overlap_findings

    findings: List[DiagnosticFinding] = []
    _overlap_findings(data, treat, list(covs), findings)
    flagged = [f for f in findings if f.severity in ("warning", "blocker")]
    if not flagged:
        skipped = [f for f in findings if f.severity == "info"]
        return _passed(skipped[0].message if skipped else "OK")
    evidence: Dict[str, Any] = {}
    for f in flagged:
        evidence.update(f.evidence or {})
    share = float(evidence.get("frac_extreme_ps", 0.0))
    message = " ".join(f.message for f in flagged) + (
        " Restrict the sample to the region of common support, or use "
        "sp.overlap_weights; sp.check_identification gives the detail."
    )
    separated = any(f.severity == "blocker" for f in flagged)
    if separated and share >= _OVERLAP_FAIL_SHARE:
        return _failed(message, **evidence)
    return _warning(message, **evidence)


_OVERLAP_CHECK = _Check(
    "propensity_overlap",
    "Do treated and control units share common support on the covariates?",
    _check_overlap,
)


_MATCHING_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "treat_column_exists",
        "Treatment column exists?",
        lambda d, k: _column_exists(d, k, "treat"),
    ),
    _Check(
        "treat_is_binary", "Is the treatment column binary 0/1?", _check_treat_binary
    ),
    _Check(
        "covariates_exist",
        "Are all covariate columns present in the DataFrame?",
        _check_covariates_exist,
    ),
    _OVERLAP_CHECK,
    _Check(
        "min_n_for_matching",
        "Is n above the typical minimum for matching (50)?",
        _make_check_min_n(50),
    ),
)


def _check_synth_panel(data: pd.DataFrame, kwargs: Dict[str, Any]) -> CheckResult:
    """Unit / time columns exist, the treated unit is one of the units and
    it has at least two pre-treatment periods to fit donor weights on."""
    unit = kwargs.get("unit")
    time = _resolve_arg(kwargs, "time")
    for name, col in (("unit", unit), ("time", time)):
        if col is None:
            return _failed(f"required argument {name!r} not provided.", arg_name=name)
        if col not in data.columns:
            return _failed(
                f"column {col!r} (passed as {name}) not found in DataFrame.",
                arg_name=name,
                column=col,
                available=list(data.columns)[:20],
            )
    treated = kwargs.get("treated_unit", kwargs.get("treat_unit"))
    when = kwargs.get("treatment_time", kwargs.get("treat_time"))
    n_units = int(data[unit].nunique())
    evidence: Dict[str, Any] = {"n_units": n_units}
    if treated is None or when is None:
        if kwargs.get("treat") or kwargs.get("treatment"):
            return _passed(**evidence)  # block / staggered design via a column
        return _failed(
            "the treated unit and the first treated period are both needed "
            "(treated_unit= / treatment_time=, or treat_unit= / treat_time=).",
            **evidence,
        )
    if treated not in set(data[unit].unique()):
        return _failed(
            f"treated unit {treated!r} is not a value of {unit!r}.",
            treated_unit=treated,
            **evidence,
        )
    periods = data.loc[data[unit] == treated, time]
    try:
        n_pre = int((periods < when).sum())
        n_post = int((periods >= when).sum())
    except TypeError:
        return _failed(
            f"the treatment time {when!r} cannot be compared with column "
            f"{time!r} (dtype {data[time].dtype}).",
            **evidence,
        )
    evidence.update(n_pre_periods=n_pre, n_post_periods=n_post)
    if n_pre < 2 or n_post < 1:
        return _failed(
            f"the treated unit has {n_pre} pre-treatment and {n_post} "
            "post-treatment period(s); donor weights need at least 2 "
            "pre-periods and the effect at least 1 post-period.",
            **evidence,
        )
    if n_units < 3:
        return _failed("fewer than two donor units.", **evidence)
    if n_pre < 5:
        return _warning(
            f"only {n_pre} pre-treatment periods: the pre-period fit says "
            "little about the counterfactual.",
            **evidence,
        )
    return _passed(**evidence)


_SYNTH_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "treated_unit_and_periods",
        "Is the treated unit in the panel, with pre- and post-treatment "
        "periods and a donor pool?",
        _check_synth_panel,
    ),
)

_DML_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "y_column_exists",
        "Outcome column exists?",
        lambda d, k: _column_exists(d, k, "y"),
    ),
    _Check(
        "treat_column_exists",
        "Treatment column exists?",
        lambda d, k: _column_exists(d, k, "treat"),
    ),
    _Check(
        "covariates_exist",
        "Are all covariate columns present in the DataFrame?",
        _check_covariates_exist,
    ),
    _OVERLAP_CHECK,
    _Check(
        "min_n_for_dml",
        "Is n above the typical minimum for cross-fitted ML nuisances (200)?",
        _make_check_min_n(200),
    ),
)

_FE_REGRESSION_CHECKS: Tuple[_Check, ...] = _UNIVERSAL + (
    _Check(
        "formula_columns_exist",
        "Are all formula identifiers present as columns?",
        _check_formula_columns,
    ),
    _Check(
        "min_n_for_regression",
        "Is n above the typical minimum for OLS (30)?",
        _make_check_min_n(30),
    ),
)


def _check_method_known(method: str) -> _Check:
    """The one check an unknown method gets beyond the universal ones.

    A PASS built from "the data is a non-empty DataFrame" read as a design
    check that had been made; the verdict is WARN and says what was not
    checked.
    """
    known = ", ".join(sorted(_METHOD_TABLES))

    def _fn(_data: pd.DataFrame, _kwargs: Dict[str, Any]) -> CheckResult:
        return _warning(
            f"no method-specific checks exist for {method!r}: only the "
            "dataset itself was checked, not the design. Methods with "
            f"checks: {known}.",
            method=method,
        )

    return _Check(
        "method_specific_checks",
        "Does preflight have design checks for this method?",
        _fn,
    )


# Method aliases mapped to their check tables.
_METHOD_TABLES: Dict[str, Tuple[_Check, ...]] = {
    "regress": _REGRESS_CHECKS,
    "ols": _REGRESS_CHECKS,
    "did": _DID_CHECKS,
    "did_2x2": _DID_CHECKS,
    "callaway_santanna": _DID_STAGGERED_CHECKS,
    "sun_abraham": _DID_STAGGERED_CHECKS,
    "did_imputation": _DID_STAGGERED_CHECKS,
    "did_analysis": _DID_ANALYSIS_CHECKS,
    "rdrobust": _RD_CHECKS,
    "rd": _RD_CHECKS,
    "ivreg": _IV_CHECKS,
    "iv": _IV_CHECKS,
    "ebalance": _MATCHING_CHECKS,
    "match": _MATCHING_CHECKS,
    "psmatch": _MATCHING_CHECKS,
    "sbw": _MATCHING_CHECKS,
    "dml": _DML_CHECKS,
    "synth": _SYNTH_CHECKS,
    "sdid": _SYNTH_CHECKS,
    "feols": _FE_REGRESSION_CHECKS,
    "hdfe_ols": _FE_REGRESSION_CHECKS,
    "panel": _FE_REGRESSION_CHECKS,
}


# ====================================================================== #
#  Public API
# ====================================================================== #


def preflight(data: pd.DataFrame, method: str, **kwargs: Any) -> Dict[str, Any]:
    """Method-specific pre-estimation diagnostics.

    Runs cheap, method-aware checks (column existence, data shape,
    treatment binarity, sample size) BEFORE the agent commits to an
    expensive estimator call. Use the verdict to decide whether to
    proceed, fix arguments, or pivot to a different method.

    Parameters
    ----------
    data : pandas.DataFrame
        Same DataFrame the agent plans to pass to ``sp.{method}(...)``.
    method : str
        Name of the StatsPAI estimator to pre-flight (e.g. ``"did"``,
        ``"rdrobust"``, ``"ivreg"``, ``"callaway_santanna"``,
        ``"ebalance"``). Unknown methods get only the universal
        DataFrame-shape sanity checks.
    **kwargs
        Estimator arguments — column names (``y``, ``treat``, ``time``,
        ``i``, ``running_var``), a Wilkinson ``formula``, a
        ``covariates`` list, etc. Passed through unchanged from what
        the agent intends to use; ``preflight`` doesn't run the
        estimator.

    Returns
    -------
    dict
        JSON-safe payload with keys:

        - ``method`` (str) — input method name (lower-cased)
        - ``verdict`` (str) — ``"PASS"`` / ``"WARN"`` / ``"FAIL"``
        - ``checks`` (list[dict]) — every check that ran, with
          ``name`` / ``question`` / ``status`` / ``message`` /
          ``evidence``
        - ``summary`` (dict) — count of ``passed`` / ``warning`` /
          ``failed``
        - ``n_obs`` (int) — sample size
        - ``known_method`` (bool) — whether the method has a
          dedicated check table (``False`` runs the universal checks
          only and the verdict is ``"WARN"``: the design was not checked)

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> df = pd.DataFrame({'y': [1, 2, 3, 4],
    ...                    'treated': [0, 1, 0, 1],
    ...                    't': [0, 0, 1, 1]})
    >>> # n=4 is below the typical-minimum threshold, so preflight warns:
    >>> sp.preflight(df, 'did', y='y', treat='treated', time='t')['verdict']
    'WARN'

    See Also
    --------
    sp.check_identification :
        Design-level diagnostics for an already-declared design.
    sp.assumption_audit :
        Heavyweight: re-runs statistical tests after fitting.
    sp.audit :
        Read-only checklist of robustness evidence ON a fitted result.
    """
    method_key = (method or "").lower().strip()
    table = _METHOD_TABLES.get(method_key)
    known = table is not None
    if table is None:
        table = _UNIVERSAL + (_check_method_known(method_key),)

    # n_obs reported even when the data is not a DataFrame.
    n_obs = len(data) if isinstance(data, pd.DataFrame) else 0

    results: List[Dict[str, Any]] = []
    n_passed = n_warning = n_failed = 0

    for chk in table:
        try:
            status, message, evidence = chk.fn(data, kwargs)
        except Exception as e:
            # A check raising means the data is in a state none of the
            # checks anticipated — fail closed and surface the
            # exception for debugging.
            status = "failed"
            message = f"check {chk.name!r} raised " f"{type(e).__name__}: {e}"
            evidence = {"exception": type(e).__name__}

        if status == "passed":
            n_passed += 1
        elif status == "warning":
            n_warning += 1
        else:
            n_failed += 1

        results.append(
            {
                "name": chk.name,
                "question": chk.question,
                "status": status,
                "message": message,
                "evidence": evidence,
            }
        )

    hygiene = data_hygiene_warnings(data) if isinstance(data, pd.DataFrame) else []

    if n_failed > 0:
        verdict = "FAIL"
    elif n_warning > 0 or hygiene:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "method": method_key,
        "verdict": verdict,
        "data_warnings": hygiene,
        "checks": results,
        "summary": {
            "passed": n_passed,
            "warning": n_warning,
            "failed": n_failed,
            "n_total": len(results),
        },
        "n_obs": n_obs,
        "known_method": known,
    }


__all__ = ["preflight"]
