"""Canonical numeric / significance formatters for the output package.

Historically each backend (``regtable`` / ``esttab`` / ``modelsummary`` /
``outreg2``) carried its own ``_format_stars`` / ``_fmt_val`` / ``_fmt_int``
implementations. Most were byte-for-byte equivalent; a few had legitimate
semantic differences (input robustness, rounding, dict-based thresholds).

This module owns the **canonical** versions used by every backend whose
behavior is identical. Backends that need different semantics keep their
own helpers but justify the divergence in a comment.

Public API for the ``output`` package only — names are kept short and
underscore-prefixed-when-imported externally to discourage cross-package
use. Stability contract: signatures and outputs are part of the rendered
result and must not change without a CHANGELOG entry.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = [
    "format_stars",
    "fmt_val",
    "fmt_int",
    "fmt_auto",
    "fmt_fixed",
    "sig_decimals",
    "value_decimals",
    "auto_decimals",
    "normalize_fmt",
    "resolve_digits",
    "format_frame",
    "format_pvalue",
    "booktabs_rules",
    "is_missing",
    "AUTO",
    "AUTO_PREFIX",
    "SIG_PREFIX",
    "AUTO_SIG_DIGITS",
    "SUBUNIT_DECIMALS",
    "MAX_AUTO_DECIMALS",
]

#: Sentinel requesting magnitude-adaptive precision.
AUTO = "auto"

#: Prefix for a *resolved* significant-digit format, ``"sig:<n>"``. Produced by
#: :func:`normalize_fmt` from R ``fixest``'s compact ``"s3"`` spelling.
SIG_PREFIX = "sig:"

#: Prefix for a *resolved* auto format, ``"auto:<decimals>"``. Produced by the
#: renderer once it has decided the precision for a coefficient/SE pair, and
#: consumed by :func:`fmt_val`. Keeping the resolved form a plain string means
#: the existing ``fmt``-threading (including ``to_dict`` round-trips) needs no
#: type changes.
AUTO_PREFIX = "auto:"

#: Significant digits targeted for values at or above 1.0. Three is the
#: working convention in applied-economics tables: ``1521`` prints as
#: ``1,521``, ``30.9`` keeps one decimal, ``3.96`` keeps two.
AUTO_SIG_DIGITS = 3

#: Decimals given to sub-unit values. Three is what published tables use for
#: elasticities, log-points and shares (``0.288``, ``0.051``, ``0.012``); the
#: floor lifts only when three would round the value away entirely.
SUBUNIT_DECIMALS = 3

#: Hard ceiling on auto-selected decimals, so a pathologically small standard
#: error cannot blow a column up to twenty decimal places.
MAX_AUTO_DECIMALS = 6


def is_missing(value: Any) -> bool:
    """Return ``True`` for ``None`` / NaN / pandas-NA scalars.

    Centralised so backends do not each reinvent the
    ``isinstance(..., float) and np.isnan(...)`` dance.
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def format_stars(
    pvalue: float,
    levels: Tuple[float, ...] = (0.10, 0.05, 0.01),
) -> str:
    """Return significance stars (``"***"`` / ``"**"`` / ``"*"`` / ``""``).

    ``levels`` are the cutoffs **from least to most strict**. The default
    ``(0.10, 0.05, 0.01)`` yields ``*`` for ``p < 0.10``, ``**`` for
    ``p < 0.05``, ``***`` for ``p < 0.01`` — the convention shared by
    ``regtable`` / ``esttab`` / ``outreg2``.
    """
    if is_missing(pvalue) or pvalue < 0:
        return ""
    stars = ""
    for lev in sorted(levels, reverse=True):
        if pvalue < lev:
            stars += "*"
    return stars


def sig_decimals(
    value: Any,
    sig: int = AUTO_SIG_DIGITS,
    max_decimals: int = MAX_AUTO_DECIMALS,
) -> Optional[int]:
    """Decimals needed to show ``|value|`` with *sig* significant digits.

    ``589`` → ``0`` (prints ``589``), ``45.3`` → ``1``, ``0.104`` → ``3``,
    ``0.0104`` → ``4``. Never negative: the integer part is always shown in
    full, so ``1084`` → ``0`` rather than ``-1``.

    Returns ``None`` for missing / non-finite / zero input — callers decide
    the fallback, because "no information about scale" is not the same as
    "zero decimals".
    """
    if is_missing(value):
        return None
    try:
        av = abs(float(value))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(av) or av == 0.0:
        return None
    return int(min(max(0, sig - 1 - math.floor(math.log10(av))), max_decimals))


def value_decimals(
    value: Any,
    sig: int = AUTO_SIG_DIGITS,
    max_decimals: int = MAX_AUTO_DECIMALS,
) -> Optional[int]:
    """Decimals a *single* value wants, following table convention.

    Two regimes, because published tables treat them differently:

    - ``|value| >= 1`` — *sig* significant digits, so ``1521`` → ``0``
      decimals, ``30.9`` → ``1``, ``3.96`` → ``2``.
    - ``|value| < 1`` — three decimals, the near-universal convention for
      sub-unit estimates (``0.288``, ``0.051``, ``0.012``). The floor lifts
      only when three decimals would round the value away entirely, so
      ``0.00042`` gets five rather than collapsing to ``0.000``.

    Returns ``None`` for missing / non-finite / zero input.
    """
    if is_missing(value):
        return None
    try:
        av = abs(float(value))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(av) or av == 0.0:
        return None
    if av >= 1.0:
        return sig_decimals(av, sig=sig, max_decimals=max_decimals)
    # Two significant digits is the point at which a sub-unit value stops
    # being legible at SUBUNIT_DECIMALS; below that, extend.
    needed = sig_decimals(av, sig=2, max_decimals=max_decimals) or SUBUNIT_DECIMALS
    return int(min(max(SUBUNIT_DECIMALS, needed), max_decimals))


def auto_decimals(
    coef: Any = None,
    se: Any = None,
    sig: int = AUTO_SIG_DIGITS,
    max_decimals: int = MAX_AUTO_DECIMALS,
) -> int:
    """Decimals shared by one coefficient/standard-error **pair**.

    Takes the finer of what the two halves want and prints both at that
    single decimal place — the convention in published economics tables,
    where a row reads ``1,556 (589)`` or ``0.288 (0.146)``, never
    ``-5.22 (45.3)`` with the estimate and its own standard error
    disagreeing about precision.

    Taking the *maximum* rather than the standard error's requirement alone
    is what keeps ``1.071 (0.054)`` intact: the coefficient by itself would
    settle for two decimals and silently truncate the SE to ``0.05``.

    Falls back to whichever half is usable when the other is missing, zero,
    or non-finite (``se_type='t'`` columns, constrained parameters), and to
    :data:`SUBUNIT_DECIMALS` when neither is.
    """
    wants = [
        d
        for d in (
            value_decimals(coef, sig=sig, max_decimals=max_decimals),
            value_decimals(se, sig=sig, max_decimals=max_decimals),
        )
        if d is not None
    ]
    if not wants:
        return int(min(SUBUNIT_DECIMALS, max_decimals))
    return int(max(wants))


def fmt_fixed(
    value: Any,
    decimals: int,
    thousands: bool = True,
    sci_fallback: bool = False,
) -> str:
    """Render *value* at exactly *decimals* places, with thousands separators.

    Separate from ``"%.<n>f"`` because printf has no thousands-separator
    flag, and published tables group thousands (``1,556``, not ``1556``).

    ``sci_fallback`` switches to scientific notation when rounding would
    render a nonzero value as all zeros. It is off by default because in a
    coefficient/SE pair a coefficient that vanishes against its own standard
    error genuinely *is* zero at the displayed precision, and ``1.00e-08``
    beside ``(0.0500)`` reads as noise. :func:`fmt_auto` turns it on, having
    no such context to lean on.
    """
    if is_missing(value):
        return ""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(f):
        return ""
    d = max(0, int(decimals))
    out = f"{f:,.{d}f}" if thousands else f"{f:.{d}f}"
    if sci_fallback and f != 0.0 and not any(ch in "123456789" for ch in out):
        # Rounding annihilated a nonzero estimate. Printing "0.000000" would
        # read as an exact zero — the precise failure mode adaptive precision
        # exists to prevent — so escape rather than lie.
        return f"{f:.{max(0, AUTO_SIG_DIGITS - 1)}e}"
    return out


def fmt_auto(value: float) -> str:
    """Magnitude-adaptive formatting of a *single* value.

    Used where no coefficient/SE pair exists (summary-statistic cells,
    extra-SE brackets). Applies the same ladder as :func:`value_decimals`,
    so ``1521.1`` → ``1,521``, ``30.925`` → ``30.9``, ``0.2876`` →
    ``0.288``. Unlike the pre-1.22 ladder, which bottomed out at three
    decimals, ``0.00042`` → ``0.00042`` instead of collapsing to ``0.000``.

    Prefer :func:`auto_decimals` + :func:`fmt_fixed` when a standard error
    is available: pairing beats per-cell guessing.
    """
    if is_missing(value):
        return ""
    d = value_decimals(value)
    if d is None:
        # Exact zero: no scale to read off. Print ``0.000`` so the cell lines
        # up with its elasticity-magnitude neighbours instead of a bare "0".
        d = SUBUNIT_DECIMALS
    return fmt_fixed(value, d, sci_fallback=True)


def _prefixed_int(fmt: Any, prefix: str) -> Optional[int]:
    """Parse ``"<prefix><n>"`` → ``n``; ``None`` when *fmt* does not match."""
    if not isinstance(fmt, str) or not fmt.startswith(prefix):
        return None
    try:
        return max(0, int(fmt[len(prefix) :]))
    except (TypeError, ValueError):
        return None


def _auto_decimals_from_fmt(fmt: str) -> Optional[int]:
    """Parse ``"auto:<n>"`` → ``n``; return ``None`` when *fmt* is not one."""
    return _prefixed_int(fmt, AUTO_PREFIX)


def fmt_val(value: Any, fmt: str = "%.4f") -> str:
    """Format a numeric value, returning ``""`` for missing / non-finite.

    ``fmt`` is a printf-style template (e.g. ``"%.3f"``), the sentinel
    ``"auto"`` (per-value adaptive precision, :func:`fmt_auto`), or a
    resolved ``"auto:<n>"`` produced by the renderer once it has picked the
    precision for a coefficient/SE pair.
    """
    if is_missing(value):
        return ""
    if fmt == AUTO:
        return fmt_auto(value)
    if fmt == STAT:
        return fmt_statistic(value)
    resolved = _auto_decimals_from_fmt(fmt)
    if resolved is not None:
        return fmt_fixed(value, resolved)
    sig = _prefixed_int(fmt, SIG_PREFIX)
    if sig is not None:
        d = sig_decimals(value, sig=max(1, sig))
        return fmt_fixed(value, SUBUNIT_DECIMALS if d is None else d, sci_fallback=True)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(f):
        return ""
    return fmt % f


def fmt_bound(value: Any, fmt: str = "%.4f") -> str:
    """:func:`fmt_val` for a confidence limit: an infinite one is printed.

    ``[, ]`` reads as an interval that was not computed; ``[-inf, inf]`` is
    one that rules nothing out.
    """
    if not is_missing(value) and np.isinf(value):
        return "inf" if value > 0 else "-inf"
    return fmt_val(value, fmt)


def normalize_fmt(fmt: Any, param: str = "fmt") -> str:
    """Coerce user input into a format string :func:`fmt_val` understands.

    Accepts an ``int`` (``3`` → ``"%.3f"``) because that is what everyone
    reaches for first, the ``"auto"`` sentinel, or a printf template. Any
    other input raises here — naming the offending parameter — rather than
    surfacing as a ``TypeError`` from inside the renderer's string
    concatenation several frames down.
    """
    if isinstance(fmt, bool):  # bool is an int subclass; almost surely a typo
        raise MethodIncompatibility(
            f"{param}={fmt!r} is a bool. Pass a decimal count (e.g. "
            f"{param}=3), the string 'auto', or a printf template "
            f"such as '%.3f'.",
            recovery_hint=f"Use {param}=3 or {param}='auto'.",
            diagnostics={param: fmt},
        )
    if isinstance(fmt, (int, np.integer)):
        n = int(fmt)
        if n < 0 or n > 20:
            raise MethodIncompatibility(
                f"{param}={n} is outside the supported range 0-20 decimals.",
                recovery_hint=f"Use e.g. {param}=3.",
                diagnostics={param: n},
            )
        return f"%.{n}f"
    if isinstance(fmt, str):
        if (
            fmt == AUTO
            or fmt == STAT
            or _auto_decimals_from_fmt(fmt) is not None
            or _prefixed_int(fmt, SIG_PREFIX) is not None
        ):
            return fmt
        # R fixest's compact spellings, so muscle memory carries over:
        # ``"r3"`` rounds to 3 decimals, ``"s3"`` keeps 3 significant digits.
        rounded = _prefixed_int(fmt, "r")
        if rounded is not None:
            return f"%.{rounded}f"
        significant = _prefixed_int(fmt, "s")
        if significant is not None:
            return f"{SIG_PREFIX}{max(1, significant)}"
        # Validate eagerly: a bad template must fail at the call site, not
        # halfway through rendering a 40-row table.
        try:
            fmt % 1.0
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"{param}={fmt!r} is not a valid printf float template " f"({exc}).",
                recovery_hint=(
                    f"Use {param}='%.3f' for fixed precision, {param}=3 for "
                    f"the same thing, or {param}='auto' for journal-style "
                    f"adaptive precision."
                ),
                diagnostics={param: fmt},
            ) from exc
        return fmt
    raise MethodIncompatibility(
        f"{param} must be an int, 'auto', or a printf template; got "
        f"{type(fmt).__name__}.",
        recovery_hint=f"Use {param}=3, {param}='auto', or {param}='%.3f'.",
        diagnostics={param: repr(fmt)},
    )


#: Tidy-frame column names carrying an estimate, its standard error, and its
#: confidence bounds. All four share one decimal place per row, for the same
#: reason ``sp.regtable`` pairs them.
ESTIMATE_COLUMNS = ("estimate", "coef", "coefficient", "att", "ate", "effect")
SE_COLUMNS = ("std_error", "std.error", "se", "stderr", "std_err")
CI_COLUMNS = (
    "conf_low",
    "conf_high",
    "conf.low",
    "conf.high",
    "ci_lower",
    "ci_upper",
)
PVALUE_COLUMNS = ("p_value", "p.value", "pvalue", "pval")
COUNT_COLUMNS = ("nobs", "n", "n_obs", "n_treated", "n_control", "df", "df_resid")


def format_pvalue(value: Any, decimals: int = SUBUNIT_DECIMALS) -> str:
    """Render a p-value, flooring at ``"<0.001"`` instead of printing ``0.000``.

    A p-value rendered as an exact zero claims certainty no finite sample
    supports; every journal writes ``< 0.001`` instead.
    """
    if is_missing(value):
        return ""
    try:
        p = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(p):
        return ""
    floor = 10.0**-decimals
    return f"<{floor:.{decimals}f}" if 0 <= p < floor else f"{p:.{decimals}f}"


#: Single-pass LaTeX escape table. Sequential ``str.replace`` calls are unsafe
#: here: ``\`` → ``\textbackslash{}`` inserts ``{`` and ``}`` that a later pass
#: would re-escape into ``\textbackslash\{\}``. Substituting once via a regex
#: guarantees each input character is escaped exactly once regardless of order.
#:
#: ``<`` and ``>`` are included because p-value cells read ``<0.001``, and in
#: LaTeX text mode under the default OT1 encoding a bare ``<`` typesets as an
#: inverted exclamation mark. ``\textless`` is correct under both OT1 and T1.
_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
}
_LATEX_RE = re.compile(r"[\\~^<>&%$#_{}]")


def latex_escape(value: Any) -> str:
    """Escape LaTeX special characters in a **data** cell or label.

    Centralised so the LaTeX exporters do not each reinvent it. Five
    partial copies had drifted apart: ``synth/report.py`` and
    ``_result_serialize.py`` both omitted ``\\`` from their replacement
    tables, so a backslash in the data went out raw and broke the
    document, and none of the five covered ``<`` / ``>``.

    Escaping is unconditional and total. There is deliberately no
    "pass my markup through" mode: a string cannot be both auto-escaped
    and hand-written LaTeX, because escaping ``_`` is right in a column
    name and wrong inside ``$\\beta_1$``, and nothing in the value itself
    says which it is. Strings that *are* markup — a caller's ``caption``
    — bypass this function entirely rather than passing a flag to it.

    Parameters
    ----------
    value : any
        Coerced with ``str``; NaN / None render as ``""``.
    """
    if is_missing(value):
        return ""
    return _LATEX_RE.sub(lambda m: _LATEX_ESCAPES[m.group(0)], str(value))


def format_frame(df: Any, fmt: Any = AUTO) -> Any:
    """Render a tidy / glance frame's numeric columns as display strings.

    The estimate, its standard error and its confidence bounds are resolved
    to a single decimal place **per row**, so a result object's
    ``to_markdown()`` reads like its ``regtable`` counterpart rather than
    showing ``13386.6`` beside ``843.643`` beside ``11733.1``. Counts render
    as integers, p-values floor at ``<0.001``, and anything else numeric
    follows *fmt*.

    Returns a copy; the input frame is untouched.
    """
    out = df.copy()
    lower = {str(c).lower(): c for c in out.columns}
    est_col = next((lower[c] for c in ESTIMATE_COLUMNS if c in lower), None)
    se_col = next((lower[c] for c in SE_COLUMNS if c in lower), None)
    paired = [
        lower[c] for c in (*ESTIMATE_COLUMNS, *SE_COLUMNS, *CI_COLUMNS) if c in lower
    ]

    for col in out.columns:
        key = str(col).lower()
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if key in PVALUE_COLUMNS:
            out[col] = [format_pvalue(v) for v in df[col]]
        elif key in COUNT_COLUMNS:
            out[col] = [fmt_int(v) for v in df[col]]
        elif col in paired and fmt == AUTO:
            # One precision per row, driven by that row's estimate/SE pair.
            decimals = [
                auto_decimals(
                    df[est_col].iloc[i] if est_col is not None else None,
                    df[se_col].iloc[i] if se_col is not None else None,
                )
                for i in range(len(df))
            ]
            out[col] = [fmt_fixed(v, d) for v, d in zip(df[col], decimals)]
        else:
            out[col] = [fmt_val(v, fmt) for v in df[col]]
    return out


def unwrap_single_sequence(args: Any) -> Tuple[Any, ...]:
    """Accept ``f([m1, m2])`` wherever ``f(m1, m2)`` is the signature.

    The table functions take ``*results``, but a list is what everyone
    reaches for first — it is how R's ``modelsummary`` is called, what this
    package's own registry examples show, and what ``sp.regtable`` already
    accepts. Silently returning an empty table for it (the old behaviour)
    is the worst of the three options.

    Only a lone sequence argument is unwrapped, and only when it does not
    itself contain sequences — nested lists mean panels to ``regtable``,
    and that reading must survive.
    """
    if len(args) != 1 or not isinstance(args[0], (list, tuple)):
        return tuple(args)
    inner = args[0]
    if any(isinstance(item, (list, tuple)) for item in inner):
        return tuple(args)
    return tuple(inner)


#: Sentinel for summary-statistic precision (R², F, Wald, Hansen J ...).
#: Resolved by :func:`fmt_statistic`.
STAT = "stat"

#: Decimals a statistic gets when it is small enough to afford them. Matches
#: the ``"%.3f"`` this sentinel replaced, so ordinary tables are unchanged.
STAT_DECIMALS = 3

#: Total significant figures a statistic may occupy before decimals start
#: being given up. Six keeps ``302.955`` and ``12.340`` exactly as they were
#: while collapsing ``538582.398`` — nine displayed figures, the last three
#: pure noise — to ``538,582``.
STAT_MAX_SIGNIFICANT = 6


def fmt_statistic(value: Any) -> str:
    """Render a summary statistic: up to three decimals, magnitude-aware.

    Fit statistics span scales that no single fixed format survives. A flat
    ``"%.3f"`` is right for R² (``0.090``) and for a Wald F the user handed
    in as ``10.5`` (``10.500``), but prints an F of 538582.398 at nine
    significant figures. Plain ``"auto"`` overcorrects the other way: three
    significant digits turn a user-supplied ``12.34`` into ``12.3``,
    discarding precision the caller explicitly asked for.

    So: keep three decimals, and surrender them one at a time only as the
    integer part grows past :data:`STAT_MAX_SIGNIFICANT` figures.
    """
    if is_missing(value):
        return ""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(f):
        return ""
    int_digits = 1 if abs(f) < 1 else int(math.floor(math.log10(abs(f)))) + 1
    decimals = min(STAT_DECIMALS, max(0, STAT_MAX_SIGNIFICANT - int_digits))
    return fmt_fixed(f, decimals)


def format_pair(*values: Any, fmt: Any = AUTO) -> Tuple[str, ...]:
    """Render scalars that belong together at one shared precision.

    The frame-level counterpart is :func:`format_frame`; this is for the
    loose scalars a result object prints outside a table — the point
    estimate, its standard error and its confidence bounds in
    ``.summary()`` and in the single-row LaTeX body. Under ``fmt="auto"``
    the decimal count is driven by the first two arguments (estimate and
    standard error), so the CI shares whatever precision the estimate got
    rather than picking its own.

    Any explicit *fmt* is applied verbatim to every value, matching how
    ``digits=3`` behaves everywhere else.
    """
    if fmt != AUTO:
        return tuple(fmt_val(v, fmt) for v in values)
    decimals = auto_decimals(
        values[0] if len(values) > 0 else None,
        values[1] if len(values) > 1 else None,
    )
    return tuple(fmt_fixed(v, decimals) for v in values)


def resolve_digits(
    fmt: Any = None,
    digits: Optional[int] = None,
    *,
    default: Any = AUTO,
    param: str = "fmt",
) -> str:
    """Collapse the ``fmt=`` / ``digits=`` pair into one canonical format.

    Every exporter in the package takes precision the same way, so the
    "which spelling did the user reach for" question is answered once, here,
    instead of at a dozen call sites:

    ==================== ==========================================
    ``digits=3``         decimals — R ``modelsummary`` / ``stargazer``
    ``fmt=3``            the same, spelled as ``fmt``
    ``fmt="%.3f"``       printf — Stata ``esttab``'s ``b(%9.3f)``
    ``fmt="r3"``         round to 3 decimals — R ``fixest``
    ``fmt="s3"``         3 significant digits — R ``fixest``
    ``fmt="auto"``       journal-adaptive precision (StatsPAI)
    ==================== ==========================================

    Passing both ``fmt`` and ``digits`` raises rather than silently
    preferring one.
    """
    if digits is not None:
        if fmt is not None:
            raise MethodIncompatibility(
                f"Pass either {param}= or digits=, not both (got "
                f"{param}={fmt!r}, digits={digits!r}).",
                recovery_hint=f"Drop one; digits=3 is shorthand for {param}='%.3f'.",
                diagnostics={param: repr(fmt), "digits": digits},
            )
        return normalize_fmt(digits, "digits")
    if fmt is None:
        return normalize_fmt(default, param)
    return normalize_fmt(fmt, param)


def fmt_int(value: Any) -> str:
    """Format an integer-valued cell with thousands separators.

    Floats are rounded to the nearest integer (mirrors how Stata / fixest
    print ``N`` derived from weighted observation counts). Returns ``""``
    for missing / non-numeric input.
    """
    if is_missing(value):
        return ""
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return ""


def booktabs_rules(latex: str) -> str:
    """Swap ``\\hline`` rules for ``booktabs`` ones in a rendered table.

    The first rule line becomes ``\\toprule``, the last ``\\bottomrule``
    and every rule in between ``\\midrule`` (a doubled ``\\hline\\hline``
    counts as one rule). Needs ``\\usepackage{booktabs}``.
    """
    lines = latex.split("\n")
    rule_idx = [
        i for i, ln in enumerate(lines) if ln.strip() in ("\\hline", "\\hline\\hline")
    ]
    if not rule_idx:
        return latex
    for i in rule_idx:
        lines[i] = "\\midrule"
    lines[rule_idx[0]] = "\\toprule"
    if len(rule_idx) > 1:
        lines[rule_idx[-1]] = "\\bottomrule"
    return "\n".join(lines)
