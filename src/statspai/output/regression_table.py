"""
Publication-quality regression tables and balance tables.

Provides ``regtable()`` for unified regression output across formats,
and ``mean_comparison()`` for balance / summary statistics tables.

Usage
-----

.. code-block:: python

    import statspai as sp

    m1 = sp.regress("y ~ x1", data=df)
    m2 = sp.regress("y ~ x1 + x2", data=df)
    sp.regtable(m1, m2)
    sp.regtable(m1, m2, output="latex", filename="table1.tex")

    sp.mean_comparison(df, variables=["age", "income"], group="treated")

Runnable examples live on :func:`regtable` and :class:`RegtableResult`.
"""

from __future__ import annotations

import sys
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import (  # noqa: F401
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from .._export_path import checks_export_path
from .._result_serialize import attach_result_protocol
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._diagnostics import extract_diagnostic_rows
from ._format import (
    AUTO,
    AUTO_PREFIX,
    MAX_AUTO_DECIMALS,
    STAT,
    auto_decimals,
    fmt_bound,
)
from ._format import latex_escape as _latex_escape
from ._format import normalize_fmt, sig_decimals
from ._journals import get_template, star_note_for
from ._repro import build_repro_note
from .estimates import (
    _DIAGNOSTIC_STAT_NAMES,
    _STAT_ALIASES,
    _STAT_DISPLAY,
    _ci_bounds,
    _extract_model_data,
    _fmt_int,
    _fmt_val,
    _html_escape,
    _ModelData,
)

# ---------------------------------------------------------------------------
# Re-use extraction helpers from estimates module
# ---------------------------------------------------------------------------


# Bracket styles cycled through when rendering ``multi_se`` extra SE rows.
# The four bracket pairs are deliberately Markdown-safe: a fourth ``||`` pair
# would collide with GFM pipe-table delimiters and break the row, so we use
# guillemets ``«»`` instead. The primary SE always uses parentheses.
_MULTI_SE_BRACKETS = (("[", "]"), ("{", "}"), ("⟨", "⟩"), ("«", "»"))


def _hc_recompute_se(
    model_data: _ModelData,
    raw_result: Any,
    vcov: str,
) -> Optional[Dict[str, Any]]:
    """SE / t / p / CI of ``raw_result`` under ``vce=vcov``, via ``sp.vcov``.

    Returns ``{'std_errors', 'tvalues', 'pvalues', 'conf_int_lower',
    'conf_int_upper'}`` keyed by variable name, or ``None`` when the result
    cannot be re-reported (no call record, the estimator does not offer the
    requested kind, or a replay does not reproduce it).

    The numbers come from re-running the estimator with ``vce=vcov``
    (:func:`statspai.vcov`). Until 1.39.6 this function re-weighted
    ``data_info['X']`` and the residuals itself: it ignored regression
    weights (HC1 0.120 against the correct 0.136 on a weighted fit) and
    applied the least-squares formula to logit fits (0.0078 against a robust
    SE of 0.276).
    """
    from ..exceptions import MethodIncompatibility
    from ..inference.vcov_refit import vcov as _vcov

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = _vcov(raw_result, vcov)
    except (MethodIncompatibility, ValueError, TypeError):
        return None
    names = list(model_data.params.index)
    out: Dict[str, Any] = {}
    for key in (
        "std_errors",
        "tvalues",
        "pvalues",
        "conf_int_lower",
        "conf_int_upper",
    ):
        value = getattr(new, key, None)
        if not isinstance(value, pd.Series):
            return None
        out[key] = value.reindex(names)
    # The re-run's intervals sit on its own reference distribution (t(G - 1)
    # after vcov='cluster ...'), which other levels must reuse.
    from .estimates import _fit_ci_alpha, _fit_ci_df

    out["ci_alpha"] = _fit_ci_alpha(new)
    out["ci_df"] = _fit_ci_df(new, model_data.params.index)
    return out


def _apply_vcov_to_panels(
    panels: List["_PanelData"],
    flat_results: List[Any],
    vcov: str,
) -> None:
    """Mutate each ``_ModelData`` in ``panels`` to substitute the recomputed
    HC SEs / t / p / CI bounds. No-op for results lacking the required
    ``data_info`` keys (other than emitting a UserWarning so users know
    the column was left unchanged).
    """
    flat_idx = 0
    skipped: List[int] = []
    for panel in panels:
        for md in panel.models:
            raw = flat_results[flat_idx]
            recompute = _hc_recompute_se(md, raw, vcov)
            if recompute is None:
                skipped.append(flat_idx + 1)
                flat_idx += 1
                continue
            object.__setattr__(md, "std_errors", recompute["std_errors"])
            object.__setattr__(md, "tvalues", recompute["tvalues"])
            object.__setattr__(md, "pvalues", recompute["pvalues"])
            object.__setattr__(md, "conf_int_lower", recompute["conf_int_lower"])
            object.__setattr__(md, "conf_int_upper", recompute["conf_int_upper"])
            object.__setattr__(md, "ci_alpha", recompute["ci_alpha"])
            object.__setattr__(md, "ci_df", recompute["ci_df"])
            flat_idx += 1
    if skipped:
        cols = ", ".join(f"({c})" for c in skipped)
        warnings.warn(
            f"vcov={vcov!r}: recompute skipped for "
            f"column{'s' if len(skipped) != 1 else ''} "
            f"{cols} — the estimator does not offer that vce, or the result "
            f"cannot be re-run (see sp.vcov). Those columns retain their "
            f"fit-time SEs.",
            UserWarning,
            stacklevel=3,
        )


def _reference_df_json(model: _ModelData, term: Any) -> Any:
    """``model.ci_df[term]`` for ``to_dict``: a number, ``"z"`` or ``None``."""
    ci_df = getattr(model, "ci_df", None)
    if not isinstance(ci_df, pd.Series) or term not in ci_df.index:
        return None
    value = float(ci_df[term])
    if np.isnan(value):
        return None
    if not np.isfinite(value):
        return "z"
    return int(value) if value.is_integer() else value


def _reference_df_from_json(
    coefs: Dict[str, Any], terms: List[str]
) -> Optional[pd.Series]:
    """Inverse of :func:`_reference_df_json` over a payload's terms."""
    values: List[float] = []
    seen = False
    for t in terms:
        raw = (coefs.get(t) or {}).get("reference_df")
        if raw == "z":
            values.append(float("inf"))
            seen = True
        elif raw is None:
            values.append(float("nan"))
        else:
            values.append(float(raw))
            seen = True
    return pd.Series(values, index=terms, dtype=float) if seen else None


def _match_coef_names(
    names: Sequence[str], patterns: Any, role: str, warn: bool = True
) -> set:
    """Coefficient names selected by ``keep=`` / ``drop=`` entries.

    An entry that is a coefficient name selects that name. Otherwise it is
    a pattern, as in Stata's ``esttab`` (wildcards), fixest's ``etable``,
    pyfixest's ``etable`` and maketables (regular expressions): with ``*``
    or ``?`` it is a glob, else a regular expression searched anywhere in
    the name, so ``drop=["fyear"]`` hides ``C(fyear)[T.1997]`` and
    ``inv_at:C(fyear)[T.1997]``. Before 2026-11-19 such an entry selected
    nothing without a word. An entry that selects nothing warns.
    """
    import fnmatch
    import re

    names = [str(n) for n in names]
    exact = set(names)
    out: set = set()
    unmatched: List[str] = []
    from ..core._term_names import INTERCEPT, INTERCEPT_SPELLINGS

    for pat in patterns or []:
        pat = str(pat)
        if pat in INTERCEPT_SPELLINGS and pat not in exact and INTERCEPT in exact:
            pat = INTERCEPT  # the table reports every constant as Intercept
        if pat in exact:
            out.add(pat)
            continue
        if "*" in pat or "?" in pat:
            hits = [n for n in names if fnmatch.fnmatchcase(n, pat)]
        else:
            try:
                rx = re.compile(pat)
                hits = [n for n in names if rx.search(n)]
            except re.error:
                hits = [n for n in names if pat in n]
        if hits:
            out.update(hits)
        else:
            unmatched.append(pat)
    if unmatched and warn:
        warnings.warn(
            f"regtable: {role}= entr{'ies' if len(unmatched) > 1 else 'y'} "
            f"{unmatched} matched no coefficient (an entry is an exact name, "
            "a glob with * / ?, or a regular expression).",
            UserWarning,
            stacklevel=6,
        )
    return out


def _format_fe_label(token: str) -> str:
    """``"firm"`` → ``"# Firm"``; ``"firm^year"`` → ``"# Firm × Year"``."""
    parts = [p.strip() for p in token.split("^") if p.strip()]
    if not parts:
        return f"# {token}"
    pretty = " × ".join(p[:1].upper() + p[1:] for p in parts)
    return f"# {pretty}"


def _build_fe_size_rows(
    flat_results: Sequence[Any],
) -> "OrderedDict[str, List[str]]":
    """Build per-FE level-count rows for ``fixef_sizes=True``.

    Reads ``model_info['n_fe_levels']`` from each result (a dict of
    FE-name → int; count.py and the pyfixest adapter family), and
    otherwise counts the levels of the absorbed effects a ``sp.feols`` /
    ``sp.fepois`` / ``sp.feglm`` fit keeps for its estimation sample.
    A model that has fixed effects and neither source is named in a
    warning: its cells would be blank, which reads as "no fixed effects".
    Rows that would be empty across every column are dropped so plain
    OLS bundles stay clean.
    """
    rows: "OrderedDict[str, List[str]]" = OrderedDict()
    union: List[str] = []
    per_col: List[Dict[str, int]] = []
    uncounted: List[int] = []
    for position, r in enumerate(flat_results, start=1):
        mi = getattr(r, "model_info", {}) or {}
        levels = mi.get("n_fe_levels") if isinstance(mi, dict) else None
        if levels is None or not isinstance(levels, dict):
            state = getattr(r, "_fe_state", None)
            names = getattr(state, "names", None)
            labels = getattr(state, "levels", None)
            if names and labels and len(names) == len(labels):
                levels = {str(k): len(v) for k, v in zip(names, labels)}
        if levels is None or not isinstance(levels, dict):
            if isinstance(mi, dict) and mi.get("fixed_effects"):
                uncounted.append(position)
            per_col.append({})
            continue
        coerced: Dict[str, int] = {}
        for k, v in levels.items():
            try:
                coerced[str(k)] = int(v)
            except (TypeError, ValueError):
                continue
        per_col.append(coerced)
        for k in coerced:
            if k not in union:
                union.append(k)
    if uncounted:
        warnings.warn(
            "regtable(fixef_sizes=True): model(s) "
            + ", ".join(f"({i})" for i in uncounted)
            + " absorb fixed effects but do not record the number of "
            "levels (interacted effects such as a^b, or an estimator "
            "that does not keep them), so they get no '# <effect>' "
            "cell. Count them on the estimation sample and pass "
            "add_rows={'# Firm': [...]}.",
            UserWarning,
            stacklevel=3,
        )
    if not union:
        return rows
    for tok in union:
        cells: List[str] = []
        for d in per_col:
            cells.append(_fmt_int(d.get(tok)) if tok in d else "")
        if any(c for c in cells):
            rows[_format_fe_label(tok)] = cells
    return rows


def _resolve_tests(
    tests: Dict[str, Sequence[Any]],
    n_models: int,
    *,
    fmt: str,
    stars: bool,
    star_levels: Optional[Tuple[float, ...]],
    notation: Union[str, Tuple[str, ...]],
) -> List[Tuple[str, List[str]]]:
    """Normalise ``tests=`` into ordered ``[(label, [cell_per_model, ...])]``.

    Each per-model entry can be:

    - ``(statistic, pvalue)`` tuple → ``"<stat>***"`` (stars from p)
    - bare ``pvalue`` float        → ``"<p>***"``
    - ``None`` / NaN               → empty cell
    - any string                   → passed through as-is

    Stars honour the configured ``notation`` family for cross-table
    consistency.
    """
    if star_levels is None:
        star_levels = (0.10, 0.05, 0.01)
    # Resolve notation to its symbol triple via the same helper as
    # ``RegtableResult._resolve_notation`` to guarantee consistency.
    if isinstance(notation, str):
        key = notation.lower()
        if key == "stars":
            ladder = ("*", "**", "***")
        elif key == "symbols":
            ladder = ("†", "‡", "§")
        else:
            ladder = ("*", "**", "***")
    else:
        try:
            tup = tuple(str(s) for s in notation)
        except TypeError:
            tup = ("*", "**", "***")
        ladder = tup if len(tup) == 3 else ("*", "**", "***")

    def _stars_for(p: float) -> str:
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return ""
        out = ""
        for i, lev in enumerate(sorted(star_levels, reverse=True)):
            if p < lev:
                out = ladder[i] if i < len(ladder) else ladder[-1]
        return out

    out: List[Tuple[str, List[str]]] = []
    for label, seq in tests.items():
        if not isinstance(label, str) or not label:
            raise MethodIncompatibility(
                f"tests keys must be non-empty strings, got {label!r}.",
                recovery_hint="Use a non-empty display label for each test row.",
                diagnostics={"label": label},
            )
        items = list(seq)
        if len(items) != n_models:
            raise MethodIncompatibility(
                f"tests[{label!r}] has {len(items)} entries but there are "
                f"{n_models} models.",
                recovery_hint="Pass one tests entry per model column.",
                diagnostics={
                    "label": label,
                    "n_entries": len(items),
                    "n_models": n_models,
                },
            )
        cells: List[str] = []
        for entry in items:
            if entry is None:
                cells.append("")
                continue
            if isinstance(entry, str):
                cells.append(entry)
                continue
            # (stat, pvalue) tuple
            if isinstance(entry, (tuple, list)) and len(entry) == 2:
                stat, p = entry
                try:
                    s_txt = _fmt_val(float(stat), fmt)
                except (TypeError, ValueError):
                    s_txt = str(stat) if stat is not None else ""
                marker = _stars_for(float(p)) if (stars and p is not None) else ""
                cells.append(f"{s_txt}{marker}")
                continue
            # Bare scalar — treat as p-value
            try:
                p = float(entry)
            except (TypeError, ValueError):
                cells.append(str(entry))
                continue
            if not np.isfinite(p):
                cells.append("")
                continue
            cells.append(f"{_fmt_val(p, fmt)}{_stars_for(p) if stars else ''}")
        out.append((label, cells))
    return out


def _resolve_multi_se(
    multi_se: Optional[Dict[str, Sequence[Any]]],
    n_models: int,
) -> List[Tuple[str, List[Dict[str, float]]]]:
    """Validate and normalise a ``multi_se`` argument.

    Returns a list of ``(label, [per-model dict-of-var->se, ...])`` tuples
    in user-supplied order. Each per-model entry is a plain ``dict``
    keyed by coefficient name; missing variables yield empty cells.
    """
    if not multi_se:
        return []
    out: List[Tuple[str, List[Dict[str, float]]]] = []
    for label, per_model in multi_se.items():
        if not isinstance(label, str) or not label:
            raise MethodIncompatibility(
                f"multi_se keys must be non-empty strings, got {label!r}.",
                recovery_hint="Use a non-empty display label for each SE row.",
                diagnostics={"label": label},
            )
        seq = list(per_model) if per_model is not None else []
        if len(seq) != n_models:
            raise MethodIncompatibility(
                f"multi_se[{label!r}] has {len(seq)} entries but there are "
                f"{n_models} models.",
                recovery_hint="Pass one multi_se entry per model column.",
                diagnostics={
                    "label": label,
                    "n_entries": len(seq),
                    "n_models": n_models,
                },
            )
        normalized: List[Dict[str, float]] = []
        for entry in seq:
            if entry is None:
                normalized.append({})
                continue
            if isinstance(entry, pd.Series):
                normalized.append(
                    {
                        str(k): float(v)
                        for k, v in entry.items()
                        if v is not None and not pd.isna(v)
                    }
                )
            elif isinstance(entry, dict):
                normalized.append(
                    {
                        str(k): float(v)
                        for k, v in entry.items()
                        if v is not None and not pd.isna(v)
                    }
                )
            else:
                raise MethodIncompatibility(
                    f"multi_se[{label!r}] entries must be pandas.Series or "
                    f"dict, got {type(entry).__name__}.",
                    recovery_hint="Pass pandas.Series, dict, or None entries.",
                    diagnostics={"label": label, "entry_type": type(entry).__name__},
                )
        out.append((label, normalized))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# RegtableResult
# ═══════════════════════════════════════════════════════════════════════════


#: Horizontal rules of the plain-text table. The box-drawing glyphs read
#: better in a modern terminal, but they are outside every 8-bit code page:
#: ``print(sp.regtable(m))`` on a Windows console running cp1252 raises
#: ``UnicodeEncodeError`` before a single row is shown. The rule set is
#: therefore chosen at render time -- see :func:`_rule_chars`.
_RULE_SETS = {
    "unicode": {"thick": "\u2501", "thin": "\u2500"},
    "ascii": {"thick": "=", "thin": "-"},
}


#: Short spellings listed when ``stats=`` names an unknown statistic.
_STAT_NAMES_FOR_HINT = (
    "N",
    "r2",
    "adj_r2",
    "pseudo_r2",
    "F",
    "ll",
    "aic",
    "bic",
    "rmse",
    "ymean",
    "ysd",
    "FE",
    "cluster",
)


def _stdout_encodes_box_drawing() -> bool:
    """Whether the interpreter's stdout can represent the box-drawing rules."""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "\u2501\u2500".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


#: Characters the ASCII rule set also has to fold away. The box-drawing
#: rules are the glyphs that break cp1252, but a pure-ASCII stream (a
#: pipe under ``PYTHONIOENCODING=ascii``, say) additionally cannot take
#: the superscript two of the R-squared labels.
_ASCII_FOLD = str.maketrans({"\u00b2": "2", "\u03c7": "chi"})


def _fold_to_ascii(text: str) -> str:
    """Replace the renderer's remaining non-ASCII glyphs with ASCII spellings.

    Applied only when the ASCII rule set is in force, and length-preserving
    for the superscript so the fixed-width columns stay aligned.
    """
    return text.translate(_ASCII_FOLD)


def _rule_chars(mode: str) -> Dict[str, str]:
    """Resolve ``rules=`` to the thick/thin characters the renderer uses.

    ``"auto"`` keeps the box-drawing rules wherever they can actually be
    written and silently degrades to ASCII where they cannot, so the
    default behaviour is unchanged on a UTF-8 terminal and stops being a
    crash on a legacy one. ``"unicode"`` and ``"ascii"`` pin the choice
    for callers who need byte-identical output across machines.
    """
    if mode not in _RULE_SETS and mode != "auto":
        raise MethodIncompatibility(
            f"rules must be 'auto', 'unicode', or 'ascii', got {mode!r}",
            recovery_hint=(
                "Pass rules='ascii' for output that is safe on any code page."
            ),
            diagnostics={"rules": mode},
        )
    if mode == "auto":
        mode = "unicode" if _stdout_encodes_box_drawing() else "ascii"
    return _RULE_SETS[mode]


def _resolved_rule_mode(mode: str) -> str:
    """``rules=`` after ``"auto"`` is resolved against the live stdout."""
    if mode == "auto":
        return "unicode" if _stdout_encodes_box_drawing() else "ascii"
    return mode


def _unique_column_keys(labels: List[str]) -> List[str]:
    """Disambiguate repeated column labels for dict-keyed serialisations.

    Unique labels pass through unchanged; a repeated label becomes
    ``"<label> (<position>)"`` with its 1-based column position, bumped
    further if that spelling is itself taken.
    """
    counts: Dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    taken = {lab for lab in labels if counts[lab] == 1}
    keys: List[str] = []
    for pos, lab in enumerate(labels, 1):
        if counts[lab] == 1:
            keys.append(lab)
            continue
        key = f"{lab} ({pos})"
        bump = 1
        while key in taken:
            key = f"{lab} ({pos}.{bump})"
            bump += 1
        taken.add(key)
        keys.append(key)
    return keys


@attach_result_protocol
class RegtableResult:
    """Rich result object for regression tables with multi-format export.

    Returned by :func:`regtable`. Bundles one or more fitted models into a
    publication-style coefficient table and renders to text, LaTeX, HTML,
    Markdown / Quarto, a :class:`pandas.DataFrame`, Excel, or Word.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> r1 = sp.regress("log_wage ~ education", data=df)
    >>> r2 = sp.regress("log_wage ~ education + experience", data=df)
    >>> table = sp.regtable(r1, r2)
    >>> type(table).__name__
    'RegtableResult'
    >>> bool("education" in table.to_text().lower())
    True
    >>> bool(table.to_latex().strip())
    True
    """

    def __init__(
        self,
        panels: List["_PanelData"],
        *,
        panel_labels: Optional[List[str]],
        model_labels: List[str],
        dep_var_labels: Optional[List[str]],
        coef_labels: Optional[Dict[str, str]],
        keep: Optional[List[str]],
        drop: Optional[List[str]],
        order: Optional[List[str]],
        se_type: str,
        stars: bool,
        star_levels: Tuple[float, ...],
        fmt: str,
        title: Optional[str],
        se_fmt: Optional[str] = None,
        stats_fmt: str = STAT,
        notes: Optional[List[str]],
        add_rows: Optional[Dict[str, List[str]]],
        stats: Optional[List[str]],
        output: str = "text",
        alpha: float = 0.05,
        multi_se: Optional[List[Tuple[str, List[Dict[str, float]]]]] = None,
        se_label: Optional[str] = None,
        template: Optional[str] = None,
        quarto_label: Optional[str] = None,
        quarto_caption: Optional[str] = None,
        eform_flags: Optional[List[bool]] = None,
        column_spanners: Optional[List[Tuple[str, int]]] = None,
        estimate_template: Optional[str] = None,
        statistic_template: Optional[str] = None,
        notation: Union[str, Tuple[str, ...]] = "stars",
        apply_coef: Optional[Any] = None,
        apply_coef_deriv: Optional[Any] = None,
        escape: bool = True,
        tests_rows: Optional[List[Tuple[str, List[str]]]] = None,
        transpose: bool = False,
        rules: str = "auto",
    ):
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"alpha must be in (0, 1), got {alpha!r}",
                recovery_hint="Use an alpha value such as 0.05.",
                diagnostics={"alpha": alpha},
            )
        self.rules = rules
        _rule_chars(
            rules
        )  # validate eagerly: a bad value should not wait for to_text()
        self.panels = panels
        self.panel_labels = panel_labels
        self.model_labels = model_labels
        n_models = sum(len(p.models) for p in panels)
        if dep_var_labels is not None and len(dep_var_labels) != n_models:
            # regtable() checks this first; the guard here covers tables
            # built another way (from_dict, direct construction) so no
            # export writes a short or shifted dependent-variable row.
            raise MethodIncompatibility(
                f"dep_var_labels has {len(dep_var_labels)} entries but "
                f"there are {n_models} models.",
                recovery_hint="Pass one dependent-variable label per model column.",
                diagnostics={
                    "n_dep_var_labels": len(dep_var_labels),
                    "n_models": n_models,
                },
            )
        self.dep_var_labels = dep_var_labels
        from ..core._term_names import INTERCEPT, INTERCEPT_SPELLINGS

        # the table reports every constant as Intercept: a label or an order
        # entry written for ``_cons`` / ``const`` / ``(Intercept)`` follows it
        self.coef_labels = {
            (INTERCEPT if k in INTERCEPT_SPELLINGS else k): v
            for k, v in (coef_labels or {}).items()
        }
        if order:
            order = [INTERCEPT if v in INTERCEPT_SPELLINGS else v for v in order]
        self.keep = keep
        self.drop = set(drop) if drop else set()
        self.order = order
        self.se_type = se_type
        self.show_stars = stars
        self.star_levels = star_levels
        self.fmt = normalize_fmt(fmt, "fmt")
        # ``se_fmt`` defaults to ``fmt`` - the published convention is one
        # precision per coefficient/SE pair. Set it only to deliberately
        # break that pairing (e.g. ``1,521 (591.3)``).
        self.se_fmt = normalize_fmt(se_fmt, "se_fmt") if se_fmt is not None else None
        # Summary-statistic rows (R2, F, ...) live on their own scale and
        # were historically pinned to "%.3f" regardless of ``fmt``. They now
        # have their own knob, still defaulting to that historical value.
        self.stats_fmt = normalize_fmt(stats_fmt, "stats_fmt")
        self.title = title
        self.notes = notes or []
        self.add_rows = add_rows or {}
        self.requested_stats = list(stats) if stats else self._default_stats(panels)
        self.alpha = float(alpha)
        self.n_models = sum(len(p.models) for p in panels)
        self.multi_se = multi_se or []
        # Override the SE-row footer label (e.g. "Robust standard errors"
        # via QJE preset). When None, the label is derived from se_type.
        self._se_label_override = se_label
        # Journal template name (informational; resolution already happened
        # at the regtable() call site).
        self.template = template
        # Quarto cross-reference metadata. When ``quarto_label`` is set,
        # ``to_quarto()`` (and ``to_markdown(quarto=True)``) emit a Quarto
        # ``: caption {#tbl-<label>}`` line so the table can be referenced
        # via ``@tbl-<label>`` in the manuscript.
        self.quarto_label = quarto_label
        self.quarto_caption = quarto_caption
        # Controls which renderer __str__ uses. Jupyter still gets HTML via
        # _repr_html_ regardless, so output='latex' in a notebook still renders
        # pretty HTML — users who want the LaTeX source call to_latex() or
        # print(result).
        self._output = output

        # Per-model eform flag (length n_models). When True for a model,
        # the rendered point estimate becomes exp(b), the SE becomes
        # exp(b)·SE(b) (delta method), and CI bounds become (exp(lo), exp(hi))
        # of the original endpoints. t and p-values are unchanged because
        # H0: b=0 is equivalent to H0: exp(b)=1.
        if eform_flags is None:
            eform_flags = [False] * self.n_models
        if len(eform_flags) != self.n_models:
            raise MethodIncompatibility(
                f"eform_flags has {len(eform_flags)} entries but "
                f"there are {self.n_models} models.",
                recovery_hint="Pass one eform flag per model.",
                diagnostics={
                    "n_eform_flags": len(eform_flags),
                    "n_models": self.n_models,
                },
            )
        self.eform_flags = [bool(f) for f in eform_flags]

        # Column spanners: a list of ``(label, span)`` tuples where the
        # spans must sum to n_models. Renders as a multi-row header above
        # the model labels (LaTeX ``\multicolumn``, HTML ``colspan``,
        # text-mode centered ASCII).
        if column_spanners is not None:
            total_span = sum(int(s) for _, s in column_spanners)
            if total_span != self.n_models:
                raise MethodIncompatibility(
                    f"column_spanners total span = {total_span} but there are "
                    f"{self.n_models} models. The spans must partition the "
                    f"columns exactly (consecutive grouping).",
                    recovery_hint="Make spanner spans sum to the number of models.",
                    diagnostics={"total_span": total_span, "n_models": self.n_models},
                )
        self.column_spanners = (
            [(str(lbl), int(s)) for lbl, s in column_spanners]
            if column_spanners
            else None
        )

        # ── estimate / statistic templates ─────────────────────────────────
        # When set, ``_coef_cell`` and ``_se_cell`` build a context dict and
        # use ``str.format_map`` to produce the cell. Backward compat: when
        # both are None, the legacy "{val}{stars}" / "({se})" path runs.
        self.estimate_template = estimate_template
        self.statistic_template = statistic_template

        # ── notation (significance markers) ────────────────────────────────
        # ``"stars"``  → ("*", "**", "***") — backward compatible
        # ``"symbols"`` → ("†", "‡", "§")     — AER / JPE alternative
        # tuple        → custom 3-tuple of strings
        self._notation_symbols = self._resolve_notation(notation)

        # ── apply_coef ────────────────────────────────────────────────────
        # Generalised eform. Conflicts with eform_flags are caught up at the
        # public regtable() entry. Optional ``apply_coef_deriv`` enables
        # delta-method SE rescaling: SE → |f'(b)| · SE(b).
        if apply_coef is not None and not callable(apply_coef):
            raise MethodIncompatibility(
                f"apply_coef must be callable, got {type(apply_coef).__name__}",
                recovery_hint="Pass a callable coefficient transform.",
                diagnostics={"apply_coef_type": type(apply_coef).__name__},
            )
        if apply_coef_deriv is not None and not callable(apply_coef_deriv):
            raise MethodIncompatibility(
                f"apply_coef_deriv must be callable, got "
                f"{type(apply_coef_deriv).__name__}",
                recovery_hint="Pass a callable derivative for apply_coef.",
                diagnostics={
                    "apply_coef_deriv_type": type(apply_coef_deriv).__name__,
                },
            )
        self.apply_coef = apply_coef
        self.apply_coef_deriv = apply_coef_deriv

        # ── escape ─────────────────────────────────────────────────────────
        # When False, the LaTeX/HTML renderers skip ``_latex_escape`` /
        # ``_html_escape`` on user-supplied label paths so users can pass
        # raw markup (e.g. ``"$\\beta_1$"``). Cell content (numeric
        # estimates, computed stat values) is still safe — it never
        # contains user-controlled metacharacters.
        self.escape = bool(escape)

        # ── tests rows (footer) ────────────────────────────────────────────
        # Pre-formatted hypothesis-test rows produced at the regtable()
        # entry. Stored as ordered ``[(label, [cell_per_model, ...])]`` so
        # rendering threads through the same code path as ``add_rows``.
        self.tests_rows = tests_rows or []

        # ── transpose ──────────────────────────────────────────────────────
        # Single-panel-only pivot: rows become models, columns become
        # variables. The validation lives at the regtable() entry; here
        # we just store the flag for renderers.
        self.transpose = bool(transpose)

        # Resolve stat keys once
        self._stat_keys = self._resolve_stat_keys()

        # -- adaptive-precision bookkeeping --------------------------------
        # ``fmt="auto"`` resolves to a concrete decimal count per
        # (panel, variable) row rather than per cell, so a row never reads
        # "-5.22 (45.3)" with the estimate and its standard error disagreeing
        # about precision. Panels resolve independently because they
        # typically hold different dependent variables, hence different
        # scales.
        self._flat_to_panel: List[int] = []
        for pi, panel in enumerate(panels):
            self._flat_to_panel.extend([pi] * len(panel.models))
        self._auto_fmt_cache: Dict[Tuple[int, str], str] = {}

        # A keep= / drop= entry that selects nothing in any panel is
        # reported here, once, at the call that built the table. Every
        # renderer resolves the rows again, and used to repeat the warning
        # each time the table printed.
        self._filter_vars(
            list(
                OrderedDict.fromkeys(
                    v for panel in panels for m in panel.models for v in m.params.index
                )
            ),
            warn=True,
        )

    # --- helpers -----------------------------------------------------------

    def _display_pair(
        self, model: _ModelData, var: str, flat_idx: int
    ) -> Tuple[Optional[float], Optional[float]]:
        """The (coefficient, SE) values **as rendered**, for precision choice.

        Precision has to be read off what the reader sees, so eform /
        ``apply_coef`` transforms are applied first: under ``eform`` a
        log-odds coefficient of ``0.7`` displays as ``2.0`` and its SE is
        delta-method rescaled, which is a different decimal regime.
        """
        if var not in model.params.index:
            return None, None
        try:
            b = float(model.params[var])
        except (TypeError, ValueError):
            return None, None
        se = model.std_errors.get(var, np.nan)
        b_new, se_new = self._apply_coef_transform(b, se, flat_idx)
        return b_new, (se_new if se_new is not None else se)

    def _pair_fmt(self, var: str, flat_idx: int) -> str:
        """Format string for the coefficient/SE pair of *var* in this column.

        Returns ``self.fmt`` unchanged unless adaptive precision is active,
        in which case it resolves to ``"auto:<decimals>"`` - one decimal
        count shared by every model in the panel so the row stays aligned.
        """
        if self.fmt != AUTO:
            return self.fmt
        panel_idx = (
            self._flat_to_panel[flat_idx] if flat_idx < len(self._flat_to_panel) else 0
        )
        key = (panel_idx, var)
        cached = self._auto_fmt_cache.get(key)
        if cached is not None:
            return cached

        decimals = 0
        largest = 0.0
        seen = False
        models = self.panels[panel_idx].models if panel_idx < len(self.panels) else []
        base_idx = sum(len(p.models) for p in self.panels[:panel_idx])
        for off, m in enumerate(models):
            # Each model's own flat position: eform is per column, so the
            # precision of a logit column must not depend on whether an OLS
            # column happens to be rendered first.
            b, se = self._display_pair(m, var, base_idx + off)
            if b is None:
                continue
            seen = True
            # Finest precision wins so no model's SE loses a significant
            # digit; the cap below keeps a wide spread from exploding.
            decimals = max(decimals, auto_decimals(b, se))
            for v in (b, se):
                try:
                    av = abs(float(v))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(av):
                    largest = max(largest, av)
        if not seen:
            return AUTO
        if largest != 0.0 and round(largest, MAX_AUTO_DECIMALS) == 0.0:
            # The whole row sits below the decimal ceiling. A fixed count
            # would print every cell as 0.000000; hand back to the per-value
            # path, which escapes to scientific notation instead.
            return AUTO
        # Cap so the widest cell in the row stays under ~7 significant
        # digits: without this, one tightly-estimated model could force
        # "500.00000" onto a neighbour with a large standard error.
        headroom = sig_decimals(largest, sig=7)
        if headroom is not None:
            decimals = min(decimals, headroom)
        resolved = f"{AUTO_PREFIX}{max(0, int(decimals))}"
        self._auto_fmt_cache[key] = resolved
        return resolved

    def _table_wide_auto_decimals(self) -> int:
        """One decimal count covering every row - for fixed-width backends.

        ``siunitx`` decimal-aligns a whole column, so it cannot use the
        per-row precision the other renderers get. Take the finest count any
        row resolved to, so no row loses a digit.
        """
        best = 0
        flat = 0
        for panel in self.panels:
            for m in panel.models:
                for var in m.params.index:
                    resolved = self._pair_fmt(str(var), flat)
                    if resolved.startswith(AUTO_PREFIX):
                        try:
                            best = max(best, int(resolved[len(AUTO_PREFIX) :]))
                        except ValueError:  # pragma: no cover - malformed cache
                            continue
                flat += 1
        return best

    def _se_cell_fmt(self, var: str, flat_idx: int) -> str:
        """Format for the bracketed statistic row.

        Defaults to the paired coefficient format; an explicit ``se_fmt``
        overrides it. Under adaptive precision the t-statistic and p-value
        variants get their own fixed precision instead of the coefficient's,
        because neither is denominated in the coefficient's units.
        """
        if self.se_fmt is not None:
            return self.se_fmt
        if self.fmt == AUTO and self.se_type in ("t", "p"):
            return "%.3f" if self.se_type == "p" else "%.2f"
        return self._pair_fmt(var, flat_idx)

    @staticmethod
    def _default_stats(panels: List["_PanelData"]) -> List[str]:
        """Summary rows shown when ``stats=`` is not given.

        ``N / R² / Adj. R² / F`` as before, plus pseudo-R² and the
        log-likelihood when a column is a likelihood model that reports a
        pseudo-R² (logit, probit, ...: the rows Stata's ``esttab`` shows
        for them). A default row that no column can fill is dropped: a
        logit or a causal estimate used to carry three empty
        ``R² / Adj. R² / F`` rows.
        """
        models = [m for p in panels for m in p.models]

        def _has(m: Any, key: str) -> bool:
            # NaN is how a model says "not defined here" (the R-squared
            # of a Poisson fit): it fills no cell.
            v = m.stats.get(key)
            if v is None:
                return False
            try:
                return not np.isnan(float(v))
            except (TypeError, ValueError):
                return True

        keys = ["N", "R2", "adj_R2", "F"]
        if any(_has(m, "Pseudo R-squared") for m in models):
            keys = ["N", "R2", "adj_R2", "pseudo_r2", "F", "ll"]
        return [
            k for k in keys if any(_has(m, _STAT_ALIASES.get(k, k)) for m in models)
        ]

    def _resolve_stat_keys(self) -> List[str]:
        available = {k for p in self.panels for m in p.models for k in m.stats}
        known = set(_STAT_ALIASES) | set(_STAT_ALIASES.values()) | available
        keys: List[str] = []
        for s in self.requested_stats:
            if s in _DIAGNOSTIC_STAT_NAMES:
                continue  # rendered by the FE / cluster indicator block
            if s not in known:
                import difflib

                close = difflib.get_close_matches(
                    str(s), sorted(known, key=str), n=3, cutoff=0.5
                )
                hint = (
                    f"Did you mean {', '.join(repr(c) for c in close)}? "
                    if close
                    else ""
                )
                raise MethodIncompatibility(
                    f"stats= has an unknown statistic {s!r}; it would print "
                    "as an empty row.",
                    recovery_hint=hint
                    + "Known statistics: "
                    + ", ".join(_STAT_NAMES_FOR_HINT)
                    + ". Use add_rows= for a custom row.",
                    diagnostics={"stat": s, "suggestions": close},
                )
            canonical = _STAT_ALIASES.get(s, s)
            if canonical not in keys:
                keys.append(canonical)
        return keys

    def _resolve_vars(self, models: List[_ModelData]) -> List[str]:
        seen: OrderedDict[str, None] = OrderedDict()
        for m in models:
            for v in m.params.index:
                seen[v] = None
        return self._filter_vars(list(seen))

    def _filter_vars(self, all_vars: List[str], warn: bool = False) -> List[str]:
        """``all_vars`` after ``keep=``, ``drop=`` and ``order=``."""
        if self.keep is not None:
            keep_set = _match_coef_names(all_vars, self.keep, "keep", warn=warn)
            all_vars = [v for v in all_vars if v in keep_set]
        if self.drop:
            drop_set = _match_coef_names(all_vars, self.drop, "drop", warn=warn)
            all_vars = [v for v in all_vars if v not in drop_set]
        if self.order:
            ordered: List[str] = []
            remaining = list(all_vars)
            for v in self.order:
                if v in remaining:
                    ordered.append(v)
                    remaining.remove(v)
            ordered.extend(remaining)
            all_vars = ordered
        return all_vars

    def _model_eform(self, flat_idx: int) -> bool:
        """Return whether model at flat position ``flat_idx`` uses eform."""
        if not self.eform_flags:
            return False
        if 0 <= flat_idx < len(self.eform_flags):
            return self.eform_flags[flat_idx]
        return False

    @staticmethod
    def _resolve_notation(
        notation: Union[str, Tuple[str, ...]],
    ) -> Tuple[str, str, str]:
        """Map a notation spec to a 3-tuple ``(low, mid, high)`` symbols.

        Mirrors the canonical Top-5 ladder where the *high* symbol marks
        the strictest significance threshold. Three valid input shapes:

        - ``"stars"`` (default) → ``("*", "**", "***")``
        - ``"symbols"``        → ``("†", "‡", "§")`` (AER / JPE family)
        - 3-tuple of strings   → custom (must be ordered low → high)
        """
        if isinstance(notation, str):
            key = notation.lower()
            if key == "stars":
                return ("*", "**", "***")
            if key == "symbols":
                return ("†", "‡", "§")
            raise MethodIncompatibility(
                f"notation={notation!r} unrecognised. Use 'stars', "
                f"'symbols', or pass a 3-tuple of custom strings.",
                recovery_hint="Use notation='stars', notation='symbols', or a 3-tuple.",
                diagnostics={"notation": notation},
            )
        try:
            tup = tuple(str(s) for s in notation)
        except TypeError:
            raise MethodIncompatibility(
                f"notation must be a string or 3-tuple, got "
                f"{type(notation).__name__}",
                recovery_hint="Use notation='stars', notation='symbols', or a 3-tuple.",
                diagnostics={"notation_type": type(notation).__name__},
            )
        if len(tup) != 3:
            raise MethodIncompatibility(
                f"notation tuple must have exactly 3 entries (low, mid, "
                f"high), got {len(tup)}.",
                recovery_hint="Pass exactly three marker strings.",
                diagnostics={"n_entries": len(tup)},
            )
        return tup  # type: ignore[return-value]

    def _format_marker(self, pvalue: float) -> str:
        """Significance marker honouring the configured notation family."""
        if pvalue is None or (isinstance(pvalue, float) and np.isnan(pvalue)):
            return ""
        # The shipping notation family is a 3-tuple ``(low, mid, high)``
        # where *high* corresponds to the strictest threshold. Building
        # via cumulative compare keeps semantics identical to the legacy
        # ``_format_stars``: e.g. p<0.01 yields "***" when stars / "§"
        # when symbols.
        sorted_levels = sorted(self.star_levels, reverse=True)
        out = ""
        low, mid, high = self._notation_symbols
        ladder = (low, mid, high)
        for i, lev in enumerate(sorted_levels):
            if pvalue < lev:
                out = ladder[i] if i < len(ladder) else ladder[-1]
        return out

    def _apply_coef_transform(
        self,
        b: float,
        se: Optional[float] = None,
        flat_idx: int = 0,
    ) -> Tuple[float, Optional[float]]:
        """Apply (eform OR apply_coef) to a (coef, SE) pair.

        Returns transformed ``(coef, se)``. eform and apply_coef are
        mutually exclusive; eform_flags is per-model whereas apply_coef
        is global. Delta method:

        - eform:  b' = exp(b), se' = exp(b) * se
        - apply_coef + apply_coef_deriv: b' = f(b), se' = |f'(b)| * se
        - apply_coef alone:              b' = f(b), se' = se (unchanged,
          user takes responsibility — flagged in footer note)
        """
        if self.apply_coef is not None:
            try:
                b_new = float(self.apply_coef(b))
            except Exception as exc:
                b_new = b  # transform raised; leave unchanged — but say so
                warnings.warn(
                    f"apply_coef raised {type(exc).__name__} for b={b!r}; "
                    "this cell is reported UNtransformed. Check the "
                    "transform's domain.",
                    RuntimeWarning,
                    stacklevel=4,
                )
            if se is not None and self.apply_coef_deriv is not None:
                try:
                    deriv = float(self.apply_coef_deriv(b))
                    se_new: Optional[float] = abs(deriv) * float(se)
                    return b_new, se_new
                except Exception as exc:
                    warnings.warn(
                        f"apply_coef_deriv raised {type(exc).__name__} for "
                        f"b={b!r}; this cell's SE is reported without the "
                        "delta-method rescaling.",
                        RuntimeWarning,
                        stacklevel=4,
                    )
            return b_new, se
        if self._model_eform(flat_idx) and np.isfinite(b):
            b_new = float(np.exp(b))
            if se is not None and not pd.isna(se):
                return b_new, float(np.exp(b)) * float(se)
            return b_new, se
        return b, se

    def _build_cell_context(
        self,
        model: _ModelData,
        var: str,
        flat_idx: int,
    ) -> Dict[str, str]:
        """Return the variable-substitution dict for template rendering.

        Keys exposed (matching R ``modelsummary`` conventions):

        - ``estimate``     — coefficient, after eform / apply_coef
        - ``std_error``    — primary SE, delta-method-rescaled
        - ``t_value``      — t-statistic (always on the original scale)
        - ``p_value``      — p-value (always on the original scale)
        - ``conf_low`` / ``conf_high`` — CI bounds, exp-rescaled under eform
        - ``stars``        — significance marker (notation-aware)

        We deliberately use underscore names (``std_error``, ``t_value``)
        because Python's ``str.format`` syntax disallows dots in field
        names; aliases ``std.error`` / ``t.statistic`` / ``conf.low`` /
        ``conf.high`` are added so prose lifted from R templates "just
        works".
        """
        if var not in model.params.index:
            return {}
        b = float(model.params[var])
        se = model.std_errors.get(var, np.nan)
        t_val = float(model.tvalues.get(var, np.nan))
        p_val = float(model.pvalues.get(var, np.nan))
        ci_lo, ci_hi = _ci_bounds(model, var, self.alpha)

        b_new, se_new = self._apply_coef_transform(b, se, flat_idx)
        if self._model_eform(flat_idx):
            if not (ci_lo is None or pd.isna(ci_lo)):
                ci_lo = float(np.exp(ci_lo))
            if not (ci_hi is None or pd.isna(ci_hi)):
                ci_hi = float(np.exp(ci_hi))
        elif self.apply_coef is not None:
            try:
                ci_lo = float(self.apply_coef(ci_lo)) if not pd.isna(ci_lo) else ci_lo
                ci_hi = float(self.apply_coef(ci_hi)) if not pd.isna(ci_hi) else ci_hi
            except Exception as exc:
                from ..core._fallback import warn_fallback

                warn_fallback(
                    f"apply_coef on the confidence bounds of {var!r}",
                    exc,
                    "the interval stays on the original scale while the "
                    "coefficient is transformed",
                )

        marker = self._format_marker(p_val) if self.show_stars else ""
        pair_fmt = self._pair_fmt(var, flat_idx)
        se_fmt = self.se_fmt or pair_fmt
        # t and p are unitless; under adaptive precision they get their own
        # fixed format rather than inheriting the coefficient's scale.
        stat_fmt = "%.3f" if self.fmt == AUTO else pair_fmt
        ctx = {
            "estimate": _fmt_val(b_new, pair_fmt),
            "std_error": _fmt_val(se_new if se_new is not None else np.nan, se_fmt),
            "t_value": _fmt_val(t_val, stat_fmt),
            "p_value": _fmt_val(p_val, stat_fmt),
            "conf_low": _fmt_val(ci_lo, pair_fmt),
            "conf_high": _fmt_val(ci_hi, pair_fmt),
            "stars": marker,
        }
        return ctx

    def _coef_cell(self, model: _ModelData, var: str, flat_idx: int = 0) -> str:
        if var not in model.params.index:
            return ""
        if self.estimate_template is not None or self.statistic_template is not None:
            ctx = self._build_cell_context(model, var, flat_idx)
            template = self.estimate_template or "{estimate}{stars}"
            return template.format_map(ctx)
        # Legacy path
        b = float(model.params[var])
        b_new, _ = self._apply_coef_transform(b, None, flat_idx)
        txt = _fmt_val(b_new, self._pair_fmt(var, flat_idx))
        if self.show_stars and var in model.pvalues.index:
            txt += self._format_marker(model.pvalues[var])
        return txt

    def _se_cell(
        self,
        model: _ModelData,
        var: str,
        flat_idx: int = 0,
        fmt_override: Optional[str] = None,
    ) -> str:
        """Render the bracketed statistic cell.

        ``fmt_override`` exists for the siunitx LaTeX path, which needs one
        fixed precision for the whole table and cannot take the row-adaptive
        format.
        """
        if var not in model.params.index or not self._shows_statistic:
            return ""
        if self.statistic_template is not None:
            ctx = self._build_cell_context(model, var, flat_idx)
            return self.statistic_template.format_map(ctx)
        eform = self._model_eform(flat_idx)
        apply_coef = self.apply_coef
        if self.se_type == "ci":
            lo_v, hi_v = _ci_bounds(model, var, self.alpha)
            if eform:
                if not (lo_v is None or pd.isna(lo_v)):
                    lo_v = float(np.exp(lo_v))
                if not (hi_v is None or pd.isna(hi_v)):
                    hi_v = float(np.exp(hi_v))
            elif apply_coef is not None:
                try:
                    if not (lo_v is None or pd.isna(lo_v)):
                        lo_v = float(apply_coef(lo_v))
                    if not (hi_v is None or pd.isna(hi_v)):
                        hi_v = float(apply_coef(hi_v))
                except Exception as exc:
                    from ..core._fallback import warn_fallback

                    warn_fallback(
                        f"apply_coef on the confidence bounds of {var!r}",
                        exc,
                        "the interval stays on the original scale while the "
                        "coefficient is transformed",
                    )
            cell_fmt = fmt_override or self._se_cell_fmt(var, flat_idx)
            lo = fmt_bound(lo_v, cell_fmt)
            hi = fmt_bound(hi_v, cell_fmt)
            return f"[{lo}, {hi}]"
        cell_fmt = fmt_override or self._se_cell_fmt(var, flat_idx)
        if self.se_type == "t":
            return f"({_fmt_val(model.tvalues.get(var, np.nan), cell_fmt)})"
        if self.se_type == "p":
            return f"({_fmt_val(model.pvalues.get(var, np.nan), cell_fmt)})"
        # default: standard error (delta method under eform / apply_coef_deriv)
        b = float(model.params[var])
        se_v = model.std_errors.get(var, np.nan)
        _, se_new = self._apply_coef_transform(b, se_v, flat_idx)
        se_txt = _fmt_val(se_new if se_new is not None else se_v, cell_fmt)
        # A coefficient-only fit (coef_only=True) has no standard error:
        # leave the cell empty instead of printing "()".
        return f"({se_txt})" if se_txt else ""

    def _exp_columns(self) -> List[bool]:
        """Columns shown as ``exp(b)``: exponentiated here, or by the fit
        (``rrr=True``, ``irr=True``)."""
        return [
            f or m.ratio is not None
            for f, m in zip(self.eform_flags, self._all_models_flat())
        ]

    def _has_any_eform(self) -> bool:
        return any(self._exp_columns())

    def _has_apply_coef_no_deriv(self) -> bool:
        """True when apply_coef is set without a matching derivative.

        Surface a footer note in this regime so reviewers know the SE
        column is **not** rescaled by the transform — only the point
        estimate is.
        """
        return self.apply_coef is not None and self.apply_coef_deriv is None

    def _esc_latex(self, s: str) -> str:
        """Escape ``s`` for LaTeX iff ``self.escape`` is True."""
        return _latex_escape(s) if self.escape else (s or "")

    def _esc_html(self, s: str) -> str:
        """Escape ``s`` for HTML iff ``self.escape`` is True."""
        return _html_escape(s) if self.escape else (s or "")

    def _star_note_text(self) -> str:
        """Render the notation-family footer line.

        Reuses :func:`star_note_for` for the legacy ``"stars"`` family so
        journal-template footnotes stay byte-aligned. For non-star
        notations we build our own line listing each ``symbol`` against
        its threshold.
        """
        low, mid, high = self._notation_symbols
        if (low, mid, high) == ("*", "**", "***"):
            return star_note_for(self.star_levels)
        sorted_levels = sorted(self.star_levels, reverse=True)
        ladder = [low, mid, high]
        parts: List[str] = []
        # Iterate in strict-first order to match _format_marker ordering
        for i, lev in enumerate(sorted_levels):
            sym = ladder[i] if i < len(ladder) else ladder[-1]
            parts.append(f"{sym} p<{lev:g}")
        return ", ".join(reversed(parts))

    def _se_label(self) -> str:
        if self._se_label_override is not None and self.se_type == "se":
            return self._se_label_override
        if self.se_type == "ci":
            level = (1.0 - self.alpha) * 100.0
            return f"{level:g}% CI"
        return {"t": "t-statistics", "p": "p-values"}.get(
            self.se_type, "Standard errors"
        )

    def _se_enclosure(self) -> str:
        """What the second line of each cell is printed in: confidence
        intervals go in square brackets, everything else in parentheses."""
        return "brackets" if self.se_type == "ci" else "parentheses"

    @property
    def _shows_statistic(self) -> bool:
        """Whether each coefficient gets a second (statistic) line.

        ``se_type="none"`` or ``statistic=""`` gives a coefficient-only
        table: no statistic rows and no "... in parentheses" footer.
        """
        return self.se_type != "none" and self.statistic_template != ""

    def _statistic_note_lines(self) -> List[str]:
        """The "Standard errors in parentheses" footer, if one applies."""
        if not self._shows_statistic:
            return []
        return [f"{self._se_label()} in {self._se_enclosure()}"]

    def _multi_se_cell(
        self,
        per_model: Dict[str, float],
        var: str,
        bracket_idx: int,
        model: Optional[_ModelData] = None,
        flat_idx: int = 0,
    ) -> str:
        """Render the bracket-wrapped extra-SE cell for one model column.

        When eform is active for the column, the extra SE (bootstrap /
        cluster / jackknife / etc.) is rescaled by ``exp(b)`` via the
        same delta-method approximation used for the primary SE — keeps
        the cells reading on a single scale.
        """
        if var not in per_model:
            return ""
        try:
            val = float(per_model[var])
        except (TypeError, ValueError):
            return ""
        if not np.isfinite(val):
            return ""
        if (
            self._model_eform(flat_idx)
            and model is not None
            and var in model.params.index
        ):
            b = float(model.params[var])
            if np.isfinite(b):
                val = float(np.exp(b)) * val
        lo, hi = _MULTI_SE_BRACKETS[bracket_idx % len(_MULTI_SE_BRACKETS)]
        # Extra SEs measure the same coefficient, so they share the row's
        # resolved precision - otherwise a bootstrap SE could print with a
        # different number of decimals than the analytic one directly above.
        return f"{lo}{_fmt_val(val, self._pair_fmt(var, flat_idx))}{hi}"

    def _stat_cell(self, model: _ModelData, key: str) -> str:
        val = model.stats.get(key)
        if val is None:
            return ""
        if key == "N":
            return _fmt_int(val)
        return _fmt_val(float(val), self.stats_fmt)

    def _star_note(self) -> str:
        # Delegate to ``_star_note_text``, which understands both the legacy
        # ``"stars"`` family (deferring to ``star_note_for`` so journal
        # presets stay byte-aligned) and the alternative notation tuples.
        return self._star_note_text()

    def _footer_note_lines(self) -> List[str]:
        """Canonical footer lines shared by Word/Excel bundle exports."""
        note_lines = self._statistic_note_lines()
        for ext_idx, (label, _) in enumerate(self.multi_se):
            lo, hi = _MULTI_SE_BRACKETS[ext_idx % len(_MULTI_SE_BRACKETS)]
            note_lines.append(f"{label} in {lo}…{hi}")
        if self._has_any_eform():
            note_lines.append(self._eform_note())
        if self.show_stars:
            note_lines.append(self._star_note())
        note_lines.extend(self.notes)
        return note_lines

    def _all_models_flat(self) -> List[_ModelData]:
        out: List[_ModelData] = []
        for p in self.panels:
            out.extend(p.models)
        return out

    # ═══════════════════════════════════════════════════════════════════════
    # TEXT
    # ═══════════════════════════════════════════════════════════════════════

    def _text_panel(
        self,
        models: List[_ModelData],
        var_list: List[str],
        col_w: int,
        label_w: int,
        panel_idx: int = 0,
    ) -> List[str]:
        lines: List[str] = []
        base_idx = sum(len(p.models) for p in self.panels[:panel_idx])
        for var in var_list:
            label = self.coef_labels.get(var, var)
            row = f"{label:<{label_w}}"
            for off, m in enumerate(models):
                row += f"{self._coef_cell(m, var, base_idx + off):>{col_w}}"
            lines.append(row)
            # SE row
            if self._shows_statistic:
                row2 = " " * label_w
                for off, m in enumerate(models):
                    row2 += f"{self._se_cell(m, var, base_idx + off):>{col_w}}"
                lines.append(row2)
            # Extra SE rows from multi_se. Each label maps to one entry per
            # model across the WHOLE table, so we slice into the panel using
            # cumulative model offsets.
            for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                row3 = " " * label_w
                for off, m in enumerate(models):
                    per_model = per_model_list[base_idx + off]
                    cell = self._multi_se_cell(
                        per_model, var, ext_idx, m, base_idx + off
                    )
                    row3 += f"{cell:>{col_w}}"
                lines.append(row3)
            if self._shows_statistic or self.multi_se:
                lines.append("")  # blank between vars
        return lines

    def _ascii_mode(self) -> bool:
        """Whether the plain-text render must stay inside ASCII."""
        return _resolved_rule_mode(self.rules) == "ascii"

    @staticmethod
    def _text_col_width(cells: Iterable[Any]) -> int:
        """Right-aligned column width: 14, widened so every cell keeps a
        two-space gutter. A fixed 14 let a long label or estimate run into
        its neighbour (``"+ Age, Educ+ Full controls"``)."""
        longest = max((len(str(c)) for c in cells), default=0)
        return max(14, longest + 2)

    def to_text(self) -> str:
        if self.transpose:
            return self._to_text_transposed()
        all_models = self._all_models_flat()
        width_cells: List[Any] = list(self.model_labels) + list(
            self.dep_var_labels or []
        )
        base = 0
        for p in self.panels:
            for var in self._resolve_vars(p.models):
                for off, m in enumerate(p.models):
                    width_cells.append(self._coef_cell(m, var, base + off))
                    width_cells.append(self._se_cell(m, var, base + off))
                    for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                        width_cells.append(
                            self._multi_se_cell(
                                per_model_list[base + off], var, ext_idx, m, base + off
                            )
                        )
            base += len(p.models)
        for vals in self.add_rows.values():
            width_cells.extend(vals)
        for _, vals in self.tests_rows:
            width_cells.extend(vals)
        for key in self._stat_keys:
            width_cells.extend(self._stat_cell(m, key) for m in all_models)
        col_w = self._text_col_width(width_cells)
        all_vars_set: set = set()
        for p in self.panels:
            all_vars_set.update(v for m in p.models for v in m.params.index)
        label_names = [self.coef_labels.get(v, v) for v in all_vars_set]
        stat_names = [_STAT_DISPLAY.get(k, k) for k in self._stat_keys]
        add_row_names = list(self.add_rows.keys())
        max_label = max(
            (len(n) for n in label_names + stat_names + add_row_names),
            default=10,
        )
        label_w = max(max_label + 2, 18)
        total_w = label_w + col_w * len(all_models) + 2

        _chars = _rule_chars(self.rules)
        thick = _chars["thick"] * total_w
        thin = _chars["thin"] * total_w
        lines: List[str] = []

        if self.title:
            lines.append(f"  {self.title}")
            lines.append("")

        lines.append(thick)

        # Column spanners: a header row above the model-label row, with
        # each label centered over its block of columns.
        if self.column_spanners:
            span_row = " " * label_w
            for lbl, span in self.column_spanners:
                block_w = col_w * span
                span_row += f"{lbl:^{block_w}}"
            lines.append(span_row)
            # Thin underline beneath each spanner block (cmidrule analog)
            rule_row = " " * label_w
            for _, span in self.column_spanners:
                block_w = col_w * span
                rule_row += " " + _chars["thin"] * (block_w - 2) + " "
            lines.append(rule_row)

        # Header: model labels
        hdr = " " * label_w
        for lbl in self.model_labels:
            hdr += f"{lbl:>{col_w}}"
        lines.append(hdr)

        # Dep-var row
        if self.dep_var_labels:
            dvr = " " * label_w
            for dv in self.dep_var_labels:
                dvr += f"{dv:>{col_w}}"
            lines.append(dvr)

        lines.append(thick)

        # Panels
        multi = len(self.panels) > 1
        for pi, panel in enumerate(self.panels):
            if multi and self.panel_labels and pi < len(self.panel_labels):
                lines.append(f"  {self.panel_labels[pi]}")
                lines.append(thin)

            var_list = self._resolve_vars(panel.models)
            lines.extend(
                self._text_panel(panel.models, var_list, col_w, label_w, panel_idx=pi)
            )

            if multi and pi < len(self.panels) - 1:
                lines.append(thin)

        lines.append(thick)

        # Add rows (Controls, FE, etc.)
        for row_label, row_vals in self.add_rows.items():
            row = f"{row_label:<{label_w}}"
            for i, m in enumerate(all_models):
                val = row_vals[i] if i < len(row_vals) else ""
                row += f"{val:>{col_w}}"
            lines.append(row)

        if self.add_rows:
            lines.append(thick)

        # Stats
        for key in self._stat_keys:
            disp = _STAT_DISPLAY.get(key, key)
            row = f"{disp:<{label_w}}"
            for m in all_models:
                row += f"{self._stat_cell(m, key):>{col_w}}"
            lines.append(row)

        # Hypothesis-test rows (Wald F, Hansen-J, etc.). They sit below
        # the stats block and above the bottom rule so they read as part
        # of the diagnostic strip — closer to AER convention than mixing
        # them with the structural ``add_rows``.
        if self.tests_rows:
            for row_label, row_vals in self.tests_rows:
                row = f"{row_label:<{label_w}}"
                for i, m in enumerate(all_models):
                    val = row_vals[i] if i < len(row_vals) else ""
                    row += f"{val:>{col_w}}"
                lines.append(row)

        lines.append(thick)

        # Notes
        lines.extend(self._statistic_note_lines())
        for ext_idx, (label, _) in enumerate(self.multi_se):
            lo, hi = _MULTI_SE_BRACKETS[ext_idx % len(_MULTI_SE_BRACKETS)]
            lines.append(f"{label} in {lo}…{hi}")
        if self._has_any_eform():
            lines.append(self._eform_note())
        if self.show_stars:
            lines.append(self._star_note())
        for note in self.notes:
            lines.append(note)

        text = "\n".join(lines)
        return _fold_to_ascii(text) if self._ascii_mode() else text

    def summary(self) -> str:
        """Return the configured human-readable regression table render.

        ``RegtableResult`` already exposed explicit renderers such as
        :meth:`to_text`, :meth:`to_latex`, and :meth:`to_markdown`. Providing a
        standard ``summary()`` surface makes the object behave like the rest of
        StatsPAI's result containers without changing any rendering semantics.
        """
        return self._render(self._output)

    # ═══════════════════════════════════════════════════════════════════════
    # Transposed renderers (single-panel pivot — rows ↔ models)
    # ═══════════════════════════════════════════════════════════════════════

    def _transposed_var_list(self) -> List[str]:
        """All variable names that the (single) panel renders, in order."""
        panel = self.panels[0]
        return self._resolve_vars(panel.models)

    def _to_text_transposed(self) -> str:
        panel = self.panels[0]
        models = panel.models
        var_list = self._transposed_var_list()
        # Each variable contributes one cell per model; we render the
        # estimate (with stars) and SE on a single row to keep the
        # transposed form compact, then a SE row for every model row.
        var_labels = [self.coef_labels.get(v, v) for v in var_list]
        width_cells: List[Any] = list(var_labels) + [
            _STAT_DISPLAY.get(k, k) for k in self._stat_keys
        ]
        for mi, m in enumerate(models):
            for var in var_list:
                width_cells.append(self._coef_cell(m, var, mi))
                width_cells.append(self._se_cell(m, var, mi))
            width_cells.extend(self._stat_cell(m, k) for k in self._stat_keys)
        col_w = self._text_col_width(width_cells)
        # Width of leftmost column (model labels)
        label_w = max(
            (len(label) for label in self.model_labels),
            default=4,
        )
        label_w = max(label_w + 2, 8)

        total_w = label_w + col_w * len(var_list) + 4
        _chars = _rule_chars(self.rules)
        thick = _chars["thick"] * total_w
        lines: List[str] = []
        if self.title:
            lines.append(f"  {self.title}")
            lines.append("")
        lines.append(thick)
        # Header: blank + variable labels
        hdr = " " * label_w
        for vl in var_labels:
            hdr += f"{vl:>{col_w}}"
        lines.append(hdr)
        lines.append(thick)
        # Body: one (estimate, SE) pair of rows per model
        for mi, m in enumerate(models):
            row_e = f"{self.model_labels[mi]:<{label_w}}"
            for var in var_list:
                row_e += f"{self._coef_cell(m, var, mi):>{col_w}}"
            lines.append(row_e)
            if self._shows_statistic:
                row_s = " " * label_w
                for var in var_list:
                    row_s += f"{self._se_cell(m, var, mi):>{col_w}}"
                lines.append(row_s)
        lines.append(thick)
        # Stats: one row per stat — N, R², Adj. R², F (each cell is the
        # value for that model under the corresponding column? No — in
        # transposed form, stats need to live somewhere new. Convention
        # we adopt: append a *trailing* per-model column for each stat
        # would over-stuff the header; instead emit a final block where
        # each stat name is a *new column* on the right, holding the
        # per-model value.
        if self._stat_keys:
            # Re-render header with stats appended for visibility
            stat_disp = [_STAT_DISPLAY.get(k, k) for k in self._stat_keys]
            # Simpler: rebuild header + body with stat columns
            # ────────────────────────────────────────────────────────
            # Reset lines and rebuild fresh
            lines = []
            if self.title:
                lines.append(f"  {self.title}")
                lines.append("")
            total_w_full = label_w + col_w * (len(var_list) + len(self._stat_keys))
            thick = _chars["thick"] * total_w_full
            lines.append(thick)
            # Combined header
            hdr = " " * label_w
            for vl in var_labels:
                hdr += f"{vl:>{col_w}}"
            for sd in stat_disp:
                hdr += f"{sd:>{col_w}}"
            lines.append(hdr)
            lines.append(thick)
            # Body
            for mi, m in enumerate(models):
                row_e = f"{self.model_labels[mi]:<{label_w}}"
                for var in var_list:
                    row_e += f"{self._coef_cell(m, var, mi):>{col_w}}"
                for k in self._stat_keys:
                    row_e += f"{self._stat_cell(m, k):>{col_w}}"
                lines.append(row_e)
                if self._shows_statistic:
                    row_s = " " * label_w
                    for var in var_list:
                        row_s += f"{self._se_cell(m, var, mi):>{col_w}}"
                    for _ in self._stat_keys:
                        row_s += f"{'':>{col_w}}"
                    lines.append(row_s)
            lines.append(thick)
        # Notes
        lines.extend(self._statistic_note_lines())
        if self._has_any_eform():
            lines.append(self._eform_note())
        if self.show_stars:
            lines.append(self._star_note())
        for note in self.notes:
            lines.append(note)
        text = "\n".join(lines)
        return _fold_to_ascii(text) if self._ascii_mode() else text

    def _to_html_transposed(self) -> str:
        panel = self.panels[0]
        models = panel.models
        var_list = self._transposed_var_list()
        var_labels = [self.coef_labels.get(v, v) for v in var_list]
        stat_disp = [_STAT_DISPLAY.get(k, k) for k in self._stat_keys]
        ncols = 1 + len(var_list) + len(self._stat_keys)
        lines: List[str] = []
        lines.append(
            '<table class="regtable regtable-transposed" '
            'style="border-collapse:collapse; '
            "font-family:'Times New Roman', serif; font-size:13px;\">"
        )
        if self.title:
            lines.append(
                f'<caption style="font-weight:bold; font-size:14px; '
                f'caption-side:top;">{self._esc_html(self.title)}</caption>'
            )
        lines.append("<thead>")
        lines.append("<tr>")
        lines.append(
            '<th style="border-top:3px solid black; border-bottom:1px solid black; '
            'padding:4px 8px;"></th>'
        )
        for vl in var_labels:
            lines.append(
                f'<th style="border-top:3px solid black; '
                f"border-bottom:1px solid black; "
                f'padding:4px 12px;">{self._esc_html(vl)}</th>'
            )
        for sd in stat_disp:
            lines.append(
                f'<th style="border-top:3px solid black; '
                f"border-bottom:1px solid black; "
                f'padding:4px 12px; font-style:italic;">{self._esc_html(sd)}</th>'
            )
        lines.append("</tr>")
        lines.append("</thead>")
        lines.append("<tbody>")
        for mi, m in enumerate(models):
            # Estimate row
            lines.append("<tr>")
            lines.append(
                f'<td style="text-align:left; padding:1px 8px;">'
                f"{self._esc_html(self.model_labels[mi])}</td>"
            )
            for var in var_list:
                lines.append(
                    f'<td style="text-align:center; padding:1px 12px;">'
                    f"{_html_escape(self._coef_cell(m, var, mi))}</td>"
                )
            for k in self._stat_keys:
                lines.append(
                    f'<td style="text-align:center; padding:1px 12px;">'
                    f"{self._stat_cell(m, k)}</td>"
                )
            lines.append("</tr>")
            # SE row
            if self._shows_statistic:
                lines.append("<tr>")
                lines.append("<td></td>")
                for var in var_list:
                    lines.append(
                        f'<td style="text-align:center; padding:0 12px; '
                        f'color:#555; font-size:12px;">'
                        f"{_html_escape(self._se_cell(m, var, mi))}</td>"
                    )
                for _ in self._stat_keys:
                    lines.append("<td></td>")
                lines.append("</tr>")
        # Bottom rule
        lines.append(
            f'<tr><td colspan="{ncols}" '
            f'style="border-top:3px solid black; padding:0;"></td></tr>'
        )
        lines.append("</tbody>")
        # Notes
        lines.append("<tfoot>")
        for note in self._statistic_note_lines():
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:4px 8px 0 8px;">{_html_escape(note)}</td></tr>'
            )
        if self.show_stars:
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:0 8px;">{_html_escape(self._star_note())}</td></tr>'
            )
        lines.append("</tfoot>")
        lines.append("</table>")
        return "\n".join(lines)

    def _eform_note(self) -> str:
        """Footer note explaining the eform transformation."""
        shown = self._exp_columns()
        if all(shown):
            return (
                "Coefficients reported as exp(b); standard errors via "
                "delta method (exp(b)·SE). Stars from p-values of the "
                "untransformed estimates."
            )
        cols = [i + 1 for i, f in enumerate(shown) if f]
        col_str = ", ".join(f"({c})" for c in cols)
        return (
            f"Columns {col_str} report exp(b) (delta-method SE); "
            f"other columns report b. Stars from p-values of the "
            f"untransformed estimates."
        )

    # ═══════════════════════════════════════════════════════════════════════
    # HTML (also _repr_html_)
    # ═══════════════════════════════════════════════════════════════════════

    def to_html(self) -> str:
        if self.transpose:
            return self._to_html_transposed()
        all_models = self._all_models_flat()
        ncols = len(all_models) + 1
        lines: List[str] = []
        lines.append(
            '<table class="regtable" style="border-collapse:collapse; '
            "font-family:'Times New Roman', serif; font-size:13px; min-width:500px;\">"
        )

        if self.title:
            lines.append(
                f'<caption style="font-weight:bold; font-size:14px; '
                f'margin-bottom:8px; caption-side:top;">'
                f"{self._esc_html(self.title)}</caption>"
            )

        # Header
        lines.append("<thead>")

        # Column spanners (above the model-label row) when set
        if self.column_spanners:
            lines.append("<tr>")
            lines.append(
                '<th style="text-align:left; border-top:3px solid black; '
                'padding:4px 8px;"></th>'
            )
            for lbl, span in self.column_spanners:
                lines.append(
                    f'<th colspan="{span}" style="text-align:center; '
                    f"border-top:3px solid black; border-bottom:1px solid #999; "
                    f'padding:4px 12px;">{self._esc_html(lbl)}</th>'
                )
            lines.append("</tr>")

        lines.append("<tr>")
        # When spanners present, the top rule already lives on the spanner row
        top_rule = "" if self.column_spanners else "border-top:3px solid black; "
        lines.append(
            f'<th style="text-align:left; {top_rule}'
            'border-bottom:1px solid black; padding:4px 8px;"></th>'
        )
        for lbl in self.model_labels:
            lines.append(
                f'<th style="text-align:center; {top_rule}'
                f'border-bottom:1px solid black; padding:4px 12px;">'
                f"{self._esc_html(lbl)}</th>"
            )
        lines.append("</tr>")

        # Dep-var row
        if self.dep_var_labels:
            lines.append("<tr>")
            lines.append('<th style="text-align:left; padding:2px 8px;"></th>')
            for dv in self.dep_var_labels:
                lines.append(
                    f'<th style="text-align:center; padding:2px 12px; '
                    f'font-style:italic; font-weight:normal;">'
                    f"{self._esc_html(dv)}</th>"
                )
            lines.append("</tr>")

        lines.append("</thead>")
        lines.append("<tbody>")

        # Panels
        multi = len(self.panels) > 1
        for pi, panel in enumerate(self.panels):
            if multi and self.panel_labels and pi < len(self.panel_labels):
                lines.append(
                    f'<tr><td colspan="{ncols}" style="text-align:left; '
                    f"font-weight:bold; padding:6px 8px 2px 8px; "
                    f'border-top:1px solid #999;">'
                    f"{self._esc_html(self.panel_labels[pi])}</td></tr>"
                )

            var_list = self._resolve_vars(panel.models)
            for var in var_list:
                label = self._esc_html(self.coef_labels.get(var, var))
                lines.append("<tr>")
                lines.append(
                    f'<td style="text-align:left; padding:1px 8px;">{label}</td>'
                )
                # Empty cells for models NOT in this panel
                flat_idx = 0
                for gi, p2 in enumerate(self.panels):
                    for m in p2.models:
                        if gi == pi:
                            coef_cell = _html_escape(self._coef_cell(m, var, flat_idx))
                            lines.append(
                                f'<td style="text-align:center; padding:1px 12px;">'
                                f"{coef_cell}</td>"
                            )
                        else:
                            lines.append(
                                '<td style="text-align:center; padding:1px 12px;"></td>'
                            )
                        flat_idx += 1
                lines.append("</tr>")
                # SE row
                if self._shows_statistic:
                    lines.append("<tr>")
                    lines.append("<td></td>")
                    flat_idx = 0
                    for gi, p2 in enumerate(self.panels):
                        for m in p2.models:
                            if gi == pi:
                                se_html = _html_escape(self._se_cell(m, var, flat_idx))
                                lines.append(
                                    f'<td style="text-align:center; padding:0 12px; '
                                    f'color:#555; font-size:12px;">'
                                    f"{se_html}</td>"
                                )
                            else:
                                lines.append(
                                    '<td style="text-align:center; '
                                    'padding:0 12px;"></td>'
                                )
                            flat_idx += 1
                    lines.append("</tr>")
                # Extra SE rows from multi_se
                base_idx = sum(len(p.models) for p in self.panels[:pi])
                for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                    lines.append("<tr>")
                    lines.append("<td></td>")
                    for gi, p2 in enumerate(self.panels):
                        for off, m in enumerate(p2.models):
                            if gi == pi:
                                per_model = per_model_list[base_idx + off]
                                cell = self._multi_se_cell(
                                    per_model, var, ext_idx, m, base_idx + off
                                )
                                lines.append(
                                    f'<td style="text-align:center; padding:0 12px; '
                                    f'color:#777; font-size:12px;">'
                                    f"{_html_escape(cell)}</td>"
                                )
                            else:
                                lines.append(
                                    '<td style="text-align:center; '
                                    'padding:0 12px;"></td>'
                                )
                    lines.append("</tr>")

        # Separator
        lines.append(
            f'<tr><td colspan="{ncols}" '
            f'style="border-top:1px solid black; padding:0;"></td></tr>'
        )

        # Add rows
        for row_label, row_vals in self.add_rows.items():
            lines.append("<tr>")
            lines.append(
                f'<td style="text-align:left; padding:1px 8px;">'
                f"{self._esc_html(row_label)}</td>"
            )
            for i in range(len(all_models)):
                val = row_vals[i] if i < len(row_vals) else ""
                lines.append(
                    f'<td style="text-align:center; padding:1px 12px;">'
                    f"{self._esc_html(val)}</td>"
                )
            lines.append("</tr>")

        if self.add_rows:
            lines.append(
                f'<tr><td colspan="{ncols}" '
                f'style="border-top:1px solid #aaa; padding:0;"></td></tr>'
            )

        # Stats
        for key in self._stat_keys:
            disp = _html_escape(_STAT_DISPLAY.get(key, key))
            lines.append("<tr>")
            lines.append(f'<td style="text-align:left; padding:1px 8px;">{disp}</td>')
            for m in all_models:
                lines.append(
                    f'<td style="text-align:center; padding:1px 12px;">'
                    f"{self._stat_cell(m, key)}</td>"
                )
            lines.append("</tr>")

        # Hypothesis-test rows
        for row_label, row_vals in self.tests_rows:
            lines.append("<tr>")
            lines.append(
                f'<td style="text-align:left; padding:1px 8px;">'
                f"{self._esc_html(row_label)}</td>"
            )
            for i in range(len(all_models)):
                val = row_vals[i] if i < len(row_vals) else ""
                lines.append(
                    f'<td style="text-align:center; padding:1px 12px;">'
                    f"{self._esc_html(val)}</td>"
                )
            lines.append("</tr>")

        # Bottom border
        lines.append(
            f'<tr><td colspan="{ncols}" '
            f'style="border-top:3px solid black; padding:0;"></td></tr>'
        )

        lines.append("</tbody>")

        # Notes
        lines.append("<tfoot>")
        for note_text in self._statistic_note_lines():
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:4px 8px 0 8px;">{_html_escape(note_text)}</td></tr>'
            )
        for ext_idx, (label, _) in enumerate(self.multi_se):
            lo, hi = _MULTI_SE_BRACKETS[ext_idx % len(_MULTI_SE_BRACKETS)]
            multi_note = f"{label} in {lo}…{hi}"
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:0 8px;">{_html_escape(multi_note)}</td></tr>'
            )
        if self._has_any_eform():
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:0 8px;">{_html_escape(self._eform_note())}</td></tr>'
            )
        if self.show_stars:
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:0 8px;">{_html_escape(self._star_note())}</td></tr>'
            )
        for note in self.notes:
            lines.append(
                f'<tr><td colspan="{ncols}" style="text-align:left; font-size:11px; '
                f'padding:0 8px;">{_html_escape(note)}</td></tr>'
            )
        lines.append("</tfoot>")
        lines.append("</table>")
        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # LaTeX
    # ═══════════════════════════════════════════════════════════════════════

    def to_latex(
        self,
        *,
        siunitx: bool = False,
        threeparttable: bool = False,
        siunitx_preamble: bool = False,
        booktabs: bool = False,
    ) -> str:
        """Render the table as a LaTeX ``table`` float.

        Parameters
        ----------
        siunitx : bool, default False
            Decimal-align the numeric columns with ``siunitx`` ``S`` columns
            (journal style): coefficients align on the decimal point and
            significance stars ride along as ``\\textsuperscript``. Requires
            ``\\usepackage{siunitx}`` (v3). Not supported together with
            ``multi_se`` / ``eform`` / ``apply_coef`` / cell templates /
            ``column_spanners`` (raises ``NotImplementedError``).
        threeparttable : bool, default False
            Wrap the table in ``threeparttable`` and move the footnotes into a
            ``tablenotes`` block (requires ``\\usepackage{threeparttable}``).
        siunitx_preamble : bool, default False
            Prepend a comment line listing the required ``\\usepackage`` lines.
        booktabs : bool, default False
            Draw ``\\toprule`` / ``\\midrule`` / ``\\bottomrule`` instead of
            ``\\hline`` (requires ``\\usepackage{booktabs}``). The default
            keeps the plain rules, which compile without extra packages.
        """
        all_models = self._all_models_flat()
        n_cols = len(all_models) + 1

        if siunitx:
            reason = None
            if self.multi_se:
                reason = "multi_se (stacked SE rows)"
            elif any(self.eform_flags):
                reason = "eform (exp-transformed coefficients)"
            elif self.apply_coef is not None:
                reason = "apply_coef (custom coefficient transform)"
            elif (
                self.estimate_template is not None
                or self.statistic_template is not None
            ):
                reason = "estimate/statistic cell templates"
            elif self.column_spanners:
                reason = "column_spanners"
            if reason is not None:
                raise NotImplementedError(
                    f"to_latex(siunitx=True) does not support {reason}. "
                    "Render with the default LaTeX path (siunitx=False), or "
                    "drop the unsupported option."
                )
            import re as _re

            # siunitx aligns on a *fixed* decimal count and parses raw digit
            # strings, so per-row adaptive precision and thousands separators
            # cannot survive here. Collapse ``fmt="auto"`` to the finest
            # precision any row asked for and render plainly.
            if self.fmt == AUTO:
                _dec = self._table_wide_auto_decimals()
                _si_fmt = f"%.{_dec}f"
            else:
                _m = _re.search(r"\.(\d+)f", self.fmt or "")
                _dec = int(_m.group(1)) if _m else 3
                _si_fmt = self.fmt
            _max_int = 1
            for _p in self.panels:
                for _mod in _p.models:
                    for _v in _mod.params.index:
                        try:
                            _b = abs(float(_mod.params[_v]))
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(_b) and _b >= 1:
                            _max_int = max(_max_int, len(str(int(_b))))
            _scol = (
                "S[table-format=-%d.%d,"
                "table-space-text-post={\\textsuperscript{***}}]" % (_max_int, _dec)
            )
            col_spec = "l" + (" " + _scol) * len(all_models)
        else:
            col_spec = "l" + "c" * len(all_models)

        def _si_coef(m: _ModelData, var: str) -> str:
            """siunitx coefficient cell: ``2.067\\textsuperscript{***}``."""
            if var not in m.params.index:
                return "{}"
            b = float(m.params[var])
            if not np.isfinite(b):
                return "{}"
            num = _fmt_val(b, _si_fmt)
            stars = ""
            if self.show_stars and var in m.pvalues.index:
                stars = self._format_marker(m.pvalues[var])
            return f"{num}\\textsuperscript{{{stars}}}" if stars else num

        lines: List[str] = []
        if siunitx and siunitx_preamble:
            pkgs = "\\usepackage{siunitx} \\usepackage{booktabs}"
            if threeparttable:
                pkgs += " \\usepackage{threeparttable}"
            lines.append(f"% Preamble: {pkgs}")
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        if self.title:
            lines.append(f"\\caption{{{self._esc_latex(self.title)}}}")
        if threeparttable:
            lines.append("\\begin{threeparttable}")
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\hline\\hline")

        # Column spanners (above the model-label row) when set. siunitx is
        # rejected above when spanners are present, so this is default-path.
        # The underline under each block is \cmidrule only in booktabs
        # mode; the default draws \cline, which needs no extra package.
        if self.column_spanners:
            cells_sp: List[str] = [""]
            span_rules: List[str] = []
            rule_cmd = "\\cmidrule(lr)" if booktabs else "\\cline"
            cur_col = 2  # LaTeX column 1 is the row-label, models start at 2
            for lbl, span in self.column_spanners:
                cells_sp.append(
                    f"\\multicolumn{{{span}}}{{c}}{{{self._esc_latex(lbl)}}}"
                )
                span_rules.append(f"{rule_cmd}{{{cur_col}-{cur_col + span - 1}}}")
                cur_col += span
            lines.append(" & ".join(cells_sp) + " \\\\")
            lines.append("".join(span_rules))

        # Header — siunitx S columns need text headers wrapped in
        # \multicolumn{1}{c}{...} so they are not parsed as numbers.
        if siunitx:
            hdr_cells = [
                f"\\multicolumn{{1}}{{c}}{{{self._esc_latex(n)}}}"
                for n in self.model_labels
            ]
        else:
            hdr_cells = [self._esc_latex(n) for n in self.model_labels]
        lines.append(" & ".join([""] + hdr_cells) + " \\\\")

        # Dep-var
        if self.dep_var_labels:
            if siunitx:
                dv_cells = [
                    f"\\multicolumn{{1}}{{c}}" f"{{\\textit{{{self._esc_latex(dv)}}}}}"
                    for dv in self.dep_var_labels
                ]
            else:
                dv_cells = [
                    f"\\textit{{{self._esc_latex(dv)}}}" for dv in self.dep_var_labels
                ]
            lines.append(" & ".join([""] + dv_cells) + " \\\\")

        lines.append("\\hline")

        # Panels
        multi = len(self.panels) > 1
        for pi, panel in enumerate(self.panels):
            if multi and self.panel_labels and pi < len(self.panel_labels):
                lines.append(
                    f"\\multicolumn{{{n_cols}}}{{l}}"
                    f"{{\\textbf{{{self._esc_latex(self.panel_labels[pi])}}}}}"
                    " \\\\"
                )
                lines.append("\\hline")

            var_list = self._resolve_vars(panel.models)
            for var in var_list:
                label = self._esc_latex(self.coef_labels.get(var, var))
                cells: List[str] = []
                flat_idx = 0
                for gi, p2 in enumerate(self.panels):
                    for m in p2.models:
                        if gi == pi:
                            if siunitx:
                                cells.append(_si_coef(m, var))
                            else:
                                cells.append(
                                    _latex_escape(self._coef_cell(m, var, flat_idx))
                                )
                        else:
                            cells.append("{}" if siunitx else "")
                        flat_idx += 1
                lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
                # SE row — siunitx wraps the parenthesised SE in braces so the
                # S column treats it as centred text, not an uncertainty.
                if self._shows_statistic:
                    cells2: List[str] = []
                    flat_idx = 0
                    for gi, p2 in enumerate(self.panels):
                        for m in p2.models:
                            if gi == pi:
                                se_txt = _latex_escape(
                                    self._se_cell(
                                        m,
                                        var,
                                        flat_idx,
                                        fmt_override=_si_fmt if siunitx else None,
                                    )
                                )
                                cells2.append("{%s}" % se_txt if siunitx else se_txt)
                            else:
                                cells2.append("{}" if siunitx else "")
                            flat_idx += 1
                    lines.append(" & " + " & ".join(cells2) + " \\\\")
                # Extra SE rows (multi_se) — rejected under siunitx above.
                base_idx = sum(len(p.models) for p in self.panels[:pi])
                for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                    cells_ext: List[str] = []
                    for gi, p2 in enumerate(self.panels):
                        for off, m in enumerate(p2.models):
                            if gi == pi:
                                per_model = per_model_list[base_idx + off]
                                cells_ext.append(
                                    _latex_escape(
                                        self._multi_se_cell(
                                            per_model, var, ext_idx, m, base_idx + off
                                        )
                                    )
                                )
                            else:
                                cells_ext.append("")
                    lines.append(" & " + " & ".join(cells_ext) + " \\\\")

            if multi and pi < len(self.panels) - 1:
                lines.append("\\hline")

        lines.append("\\hline")

        # Add rows
        for row_label, row_vals in self.add_rows.items():
            cells_ar: List[str] = []
            for i in range(len(all_models)):
                val = row_vals[i] if i < len(row_vals) else ""
                esc = self._esc_latex(val)
                cells_ar.append("\\multicolumn{1}{c}{%s}" % esc if siunitx else esc)
            lines.append(
                f"{self._esc_latex(row_label)} & " + " & ".join(cells_ar) + " \\\\"
            )

        if self.add_rows:
            lines.append("\\hline")

        # Stats
        for key in self._stat_keys:
            disp = _STAT_DISPLAY.get(key, key)
            if key == "R-squared":
                disp = "R$^2$"
            elif key == "Adj. R-squared":
                disp = "Adj. R$^2$"
            elif key == "Pseudo R-squared":
                disp = "Pseudo R$^2$"
            else:
                disp = _latex_escape(disp)
            cells_s = [self._stat_cell(m, key) for m in all_models]
            if siunitx:
                cells_s = ["\\multicolumn{1}{c}{%s}" % c for c in cells_s]
            lines.append(f"{disp} & " + " & ".join(cells_s) + " \\\\")

        # Hypothesis-test rows
        for row_label, row_vals in self.tests_rows:
            cells_t: List[str] = []
            for i in range(len(all_models)):
                val = row_vals[i] if i < len(row_vals) else ""
                esc = self._esc_latex(val)
                cells_t.append("\\multicolumn{1}{c}{%s}" % esc if siunitx else esc)
            lines.append(
                f"{self._esc_latex(row_label)} & " + " & ".join(cells_t) + " \\\\"
            )

        lines.append("\\hline\\hline")

        # Notes — collected once, then emitted either as full-width
        # \multicolumn rows inside the tabular (default) or as a
        # threeparttable \begin{tablenotes} block after \end{tabular}.
        note_texts: List[str] = self._statistic_note_lines()
        for ext_idx, (label, _) in enumerate(self.multi_se):
            lo, hi = _MULTI_SE_BRACKETS[ext_idx % len(_MULTI_SE_BRACKETS)]
            note_texts.append(f"{label} in {lo}…{hi}")
        if self._has_any_eform():
            note_texts.append(self._eform_note())
        if self.show_stars:
            note_texts.append(self._star_note())
        note_texts.extend(self.notes)

        if threeparttable:
            lines.append("\\end{tabular}")
            lines.append("\\begin{tablenotes}[flushleft]")
            lines.append("\\footnotesize")
            for note in note_texts:
                lines.append(f"\\item {_latex_escape(note)}")
            lines.append("\\end{tablenotes}")
            lines.append("\\end{threeparttable}")
        else:
            for note in note_texts:
                lines.append(
                    f"\\multicolumn{{{n_cols}}}{{l}}"
                    f"{{\\footnotesize {_latex_escape(note)}}} \\\\"
                )
            lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        out = "\n".join(lines)
        if booktabs:
            from ._format import booktabs_rules

            out = booktabs_rules(out)
        return out

    # ═══════════════════════════════════════════════════════════════════════
    # Markdown
    # ═══════════════════════════════════════════════════════════════════════

    def to_markdown(self, *, quarto: bool = False) -> str:
        """Render the table as Markdown.

        Parameters
        ----------
        quarto : bool, default False
            When ``True``, append a Quarto cross-reference caption block
            of the form ``: <caption> {#tbl-<label>}`` so the table can be
            referenced via ``@tbl-<label>`` in the manuscript. Requires
            ``quarto_label`` to have been set on the result (typically via
            ``regtable(..., quarto_label="main")``). Equivalent to calling
            :meth:`to_quarto`.
        """
        if quarto:
            return self.to_quarto()
        all_models = self._all_models_flat()
        lines: List[str] = []
        if self.title:
            lines.append(f"**{self.title}**")
            lines.append("")

        # Column spanners — Markdown has no native colspan, so we render
        # each spanner block as repeated label cells (one per column it
        # covers) inside a bold formatting band. Pandoc / GFM renderers
        # show this as a centered visual group.
        if self.column_spanners:
            spanner_cells: List[str] = []
            for lbl, span in self.column_spanners:
                spanner_cells.extend([f"**{lbl}**"] * span)
            lines.append("| |" + "|".join(f" {c} " for c in spanner_cells) + "|")

        # Header
        hdr = "| |" + "|".join(f" {n} " for n in self.model_labels) + "|"
        sep = "|---|" + "|".join("---:" for _ in self.model_labels) + "|"
        lines.append(hdr)
        lines.append(sep)

        multi = len(self.panels) > 1
        for pi, panel in enumerate(self.panels):
            if multi and self.panel_labels and pi < len(self.panel_labels):
                lines.append(
                    f"| **{self.panel_labels[pi]}** |"
                    + "|".join(" " for _ in self.model_labels)
                    + "|"
                )

            var_list = self._resolve_vars(panel.models)
            for var in var_list:
                label = self.coef_labels.get(var, var)
                cells: List[str] = []
                flat_idx = 0
                for gi, p2 in enumerate(self.panels):
                    for m in p2.models:
                        if gi == pi:
                            cells.append(self._coef_cell(m, var, flat_idx))
                        else:
                            cells.append("")
                        flat_idx += 1
                lines.append(f"| {label} |" + "|".join(f" {c} " for c in cells) + "|")
                # SE row
                if self._shows_statistic:
                    cells2: List[str] = []
                    flat_idx = 0
                    for gi, p2 in enumerate(self.panels):
                        for m in p2.models:
                            if gi == pi:
                                cells2.append(self._se_cell(m, var, flat_idx))
                            else:
                                cells2.append("")
                            flat_idx += 1
                    lines.append("| |" + "|".join(f" {c} " for c in cells2) + "|")
                # Extra SE rows from multi_se
                base_idx = sum(len(p.models) for p in self.panels[:pi])
                for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                    cells3: List[str] = []
                    for gi, p2 in enumerate(self.panels):
                        for off, m in enumerate(p2.models):
                            if gi == pi:
                                per_model = per_model_list[base_idx + off]
                                cells3.append(
                                    self._multi_se_cell(
                                        per_model, var, ext_idx, m, base_idx + off
                                    )
                                )
                            else:
                                cells3.append("")
                    lines.append("| |" + "|".join(f" {c} " for c in cells3) + "|")

        # Add rows
        for row_label, row_vals in self.add_rows.items():
            cells_ar: List[str] = []
            for i in range(len(all_models)):
                val = row_vals[i] if i < len(row_vals) else ""
                cells_ar.append(val)
            lines.append(
                f"| {row_label} |" + "|".join(f" {c} " for c in cells_ar) + "|"
            )

        # Stats
        for key in self._stat_keys:
            disp = _STAT_DISPLAY.get(key, key)
            cells_s = [self._stat_cell(m, key) for m in all_models]
            lines.append(f"| {disp} |" + "|".join(f" {c} " for c in cells_s) + "|")

        # Hypothesis-test rows
        for row_label, row_vals in self.tests_rows:
            cells_t = [
                row_vals[i] if i < len(row_vals) else "" for i in range(len(all_models))
            ]
            lines.append(f"| {row_label} |" + "|".join(f" {c} " for c in cells_t) + "|")

        lines.append("")
        lines.extend(f"*{line}*" for line in self._statistic_note_lines())
        for ext_idx, (label, _) in enumerate(self.multi_se):
            lo, hi = _MULTI_SE_BRACKETS[ext_idx % len(_MULTI_SE_BRACKETS)]
            lines.append(f"*{label} in {lo}…{hi}*")
        if self._has_any_eform():
            lines.append(f"*{self._eform_note()}*")
        if self.show_stars:
            # Escape the legend's asterisks: inside the italic wrapper an
            # unescaped "***" opens bold-italic and the line renders as
            # "**** p<0.01 ...".
            star_note = self._star_note().replace("*", "\\*")
            lines.append(f"*{star_note}*")
        for note in self.notes:
            lines.append(f"*{note}*")

        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # Quarto
    # ═══════════════════════════════════════════════════════════════════════

    def to_quarto(self) -> str:
        """Render as a Quarto-cross-referenceable Markdown table.

        Builds on :meth:`to_markdown` and appends a Quarto caption block
        of the form::

            : <caption> {#tbl-<label>}

        which lets the manuscript reference the table via
        ``@tbl-<label>``. The ``tbl-`` prefix is auto-prepended when the
        user passes a bare ``quarto_label="main"``.

        Behaviour
        ---------
        - ``quarto_label`` is required. Without it, ``ValueError`` is
          raised — Quarto cross-references need an id.
        - ``quarto_caption`` falls back to ``title`` when not provided.
          If neither is set, a generic ``"Regression results"`` is used
          and a warning is emitted.
        - The leading title line is dropped (the caption block replaces
          it) to avoid duplicating the heading.
        """
        if not self.quarto_label:
            raise ValueError(
                "to_quarto() requires quarto_label to be set. "
                "Pass quarto_label='main' (or similar) to regtable()."
            )

        raw_label = str(self.quarto_label).strip()
        label = raw_label if raw_label.startswith("tbl-") else f"tbl-{raw_label}"

        if self.quarto_caption:
            caption = str(self.quarto_caption)
        elif self.title:
            caption = str(self.title)
        else:
            warnings.warn(
                "to_quarto(): no quarto_caption or title provided; "
                "using default 'Regression results'. Quarto cross-refs "
                "render better with an explicit caption.",
                UserWarning,
                stacklevel=2,
            )
            caption = "Regression results"

        saved_title = self.title
        try:
            self.title = None
            body = self.to_markdown()
        finally:
            self.title = saved_title

        body = body.rstrip()
        return f"{body}\n\n: {caption} {{#{label}}}\n"

    # ═══════════════════════════════════════════════════════════════════════
    # DataFrame
    # ═══════════════════════════════════════════════════════════════════════

    def to_dataframe(self) -> pd.DataFrame:
        """Return the table as a pandas DataFrame.

        One column per model, in model order, headed by ``model_labels``.
        Rows are built positionally, so repeated labels (``["OLS", "OLS",
        "2SLS"]``) give repeated column names rather than one model silently
        overwriting another.
        """
        all_models = self._all_models_flat()
        n_cols = len(self.model_labels)
        index: List[str] = []
        rows: List[List[str]] = []

        def _emit(label: str, cells: List[str]) -> None:
            index.append(label)
            rows.append(cells)

        def _panel_cells(pi: int, cell_fn: Callable[[Any, int, int], str]) -> List[str]:
            # ``cell_fn(model, flat_index, offset_in_panel)`` fills the
            # columns of panel ``pi``; every other panel's columns stay blank.
            cells: List[str] = []
            mi = 0
            for gi, p2 in enumerate(self.panels):
                for off, m in enumerate(p2.models):
                    cells.append(cell_fn(m, mi, off) if gi == pi else "")
                    mi += 1
            return cells

        def _padded(values: Sequence[str]) -> List[str]:
            return [values[i] if i < len(values) else "" for i in range(n_cols)]

        multi = len(self.panels) > 1
        for pi, panel in enumerate(self.panels):
            if multi and self.panel_labels and pi < len(self.panel_labels):
                _emit(self.panel_labels[pi], [""] * n_cols)

            var_list = self._resolve_vars(panel.models)
            base_idx = sum(len(p.models) for p in self.panels[:pi])
            for var in var_list:
                label = self.coef_labels.get(var, var)
                _emit(
                    label,
                    _panel_cells(pi, lambda m, mi, off: self._coef_cell(m, var, mi)),
                )
                if self._shows_statistic:
                    _emit(
                        "",
                        _panel_cells(pi, lambda m, mi, off: self._se_cell(m, var, mi)),
                    )
                # Extra SE rows (multi_se)
                for ext_idx, (_, per_model_list) in enumerate(self.multi_se):
                    _emit(
                        "",
                        _panel_cells(
                            pi,
                            lambda m, mi, off: self._multi_se_cell(
                                per_model_list[base_idx + off],
                                var,
                                ext_idx,
                                m,
                                base_idx + off,
                            ),
                        ),
                    )

        for row_label, row_vals in self.add_rows.items():
            _emit(row_label, _padded(row_vals))

        for key in self._stat_keys:
            _emit(
                _STAT_DISPLAY.get(key, key),
                [self._stat_cell(m, key) for m in all_models],
            )

        for row_label, row_vals in self.tests_rows:
            _emit(row_label, _padded(row_vals))

        df = pd.DataFrame(rows, index=index, columns=list(self.model_labels))
        df.index.name = None
        return df

    # ──────────────────────────────────────────────────────────────────────
    # Agent-native serialisation
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _jsonable(value: Any) -> Any:
        """Coerce a scalar to a JSON-safe primitive (NaN/Inf → ``None``)."""
        if value is None:
            return None
        if isinstance(value, (bool, str)):
            return value
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            v = float(value)
            return v if np.isfinite(v) else None
        if isinstance(value, np.ndarray):
            return [RegtableResult._jsonable(x) for x in value.tolist()]
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return str(value)

    def to_dict(
        self,
        *,
        renders: Union[bool, Sequence[str], None] = None,
    ) -> Dict[str, Any]:
        """Return a JSON-safe dict representation of the table.

        The package is agent-native (CLAUDE.md §1): a rendered regression
        table is a first-class artifact an LLM tool loop should be able to
        serialise, cache, and reason over without re-rendering.  The payload
        carries three layers:

        - **metadata** — ``model_labels``, ``dep_var_labels``,
          ``panel_labels``, ``title``, ``notes``, ``template``, ``se_type``,
          ``stars`` / ``star_levels``, ``requested_stats``, ``coef_labels``.
        - **table** — the *rendered* cell grid (the same strings
          :meth:`to_dataframe` produces: ``"2.067***"``, ``"(0.074)"`` …),
          as a list of ``{"term": ..., <model label>: <cell>}`` records.
        - **models** — the *numeric* truth per model: coefficient estimates,
          standard errors, t / p values, confidence bounds, summary stats and
          the dependent variable.  Use this layer for machine reasoning; use
          ``table`` for faithful re-display.

        Parameters
        ----------
        renders : bool | sequence of str, optional
            When truthy, also embed fully rendered strings under
            ``"renders"``.  ``True`` embeds ``latex`` / ``html`` / ``markdown``
            / ``text``; a sequence selects specific formats
            (e.g. ``renders=["latex"]``).  Default ``None`` keeps the payload
            compact.

        Returns
        -------
        dict
            JSON-safe; round-trips through ``json.dumps``.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.cps_wage()
        >>> m1 = sp.regress("log_wage ~ education", data=df)
        >>> m2 = sp.regress("log_wage ~ education + experience", data=df)
        >>> payload = sp.regtable(m1, m2, template="aer").to_dict()
        >>> sorted(payload)[:3]
        ['coef_labels', 'columns', 'dep_var_labels']
        >>> isinstance(payload["models"][0]["coefficients"]["education"], dict)
        True
        """
        df = self.to_dataframe()
        column_keys = _unique_column_keys([str(c) for c in df.columns])
        table_rows: List[Dict[str, Any]] = []
        for idx, values in zip(df.index, df.itertuples(index=False, name=None)):
            rec: Dict[str, Any] = {"term": "" if idx is None else str(idx)}
            for key, val in zip(column_keys, values):
                rec[key] = "" if pd.isna(val) else str(val)
            table_rows.append(rec)

        models: List[Dict[str, Any]] = []
        flat = self._all_models_flat()
        for i, m in enumerate(flat):
            label = self.model_labels[i] if i < len(self.model_labels) else f"({i + 1})"
            coefs: Dict[str, Dict[str, Any]] = {}
            for term in list(m.params.index):
                t = str(term)
                coefs[t] = {
                    "estimate": self._jsonable(m.params.get(term)),
                    "std_error": self._jsonable(m.std_errors.get(term)),
                    "t_statistic": self._jsonable(
                        m.tvalues.get(term) if m.tvalues is not None else None
                    ),
                    "p_value": self._jsonable(
                        m.pvalues.get(term) if m.pvalues is not None else None
                    ),
                    "conf_low": self._jsonable(
                        m.conf_int_lower.get(term)
                        if m.conf_int_lower is not None
                        else None
                    ),
                    "conf_high": self._jsonable(
                        m.conf_int_upper.get(term)
                        if m.conf_int_upper is not None
                        else None
                    ),
                    # df of the t reference for intervals at other levels;
                    # "z" for the normal, None when the fit did not say.
                    "reference_df": _reference_df_json(m, term),
                }
                if m.ratio is not None and bool(m.ratio.get(term, False)):
                    coefs[str(term)]["ratio"] = True
            models.append(
                {
                    "label": str(label),
                    "depvar": self._jsonable(getattr(m, "depvar", None)),
                    "coefficients": coefs,
                    "stats": {
                        str(k): self._jsonable(v)
                        for k, v in (getattr(m, "stats", {}) or {}).items()
                    },
                    "df_resid": self._jsonable(getattr(m, "df_resid", None)),
                    "ci_level": 1.0 - float(getattr(m, "ci_alpha", 0.05)),
                }
            )

        payload: Dict[str, Any] = {
            "kind": "regression_table",
            "n_models": self.n_models,
            "n_panels": len(self.panels),
            "model_labels": [str(x) for x in self.model_labels],
            "dep_var_labels": (
                [str(x) for x in self.dep_var_labels] if self.dep_var_labels else None
            ),
            "panel_labels": (
                [str(x) for x in self.panel_labels] if self.panel_labels else None
            ),
            "title": self.title,
            "notes": [str(x) for x in self.notes],
            "template": self.template,
            "se_type": self.se_type,
            "stars": bool(self.show_stars),
            "star_levels": [self._jsonable(x) for x in self.star_levels],
            "requested_stats": [str(x) for x in self.requested_stats],
            "coef_labels": {str(k): str(v) for k, v in self.coef_labels.items()},
            # Row keys: the model label, suffixed with its 1-based column
            # position only when that label repeats (``model_labels`` keeps
            # the labels exactly as given).
            "columns": ["term"] + column_keys,
            "table": table_rows,
            "models": models,
            # Render-controlling parameters so from_dict() can faithfully
            # reconstruct a RegtableResult that re-renders identically for the
            # common feature set (coefficients / SE / stats / labels / keep /
            # drop / order / fmt). Exotic features (multi_se, eform,
            # column_spanners, tests, apply_coef) are intentionally NOT in the
            # payload and do not survive a round-trip — see from_dict().
            "render_spec": {
                "fmt": self.fmt,
                "alpha": self._jsonable(self.alpha),
                "panel_sizes": [len(p.models) for p in self.panels],
                "add_rows": {
                    str(k): [str(x) for x in v] for k, v in self.add_rows.items()
                },
                "keep": list(self.keep) if self.keep else None,
                "drop": (sorted(str(x) for x in self.drop) if self.drop else None),
                "order": list(self.order) if self.order else None,
                "se_label": self._se_label_override,
            },
        }

        if renders:
            if renders is True:
                wanted = ["latex", "html", "markdown", "text"]
            else:
                wanted = [str(f) for f in renders]
            renderers = {
                "latex": self.to_latex,
                "html": self.to_html,
                "markdown": self.to_markdown,
                "text": self.to_text,
            }
            rendered: Dict[str, str] = {}
            for fmt in wanted:
                fn = renderers.get(fmt)
                if fn is None:
                    raise ValueError(
                        f"renders={fmt!r} is not one of " f"{sorted(renderers)}"
                    )
                rendered[fmt] = fn()
            payload["renders"] = rendered

        return payload

    def to_json(
        self,
        *,
        indent: Optional[int] = None,
        renders: Union[bool, Sequence[str], None] = None,
    ) -> str:
        """Serialise :meth:`to_dict` via ``json.dumps``."""
        import json

        return json.dumps(self.to_dict(renders=renders), indent=indent, default=str)

    def to_agent_summary(
        self,
        *,
        max_rows: int = 12,
        max_terms: int = 8,
    ) -> Dict[str, Any]:
        """Return a compact JSON-ready summary for agent/tool workflows.

        The full :meth:`to_dict` payload is lossless and can be large. This
        method keeps the decision-critical metadata, the first rendered rows,
        and a bounded coefficient slice per model so agents can inspect a
        regression table without pulling every rendered/export format.
        """
        payload = self.to_dict()
        row_limit = max(0, int(max_rows))
        term_limit = max(0, int(max_terms))
        models: List[Dict[str, Any]] = []
        for model in payload["models"]:
            coefficients = model.get("coefficients", {})
            if isinstance(coefficients, dict):
                coefficients = dict(list(coefficients.items())[:term_limit])
            else:
                coefficients = {}
            models.append(
                {
                    "label": model.get("label"),
                    "depvar": model.get("depvar"),
                    "coefficients": coefficients,
                    "stats": model.get("stats", {}),
                }
            )
        return {
            "kind": "regression_table_summary",
            "n_models": payload["n_models"],
            "n_panels": payload["n_panels"],
            "model_labels": payload["model_labels"],
            "dep_var_labels": payload["dep_var_labels"],
            "panel_labels": payload["panel_labels"],
            "title": payload["title"],
            "template": payload["template"],
            "se_type": payload["se_type"],
            "columns": payload["columns"],
            "table_head": payload["table"][:row_limit],
            "models": models,
            "notes": payload["notes"][:5],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RegtableResult":
        """Reconstruct a :class:`RegtableResult` from a :meth:`to_dict` payload.

        The inverse of :meth:`to_dict`.  Rebuilds one normalised model per
        entry in the ``models`` layer (coefficient estimates, SE, t, p, CI,
        summary stats, dependent variable), re-splits them into panels per
        ``render_spec.panel_sizes``, and restores the render-controlling
        metadata (labels, ``fmt``, ``se_type``, stars / star levels, stats,
        ``keep`` / ``drop`` / ``order``, ``add_rows``, ``alpha``, template).
        For a table built without exotic options this round-trips exactly:

        >>> import statspai as sp
        >>> df = sp.cps_wage()
        >>> m1 = sp.regress("log_wage ~ education", data=df)
        >>> m2 = sp.regress("log_wage ~ education + experience", data=df)
        >>> t = sp.regtable(m1, m2, template="aer")
        >>> RegtableResult.from_dict(t.to_dict()).to_latex() == t.to_latex()
        True

        Notes
        -----
        Exotic features that are not part of the ``to_dict`` payload —
        stacked ``multi_se`` rows, ``eform`` transforms, ``column_spanners``,
        ``tests`` rows, and custom ``apply_coef`` transforms — are NOT
        preserved across the round-trip (they reconstruct as a plain table).
        The serialised ``table`` / ``renders`` layers already capture their
        rendered form if you only need to re-display, not re-compute.
        """
        if not isinstance(payload, dict) or payload.get("kind") != "regression_table":
            raise ValueError(
                "from_dict() expects a RegtableResult.to_dict() payload "
                "(kind == 'regression_table')."
            )

        spec = payload.get("render_spec", {}) or {}

        def _series(coefs: Dict[str, Any], field: str, terms: List[str]) -> pd.Series:
            return pd.Series({t: coefs[t].get(field) for t in terms}, dtype=float)

        def _build_model(m: Dict[str, Any]) -> _ModelData:
            coefs = m.get("coefficients", {}) or {}
            terms = list(coefs.keys())
            return _ModelData(
                params=_series(coefs, "estimate", terms),
                std_errors=_series(coefs, "std_error", terms),
                tvalues=_series(coefs, "t_statistic", terms),
                pvalues=_series(coefs, "p_value", terms),
                conf_int_lower=_series(coefs, "conf_low", terms),
                conf_int_upper=_series(coefs, "conf_high", terms),
                stats=dict(m.get("stats", {}) or {}),
                depvar=m.get("depvar") or "",
                df_resid=m.get("df_resid"),
                ci_alpha=(
                    1.0 - float(m["ci_level"])
                    if m.get("ci_level") is not None
                    else None
                ),
                ci_df=_reference_df_from_json(coefs, terms),
                ratio=(
                    pd.Series({t: bool(coefs[t].get("ratio")) for t in terms})
                    if any(coefs[t].get("ratio") for t in terms)
                    else None
                ),
            )

        models = [_build_model(m) for m in payload.get("models", [])]
        sizes = spec.get("panel_sizes") or [len(models)]
        # Guard against a sizes/models mismatch (e.g. hand-edited payload):
        # fall back to a single panel rather than silently dropping models.
        if sum(int(s) for s in sizes) != len(models):
            sizes = [len(models)]
        panels: List[_PanelData] = []
        cursor = 0
        for sz in sizes:
            sz = int(sz)
            panels.append(_PanelData(models[cursor : cursor + sz]))
            cursor += sz

        star_levels = payload.get("star_levels")
        return cls(
            panels,
            panel_labels=payload.get("panel_labels"),
            model_labels=list(payload.get("model_labels", [])),
            dep_var_labels=payload.get("dep_var_labels"),
            coef_labels=dict(payload.get("coef_labels", {}) or {}),
            keep=spec.get("keep"),
            drop=spec.get("drop"),
            order=spec.get("order"),
            se_type=payload.get("se_type", "se"),
            stars=bool(payload.get("stars", True)),
            star_levels=(tuple(star_levels) if star_levels else (0.10, 0.05, 0.01)),
            fmt=spec.get("fmt", "%.3f"),
            title=payload.get("title"),
            notes=list(payload.get("notes", []) or []),
            add_rows={k: list(v) for k, v in (spec.get("add_rows", {}) or {}).items()},
            stats=list(payload.get("requested_stats", []) or []) or None,
            alpha=float(spec.get("alpha", 0.05) or 0.05),
            se_label=spec.get("se_label"),
            template=payload.get("template"),
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Excel
    # ═══════════════════════════════════════════════════════════════════════

    @checks_export_path("excel")
    def to_excel(self, filename: str) -> None:
        """Export table to Excel as a strict book-tab three-line table.

        Uses the shared ``_excel_style`` primitives so the visual output
        is byte-aligned with ``sumstats``, ``tab``, ``paper_tables``,
        ``collection``, ``modelsummary`` and ``outreg2``: thick top rule
        above the column header, thin mid rule between header and body,
        thick bottom rule below the last data row, Times New Roman
        throughout. The header block carries the same rows as
        :meth:`to_latex`: column spanners, model labels, then the
        ``dep_var_labels`` row in italics.
        """
        try:
            import openpyxl
        except ImportError:
            warnings.warn(
                "openpyxl is required for Excel export. "
                "Install with: pip install openpyxl"
            )
            return

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Regression Table"
        self._write_excel_sheet(ws, title=self.title)
        wb.save(filename)

    def _write_excel_sheet(
        self,
        ws: Any,
        *,
        title: Optional[str] = None,
        start_row: int = 1,
        max_width: int = 25,
    ) -> int:
        """Render the table into an existing worksheet; return the next row.

        Shared by :meth:`to_excel` and the multi-table writers
        (``Collection.to_xlsx``, ``PaperTables.to_xlsx``) so spanners and
        dependent-variable labels reach every Excel export.
        """
        from openpyxl.styles import Alignment, Font

        from ._excel_style import (
            BODY_PT,
            HEADER_PT,
            NOTES_PT,
            TIMES,
            apply_booktab_borders,
            apply_publication_sheet_defaults,
            autofit_columns,
            write_title,
        )

        df = self.to_dataframe()
        header_font = Font(bold=True, name=TIMES, size=HEADER_PT)
        dep_var_font = Font(italic=True, name=TIMES, size=HEADER_PT)
        body_font = Font(name=TIMES, size=BODY_PT)
        notes_font = Font(italic=True, name=TIMES, size=NOTES_PT)
        center = Alignment(horizontal="center")
        left = Alignment(horizontal="left")

        n_cols = len(df.columns) + 1  # +1 for the row-label column
        row_idx = start_row
        if title:
            row_idx = write_title(ws, row_idx, n_cols, title)

        # Column spanners (above the model-label header) when set —
        # rendered as merged cells centered over each column block.
        header_top_row = row_idx
        if self.column_spanners:
            cur_col = 2  # col 1 reserved for row-label
            for lbl, span in self.column_spanners:
                top_cell = ws.cell(row=row_idx, column=cur_col, value=str(lbl))
                top_cell.font = header_font
                top_cell.alignment = center
                if span > 1:
                    ws.merge_cells(
                        start_row=row_idx,
                        start_column=cur_col,
                        end_row=row_idx,
                        end_column=cur_col + span - 1,
                    )
                cur_col += span
            row_idx += 1

        # Header row
        c0 = ws.cell(row=row_idx, column=1, value="")
        c0.font = header_font
        for j, col in enumerate(df.columns, 2):
            cell = ws.cell(row=row_idx, column=j, value=col)
            cell.font = header_font
            cell.alignment = center
        header_bot_row = row_idx
        row_idx += 1

        # Dependent-variable row, directly below the model labels and
        # inside the header block (the mid rule sits beneath it), as in
        # to_latex / to_html.
        for j, dv in enumerate(self._dep_var_cells(), 2):
            cell = ws.cell(row=row_idx, column=j, value=dv)
            cell.font = dep_var_font
            cell.alignment = center
        if self.dep_var_labels:
            ws.cell(row=row_idx, column=1, value="").font = header_font
            header_bot_row = row_idx
            row_idx += 1

        # Body rows
        body_top_row = row_idx
        for idx, row_data in df.iterrows():
            c0 = ws.cell(row=row_idx, column=1, value=str(idx))
            c0.font = body_font
            c0.alignment = left
            for j, val in enumerate(row_data, 2):
                cell = ws.cell(row=row_idx, column=j, value=str(val))
                cell.font = body_font
                cell.alignment = center
            row_idx += 1
        body_bot_row = row_idx - 1

        apply_booktab_borders(
            ws,
            header_top_row=header_top_row,
            header_bot_row=header_bot_row,
            body_top_row=body_top_row,
            body_bot_row=body_bot_row,
            n_cols=n_cols,
        )

        # Notes — shared with Word/bundle exports so multi_se / eform /
        # repro/user notes do not drift across file formats.
        note_row = body_bot_row + 1
        for note in self._footer_note_lines():
            ws.cell(row=note_row, column=1, value=note).font = notes_font
            note_row += 1

        autofit_columns(ws, n_cols, max_width=max_width)
        apply_publication_sheet_defaults(
            ws,
            header_top_row=header_top_row,
            header_bot_row=header_bot_row,
            final_row=max(note_row - 1, body_bot_row),
            n_cols=n_cols,
        )
        return note_row

    def _dep_var_cells(self) -> List[str]:
        """The ``dep_var_labels`` row as strings, one per model column.

        The constructor guarantees one label per model, so Word and Excel
        place each label under its own model column, as LaTeX does.
        """
        return [str(dv) for dv in self.dep_var_labels or []]

    # ═══════════════════════════════════════════════════════════════════════
    # Word (docx)
    # ═══════════════════════════════════════════════════════════════════════

    @checks_export_path("word")
    def to_word(self, filename: str) -> None:
        """Export table to Word (.docx) file in AER/QJE book-tab style.

        The exported document follows economics-journal conventions:
        a heavy top rule, thin mid rule below the header, heavy bottom
        rule above notes, and **no** internal vertical borders. Body
        text is Times New Roman 10pt; the notes paragraph is 8pt italic.
        The header block carries the same rows as :meth:`to_latex`:
        column spanners, model labels, then the ``dep_var_labels`` row
        in italics.
        """
        try:
            from docx import Document
        except ImportError:
            warnings.warn(
                "python-docx is required for Word export. "
                "Install with: pip install python-docx"
            )
            return

        from ._aer_style import apply_word_document_defaults

        doc = Document()
        apply_word_document_defaults(doc)
        if self.title:
            doc.add_heading(self.title, level=2)
        self._add_word_table(doc)
        doc.save(filename)

    def _add_word_table(self, doc: Any, *, center: bool = False) -> Any:
        """Append the table and its notes to ``doc``; return the table.

        Shared by :meth:`to_word` and the multi-table writers
        (``Collection.to_docx``, ``PaperTables.to_docx``, which pass
        ``center=True``) so spanners and dependent-variable labels reach
        every Word export.
        """
        from ._aer_style import (
            add_word_notes_paragraph,
            apply_word_booktab_rules,
            style_word_table_typography,
        )

        df = self.to_dataframe()
        dep_var_cells = self._dep_var_cells()
        # Header block: [spanner row], model-label row, [dep-var row].
        spanner_row_idx = 0 if self.column_spanners else None
        header_row_idx = 1 if self.column_spanners else 0
        dep_var_row_idx = header_row_idx + 1 if dep_var_cells else None
        body_start_idx = header_row_idx + 1 + (1 if dep_var_cells else 0)
        n_rows = len(df) + body_start_idx
        n_cols = len(df.columns) + 1
        table = doc.add_table(rows=n_rows, cols=n_cols)
        table.autofit = True
        if center:
            from docx.enum.table import WD_TABLE_ALIGNMENT

            table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Spanner row (above the model-label row) when set
        if self.column_spanners:
            cur_col = 1  # col 0 reserved for row-label
            spanner_row = table.rows[spanner_row_idx]
            spanner_row.cells[0].text = ""
            for lbl, span in self.column_spanners:
                spanner_row.cells[cur_col].text = str(lbl)
                if span > 1:
                    end_col = cur_col + span - 1
                    spanner_row.cells[cur_col].merge(spanner_row.cells[end_col])
                cur_col += span

        # Populate header (model labels)
        header_row = table.rows[header_row_idx]
        header_row.cells[0].text = ""
        for j, col in enumerate(df.columns, 1):
            header_row.cells[j].text = str(col)
        # Dependent-variable row, directly below the model labels
        if dep_var_row_idx is not None:
            dv_row = table.rows[dep_var_row_idx]
            dv_row.cells[0].text = ""
            for j, dv in enumerate(dep_var_cells, 1):
                dv_row.cells[j].text = dv
        # Populate body
        for i, (idx, row_data) in enumerate(df.iterrows(), body_start_idx):
            table.rows[i].cells[0].text = str(idx)
            for j, val in enumerate(row_data, 1):
                table.rows[i].cells[j].text = str(val)

        header_rows = tuple(
            i
            for i in (spanner_row_idx, header_row_idx, dep_var_row_idx)
            if i is not None
        )
        style_word_table_typography(table, header_rows=header_rows)
        if dep_var_row_idx is not None:
            # italic, not bold: the to_latex \textit / to_html convention
            for cell in table.rows[dep_var_row_idx].cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        run.font.bold = False
                        run.font.italic = True
        apply_word_booktab_rules(
            table,
            header_top_idx=header_rows[0],
            header_bot_idx=header_rows[-1],
        )

        add_word_notes_paragraph(doc, "\n".join(self._footer_note_lines()))
        return table

    @checks_export_path("word")
    def to_docx(self, filename: str) -> None:
        """Alias for :meth:`to_word` — mirrors Stata ``outreg2`` convention."""
        self.to_word(filename)

    # ═══════════════════════════════════════════════════════════════════════
    # Save (auto-detect from extension)
    # ═══════════════════════════════════════════════════════════════════════

    def save(self, filename: str, *, booktabs: bool = False) -> None:
        """Auto-detect format from file extension and save.

        Parameters
        ----------
        filename : str
            Output path; the extension picks the renderer.
        booktabs : bool, default False
            For ``.tex`` only: draw ``booktabs`` rules instead of
            ``\\hline``, as ``to_latex(booktabs=True)`` does. The document
            then needs ``\\usepackage{booktabs}``.
        """
        path = Path(filename)
        ext = path.suffix.lower()
        if booktabs and ext != ".tex":
            raise MethodIncompatibility(
                f"booktabs=True applies to .tex files, not {ext!r}.",
                recovery_hint="Save to a .tex path, or drop booktabs=True.",
            )

        if ext in (".xlsx", ".xls"):
            self.to_excel(filename)
        elif ext == ".docx":
            self.to_word(filename)
        elif ext == ".tex":
            path.write_text(self.to_latex(booktabs=booktabs), encoding="utf-8")
        elif ext in (".html", ".htm"):
            path.write_text(self.to_html(), encoding="utf-8")
        elif ext == ".md":
            path.write_text(self.to_markdown(), encoding="utf-8")
        elif ext == ".qmd":
            path.write_text(self.to_quarto(), encoding="utf-8")
        elif ext == ".csv":
            self.to_dataframe().to_csv(filename)
        elif ext == ".json":
            path.write_text(self.to_json(indent=2), encoding="utf-8")
        else:
            path.write_text(self.to_text(), encoding="utf-8")

    # ═══════════════════════════════════════════════════════════════════════
    # Dunder methods
    # ═══════════════════════════════════════════════════════════════════════

    def _render(self, fmt: str) -> str:
        return {
            "text": self.to_text,
            "latex": self.to_latex,
            "tex": self.to_latex,
            "html": self.to_html,
            "markdown": self.to_markdown,
            "md": self.to_markdown,
            "quarto": self.to_quarto,
            "qmd": self.to_quarto,
        }.get(fmt, self.to_text)()

    def __str__(self) -> str:
        return self._render(self._output)

    def __repr__(self) -> str:
        return self.__str__()

    def _repr_html_(self) -> str:
        return self.to_html()


# ═══════════════════════════════════════════════════════════════════════════
# _PanelData: lightweight container for a group of models
# ═══════════════════════════════════════════════════════════════════════════


class _PanelData:
    __slots__ = ("models",)

    def __init__(self, models: List[_ModelData]):
        self.models = models


_MODEL_TERM_SERIES = (
    "params",
    "std_errors",
    "tvalues",
    "pvalues",
    "conf_int_lower",
    "conf_int_upper",
    "ci_df",
    "ratio",
)


def _merge_shared_labels(
    panels: List[_PanelData],
    multi_se: List[Tuple[str, List[Dict[str, float]]]],
    coef_labels: Dict[str, str],
    *,
    keep: Optional[List[str]],
    drop: set,
    order: Optional[List[str]],
) -> Dict[str, str]:
    """Merge coefficients that render under the same label into one row.

    Mirrors esttab's ``rename()``: when ``coef_labels`` (or ``coef_map``)
    gives two coefficients the same label and no model has both, they share
    one row. The row sits where the first of them would have been (table
    order after ``keep`` / ``drop`` / ``order``). A model that has both
    cannot be shown in one cell, so that is refused.

    Model data are copied before renaming, so a ``_ModelData`` the caller
    passed in is not mutated. Returns the label map, now keyed by the
    surviving coefficient name of each merged group.
    """
    models = [m for p in panels for m in p.models]
    seen: "OrderedDict[str, None]" = OrderedDict()
    for m in models:
        for v in m.params.index:
            seen[str(v)] = None
    names = list(seen)
    if keep is not None:
        keep_set = _match_coef_names(names, keep, "keep", warn=False)
        names = [v for v in names if v in keep_set]
    if drop:
        drop_set = _match_coef_names(names, drop, "drop", warn=False)
        names = [v for v in names if v not in drop_set]
    if order:
        ordered = [v for v in order if v in names]
        names = list(dict.fromkeys(ordered + names))

    groups: "OrderedDict[str, List[str]]" = OrderedDict()
    for v in names:
        groups.setdefault(str(coef_labels.get(v, v)), []).append(v)
    rename: Dict[str, str] = {}
    for label, members in groups.items():
        if len(members) < 2:
            continue
        for col, m in enumerate(models, start=1):
            present = [v for v in members if v in m.params.index]
            if len(present) > 1:
                raise MethodIncompatibility(
                    f"Coefficients {present} of model ({col}) all map to the "
                    f"label {label!r}; one row cannot hold two estimates "
                    "of the same model.",
                    recovery_hint=(
                        "Give these coefficients distinct labels, or drop "
                        "one of them with drop= (or leave it out of coef_map)."
                    ),
                    diagnostics={
                        "label": label,
                        "coefficients": present,
                        "model": col,
                    },
                )
        for v in members[1:]:
            rename[v] = members[0]
    if not rename:
        return coef_labels

    for panel in panels:
        new_models: List[_ModelData] = []
        for m in panel.models:
            if not any(v in m.params.index for v in rename):
                new_models.append(m)
                continue
            fields = {}
            for attr in _ModelData.__slots__:
                val = getattr(m, attr)
                if attr in _MODEL_TERM_SERIES and isinstance(val, pd.Series):
                    val = val.rename(index=lambda t: rename.get(str(t), t))
                fields[attr] = val
            new_models.append(_ModelData(**fields))
        panel.models = new_models
    for _, per_model in multi_se:
        for i, entry in enumerate(per_model):
            if any(v in entry for v in rename):
                per_model[i] = {rename.get(k, k): val for k, val in entry.items()}
    out = {k: v for k, v in coef_labels.items() if k not in rename}
    for old, new in rename.items():
        out.setdefault(new, coef_labels.get(old, old))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# regtable() — the main public API
# ═══════════════════════════════════════════════════════════════════════════


_VALID_SE_TYPES = ("se", "t", "p", "ci", "none")


@accepts_aliases(
    _strict=True,
    vce="vcov",
    model_names="model_labels",
    mtitles="model_labels",
    coeflabels="coef_labels",
    variable_labels="coef_labels",
)
def regtable(
    *args: Any,
    panel_labels: Optional[List[str]] = None,
    coef_labels: Optional[Dict[str, str]] = None,
    dep_var_labels: Optional[List[str]] = None,
    model_labels: Optional[List[str]] = None,
    keep: Optional[Sequence[str]] = None,
    drop: Optional[Sequence[str]] = None,
    order: Optional[Sequence[str]] = None,
    stats: Optional[Sequence[str]] = None,
    se_type: str = "se",
    stars: bool = True,
    star_levels: Optional[Tuple[float, ...]] = None,
    fmt: Union[str, int, None] = None,
    se_fmt: Union[str, int, None] = None,
    stats_fmt: Union[str, int] = STAT,
    digits: Optional[int] = None,
    output: str = "text",
    filename: Optional[str] = None,
    title: Optional[str] = None,
    notes: Optional[List[str]] = None,
    add_rows: Optional[Dict[str, List[str]]] = None,
    alpha: float = 0.05,
    template: Optional[str] = None,
    diagnostics: Union[str, bool] = "auto",
    multi_se: Optional[Dict[str, Sequence[Any]]] = None,
    repro: Union[bool, Dict[str, Any], None] = None,
    quarto_label: Optional[str] = None,
    quarto_caption: Optional[str] = None,
    eform: Union[bool, Sequence[bool]] = False,
    column_spanners: Optional[Sequence[Tuple[str, int]]] = None,
    coef_map: Optional[Dict[str, str]] = None,
    consistency_check: bool = True,
    estimate: Optional[str] = None,
    statistic: Optional[str] = None,
    notation: Union[str, Tuple[str, ...]] = "stars",
    apply_coef: Optional[Any] = None,
    apply_coef_deriv: Optional[Any] = None,
    escape: bool = True,
    tests: Optional[Dict[str, Sequence[Any]]] = None,
    fixef_sizes: bool = False,
    vcov: Optional[str] = None,
    transpose: bool = False,
    rules: str = "auto",
    labels: Optional[pd.DataFrame] = None,
) -> RegtableResult:
    """
    Unified publication-quality regression table.

    Accepts model results as positional arguments. If the first argument
    is a list, each list is treated as a separate panel.

    Parameters
    ----------
    *args : model results or lists of model results
        ``EconometricResults``, ``CausalResult``, or any duck-typed object
        with ``params`` / ``std_errors`` attributes. A fitted
        ``sp.causal_forest`` is a one-row ``ATE`` column (``cf.ate()``, the
        forest's doubly robust estimate and its SE); ``cf.att()`` or any
        other ``ScalarEffect`` is a row named by its estimand. Pass
        multiple lists to create a multi-panel table.
    panel_labels : list of str, optional
        Labels for each panel (e.g., ``["Panel A: Wages", "Panel B: Hours"]``).
    coef_labels : dict, optional
        Rename variables: ``{"education": "Years of Education"}``.
    labels : pd.DataFrame, optional
        The estimation data, to label the rows from its variable and value
        labels (Stata's ``esttab, label``): ``wage`` is shown by its
        variable label, ``C(edu)[T.2]`` / ``edu::2`` as
        ``"<label of edu>: <label of code 2>"``, and the parts of an
        interaction are joined by ``" × "``.  The labels are those in
        ``labels.attrs`` (set by ``sp.read_data`` on a .dta file, or by
        ``sp.label_var`` / ``sp.label_values``).  Entries of
        ``coef_labels`` take precedence; with ``coef_map`` the labels fill
        in only what the map does not rename, which is nothing, so the two
        are mutually exclusive.
    dep_var_labels : list of str, optional
        Dependent variable labels shown below column headers.
    model_labels : list of str, optional
        Column header labels. Defaults to ``(1), (2), ...``.
    keep : list of str, optional
        Only show these variables. Each entry is a coefficient name, or
        else a pattern: a glob with ``*`` / ``?`` (Stata ``esttab``) or a
        regular expression searched in the name (fixest, pyfixest and
        maketables ``etable``). An entry that matches nothing warns.
    drop : list of str, optional
        Hide these variables; entries as for ``keep``, so
        ``drop=["fyear"]`` hides every ``C(fyear)`` term and its
        interactions.
    order : list of str, optional
        Reorder variables.
    stats : list of str, optional
        Summary statistics. Defaults to ``["N", "R2", "adj_R2", "F"]``.
        Also ``"ll"``, ``"aic"``, ``"bic"``, ``"rmse"``, ``"pseudo_r2"``,
        ``"ymean"``, ``"ysd"``. For ``sp.feols`` and ``sp.fepois``
        columns ``"rmse"``, ``"aic"`` and ``"bic"`` are the numbers of
        fixest's ``fitstat(~ rmse + aic + bic)``, the fixed effects
        counted as parameters. A weighted ``sp.feols`` column leaves
        ``"aic"`` / ``"bic"`` empty.
    se_type : str, default ``"se"``
        What to show beneath coefficients: ``"se"``, ``"t"``, ``"p"``,
        ``"ci"`` for confidence intervals, or ``"none"`` for a
        coefficient-only table. ``"none"`` drops the statistic rows and
        the "Standard errors in parentheses" footer; stars (unless
        ``stars=False``), ``stats=`` rows and ``notes=`` stay.
        ``statistic=""`` has the same effect.
    stars : bool, default True
        Append significance stars.
    star_levels : tuple, default ``(0.10, 0.05, 0.01)``
        Thresholds for ``*``, ``**``, ``***``.
    fmt : str or int, default ``"auto"``
        Numeric precision for coefficients and their standard errors.

        - ``"auto"`` (default) — journal-style adaptive precision. Each
          coefficient row gets one decimal count, chosen so neither the
          estimate nor its standard error loses a significant digit, and
          both print at that same decimal place. A table can then mix a
          dollar-magnitude row (``1,556 (589)``) with an elasticity row
          (``0.288 (0.146)``) without either being rounded into
          meaninglessness.
        - an ``int`` — ``3`` is shorthand for ``"%.3f"``.
        - a printf template — ``"%.4f"``, ``"%.0f"``, ... for fixed
          precision everywhere. Note that a fixed template can annihilate
          small coefficients: ``"%.0f"`` renders ``0.288***`` as ``0***``.

        Journal templates supply ``"auto"``; passing ``fmt=`` explicitly
        always wins over the template.
    se_fmt : str or int, optional
        Override the precision of the bracketed standard-error row alone.
        Defaults to ``fmt``, which is what published tables do — the two
        halves of a coefficient/SE pair share a decimal place. Set this
        only to deliberately break the pairing (e.g. ``1,521 (591.3)``).
    stats_fmt : str or int, default ``"stat"``
        Precision for the summary-statistic rows (R², adj. R², F, ...) and
        for ``tests=`` footer statistics. These live on their own scale, so
        they do not follow ``fmt`` — but they also span scales among
        themselves, which no fixed decimal count survives. ``"stat"`` keeps
        three decimals and surrenders them only as the integer part grows:
        R² stays ``0.090``, a Wald F passed in as ``10.5`` stays
        ``10.500``, and an F of 538582.398 stops printing nine significant
        figures and reads ``538,582``. Pass ``"%.3f"`` for the old fixed
        behaviour. ``N`` is always a thousands-separated integer.
    digits : int, optional
        Int-flavoured alias for ``fmt``: ``digits=3`` ≡ ``fmt="%.3f"``.
        Passing both ``fmt=`` and ``digits=`` raises.
    output : str, default ``"text"``
        Controls what ``str(result)`` / ``repr(result)`` / ``print(result)``
        returns — one of ``"text"``, ``"latex"``, ``"html"``, ``"markdown"``,
        ``"quarto"``, ``"word"``, ``"excel"``. In Jupyter, ``_repr_html_``
        always renders HTML regardless of this setting.
    filename : str, optional
        Save the table to this file path. The format is chosen from the
        **file extension** (``.tex``/``.html``/``.md``/``.qmd``/``.docx``/
        ``.xlsx``/``.csv``/``.json``), independently of ``output=``. The
        ``.json`` form writes the agent-native :meth:`RegtableResult.to_dict`
        payload. Pass a matching extension and ``output=`` to avoid surprises.
    quarto_label : str, optional
        Quarto cross-reference id. Pass ``"main"`` to make the table
        referenceable as ``@tbl-main`` from the manuscript prose. The
        ``tbl-`` prefix is auto-prepended when missing. Required for
        ``to_quarto()`` and ``output="quarto"``.
    quarto_caption : str, optional
        Caption rendered alongside the Quarto cross-ref id. Falls back
        to ``title`` when omitted; if both are absent, a generic
        ``"Regression results"`` is used and a warning is emitted.
    title : str, optional
        Table title / caption.
    notes : list of str, optional
        Additional notes beneath the table.
    add_rows : dict, optional
        Custom rows: ``{"Controls": ["No", "Yes", "Yes"]}``. User-provided
        rows take precedence over auto-extracted diagnostic rows with the
        same label.
    alpha : float, default 0.05
        Significance level used when ``se_type='ci'``. Displayed CI is
        ``(1 - alpha) * 100``%. With ``alpha=0.05`` (default) the bounds
        come from the model's stored 95% CI; for any other ``alpha`` the
        bounds are recomputed as ``b ± crit · se``, using the
        t-distribution when ``df_resid`` is known, else the standard
        normal.
    template : str, optional
        Journal preset name. One of ``"aer"``, ``"qje"``, ``"econometrica"``,
        ``"restat"``, ``"jf"``, ``"aeja"``, ``"jpe"``, ``"restud"``. When
        set, fills in defaults for ``star_levels``, the SE-row footer label
        (e.g. QJE → "Robust standard errors"), the default ``stats``
        selection (e.g. JF/AEJA include Adj. R²), and any extra notes —
        but every explicit kwarg you pass still wins. See
        :data:`statspai.output._journals.JOURNALS`.
    diagnostics : {'auto', 'off'} or bool, default ``'auto'``
        Auto-extract publication-quality diagnostic rows from the result
        objects:

        - **FE / Cluster indicators** — one row per distinct fixed effect
          variable (AER style: ``"Firm FE: Yes/No"``, ``"Year FE: Yes/No"``;
          interactions render as ``"Firm × Year FE"``), plus
          ``"Cluster SE: <var>"``. Falls back to a single
          ``"Fixed Effects: Yes/No"`` row when FE metadata is present but
          unparseable.
        - **IV** — first-stage F (Olea-Pflueger / KP), Hansen-J p.
        - **DiD** — pre-trend p-value, treated-group count.
        - **RD** — bandwidth, kernel, polynomial order.

        ``"auto"`` (and ``True``) emit only rows where at least one column
        produces a non-empty cell; ``False`` / ``"off"`` disables all
        auto-extraction. User-supplied ``add_rows`` always override.
    multi_se : dict, optional
        Stack additional SE specifications under the primary SE row.
        Keys are display labels (e.g. ``"Cluster SE"``, ``"Bootstrap SE"``)
        and values are sequences of :class:`pandas.Series` or dicts
        (one per model column) mapping coefficient names to SE values.
        Bracket styles cycle ``[]``/``{}``/``⟨⟩``/``||``. Footer notes
        record each label automatically.
    repro : bool or dict, optional
        Append a reproducibility metadata note (StatsPAI version, optional
        seed and data hash, timestamp) as the last footer line. ``True``
        emits the version + timestamp only. Pass a dict to record more:
        ``{"data": df, "seed": 42, "extra": "git@<sha>"}``.
    eform : bool or list of bool, default ``False``
        Report exponentiated coefficients — odds ratios for ``logit`` /
        ``probit``, incidence-rate ratios for ``poisson``, hazard ratios
        for Cox-style models. Standard errors use the delta method
        (``exp(b)·SE(b)``), CI bounds are ``(exp(lo), exp(hi))`` of the
        original endpoints, and t / p values are unchanged because
        ``H_0: b=0`` is equivalent to ``H_0: exp(b)=1``. Pass a per-model
        list (length matches ``n_models``) to mix transformed and
        untransformed columns (e.g. logit + OLS in the same table). A
        footer note transparently flags which columns are exponentiated.
        A fit that already reports ratios (``sp.mlogit(rrr=True)``,
        ``sp.poisson(irr=True)``) is shown as it is, not exponentiated again.
    column_spanners : list of (label, span), optional
        Multi-row header above the model labels — each tuple groups
        ``span`` consecutive columns under ``label``. Spans must
        partition all model columns (sum equals ``n_models``). Renders
        as ``\\multicolumn{n}{c}{label}`` + ``\\cline`` in LaTeX
        (``\\cmidrule`` with ``to_latex(booktabs=True)``),
        ``colspan="n"`` in HTML, merged cells in Word and Excel,
        repeated bold cells in Markdown, and centered ASCII in text.
        Mirrors Stata ``mgroups()`` and R ``modelsummary``'s
        ``group`` argument. Example: ``column_spanners=[("OLS", 2),
        ("IV", 2)]`` over four models.
    coef_map : dict, optional
        Single-shot rename + reorder + drop. Mirrors R
        ``modelsummary``'s ``coef_map``: pass an ordered dict whose
        keys are coefficient names to **keep** (in display order) and
        values are the rendered labels. Variables not in ``coef_map``
        are dropped. Mutually exclusive with ``coef_labels`` /
        ``keep`` / ``drop`` / ``order`` — pass either the unified map
        or the legacy four-parameter spec.
    consistency_check : bool, default True
        When two or more columns are passed and their sample sizes
        differ, emit a ``UserWarning``. This sample-size comparison is
        the only check it controls. When the N-mismatch is intentional
        (IV first stage on a subsample, RD bandwidth restriction,
        etc.), explain it with ``notes=[...]`` and set
        ``consistency_check=False``. A note on its own documents the
        difference for the reader but does not silence the warning.
    estimate : str, optional
        Custom format string for the **top** (coefficient) line in
        each cell. Mirrors R ``modelsummary``'s ``estimate=`` argument.
        Placeholders: ``{estimate}``, ``{stars}``, ``{std_error}``,
        ``{t_value}``, ``{p_value}``, ``{conf_low}``, ``{conf_high}``.
        Default ``"{estimate}{stars}"``. Pass e.g. ``"{stars}{estimate}"``
        for stars-first, or ``"{estimate} ({std_error}){stars}"`` for an
        inline single-line cell.
    statistic : str, optional
        Custom format string for the **bottom** (statistic) line in
        each cell. Same placeholders as ``estimate``. Default depends
        on ``se_type``: ``"({std_error})"`` for ``se``, ``"[{conf_low},
        {conf_high}]"`` for ``ci``, etc. Pass e.g. ``"t={t_value},
        p={p_value}"`` for working-paper-style cells.
    notation : ``"stars"`` | ``"symbols"`` | tuple of 3 strings
        Family of significance markers used when ``stars=True``.
        ``"stars"`` (default) → ``("*", "**", "***")``;
        ``"symbols"`` → ``("†", "‡", "§")`` (AER / JPE alternative
        when stars conflict with footnote markers); a 3-tuple of
        custom strings is accepted, ordered low → high.
    apply_coef : callable, optional
        Apply an arbitrary transformation ``f(b)`` to each rendered
        coefficient. Generalises ``eform`` (which is shorthand for
        ``apply_coef=np.exp``). Useful for percentage transforms
        (``apply_coef=lambda b: 100*b``), log scales, or signed
        sqrt for distortion measures. Pair with ``apply_coef_deriv``
        for delta-method SE rescaling.
        Mutually exclusive with ``eform``.
    apply_coef_deriv : callable, optional
        Derivative ``f'(b)`` of the ``apply_coef`` callable. When
        provided, SEs are rescaled as ``|f'(b)| · SE(b)``. When omitted,
        SEs stay on the original scale and a footer warns the reader.
    escape : bool, default True
        Auto-escape user-supplied label strings (``coef_labels``,
        ``model_labels``, ``panel_labels``, ``dep_var_labels``,
        ``column_spanners`` labels, ``add_rows`` labels and values,
        ``title``) for the active output format (LaTeX / HTML).
        Pass ``escape=False`` when those strings already contain raw
        markup you want to preserve verbatim — e.g. math-mode
        coefficient names like ``"$\\beta_1$"``, or HTML tags like
        ``"<i>β</i>"``. Cell content (numeric estimates, computed
        stats) is unaffected; it never contains user-controlled
        metacharacters.
    tests : dict, optional
        Render hypothesis-test rows in the diagnostic strip below the
        stats block. Keys are display labels ("F-test x1=0",
        "Hansen J p-value", "Wald χ²"); values are sequences whose
        length equals ``n_models``. Each per-model entry can be:

        - ``(statistic, pvalue)`` tuple → ``"<stat>***"`` (stars from p)
        - bare ``pvalue`` float        → ``"<p>***"``
        - ``None`` / ``NaN``           → empty cell
        - any string                   → passed through as-is

        Stars honour the configured ``notation`` family for cross-table
        consistency. Closes the gap to Stata ``estadd scalar`` /
        ``test`` integration where reviewers expect Wald / Sargan /
        Hansen-J / first-stage F right under the main results block.
    fixef_sizes : bool, default False
        Auto-emit "# Firm: 1,234" / "# Year: 30" rows showing the
        number of distinct levels per fixed effect on the estimation
        sample. Available for ``sp.feols`` / ``sp.fepois`` / ``sp.feglm``
        fits with additive fixed effects and for the count models that
        record ``model_info['n_fe_levels']``. A model that absorbs fixed
        effects without recording their sizes (interacted effects such
        as ``a^b``) is named in a warning and gets no cell. Mirrors R
        fixest's ``etable(..., fixef_sizes=TRUE)``.
    vcov : str, optional
        Re-report the SE / t / p / CI columns under another ``vce=``
        (also accepted as ``vce=``): ``"HC1"`` / ``"robust"``, ``"HC3"``,
        ``"cluster state"``, or any kind the column's estimator offers.
        Each column is re-run through :func:`statspai.vcov`, so the numbers
        are what that estimator returns with ``vce=`` -- weights, fixed
        effects and the estimator's own sandwich (the ML sandwich for
        logit) included. Columns whose estimator does not offer the kind,
        or whose result cannot be re-run, keep their fit-time SEs and are
        listed in a ``UserWarning``.

        .. versionchanged:: 1.39.6
           Previously re-weighted ``data_info['X']`` and the residuals
           itself, which ignored regression weights and applied the
           least-squares formula to logit fits.
    transpose : bool, default False
        Render with axes swapped: rows become models, columns become
        variables. Single-panel only; multi-panel input or
        ``multi_se=`` is rejected with ``NotImplementedError`` to keep
        the layout pivot semantics tight. Currently supports text and
        HTML renderers.

    Returns
    -------
    RegtableResult
        Object with ``.to_text()``, ``.to_latex()``, ``.to_html()``,
        ``.to_markdown()``, ``.to_excel(filename)``, ``.to_word(filename)``,
        ``.to_dataframe()``, ``.to_dict()`` / ``.to_json()`` (agent-native),
        ``.save(filename)`` methods.
        Renders as rich HTML in Jupyter notebooks via ``_repr_html_()``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> m1 = sp.regress("log_wage ~ education", data=df)
    >>> m2 = sp.regress("log_wage ~ education + experience", data=df)
    >>> table = sp.regtable(m1, m2)
    >>> type(table).__name__
    'RegtableResult'
    >>> bool("education" in table.to_text().lower())
    True
    >>> sp.regtable(m1, m2, output="latex", filename="table1.tex")  # doctest: +SKIP

    Unified ``coef_map`` (rename + reorder + drop in one shot):

    >>> table2 = sp.regtable(m1, m2, coef_map={
    ...     "experience": "Experience",
    ...     "education": "Years of schooling",
    ... })
    >>> bool(table2.to_latex().strip())
    True

    Odds ratios via ``eform`` for a logit model:

    >>> lg = sp.logit("union ~ education", data=df)
    >>> type(sp.regtable(lg, eform=True)).__name__
    'RegtableResult'
    """
    if not args:
        raise DataInsufficient(
            "At least one model result is required.",
            recovery_hint="Pass one or more fitted model result objects.",
        )

    _VALID_OUTPUTS = {
        "text",
        "latex",
        "tex",
        "html",
        "markdown",
        "md",
        "quarto",
        "qmd",
        "word",
        "excel",
    }
    if output not in _VALID_OUTPUTS:
        raise MethodIncompatibility(
            f"output={output!r} is invalid. Must be one of: "
            f"{sorted(_VALID_OUTPUTS)}",
            recovery_hint="Choose a supported table output format.",
            diagnostics={"output": output},
        )

    if isinstance(se_type, str):
        se_type = se_type.lower()
    if se_type not in _VALID_SE_TYPES:
        raise MethodIncompatibility(
            f"se_type={se_type!r} is invalid. Must be one of: "
            f"{list(_VALID_SE_TYPES)}",
            recovery_hint=(
                "Use 'se', 't', 'p', 'ci', or 'none' for a coefficient-only " "table."
            ),
            diagnostics={"se_type": se_type},
        )

    # --- Resolve numeric precision (digits= is the int-flavoured alias) ---
    if digits is not None:
        if fmt is not None:
            raise MethodIncompatibility(
                f"Pass either fmt= or digits=, not both (got fmt={fmt!r}, "
                f"digits={digits!r}).",
                recovery_hint="Drop one; digits=3 is shorthand for fmt='%.3f'.",
                diagnostics={"fmt": repr(fmt), "digits": digits},
            )
        fmt = digits

    # --- Resolve journal template (sets defaults; explicit kwargs win) ---
    se_label_override: Optional[str] = None
    template_notes: List[str] = []
    if template is not None:
        preset = get_template(template)
        if star_levels is None:
            star_levels = tuple(preset["star_levels"])
        if stats is None:
            stats = list(preset["stats"])
        if fmt is None and preset.get("fmt") is not None:
            fmt = preset["fmt"]
        if se_type == "se":
            se_label_override = preset.get("se_label")
        # Footer notes from the template are appended *after* user notes,
        # except we skip the boilerplate "stars" / "SE in parentheses"
        # lines because the renderer emits those itself.
        for line in preset.get("notes_default", ()):
            low = line.lower()
            if "in parenthes" in low or "p<0" in low:
                continue
            template_notes.append(line)

    if star_levels is None:
        star_levels = (0.10, 0.05, 0.01)
    if fmt is None:
        fmt = AUTO

    # --- coef_map shortcut (mirrors R modelsummary's three-in-one) ----
    # When set, it simultaneously renames + reorders + drops via a single
    # ordered dict. Conflicts with the legacy keep/drop/order/coef_labels
    # parameters are rejected up front because resolving them is ambiguous
    # and silent precedence would surprise users.
    if labels is not None and not isinstance(labels, pd.DataFrame):
        raise MethodIncompatibility(
            f"labels must be the DataFrame the models were fit on; got "
            f"{type(labels).__name__}.",
            recovery_hint="Pass labels=df, or a dict through coef_labels=.",
        )
    if coef_map is not None:
        if labels is not None:
            raise MethodIncompatibility(
                "Pass either coef_map or labels, not both: coef_map names "
                "every row it keeps.",
                recovery_hint="Drop labels=, or use coef_labels= with it.",
            )
        if coef_labels is not None:
            raise MethodIncompatibility(
                "Pass either coef_map or coef_labels, not both. coef_map is "
                "the unified shortcut (rename + order + drop); coef_labels "
                "only renames.",
                recovery_hint="Use coef_map alone or coef_labels alone.",
            )
        if keep is not None or drop is not None or order is not None:
            raise MethodIncompatibility(
                "coef_map already defines the keep / order behaviour "
                "(via its insertion order and key set). Drop the explicit "
                "keep/drop/order arguments when using coef_map.",
                recovery_hint="Remove keep/drop/order when using coef_map.",
            )
        coef_labels = dict(coef_map)
        keep = list(coef_map.keys())
        order = list(coef_map.keys())

    # --- Detect panel structure ---
    # If first arg is a list, treat each positional arg as a panel
    if isinstance(args[0], list):
        raw_panels = list(args)
        flat_results = [r for raw in raw_panels for r in raw]
    else:
        raw_panels = [list(args)]
        flat_results = list(args)

    # Extract model data per panel
    panels: List[_PanelData] = []
    total_models = 0
    for raw in raw_panels:
        model_data_list = [_extract_model_data(r) for r in raw]
        panels.append(_PanelData(model_data_list))
        total_models += len(model_data_list)

    if labels is not None:
        from ..utils.labels import term_labels

        names: List[str] = []
        for r in flat_results:
            index = getattr(getattr(r, "params", None), "index", None)
            if index is not None:
                names.extend(str(v) for v in index)
        coef_labels = {**term_labels(names, labels), **(coef_labels or {})}

    # --- vcov= : re-report SE / t / p / CI under another vce= ----------
    # Runs after extraction so journal templates and other pre-extraction
    # logic stay untouched. Each column goes through sp.vcov (a re-run of
    # the estimator with vce= swapped); a column it cannot re-report keeps
    # its fit-time SEs and is named in a UserWarning.
    if vcov is not None:
        # A spelling no estimator knows is a typo: refuse it here rather
        # than keep every column's fit-time SEs under a warning.
        from ..core._vcov_spec import _SE_KIND_SYNONYMS, parse_se_request

        specs = vcov.values() if isinstance(vcov, dict) else [vcov]
        for spec in specs:
            if isinstance(spec, str):
                parse_se_request(
                    spec,
                    function="regtable(vcov=)",
                    supported=set(_SE_KIND_SYNONYMS.values()),
                    multiway=True,
                )
        _apply_vcov_to_panels(panels, flat_results, vcov)

    # --- transpose validation (must run BEFORE we lose multi-panel info) ----
    if transpose:
        if isinstance(args[0], list) and len(args) > 1:
            raise NotImplementedError(
                "transpose=True is single-panel only. Multi-panel "
                "input is rejected to keep the layout pivot semantics "
                "tight; render each panel as its own transposed table."
            )
        if multi_se:
            raise NotImplementedError(
                "transpose=True is incompatible with multi_se: extra "
                "SE specs are bracket-rendered below the primary SE in "
                "the conventional layout, and there is no equally clean "
                "convention for the transposed view."
            )

    # --- Resolve eform flags (one bool per flat model position) -------
    if isinstance(eform, bool):
        eform_flags = [eform] * total_models
    else:
        eform_seq = list(eform)
        if len(eform_seq) != total_models:
            raise MethodIncompatibility(
                f"eform list has {len(eform_seq)} entries but there are "
                f"{total_models} models.",
                recovery_hint="Pass one eform flag per model.",
                diagnostics={
                    "n_eform_flags": len(eform_seq),
                    "n_models": total_models,
                },
            )
        eform_flags = [bool(f) for f in eform_seq]
    # A fit that already reports ratios (rrr=True, irr=True) is not
    # exponentiated a second time.
    in_order = [m for panel in panels for m in panel.models]
    eform_flags = [f and m.ratio is None for f, m in zip(eform_flags, in_order)]

    # eform and apply_coef are mutually exclusive — both transform the
    # point estimate, and silently combining them would hide whichever
    # the user listed second.
    if apply_coef is not None and any(eform_flags):
        raise MethodIncompatibility(
            "eform and apply_coef both transform the coefficient. "
            "Pick one — eform=True is the canonical exp(b) shortcut "
            "for logit/poisson/cox; apply_coef accepts an arbitrary "
            "callable for percentage / log / signed-sqrt transforms.",
            recovery_hint="Use either eform or apply_coef, not both.",
        )

    # Validate template placeholders early — surface a KeyError at the
    # regtable() call site rather than buried inside the renderer.
    if estimate is not None or statistic is not None:
        _allowed_keys = {
            "estimate",
            "std_error",
            "t_value",
            "p_value",
            "conf_low",
            "conf_high",
            "stars",
        }
        for tmpl_name, tmpl in (("estimate", estimate), ("statistic", statistic)):
            if tmpl is None:
                continue
            try:
                tmpl.format_map({k: "" for k in _allowed_keys})
            except KeyError as exc:
                raise KeyError(
                    f"{tmpl_name}={tmpl!r} references unknown placeholder "
                    f"{exc.args[0]!r}. Allowed placeholders: "
                    f"{sorted(_allowed_keys)}."
                ) from exc

    # --- Consistency checks: warn on N-mismatch -----------------------
    # Mixed sample sizes across columns is a Reviewer red flag. We don't
    # *block* (sometimes mixing is intentional — IV first stage on a
    # subsample, RD bandwidth restriction); we warn so the user puts an
    # explicit footnote.
    if consistency_check and total_models >= 2:
        ns = []
        for p in panels:
            for m in p.models:
                n_val = m.stats.get("N")
                if n_val is not None:
                    try:
                        ns.append(int(n_val))
                    except (TypeError, ValueError):
                        pass
        if len(ns) >= 2 and (max(ns) - min(ns) > 0):
            warnings.warn(
                f"Sample sizes differ across columns (range "
                f"{min(ns):,}–{max(ns):,}). If this is intentional (e.g. "
                f"IV first stage on a subsample), explain it in a footnote "
                f"via notes=[...] and pass consistency_check=False to "
                f"silence this warning (notes= alone does not, and "
                f"consistency_check governs only this sample-size check); "
                f"otherwise re-fit on a common sample.",
                UserWarning,
                stacklevel=2,
            )

    # Default model labels
    if model_labels is None:
        model_labels = [f"({i + 1})" for i in range(total_models)]
    elif len(model_labels) != total_models:
        raise MethodIncompatibility(
            f"model_labels has {len(model_labels)} entries but "
            f"there are {total_models} models.",
            recovery_hint="Pass one model label per model column.",
            diagnostics={
                "n_model_labels": len(model_labels),
                "n_models": total_models,
            },
        )

    # Validate dep_var_labels length
    if dep_var_labels is not None and len(dep_var_labels) != total_models:
        raise MethodIncompatibility(
            f"dep_var_labels has {len(dep_var_labels)} entries but "
            f"there are {total_models} models.",
            recovery_hint="Pass one dependent-variable label per model column.",
            diagnostics={
                "n_dep_var_labels": len(dep_var_labels),
                "n_models": total_models,
            },
        )

    # --- Auto-extract diagnostic rows ----------------------------------
    if diagnostics in (False, "off"):
        auto_rows: Dict[str, List[str]] = {}
    else:
        auto_rows = dict(extract_diagnostic_rows(flat_results))

    # Merge: user's add_rows wins on collisions, auto rows fill gaps.
    # Backwards-compat: if user supplies the legacy "Fixed Effects" row,
    # suppress the auto-emitted per-variable FE rows ("Firm FE", "Year FE",
    # …) so old tables don't suddenly show a single row + auto rows stacked.
    user_rows = dict(add_rows) if add_rows else {}
    if "Fixed Effects" in user_rows:
        auto_rows = {k: v for k, v in auto_rows.items() if not k.endswith(" FE")}
    merged_add_rows: Dict[str, List[str]] = {}
    for label, vals in auto_rows.items():
        if label not in user_rows:
            merged_add_rows[label] = list(vals)
    for label, vals in user_rows.items():
        merged_add_rows[label] = list(vals)

    # --- fixef_sizes: emit "# <FE>: count" rows ------------------------
    # Reads ``model_info['n_fe_levels']`` (a dict of FE-name → integer
    # count) per model, or the absorbed effects a feols / fepois / feglm
    # fit keeps; a model with fixed effects and no count is named in a
    # warning. Mirrors R fixest's ``fixef_sizes = TRUE``.
    if fixef_sizes:
        fe_size_rows = _build_fe_size_rows(flat_results)
        for label, vals in fe_size_rows.items():
            if label not in merged_add_rows:
                merged_add_rows[label] = vals

    # --- tests=: render hypothesis-test footer rows --------------------
    tests_rows_norm: List[Tuple[str, List[str]]] = []
    if tests:
        tests_rows_norm = _resolve_tests(
            tests,
            total_models,
            # Hypothesis-test statistics (F, chi2, J) are summary statistics
            # on their own scale, not coefficients - they follow
            # ``stats_fmt`` rather than the coefficient precision.
            fmt=stats_fmt,
            stars=stars,
            star_levels=star_levels,
            notation=notation,
        )

    # --- Resolve multi_se -----------------------------------------------
    multi_se_norm = _resolve_multi_se(multi_se, total_models)

    # --- Resolve reproducibility note -----------------------------------
    final_notes = list(notes) if notes else []
    final_notes.extend(template_notes)
    if repro:
        repro_kwargs = dict(repro) if isinstance(repro, dict) else {}
        repro_note = build_repro_note(**repro_kwargs)
        if repro_note:
            final_notes.append(repro_note)

    # --- labels shared by several coefficients: one row ----------------
    # esttab's ``rename()`` merges two coefficients that map to the same
    # name into one row; ``coef_labels`` / ``coef_map`` used to print the
    # label twice, each row filled in different columns.
    if coef_labels:
        coef_labels = _merge_shared_labels(
            panels,
            multi_se_norm,
            dict(coef_labels),
            keep=list(keep) if keep else None,
            drop=set(drop) if drop else set(),
            order=list(order) if order else None,
        )

    result = RegtableResult(
        panels=panels,
        panel_labels=panel_labels,
        model_labels=model_labels,
        dep_var_labels=dep_var_labels,
        coef_labels=coef_labels,
        keep=list(keep) if keep else None,
        drop=list(drop) if drop else None,
        order=list(order) if order else None,
        se_type=se_type,
        stars=stars,
        star_levels=tuple(star_levels),
        fmt=fmt,
        se_fmt=se_fmt,
        stats_fmt=stats_fmt,
        title=title,
        notes=final_notes,
        add_rows=merged_add_rows,
        stats=list(stats) if stats else None,
        output=output,
        alpha=alpha,
        multi_se=multi_se_norm,
        se_label=se_label_override,
        template=template,
        quarto_label=quarto_label,
        quarto_caption=quarto_caption,
        eform_flags=eform_flags,
        column_spanners=list(column_spanners) if column_spanners else None,
        estimate_template=estimate,
        statistic_template=statistic,
        notation=notation,
        apply_coef=apply_coef,
        apply_coef_deriv=apply_coef_deriv,
        escape=escape,
        tests_rows=tests_rows_norm,
        transpose=transpose,
        rules=rules,
    )

    # --- Output handling ---
    # Do NOT auto-print: Jupyter renders via _repr_html_, REPL via __repr__.
    # Scripts that want the rendered text should `print(regtable(...))`.
    if filename:
        result.save(filename)
    elif output in ("word", "excel"):
        warnings.warn(
            f"output='{output}' requires a filename. "
            f"Use filename='table.{'docx' if output == 'word' else 'xlsx'}'"
        )

    return result


# ═══════════════════════════════════════════════════════════════════════════
# ``MeanComparisonResult`` / ``mean_comparison`` moved to
# ``mean_comparison.py`` (was 510 lines wedged at the tail of this file).
# Re-export here so existing
# ``from statspai.output.regression_table import MeanComparisonResult``
# imports keep working unchanged.
# ═══════════════════════════════════════════════════════════════════════════

from .mean_comparison import MeanComparisonResult, mean_comparison  # noqa: E402,F401
