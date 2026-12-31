"""
Utility functions for formula parsing and data processing
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from patsy import dmatrices

from ._formula_columns import refuse_object_columns, warn_empty_terms
from ._formula_dtypes import (
    coerce_formula_value_columns,
    float_generated_term_columns,
    formula_factor_codes,
    warn_wrapped_integer_columns,
)
from ._formula_splines import bs, cc, center, cr, ns, poly, scale, standardize, te

_BARE_NAME_RE = re.compile(r"^[^\W\d]\w*$")

# Functions a formula may call without the ``np.`` prefix, so that a formula
# written for R or Stata (``log(wage) ~ educ + sqrt(exper)``) reads the same
# here. A data column of the same name takes precedence, as in patsy.
_FORMULA_FUNCTIONS: Dict[str, Any] = {
    "np": np,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "log1p": np.log1p,
    "exp": np.exp,
    "sqrt": np.sqrt,
    # R's orthogonal polynomials and natural splines, memorised on the
    # estimation sample (core/_formula_splines.py)
    "poly": poly,
    "ns": ns,
    # the standard deviation of R's scale() has the divisor n - 1
    "scale": scale,
    "center": center,
    "standardize": standardize,
    # patsy's smooths, with the knots read off the observed rows
    "bs": bs,
    "cr": cr,
    "cc": cc,
    "te": te,
}


_R_FACTOR_CALL = re.compile(r"(?<![\w.])(?:as\.)?factor\(")


def r_formula_idioms(formula: str, fixest_fe: bool = False) -> str:
    """Read a formula written the way R writes it.

    Three spellings are translated before the formula reaches the parser:

    * ``factor(x)`` and ``as.factor(x)`` become ``C(x)``. They are how R
      marks a categorical term; the coefficient labels are the house ones
      (``C(x)[T.2]``), so ``sp.test``, ``sp.margins`` and the table
      builders read them without knowing where the formula came from.
    * ``^`` inside ``I(...)`` becomes ``**``, see
      :func:`_caret_as_power_in_identity`.
    * a name in backticks becomes ``Q("name")``, see
      :func:`backticks_to_q`.

    Stata's factor-variable terms (``i.g##c.x``, ``ib2.g``, ``c.x#c.x``)
    are translated as ``sp.from_stata`` translates them, see
    :mod:`statspai.core._stata_formula`. A time-series term (``L.x``) needs
    the data and is resolved by :func:`create_design_matrices`; here it is
    refused with the spelling that works.

    ``fixest_fe=True`` (the fixest layer) leaves the fixed-effects part of
    ``y ~ x | fe`` untranslated: there ``i.f#c.x`` is an absorbed varying
    slope (``reghdfe absorb(i.f#c.x)``), not a regressor.
    """
    from ._stata_formula import has_stata_ts_terms, stata_factor_syntax

    if has_stata_ts_terms(formula):
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"{formula!r} uses a Stata time-series operator (L. / F. / D.), "
            "which this estimator's formula parser does not resolve",
            recovery_hint="Make the column first, e.g. df['x_L1'] = "
            "sp.lag(df, 'x', id='unit', time='period'), and name it in the "
            "formula; or use an estimator that resolves L.x after "
            "sp.xtset (sp.regress, sp.logit, sp.glm ...).",
        )
    formula = stata_factor_syntax(formula, fixest_fe=fixest_fe)
    if "`" in formula:
        formula = backticks_to_q(formula)
    if "factor(" in formula:
        formula = _R_FACTOR_CALL.sub("C(", formula)
    return _caret_as_power_in_identity(formula)


_Q_NAME = re.compile(r"""^Q\(\s*(["'])(.*)\1\s*\)$""")


def unquote_name(term: str) -> str:
    """The column a quoted term names: ``Q("my col")`` or `` `my col` ``.

    Anything else is returned unchanged. For the parsers that read column
    names only (fixed effects, the variable of a smooth).
    """
    term = term.strip()
    if len(term) >= 2 and term[0] == term[-1] == "`":
        return term[1:-1]
    match = _Q_NAME.match(term)
    if match and match.group(1) not in match.group(2).replace(
        "\\" + match.group(1), ""
    ):
        return (
            match.group(2)
            .replace("\\" + match.group(1), match.group(1))
            .replace("\\\\", "\\")
        )
    return term


def backticks_to_q(formula: str) -> str:
    """Rewrite R's backtick-quoted names as ``Q("name")``.

    R writes a column whose name is not an identifier between backticks,
    as in a formula with the terms In-game Purchases and Side-quest
    Engagement. The parser reads the same thing as
    ``Q("In-game Purchases")``, so the backticks are translated and
    everything downstream (term names, ``sp.test``, tables) sees the one
    spelling. Backticks inside a quoted string are left alone.
    """
    out: List[str] = []
    i, n = 0, len(formula)
    quote = ""
    while i < n:
        ch = formula[i]
        if quote:
            out.append(ch)
            if ch == quote:
                quote = ""
            i += 1
        elif ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
        elif ch == "`":
            end = formula.find("`", i + 1)
            if end == -1:
                from ..exceptions import MethodIncompatibility

                raise MethodIncompatibility(
                    f"Formula {formula!r} has an unmatched backtick.",
                    recovery_hint=(
                        "Quote a column name on both sides: `my column`, "
                        'or write Q("my column").'
                    ),
                    diagnostics={"formula": formula},
                )
            name = formula[i + 1 : end].replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'Q("{name}")')
            i = end + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _caret_as_power_in_identity(formula: str) -> str:
    """Read ``^`` inside ``I(...)`` as a power, the way R does.

    ``I(exper^2)`` is how R (and anyone coming from it) writes a squared
    term. patsy hands the inside of ``I()`` to Python, where ``^`` is
    bitwise XOR, so the term used to fail with a message about ``xor`` on a
    float array. Inside ``I()`` the caret has no formula meaning, and XOR of
    two regressors is not something a regression formula asks for, so it is
    rewritten to ``**``. Outside ``I()`` the caret keeps patsy's meaning
    (``(a + b)^2`` expands interactions) and is left alone.
    """
    if "^" not in formula or "I(" not in formula:
        return formula
    out: List[str] = []
    i, n = 0, len(formula)
    while i < n:
        ch = formula[i]
        starts = (
            ch == "I"
            and formula.startswith("I(", i)
            and (i == 0 or not (formula[i - 1].isalnum() or formula[i - 1] in "_."))
        )
        if not starts:
            out.append(ch)
            i += 1
            continue
        depth, j = 0, i + 1
        while j < n:
            if formula[j] == "(":
                depth += 1
            elif formula[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append(formula[i : j + 1].replace("^", "**"))
        i = j + 1
    return "".join(out)


def formula_eval_env() -> Any:
    """The namespace in which every StatsPAI formula is evaluated."""
    from patsy import EvalEnvironment

    from ._factor_levels import C

    return EvalEnvironment([{**_FORMULA_FUNCTIONS, "C": C}])


_PATSY_BUILTINS = frozenset(
    {
        "C", "I", "Q", "Treatment", "Sum", "Poly", "Helmert", "Diff",
        "center", "standardize", "scale", "bs", "cr", "cc", "te",
        "True", "False", "None", "and", "or", "not", "in", "is", "if", "else",
    }
)  # fmt: skip
_QUOTED_NAME_RE = re.compile(r"""\bQ\(\s*(["'])(.*?)\1\s*\)""")
_STRING_LITERAL_RE = re.compile(r"""(["'])(?:\\.|(?!\1).)*\1""")
# a bare name that is neither called (``f(``) nor a keyword (``reference=``)
_IDENTIFIER_RE = re.compile(r"(?<![\w.])([^\W\d]\w*)\b(?![\w.]*\s*\()(?!\s*=(?!=))")
# patsy: "name 'x' is not defined" / "no data named 'x'"; formulaic (pyfixest):
# "`x` is not present in the dataset"
_NAME_ERROR_RE = re.compile(
    r"""name '([^']+)' is not defined|no data named '([^']+)'"""
    r"""|`([^`]+)` is not present in the dataset"""
)


def _formula_name_error(error: BaseException) -> Optional[str]:
    """The name an evaluation failure could not resolve, if it was a lookup."""
    seen = set()
    exc: Optional[BaseException] = error
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, NameError):
            name = getattr(exc, "name", None)
            if name:
                return str(name)
            hit = _NAME_ERROR_RE.search(str(exc))
            if hit:
                return next(g for g in hit.groups() if g)
        exc = exc.__cause__ or exc.__context__
    hit = _NAME_ERROR_RE.search(str(error))
    if hit:
        return next(g for g in hit.groups() if g)
    return None


def formula_unknown_columns(formula: str, data: pd.DataFrame) -> List[str]:
    """Names a formula reads as data columns that ``data`` does not have.

    Bare identifiers that are not called as functions, plus the contents
    of ``Q("...")``; names of the formula namespace (``log``, ``np`` ...)
    and patsy's own helpers are not columns.  Order of first appearance.
    """
    cols = set(map(str, data.columns))
    found: List[str] = []
    for match in _QUOTED_NAME_RE.finditer(formula):
        found.append(match.group(2))
    bare = _STRING_LITERAL_RE.sub(" ", _QUOTED_NAME_RE.sub(" ", formula))
    for match in _IDENTIFIER_RE.finditer(bare):
        name = match.group(1)
        if name in _FORMULA_FUNCTIONS or name in _PATSY_BUILTINS:
            continue
        found.append(name)
    out: List[str] = []
    for name in found:
        if name not in cols and name not in out:
            out.append(name)
    return out


def raise_if_formula_names_missing(
    formula: str,
    data: pd.DataFrame,
    error: Optional[BaseException] = None,
    *,
    context: Optional[str] = None,
) -> None:
    """Raise :class:`~statspai.exceptions.ColumnNotFound` for unknown columns.

    Called where a formula is turned into a design matrix.  With ``error``
    (the exception patsy raised) it fires only when the failure was a name
    lookup for something used as a variable, not a misspelled function
    (``lg(x)``), so other evaluation errors keep their own message.
    Without ``error`` it is a pre-flight check on the formula text.
    """
    from ..exceptions import ColumnNotFound

    if error is not None:
        name = _formula_name_error(error)
        if name is None or re.search(
            r"(?<![\w.])" + re.escape(name) + r"\s*\(", formula
        ):
            return
    missing = formula_unknown_columns(formula, data)
    if (
        error is not None
        and name is not None
        and name not in missing
        and name not in set(map(str, data.columns))
    ):
        missing.append(name)
    if not missing:
        return
    extra: Dict[str, Any] = {"formula": formula}
    if error is not None:
        extra["parser_error"] = f"{type(error).__name__}: {str(error)[:300]}"
    exc = ColumnNotFound.from_missing(
        missing,
        list(data.columns),
        context=context,
        extra_diagnostics=extra,
    )
    # Not chained to the parser's error: patsy's NameError keeps its
    # evaluation frame, whose variable lookup raises KeyError when a
    # traceback formatter lists the frame's names for a suggestion
    # (exceptiongroup on Python 3.10), and the report itself then fails.
    raise exc from None


def evaluate_formula_expression(expr: str, data: pd.DataFrame) -> pd.Series:
    """One formula expression (``np.log(wage)``, ``I(a / b)``) as a column.

    Rows on which it cannot be evaluated are missing in the result. An
    expression that expands to several columns (``C(g)``, ``a * b``) is
    refused: an outcome or an endogenous regressor is a single variable.
    """
    from patsy import NAAction, dmatrix

    from ..exceptions import MethodIncompatibility

    code = "0 + " + r_formula_idioms(expr)
    frame = _coerce_string_extension_dtypes(data, code)
    try:
        design = dmatrix(
            code,
            frame,
            eval_env=formula_eval_env(),
            return_type="dataframe",
            NA_action=NAAction(on_NA="drop"),
        )
    except Exception as exc:
        raise_if_formula_names_missing(expr, frame, exc)
        raise MethodIncompatibility(
            f"Could not evaluate {expr!r} on the data: {exc}",
            recovery_hint=(
                "Check the column names; log, exp, sqrt and np.<function> "
                "are available, and arithmetic goes inside I(...)."
            ),
            diagnostics={"expression": expr},
        ) from exc
    if design.shape[1] != 1:
        raise MethodIncompatibility(
            f"{expr!r} expands to {design.shape[1]} columns "
            f"({list(design.columns)}); a single variable is needed here.",
            recovery_hint="Create the variable as a column first.",
            diagnostics={"expression": expr},
        )
    return design.iloc[:, 0].astype(float).reindex(data.index)


def label_columns(data: Any, names: Any) -> List[str]:
    """Regressor names whose column holds category labels, not numbers.

    Text, object and ``category`` columns. An estimator that builds its
    design with ``data[v].astype(float)`` read a column of digit labels
    (Fama-French industry ``"1"`` ... ``"48"``, SIC codes kept as text) as
    one continuous regressor without a word, and failed on letters. patsy,
    statsmodels and R expand such a column into indicators; so do the
    estimators that route it through their formula path. Booleans are 0/1
    and are not listed.
    """
    if not isinstance(data, pd.DataFrame):
        return []
    out: List[str] = []
    for v in names or []:
        if not isinstance(v, str) or v not in data.columns:
            continue
        col = data[v]
        if isinstance(col, pd.DataFrame):
            continue
        dtype = col.dtype
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
            continue
        if isinstance(dtype, pd.CategoricalDtype):
            out.append(v)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            # an object column of plain numbers keeps its numeric reading
            kind = pd.api.types.infer_dtype(col, skipna=True)
            if kind not in (
                "integer",
                "floating",
                "mixed-integer-float",
                "decimal",
                "boolean",
                "empty",
            ):
                out.append(v)
    return out


def refuse_label_columns(data: Any, names: Any, *, function: str) -> None:
    """Raise when a regressor list names a column of category labels.

    For the column-list entry points (``y=`` / ``x=``) that have no factor
    expansion: casting the labels to float would fit an industry code as a
    number.
    """
    found = label_columns(data, names)
    if not found:
        return
    from ..exceptions import MethodIncompatibility

    raise MethodIncompatibility(
        f"{function}: regressor column(s) {found} hold category labels "
        "(text or category dtype), not numbers; reading them as one "
        "numeric regressor would treat the codes as quantities.",
        recovery_hint=(
            "Pass a formula with C(name) to expand the column into "
            "indicators, add the indicators yourself (pd.get_dummies), or "
            "convert the column to numbers if it really is a quantity."
        ),
        diagnostics={"label_columns": found},
    )


def formula_to_columns(
    formula: str, data: pd.DataFrame
) -> Tuple[pd.DataFrame, str, List[str]]:
    """Evaluate ``y ~ terms`` and return ``(frame, y_name, x_names)``.

    For estimators that work from column names: the transformed outcome and
    every built regressor (``np.log(x)``, ``I(x**2)``, ``C(g)``, ``a:b``)
    become columns of a copy of ``data``, restricted to the rows on which
    the formula could be evaluated. The intercept is not among ``x_names``.
    """
    if data.index.is_unique:
        y_df, X_df = create_design_matrices(formula, data)
        frame = data.loc[X_df.index].copy()
    else:
        # the rows kept are looked up by label, so repeated labels (stacked
        # files) would each return every row that shares them
        y_df, X_df = create_design_matrices(formula, data.reset_index(drop=True))
        frame = data.iloc[np.asarray(X_df.index, dtype=int)].copy()
    y_name = str(y_df.columns[0])
    frame[y_name] = np.asarray(y_df.iloc[:, 0], dtype=float)
    x_names = [str(c) for c in X_df.columns if c != "Intercept"]
    for col in x_names:
        frame[col] = np.asarray(X_df[col], dtype=float)
    return frame, y_name, x_names


def _split_additive_formula_terms(part: str) -> List[str]:
    """Split simple ``+`` formulas, preserving common intercept controls."""
    normalized = re.sub(r"(?<!^)\s*-\s*(?=[01](?:\b|$))", "+-", part)
    terms: List[str] = []
    for raw in normalized.split("+"):
        term = raw.strip()
        if not term:
            continue
        compact = re.sub(r"\s+", "", term)
        # ``- 0`` removes "no intercept", i.e. it is ``+ 1`` (R, patsy)
        if compact in {"1", "+1", "-0"}:
            terms.append("1")
        elif compact == "-1":
            terms.append("-1")
        elif compact in {"0", "+0"}:
            terms.append("0")
        else:
            terms.append(term)
    return terms


def _try_simple_numeric_design_matrices(
    formula: str,
    data: pd.DataFrame,
    return_type: str = "dataframe",
) -> Optional[Tuple[Any, Any]]:
    """Fast path for plain numeric additive formulas.

    Patsy remains the compatibility path for categorical transforms,
    interactions, functions, quoting, and any non-numeric column. The common
    benchmark/user path ``y ~ x1 + x2`` can be built directly with the same
    column names, intercept convention, and NA-drop row index.
    """
    if return_type not in {"dataframe", "array"}:
        return None
    if formula.count("~") != 1 or "|" in formula:
        return None

    lhs, rhs = (part.strip() for part in formula.split("~", 1))
    if not _BARE_NAME_RE.match(lhs) or lhs not in data.columns:
        return None
    if not rhs:
        return None

    # Reject Patsy syntax and non-bare column names. A leading '-' is only
    # supported for the intercept-removal idiom, not variable subtraction.
    if re.search(r"[():*/\[\]{}]", rhs):
        return None
    if not re.fullmatch(r"[\w\s+\-]+", rhs):
        return None

    intercept = True
    rhs_terms = [
        term.strip()
        for term in re.sub(r"(?<!^)-", "+-", rhs).split("+")
        if term.strip()
    ]
    x_names: List[str] = []
    seen = set()
    for term in rhs_terms:
        term = re.sub(r"\s+", "", term)
        # read left to right, as R and patsy do: ``x - 1 + 1`` keeps the
        # intercept, ``1 + x - 1`` drops it, and ``- 0`` means ``+ 1``
        if term in {"1", "+1", "-0"}:
            intercept = True
            continue
        if term in {"0", "+0", "-1"}:
            intercept = False
            continue
        if term.startswith("-"):
            return None
        if not _BARE_NAME_RE.match(term) or term not in data.columns:
            return None
        if term in seen:
            continue
        if not pd.api.types.is_numeric_dtype(data[term]):
            return None
        x_names.append(term)
        seen.add(term)

    if not x_names and not intercept:
        return None
    if not pd.api.types.is_numeric_dtype(data[lhs]):
        return None

    col_arrays = [
        data[col].to_numpy(dtype=float, na_value=np.nan, copy=False)
        for col in [lhs] + x_names
    ]
    complete = np.ones(len(data), dtype=bool)
    for col_arr in col_arrays:
        complete &= ~np.isnan(col_arr)
    if not bool(complete.any()):
        return None
    all_complete = bool(complete.all())
    if all_complete:
        index = data.index
    else:
        index = data.index[complete]

    y_values = col_arrays[0] if all_complete else col_arrays[0][complete]
    y_arr = y_values.reshape(-1, 1)
    x_cols: List[str] = []
    n_rows = y_arr.shape[0]
    n_cols = int(intercept) + len(x_names)
    X_arr = np.empty((n_rows, n_cols), dtype=float)
    offset = 0
    if intercept:
        X_arr[:, 0] = 1.0
        x_cols.append("Intercept")
        offset = 1
    if x_names:
        for pos, col_arr in enumerate(col_arrays[1:], start=offset):
            X_arr[:, pos] = col_arr if all_complete else col_arr[complete]
        x_cols.extend(x_names)

    if return_type == "array":
        return y_arr, X_arr
    y_df = pd.DataFrame(y_arr, columns=[lhs], index=index)
    X_df = pd.DataFrame(X_arr, columns=x_cols, index=index)
    return y_df, X_df


def bar_block(formula: Any) -> Optional[str]:
    """Text after the first top-level ``|`` of a formula, else ``None``.

    A bar inside parentheses, brackets or quotes is part of a term
    (``I(a | b)``, ``Q("a|b")``) and does not count.
    """
    if not isinstance(formula, str):
        return None
    depth, quote = 0, ""
    for i, char in enumerate(formula):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"`":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "|" and depth == 0:
            return formula[i + 1 :].strip()
    return None


def refuse_bar_block(formula: Any, function: str, recovery_hint: str) -> None:
    """Refuse a ``| ...`` block in an estimator that has no use for one.

    :func:`parse_formula` files the block under ``fixed_effects``. A caller
    that never reads that entry fits the model without it, so the user gets
    the estimate of a different specification with nothing to show for it.
    """
    block = bar_block(formula)
    if block is None:
        return
    from ..exceptions import MethodIncompatibility

    raise MethodIncompatibility(
        f"{function}: the formula {formula!r} has fixed effects after the bar "
        f"({block!r}), which {function} does not absorb.",
        recovery_hint=recovery_hint,
        diagnostics={"formula": formula, "bar_block": block},
    )


def _drops_intercept(part: str) -> bool:
    """Whether the terms ``part`` remove the constant (``- 1``, ``+ 0``)."""
    flat, depth = [], 0
    for ch in part:  # only signs outside parentheses separate terms
        depth -= ch in ")]}"
        if depth == 0:
            flat.append(ch)
        depth += ch in "([{"
    kept = True
    for sign, term in re.findall(r"([+-]?)\s*([^+-]*)", "".join(flat)):
        if term.strip() in ("0", "1"):
            # the last one written decides, as in R and patsy
            kept = (term.strip() == "1") != (sign == "-")
    return not kept


def formula_has_constant(formula: Any, x_names: List[str], function: str) -> bool:
    """Whether a formula fit has a constant: False after ``- 1`` or ``+ 0``.

    For estimators that add the constant themselves and can leave it out.
    A formula without a constant and without a regressor is refused.
    """
    if not isinstance(formula, str) or not _drops_intercept(formula.split("~", 1)[-1]):
        return True
    if not x_names:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"{function}: the formula {formula!r} has neither a constant nor a "
            "regressor.",
            recovery_hint="Add a regressor, or write 'y ~ 1'.",
            diagnostics={"formula": formula},
        )
    return False


def refuse_no_intercept(
    formula: Any, function: str, recovery_hint: str = "Drop '- 1' / '+ 0'."
) -> None:
    """Refuse ``y ~ x - 1`` in an estimator that always has a constant.

    A caller that reads only the names of the regressors would fit the model
    with a constant and say nothing. Every part of a ``|`` formula is read.
    """
    if not isinstance(formula, str):
        return
    if not any(_drops_intercept(p) for p in formula.split("~", 1)[-1].split("|")):
        return
    from ..exceptions import MethodIncompatibility

    raise MethodIncompatibility(
        f"{function}: the formula {formula!r} removes the constant, and "
        f"{function} always estimates one.",
        recovery_hint=recovery_hint,
        diagnostics={"formula": formula},
    )


def parse_formula(formula: str) -> Dict[str, Any]:
    """
    Parse econometric formula into components

    Supports formulas like:
    - "y ~ x1 + x2"  (basic regression)
    - "y ~ x1 + x2 | fe1 + fe2"  (fixed effects)
    - "y ~ (x1 ~ z1 + z2) + x3"  (instrumental variables)

    Parameters
    ----------
    formula : str
        Formula string

    Returns
    -------
    Dict[str, Any]
        Parsed formula components
    """
    result: Dict[str, Any] = {
        "dependent": None,
        "exogenous": [],
        "endogenous": [],
        "instruments": [],
        "fixed_effects": [],
        "has_constant": True,
    }

    if "`" in formula:
        formula = backticks_to_q(formula)

    # Split by | for fixed effects
    if "|" in formula:
        main_formula, fe_part = formula.split("|", 1)
        result["fixed_effects"] = [unquote_name(var) for var in fe_part.split("+")]
    else:
        main_formula = formula

    # Split dependent and independent variables
    if "~" not in main_formula:
        raise ValueError(
            "Formula must contain '~' to separate dependent and "
            "independent variables"
        )

    dependent_part, independent_part = main_formula.split("~", 1)
    result["dependent"] = dependent_part.strip()

    # Parse instrumental variables (in parentheses)
    iv_pattern = r"\(([^)]+)\)"
    iv_matches = re.findall(iv_pattern, independent_part)

    if iv_matches:
        for iv_spec in iv_matches:
            if "~" in iv_spec:
                endog, instruments = iv_spec.split("~", 1)
                result["endogenous"].extend([var.strip() for var in endog.split("+")])
                result["instruments"].extend(
                    [var.strip() for var in instruments.split("+")]
                )
            else:
                result["exogenous"].extend([var.strip() for var in iv_spec.split("+")])

        # Remove IV specifications from independent part
        independent_part = re.sub(iv_pattern, "", independent_part)

    # Parse remaining exogenous variables
    remaining_vars = _split_additive_formula_terms(independent_part)
    result["exogenous"].extend(remaining_vars)

    # Check for constant term: the last of ``1`` / ``-1`` / ``0`` decides,
    # as in R and patsy (``x - 1 + 1`` keeps the intercept)
    for var in result["exogenous"]:
        if var == "1":
            result["has_constant"] = True
        elif var in ("-1", "0"):
            result["has_constant"] = False
    result["exogenous"] = [
        var for var in result["exogenous"] if var not in ("1", "-1", "0")
    ]

    return result


def _coerce_string_extension_dtypes(
    data: pd.DataFrame, formula: Any = None, undecided: str = "drop"
) -> pd.DataFrame:
    """Cast pandas string-extension columns to ``object`` for patsy.

    pandas >= 3.0 makes ``StringDtype`` the default for text columns. patsy's
    categorical sniffer calls ``np.issubdtype(col.dtype, np.bool_)``, which
    raises ``TypeError: Cannot interpret '<StringDtype(...)>' as a data type``
    on any pandas extension dtype. Casting the offending columns back to
    ``object`` restores the pandas < 3.0 code path (object -> categorical) with
    identical downstream design matrices. Numeric / bool / datetime columns are
    left untouched, and the frame is copied only when a conversion is needed.

    With ``formula`` (a formula string or a patsy ``DesignInfo``), the
    integer columns that a generated term such as ``I(x**3)`` reads are cast
    to ``float64`` as well (:func:`float_generated_term_columns`).

    pandas nullable numeric / boolean columns (``Int64``, ``boolean``) fail
    in the same sniffer and are cast to numpy types
    (:func:`~statspai.core._formula_columns.numpy_nullable_columns`).

    Rows on which a comparison of the formula reads a missing value leave
    with the other incomplete rows
    (:func:`~statspai.core._formula_missing.undecided_rows`);
    ``undecided="keep"`` is for callers that count rows by position.
    """
    from ._formula_columns import numpy_nullable_columns
    from ._formula_missing import drop_undecided_rows

    if formula is not None and undecided == "drop":
        data = drop_undecided_rows(data, formula)

    offenders = {}
    for col in data.columns:
        dtype = data[col].dtype
        if isinstance(dtype, pd.StringDtype) or (
            pd.api.types.is_extension_array_dtype(dtype)
            and pd.api.types.is_string_dtype(dtype)
        ):
            offenders[col] = data[col].astype(object)
    if offenders:
        data = data.assign(**offenders)
    data = numpy_nullable_columns(data, formula)
    data = _widen_narrow_integers(data)
    if formula is not None:
        from ._formula_dtypes import refuse_datetime_formula_columns

        refuse_datetime_formula_columns(data, formula)
        # integer arithmetic inside I(...) wraps around even in int64
        data = float_generated_term_columns(data, formula)
    return data


def _widen_narrow_integers(data: pd.DataFrame) -> pd.DataFrame:
    """Cast ``int8`` / ``int16`` / ``int32`` (and unsigned) columns to ``int64``.

    ``pd.read_stata`` and ``pd.read_parquet`` keep the storage type of the
    file, so a Stata ``int`` arrives as ``int16``. numpy arithmetic stays in
    that type and wraps around without a warning: ``I(x**2)`` on an ``int16``
    column with values above 181 is a column of garbage, and the regression
    built on it has no error to show for it. Stata and R do arithmetic in
    double precision, so the same formula there is right. ``int64`` keeps the
    names of ``C(x)`` levels unchanged (a cast to float would rename ``T.2``
    to ``T.2.0``). A column that only holds -1, 0 and 1 cannot overflow in
    a product or a power and is left as it is, so the indicator columns of a
    large frame are not copied; the frame itself is copied only when a
    column is widened.
    """
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        return data
    narrow = {}
    for col, dtype in data.dtypes.items():
        if not (
            isinstance(dtype, np.dtype) and dtype.kind in "iu" and dtype.itemsize < 8
        ):
            continue
        values = data[col].to_numpy()
        if values.size and (values.max() > 1 or values.min() < -1):
            narrow[col] = values.astype(np.int64)
    if narrow:
        data = data.assign(**narrow)
    return data


# terms computed from the whole column, not row by row
_READS_ALL_ROWS = re.compile(
    r"(?<![\w.])(?:poly|ns|bs|cr|cc|te|center|standardize|scale)\("
    r"|\.(?:mean|std|var|median|min|max|sum|quantile)\("
)


def _complete_cases_for_factors(formula: str, data: pd.DataFrame) -> pd.DataFrame:
    """Drop the rows that listwise deletion will drop before the levels of
    a categorical term are read.

    patsy takes the levels of ``C(g)`` from every row in which ``g`` is
    observed, also the rows it then drops because another variable is
    missing. A level that occurs only in such rows became the reference
    category of an empty cell, and the remaining indicators added up to
    the intercept. R (``model.frame`` drops unused levels) and Stata (the
    base is the lowest level in the estimation sample) read the levels
    from the rows that are used; so does this. The rows are the same ones
    patsy would have dropped, so only the coding of the factor changes.
    """
    if "C(" not in formula or not isinstance(data, pd.DataFrame):
        return data
    names = {
        m.group(0)
        for m in re.finditer(r"(?<![\w.\"'])[^\W\d]\w*(?![\w(.\"'])", formula)
    }
    used = [c for c in data.columns if isinstance(c, str) and c in names]
    if not used:
        return data
    keep = data[used].notna().all(axis=1)
    if bool(keep.all()):
        return data
    factors = [
        m.group(1) for m in re.finditer(r"(?<![\w.])C\(\s*([^\W\d]\w*)\s*[,)]", formula)
    ]
    if (
        _READS_ALL_ROWS.search(formula)
        and len(factors) == len(re.findall(r"(?<![\w.])C\(", formula))
        and all(f in data.columns for f in factors)
    ):
        # poly(z, 2) and z.mean() are computed on every row with z, as in R's
        # model.frame, so the rows stay and lose their level instead
        blank = {
            f: data[f].astype(object).where(keep, None) for f in dict.fromkeys(factors)
        }
        return data.assign(**blank)
    return data.loc[keep]


_KEPT_ROW = "_sp_kept_row"
_KEYWORD_SUFFIX = "__pykw"


def _alias_keyword_columns(
    formula: str, data: pd.DataFrame
) -> Tuple[str, pd.DataFrame, Dict[str, str]]:
    """Make a formula over columns named like Python keywords evaluable.

    patsy evaluates each term as Python code, so ``y ~ C(class)`` or
    ``ret ~ log(yield)`` is a syntax error although ``class``, ``return``
    and ``yield`` are ordinary variable names in Stata and R data. The
    columns are given an alias for the evaluation; the caller writes the
    names back into the design columns. Text inside quotes is left alone
    (``Q("class")`` keeps working).

    Returns the formula, the data and ``{alias: name}`` (empty when no
    such column is used).
    """
    import keyword

    if not isinstance(data, pd.DataFrame):
        return formula, data, {}
    names = [
        c
        for c in data.columns
        if isinstance(c, str) and (keyword.iskeyword(c) or _reads_as_number(c))
    ]
    if not names:
        return formula, data, {}
    pattern = re.compile(
        r"(?<![\w.])(" + "|".join(re.escape(n) for n in names) + r")(?![\w(])"
    )
    used: Dict[str, str] = {}

    def alias(match: "re.Match[str]") -> str:
        used[match.group(1) + _KEYWORD_SUFFIX] = match.group(1)
        return match.group(1) + _KEYWORD_SUFFIX

    pieces = re.split(r"(\"[^\"]*\"|'[^']*')", formula)
    rewritten = "".join(
        piece if i % 2 else pattern.sub(alias, piece) for i, piece in enumerate(pieces)
    )
    if not used:
        return formula, data, {}
    renamed = data.rename(columns={name: key for key, name in used.items()})
    return rewritten, renamed, used


def _reads_as_number(name: str) -> bool:
    """An identifier patsy's tokenizer turns into a number (``inf``, ``nan``).

    patsy treats any token ``float()`` accepts as a numeric literal, so a
    column called ``inf`` (inflation in Wooldridge's ``fair`` data) fails
    inside an interaction: "numbers besides '0' and '1' are only allowed
    with **".
    """
    if not name.isidentifier():
        return False
    try:
        float(name)
    except ValueError:
        return False
    return True


def _unalias(text: str, aliases: Dict[str, str]) -> str:
    for key, name in aliases.items():
        text = text.replace(key, name)
    return text


_QUOTED = re.compile(r"""(["'`]).*?\1""")
_DOT_TERM = re.compile(r"(?<![\w.)\]])\.(?![\w.(])")
_IDENTIFIER = re.compile(r"[^\W\d]\w*")


def expand_dot(formula: str, data: pd.DataFrame) -> str:
    """Write out the ``.`` of ``y ~ .`` as every other column of ``data``.

    R's shorthand for "regress on everything else": the dot stands for
    all columns not named on the left-hand side. Terms can still be
    removed or added around it (``y ~ . - id``, ``y ~ . + I(x**2)``).
    Columns whose names are not Python identifiers are quoted. A formula
    without a free-standing dot, or with the ``|`` of an instrument or
    fixed-effect part, is returned unchanged.
    """
    if "~" not in formula or "|" in formula or "." not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    masked = _QUOTED.sub(lambda m: "_" * len(m.group(0)), rhs)
    spots = [m.start() for m in _DOT_TERM.finditer(masked)]
    if not spots:
        return formula
    outcome = set(_IDENTIFIER.findall(lhs)) | {lhs.strip().strip("`")}
    terms = []
    for col in data.columns:
        name = str(col)
        if name in outcome:
            continue
        if _IDENTIFIER.fullmatch(name):
            terms.append(name)
        else:
            escaped = name.replace("\\", "\\\\").replace('"', '\\"')
            terms.append(f'Q("{escaped}")')
    if not terms:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            "The '.' in the formula stands for every other column of the "
            "data, and there is none."
        )
    expansion = "(" + " + ".join(terms) + ")"
    out = rhs
    for pos in reversed(spots):
        out = out[:pos] + expansion + out[pos + 1 :]
    return f"{lhs}~{out}"


def _logical_outcome_as_indicator(y: Any, return_type: str) -> Any:
    """A true / false left-hand side as one 0 / 1 column.

    ``(earn > 0) ~ height`` is how R writes a binary outcome defined on
    the fly. patsy codes a logical term as two indicator columns,
    ``[False]`` and ``[True]``; every estimator downstream expects one
    outcome column and failed on the doubled length. The ``[True]``
    column is the outcome, named by the expression.
    """
    info = getattr(y, "design_info", None)
    names = list(getattr(info, "column_names", []) or [])
    if len(names) != 2:
        return y
    first, second = str(names[0]), str(names[1])
    if not (first.endswith("[False]") and second.endswith("[True]")):
        return y
    if first[: -len("[False]")] != second[: -len("[True]")]:
        return y
    label = second[: -len("[True]")]
    if return_type == "dataframe":
        out = y.iloc[:, [1]].copy()
        out.columns = [label]
        return out
    return np.asarray(y)[:, [1]]


def create_design_matrices(
    formula: str, data: pd.DataFrame, return_type: str = "dataframe"
) -> Tuple[Any, Any]:
    """
    Create design matrices from formula and data

    Parameters
    ----------
    formula : str
        Regression formula
    data : pd.DataFrame
        Input data
    return_type : str, default 'dataframe'
        Return type ('dataframe' or 'array')

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (y, X) matrices
    """
    from ._formula_depth import shallow_formula
    from ._stata_formula import resolve_formula_ts_terms, stata_factor_syntax

    # Stata syntax first: L.x reads the declared panel, and grouped factor
    # terms (c.(x1-x3)) expand against the data's columns
    formula, data = resolve_formula_ts_terms(formula, data)
    formula = stata_factor_syntax(formula, columns=list(data.columns))
    formula = expand_dot(formula, data)
    formula = r_formula_idioms(formula)
    # Before patsy sees it: on integer or boolean columns patsy evaluates
    # ``d | g`` as a bitwise OR and fits that one column without complaint.
    if bar_block(formula) is not None:
        from ..exceptions import MethodIncompatibility

        parsed = parse_formula(formula)
        blocks = {
            "fixed effects": [v.strip() for v in parsed["fixed_effects"] if v.strip()],
            "endogenous regressors": parsed["endogenous"],
        }
        blocks = {k: v for k, v in blocks.items() if v}
        raise MethodIncompatibility(
            f"The formula {formula!r} has "
            + (
                " and ".join(f"{k} {v}" for k, v in blocks.items())
                or "a '|' at the top level"
            )
            + ", which this estimator's design matrix cannot hold.",
            recovery_hint=(
                "Absorb fixed effects with sp.feols('y ~ x | fe') or "
                "sp.hdfe_ols, and fit IV blocks with sp.iv / sp.ivreg. For a "
                "logical OR of two columns write I(a | b)."
            ),
            diagnostics={"formula": formula, **blocks},
        )
    warn_wrapped_integer_columns(data, formula)
    # Decimal / Python-int object columns are numbers, not 200-level
    # factors; int64 beyond 2**53 is flagged before float64 rounds it
    if any(
        t == object or (t.kind in "iu" and t.itemsize == 8)
        for t in data.dtypes
        if isinstance(t, np.dtype)
    ):
        data = coerce_formula_value_columns(
            data, formula_factor_codes(formula), stacklevel=4
        )
    fast = _try_simple_numeric_design_matrices(formula, data, return_type)
    if fast is not None:
        _refuse_infinite_design(fast[0], fast[1], formula)
        return fast

    refuse_object_columns(data, formula)
    # R's model.frame evaluates poly(z, 2) on every row with z and drops the
    # incomplete rows afterwards, so the rows without an answer to a
    # comparison are only marked here
    marked = None
    if return_type == "dataframe" and _READS_ALL_ROWS.search(formula):
        from ._formula_missing import undecided_rows

        marked = undecided_rows(data, formula_factor_codes(formula))
    data = _coerce_string_extension_dtypes(
        data, formula, undecided="drop" if marked is None else "keep"
    )
    if marked is not None:
        data = data.assign(**{_KEPT_ROW: np.where(marked, np.nan, 0.0)})
    data = _complete_cases_for_factors(formula, data)

    safe_formula, safe_data, aliases = _alias_keyword_columns(formula, data)
    safe_formula = shallow_formula(safe_formula)
    if marked is not None:
        lhs, rhs = safe_formula.split("~", 1)
        safe_formula = f"{lhs.strip()} + {_KEPT_ROW} ~ {rhs.strip()}"
    from ._factor_levels import categorical_labels, fast_factor_levels

    safe_data = categorical_labels(safe_data, formula_factor_codes(safe_formula))
    try:
        with fast_factor_levels():
            y, X = dmatrices(
                safe_formula,
                safe_data,
                eval_env=formula_eval_env(),
                return_type=return_type,
            )
        # patsy puts categorical-only terms first; R, Stata and sp.feols
        # keep the written order (only the columns move, the coding stays)
        from ._formula_order import formula_ordered

        X = formula_ordered(X, safe_formula)
        if aliases and return_type == "dataframe":
            for frame in (y, X):
                frame.columns = [_unalias(str(c), aliases) for c in frame.columns]
        if marked is not None:
            y = y.drop(columns=_KEPT_ROW)
        y = _logical_outcome_as_indicator(y, return_type)
    except Exception as patsy_error:
        # A misspelled column is the common failure: name it, with a
        # did-you-mean, before the manual-parse fallback below.
        raise_if_formula_names_missing(formula, data, patsy_error)
        # Fallback to manual parsing if patsy fails
        parsed = parse_formula(formula)
        unknown = [
            name
            for name in [parsed["dependent"]] + list(parsed["exogenous"])
            if name not in data.columns
        ]
        if unknown:
            # the manual parser reads column names only; without them the
            # patsy message is the one that says what is wrong
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"Could not evaluate the formula {formula!r}: {patsy_error}",
                recovery_hint=(
                    "Check the column names and the functions the formula "
                    "calls; log, exp, sqrt and np.<function> are available."
                ),
                diagnostics={"formula": formula, "unknown_terms": unknown},
            ) from patsy_error

        # The manual parser recognises a fixed-effect block (``| fe``) and an
        # IV block (``(d ~ z)``), but the design below holds only the plain
        # regressors. Until 2026-10 both blocks were dropped without a word:
        # sp.regress("y ~ d + x | fe") fitted pooled OLS (2.63 against the
        # within estimate 0.71), and "y ~ x + (d ~ z)" left d out.
        dropped = {
            "fixed effects": [v.strip() for v in parsed["fixed_effects"] if v.strip()],
            "endogenous regressors": parsed["endogenous"],
        }
        dropped = {k: v for k, v in dropped.items() if v}
        if dropped:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"The formula {formula!r} has "
                + " and ".join(f"{k} {v}" for k, v in dropped.items())
                + ", which this estimator's design matrix cannot hold.",
                recovery_hint=(
                    "Absorb fixed effects with sp.feols('y ~ x | fe') or "
                    "sp.hdfe_ols, and fit IV blocks with sp.iv / sp.ivreg."
                ),
                diagnostics={"formula": formula, **dropped},
            ) from patsy_error

        y = data[parsed["dependent"]].values
        if return_type == "dataframe":
            y = pd.DataFrame(
                y,
                columns=[parsed["dependent"]],
                index=data.index,
            )

        X_cols = parsed["exogenous"].copy()
        if parsed["has_constant"]:
            X_cols = ["Intercept"] + X_cols

        if parsed["has_constant"]:
            X = np.column_stack(
                [np.ones(len(data))] + [data[col].values for col in parsed["exogenous"]]
            )
        else:
            X = np.column_stack([data[col].values for col in parsed["exogenous"]])

        if return_type == "dataframe":
            X = pd.DataFrame(X, columns=X_cols, index=data.index)

        _refuse_infinite_design(y, X, formula)
        return y, X
    _refuse_infinite_design(y, X, formula)
    warn_empty_terms(X, formula)
    return y, X


def _refuse_infinite_design(y: Any, X: Any, formula: str) -> None:
    """Refuse a design whose outcome or regressor columns hold ``inf``.

    Missing values are dropped before this point (patsy's listwise deletion);
    an infinite value is not missing, and passed on it gives a NaN or
    meaningless fit (``sp.logit`` returned NaN coefficients, ``sp.glm`` an
    unconverged NaN fit). Shared by every estimator that builds its design
    here, so the same data are refused the same way; see
    :func:`statspai._input_validation.require_finite` for the policy.
    """
    from .._input_validation import raise_infinite

    counts: Dict[str, int] = {}
    for label, block in (("y", y), ("X", X)):
        try:
            arr = (
                block.to_numpy(dtype=float, copy=False)
                if isinstance(block, pd.DataFrame)
                else np.asarray(block, dtype=float)
            )
        except (TypeError, ValueError):
            continue  # object columns: the estimator's own checks apply
        if arr.size == 0 or not np.isinf(arr).any():
            continue
        arr2 = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr[:, None]
        names = (
            [str(c) for c in block.columns]
            if isinstance(block, pd.DataFrame)
            else [f"{label}[{j}]" for j in range(arr2.shape[1])]
        )
        per_col = np.isinf(arr2).sum(axis=0)
        for name, n_inf in zip(names, per_col):
            if n_inf:
                counts[name] = int(n_inf)
    raise_infinite(counts, function=f"formula {formula!r}")


def prepare_data(
    data: pd.DataFrame,
    dependent: str,
    independent: List[str],
    weights: Optional[str] = None,
    subset: Optional[pd.Series] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Prepare data for econometric estimation

    Parameters
    ----------
    data : pd.DataFrame
        Input data
    dependent : str
        Dependent variable name
    independent : List[str]
        Independent variable names
    weights : str, optional
        Weight variable name
    subset : pd.Series, optional
        Boolean series for subsetting data

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]
        (y, X, weights) arrays
    """
    # Apply subset if provided
    if subset is not None:
        data = data[subset].copy()

    # Drop missing values
    all_vars = [dependent] + independent
    if weights:
        all_vars.append(weights)

    data_clean = data[all_vars].dropna()

    # Extract arrays
    y = data_clean[dependent].values
    X = data_clean[independent].values
    w = data_clean[weights].values if weights else None

    return y, X, w


def add_constant(X: np.ndarray, has_constant: bool = True) -> np.ndarray:
    """
    Add constant term to design matrix

    Parameters
    ----------
    X : np.ndarray
        Design matrix
    has_constant : bool, default True
        Whether to add constant

    Returns
    -------
    np.ndarray
        Design matrix with constant if requested
    """
    if has_constant:
        return np.column_stack([np.ones(X.shape[0]), X])
    return X


def get_variable_names(
    formula: str, data: pd.DataFrame, include_constant: bool = True
) -> List[str]:
    """
    Get variable names from formula

    Parameters
    ----------
    formula : str
        Regression formula
    data : pd.DataFrame
        Input data
    include_constant : bool, default True
        Whether to include constant in names

    Returns
    -------
    List[str]
        Variable names
    """
    parsed = parse_formula(formula)

    names = []
    if include_constant and parsed["has_constant"]:
        names.append("const")

    names.extend(parsed["exogenous"])

    return names
