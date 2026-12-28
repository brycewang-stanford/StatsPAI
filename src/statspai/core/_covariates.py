"""Categorical covariates for the estimators that take a covariate list.

``covariates=['age', 'region']`` is read by most estimators as "these
columns, as numbers". That is wrong in two ways for a categorical column.
Text levels fail in numpy with ``could not convert string to float``, and a
``category`` column whose levels look like numbers is cast to those numbers
and enters the model as one linear term, although the dtype says it is not a
quantity.

:func:`expand_categorical_covariates` turns each categorical entry into
indicator columns (first level omitted) and leaves every numeric entry
alone, so a call with numeric covariates runs on the frame it was given.
:func:`expands_categorical_covariates` is the decorator form.
"""

from __future__ import annotations

import functools
import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, cast

import pandas as pd

from ..exceptions import MethodIncompatibility

_F = TypeVar("_F", bound=Callable[..., Any])

_FACTOR_CALL = re.compile(r"^\s*(?:C\(\s*([^(),]+?)\s*\)|i\.(\w+))\s*$")


def _factor_column(entry: Any) -> Optional[str]:
    """Column named by ``C(col)`` or ``i.col``; ``None`` for a plain name."""
    if not isinstance(entry, str):
        return None
    m = _FACTOR_CALL.match(entry)
    if m is None:
        return None
    return m.group(1) or m.group(2)


def _is_categorical(col: pd.Series) -> bool:
    dtype = col.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if isinstance(dtype, pd.StringDtype):
        return True
    if pd.api.types.is_object_dtype(dtype):
        # An object column of numbers (ints next to None, Decimal) is a
        # number and is left to the estimator's own cast.
        return bool(pd.api.types.infer_dtype(col, skipna=True) == "string")
    return False


def _levels(col: pd.Series) -> List[Any]:
    if isinstance(col.dtype, pd.CategoricalDtype):
        present = set(col.dropna().unique())
        return [lv for lv in col.cat.categories if lv in present]
    values = col.dropna().unique()
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=repr)


def expand_categorical_covariates(
    data: pd.DataFrame,
    covariates: Sequence[Any],
    *,
    function: str,
) -> Tuple[pd.DataFrame, List[Any], Optional[Dict[str, Any]]]:
    """Replace categorical covariates by indicator columns.

    An entry is categorical when it is written ``C(col)`` or ``i.col``, or
    when the column has ``object``, string or ``category`` dtype. Its levels
    are sorted (a ``category`` column keeps its own order), the first is the
    omitted base, and each other level becomes a 0/1 column named
    ``col[T.level]``. A row with a missing value is missing in every
    indicator, so the estimator's own complete-case rule drops it. A
    ``bool`` column becomes 0/1.

    Returns
    -------
    data : pd.DataFrame
        ``data`` itself when nothing was expanded, else a copy with the
        indicator columns added.
    covariates : list
        The covariate list with each categorical entry replaced by its
        indicators, in place.
    info : dict or None
        ``{'levels': {col: [...]}, 'columns': {col: [...]}}`` for the
        expanded columns; ``None`` when nothing was expanded.
    """
    covariates = list(covariates)
    plan: List[Tuple[int, str, Any]] = []
    bools: List[str] = []
    for pos, entry in enumerate(covariates):
        named = _factor_column(entry)
        col = named if named is not None else entry
        if not isinstance(col, str) or col not in data.columns:
            if named is not None:
                raise MethodIncompatibility(
                    f"{function}: covariate {entry!r} names column {named!r}, "
                    "which is not in the data.",
                    diagnostics={"missing": [named]},
                )
            continue
        series = data[col]
        if named is not None or _is_categorical(series):
            plan.append((pos, col, entry))
        elif pd.api.types.is_bool_dtype(series.dtype):
            bools.append(col)
    if not plan and not bools:
        return data, covariates, None

    out = data.copy()
    for col in bools:
        out[col] = out[col].astype(float)

    levels_by_col: Dict[str, List[Any]] = {}
    columns_by_col: Dict[str, List[str]] = {}
    replacement: Dict[int, List[str]] = {}
    n = len(out)
    for pos, col, _entry in plan:
        series = data[col]
        levels = _levels(series)
        if len(levels) > max(n // 2, 1):
            raise MethodIncompatibility(
                f"{function}: covariate {col!r} has {len(levels)} distinct "
                f"levels in {n} rows, which looks like an identifier rather "
                "than a category.",
                recovery_hint=(
                    "Drop it from covariates, or pass it where the estimator "
                    "takes a unit, cluster or fixed-effect column."
                ),
                diagnostics={"column": col, "n_levels": len(levels)},
            )
        names: List[str] = []
        missing = series.isna()
        for level in levels[1:]:
            name = f"{col}[T.{level}]"
            dummy = (series == level).astype(float)
            out[name] = dummy.where(~missing)
            names.append(name)
        levels_by_col[col] = levels
        columns_by_col[col] = names
        replacement[pos] = names

    expanded: List[Any] = []
    for pos, entry in enumerate(covariates):
        expanded.extend(replacement.get(pos, [entry]))
    if not plan:
        return out, expanded, None
    info = {"levels": levels_by_col, "columns": columns_by_col}
    return out, expanded, info


_I_CALL = re.compile(r"^\s*I\((.*)\)\s*$", re.S)


def _split_interaction(entry: str) -> List[str]:
    """Factors of ``a:b:c``, splitting on colons outside parentheses."""
    parts, depth, start = [], 0, 0
    for pos, ch in enumerate(entry):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == ":" and depth == 0:
            parts.append(entry[start:pos].strip())
            start = pos + 1
    parts.append(entry[start:].strip())
    return parts


def _is_term(entry: Any, data: pd.DataFrame) -> bool:
    if not isinstance(entry, str) or entry in data.columns:
        return False  # a column whose own name has a colon stays a column
    return _I_CALL.match(entry) is not None or len(_split_interaction(entry)) > 1


def _evaluate_I(data: pd.DataFrame, entry: str, function: str) -> pd.Series:
    expr = _I_CALL.match(entry).group(1)  # type: ignore[union-attr]
    try:
        value = data.eval(expr.replace("^", "**"), engine="python")
    except (
        SyntaxError,
        NameError,
        TypeError,
        ValueError,
        KeyError,
        AttributeError,
        ArithmeticError,
        NotImplementedError,
    ) as exc:
        raise MethodIncompatibility(
            f"{function}: could not evaluate covariate {entry!r}: "
            f"{type(exc).__name__}: {exc}",
            recovery_hint="Write the expression with column names and "
            "arithmetic, e.g. 'I(age**2)', or add the column to the data.",
            diagnostics={"covariate": entry},
        ) from exc
    if not isinstance(value, pd.Series):
        value = pd.Series(value, index=data.index)
    from ._formula_missing import undecided_rows

    # I(x > 0) is missing where x is, not False
    undecided = undecided_rows(data, [expr])
    value = value.astype(float)
    return value if undecided is None else value.mask(undecided)


def _refuse_intervened_terms(
    entry: str, *, function: str, treat: Optional[str], mediators: Sequence[str]
) -> None:
    """Refuse a term computed from a variable the estimator intervenes on.

    ``m:x`` or ``I(m**2)`` is a fixed column once built. It cannot follow the
    mediator when that is drawn from its counterfactual law, and it would also
    explain the mediator by a function of itself in the mediator model.
    """
    names = set(re.findall(r"(?<![\w.])[^\W\d]\w*\b(?!\s*\()", entry))
    hit = [m for m in mediators if m in names]
    if hit:
        raise MethodIncompatibility(
            f"{function}: covariate {entry!r} is computed from the mediator "
            f"{hit[0]!r}. A precomputed column cannot follow the mediator when "
            "it is set to its counterfactual distribution.",
            recovery_hint="List pre-treatment covariates only. sp.mediate("
            "interaction=True) fits a treatment-mediator interaction; for a "
            "mediator-covariate interaction, estimate within covariate strata.",
            diagnostics={"covariate": entry, "mediator": hit[0]},
            alternative_functions=["sp.mediate", "sp.four_way_decomposition"],
        )
    if treat is not None and treat in names and treat not in _split_interaction(entry):
        raise MethodIncompatibility(
            f"{function}: covariate {entry!r} is computed from the treatment "
            f"{treat!r}. A precomputed column cannot follow the treatment when "
            "it is set to its counterfactual values.",
            recovery_hint=f"Write a treatment interaction as '{treat}:x' where "
            "the estimator takes one (sp.g_computation), or use by_arm=True.",
            diagnostics={"covariate": entry},
            alternative_functions=["sp.g_computation", "sp.avg_comparisons"],
        )


def expand_term_covariates(
    data: pd.DataFrame,
    covariates: Sequence[Any],
    *,
    function: str,
    treat: Optional[str] = None,
    keep_treat_interactions: bool = False,
    mediators: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[Any]]:
    """Build the columns of the formula terms in a covariate list.

    Two kinds of entry are read as patsy would read them in a formula:

    * ``I(expr)``: the expression evaluated on the data (``I(age**2)``,
      ``I(age*wt)``), in a column named as written;
    * ``a:b`` (any number of factors): the product of the factors. A
      factor is a numeric column, an ``I(...)`` expression, or a
      categorical (``C(col)``, ``i.col``, or a text / ``category``
      column), which contributes its indicators. As in a formula, the
      coding depends on what else is in the list: with the other factors'
      own term present (``['age', 'C(edu):age']``) the first level is
      omitted and the columns are differences in slope from it; without
      it (``['C(edu):age']``) every level gets a column, one slope each.

    An interaction with the treatment column is different in kind: the
    product must be recomputed when the treatment is set to a counterfactual
    value, which a precomputed column cannot do. Such an entry is returned
    untouched when ``keep_treat_interactions`` (the caller handles it) and
    refused otherwise.

    Returns the frame (a copy when a column was added) and the covariate
    list with each term replaced by its column name(s).
    """
    covariates = list(covariates)
    if not any(_is_term(e, data) for e in covariates):
        return data, covariates
    out = data.copy()
    new: List[Any] = []

    def factor_columns(factor: str, entry: str, full: bool = False) -> List[str]:
        nonlocal out
        if _I_CALL.match(factor):
            if factor not in out.columns:
                out[factor] = _evaluate_I(out, factor, function)
            return [factor]
        named = _factor_column(factor)
        col = named if named is not None else factor
        if col not in out.columns:
            raise MethodIncompatibility(
                f"{function}: covariate {entry!r} names {col!r}, which is "
                "not a column of the data.",
                recovery_hint="Factors of an interaction are columns, "
                "'C(col)' or 'I(expression)'.",
                diagnostics={"missing": [col]},
            )
        if named is not None or _is_categorical(out[col]):
            out, names, info = expand_categorical_covariates(
                out, [factor], function=function
            )
            names = [str(n) for n in names]
            if full and info is not None:
                # every level gets a column: the base one too
                base = info["levels"][col][0]
                base_name = f"{col}[{base}]"
                series = out[col]
                out[base_name] = (series == base).astype(float).where(series.notna())
                names = [base_name] + names
            return names
        return [col]

    for entry in covariates:
        if not _is_term(entry, data):
            new.append(entry)
            continue
        _refuse_intervened_terms(
            entry, function=function, treat=treat, mediators=mediators
        )
        factors = _split_interaction(entry)
        if len(factors) == 1:
            new.extend(factor_columns(factors[0], entry))
            continue
        if treat is not None and treat in factors:
            if keep_treat_interactions:
                new.append(entry)
                continue
            raise MethodIncompatibility(
                f"{function}: covariate {entry!r} interacts the treatment "
                f"{treat!r} with a covariate. A product column cannot follow "
                "the treatment when it is set to its counterfactual values.",
                recovery_hint="sp.g_computation takes 'treat:x' in "
                "covariates; by_arm=True (one regression per arm) interacts "
                "the treatment with every covariate.",
                diagnostics={"covariate": entry},
                alternative_functions=["sp.g_computation", "sp.avg_comparisons"],
            )
        combos: List[Tuple[str, pd.Series]] = [("", pd.Series(1.0, index=out.index))]
        for factor in factors:
            rest = [f for f in factors if f is not factor]
            marginal = any(
                isinstance(e, str) and _split_interaction(e) == rest for e in covariates
            )
            cols = factor_columns(factor, entry, full=not marginal)
            combos = [
                (f"{name}:{c}" if name else c, value * out[c].astype(float))
                for name, value in combos
                for c in cols
            ]
        for name, value in combos:
            out[name] = value
            new.append(name)
    return out, new


def expand_covariate_list(
    data: pd.DataFrame,
    covariates: Sequence[Any],
    *,
    function: str,
    treat: Optional[str] = None,
    keep_treat_interactions: bool = False,
    mediators: Sequence[str] = (),
    text: bool = True,
) -> Tuple[pd.DataFrame, List[Any], Optional[Dict[str, Any]]]:
    """Terms, then categorical entries, of one covariate list.

    ``text=False`` expands what is written as a term or as ``C(col)`` /
    ``i.col`` and leaves a bare text column to the caller, for estimators
    with a rule of their own for those.
    """
    data, entries = expand_term_covariates(
        data,
        covariates,
        function=function,
        treat=treat,
        keep_treat_interactions=keep_treat_interactions,
        mediators=mediators,
    )
    if text:
        return expand_categorical_covariates(data, entries, function=function)
    out: List[Any] = []
    levels: Dict[str, Any] = {}
    columns: Dict[str, Any] = {}
    for entry in entries:
        if isinstance(entry, str) and entry in data.columns:
            out.append(entry)
            continue
        if _factor_column(entry) is None:
            out.append(entry)
            continue
        data, names, info = expand_categorical_covariates(
            data, [entry], function=function
        )
        out.extend(names)
        if info is not None:
            levels.update(info["levels"])
            columns.update(info["columns"])
    return data, out, ({"levels": levels, "columns": columns} if levels else None)


def _expand_test_frame(
    test: pd.DataFrame,
    given: Sequence[Any],
    expected: Sequence[Any],
    info: Optional[Dict[str, Any]],
    function: str,
) -> pd.DataFrame:
    """The columns ``expected`` of a ``test_data`` frame."""
    test = apply_covariate_expansion(test, info)
    test, _ = expand_term_covariates(test, given, function=function)
    missing = [c for c in expected if c not in test.columns]
    if missing:
        raise MethodIncompatibility(
            f"{function}: test_data does not give the covariate columns "
            f"{missing[:5]} of the training data.",
            recovery_hint="test_data needs every covariate, with the same "
            "categories; build the interaction columns in both frames if a "
            "category is absent from one of them.",
            diagnostics={"missing": missing},
        )
    return test


def apply_covariate_expansion(
    data: pd.DataFrame, info: Optional[Dict[str, Any]]
) -> pd.DataFrame:
    """Add to ``data`` the indicator columns an earlier expansion created.

    For prediction on new rows: the levels are the ones seen at fit time, so
    the columns line up with the fitted model whatever levels the new rows
    happen to contain. A level not seen at fit time is an error.
    """
    if not info:
        return data
    out = data.copy()
    for col, levels in info["levels"].items():
        if col not in out.columns:
            continue
        series = out[col]
        unseen = set(series.dropna().unique()) - set(levels)
        if unseen:
            raise MethodIncompatibility(
                f"Covariate {col!r} has levels that were not in the fitted "
                f"data: {sorted(unseen, key=repr)[:5]}.",
                diagnostics={"column": col},
            )
        missing = series.isna()
        for level, name in zip(levels[1:], info["columns"][col]):
            out[name] = (series == level).astype(float).where(~missing)
    return out


def expands_categorical_covariates(
    *names: str,
    treat_interactions: bool = False,
    text: bool = True,
) -> Callable[[_F], _F]:
    """Decorator: expand categorical entries of a covariate-list parameter.

    ``names`` are the parameter names to look at (default ``'covariates'``).
    The expansion is recorded in ``result.model_info['covariate_expansion']``
    when the result has a ``model_info`` dict. A call whose covariates are
    all numeric reaches the function unchanged.

    Formula terms in the list (``I(age**2)``, ``age:wt``, ``C(edu):age``)
    are built first, see :func:`expand_term_covariates`. With
    ``treat_interactions=True`` the function itself handles ``treat:x``
    entries of its first covariate parameter. With ``text=False`` a bare
    text column is left to the function, which has its own rule for it. A
    ``test_data`` frame gets the same columns.
    """
    params = names or ("covariates",)

    def decorate(fn: _F) -> _F:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                bound = sig.bind(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)
            a = bound.arguments
            data = a.get("data")
            if not isinstance(data, pd.DataFrame):
                return fn(*args, **kwargs)
            merged: Dict[str, Any] = {"levels": {}, "columns": {}}
            changed = False
            treat = a.get("treat", a.get("treatment"))
            mediators: List[str] = []
            for key in ("mediator", "mediators"):
                given = a.get(key)
                given = [given] if isinstance(given, str) else given
                if isinstance(given, (list, tuple)):
                    mediators += [m for m in given if isinstance(m, str)]
            for name in params:
                value = a.get(name)
                if not isinstance(value, (list, tuple)) or not value:
                    continue
                before = data
                data, new_value, info = expand_covariate_list(
                    data,
                    value,
                    function=fn.__name__,
                    treat=treat if isinstance(treat, str) else None,
                    keep_treat_interactions=treat_interactions and name == params[0],
                    mediators=mediators,
                    text=text,
                )
                # an I(...) column is named as written: the list is the same
                if data is not before or new_value != list(value):
                    a[name] = new_value
                    changed = True
                    test = a.get("test_data")
                    if isinstance(test, pd.DataFrame):
                        a["test_data"] = _expand_test_frame(
                            test, value, new_value, info, fn.__name__
                        )
                if info is not None:
                    merged["levels"].update(info["levels"])
                    merged["columns"].update(info["columns"])
            if data is a.get("data") and not changed:
                return fn(*args, **kwargs)
            a["data"] = data
            result = fn(*bound.args, **bound.kwargs)
            model_info = getattr(result, "model_info", None)
            if merged["levels"] and isinstance(model_info, dict):
                model_info["covariate_expansion"] = merged
            return result

        return cast(_F, wrapper)

    return decorate
