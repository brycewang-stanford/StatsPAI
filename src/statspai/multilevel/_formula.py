"""
The lme4 formula interface of the mixed-model functions.

``sp.melogit(df, "y ~ x + C(f) + (1 + x | g)")`` is translated to the
column-name call.  The fixed part is an ordinary StatsPAI / patsy formula;
the random part takes the lme4 forms

=================================  =======================================
``(1 | g)``                        random intercept
``(x | g)``, ``(1 + x | g)``       correlated intercept and slope
``(x || g)``                       uncorrelated intercept and slope
``(0 + x | g)``                    slope without intercept
``(1 | a/b)``                      ``b`` nested in ``a``
``(1 | a) + (1 | b)``              crossed, or nested when the data are
``(1 | a:b)``                      one effect per combination
=================================  =======================================

Slopes are numeric columns of the data.
"""

from __future__ import annotations

import functools
import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, cast

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["formula_interface", "translate_formula", "add_interaction_keys"]

_F = TypeVar("_F", bound=Callable[..., Any])
_NAME = re.compile(r"^(?:[^\W\d]|\.)\w*$")


@dataclass
class _Term:
    key: Tuple[str, ...]
    intercept: bool
    slopes: List[str]
    correlated: bool


@dataclass
class FormulaCall:
    """A translated formula: the column-name arguments and the record."""

    data: pd.DataFrame
    args: Dict[str, Any]
    info: Dict[str, Any]
    factor_levels: Dict[str, Any] = field(default_factory=dict)


def _refuse(func: str, message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"{func}(): {message}", recovery_hint=hint)


def _split_top(text: str, sep: str) -> List[str]:
    """Split at ``sep`` outside parentheses and brackets."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [t.strip() for t in out if t.strip()]


def _parse_random(text: str, func: str) -> List[_Term]:
    body = text[1:-1]
    double = "||" in body
    left, _, right = body.partition("||" if double else "|")
    intercept, slopes = True, []
    for part in _split_top(left, "+"):
        if part == "1":
            continue
        if part in ("0", "-1"):
            intercept = False
        elif _NAME.match(part):
            slopes.append(part)
        else:
            raise _refuse(
                func,
                f"random slope {part!r} in {text!r} is not a column name.",
                "Create the transformed or dummy column in the data and use its "
                "name.",
            )
    if not intercept and not slopes:
        raise _refuse(func, f"{text!r} has no random effect.", "Write e.g. (1 | g).")
    grouping = right.replace(" ", "")
    nested = grouping.split("/")
    keys = [tuple(":".join(nested[: i + 1]).split(":")) for i in range(len(nested))]
    for key in keys:
        if not all(_NAME.match(k) for k in key):
            raise _refuse(
                func,
                f"grouping {right.strip()!r} is not made of column names.",
                "Use g, a/b or a:b.",
            )
    return [_Term(k, intercept, list(slopes), not double) for k in keys]


def _merge(terms: List[_Term], func: str) -> List[_Term]:
    """One term per grouping key; independent pieces become a diagonal one."""
    out: Dict[Tuple[str, ...], _Term] = {}
    for t in terms:
        seen = out.get(t.key)
        if seen is None:
            out[t.key] = t
            continue
        sizes = [int(v.intercept) + len(v.slopes) for v in (seen, t)]
        names = set(seen.slopes) & set(t.slopes)
        if (
            (sizes[0] > 1 and seen.correlated)
            or (sizes[1] > 1 and t.correlated)
            or names
            or (seen.intercept and t.intercept)
        ):
            raise _refuse(
                func,
                f"two random terms for {':'.join(t.key)!r} that are not all "
                "independent single effects.",
                "Write one term: (1 + x | g) for correlated or (x || g) for "
                "independent effects.",
            )
        out[t.key] = _Term(
            t.key, seen.intercept or t.intercept, seen.slopes + t.slopes, False
        )
    return list(out.values())


def add_interaction_keys(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """``data`` with the combined key of every ``a:b`` name it lacks."""
    new = {}
    for c in columns:
        parts = c.split(":")
        if c in data.columns or len(parts) < 2:
            continue
        if not all(p in data.columns for p in parts):
            continue
        text = [
            pd.Series([_label(v) for v in data[p]], index=data.index, dtype=object)
            for p in parts
        ]
        key = text[0]
        for t in text[1:]:
            key = key + ":" + t
        missing = data[parts].isna().any(axis=1)
        new[c] = key.where(~missing)
    return data.assign(**new) if new else data


def _label(v: Any) -> str:
    if isinstance(v, (float, np.floating)) and v == v and float(v).is_integer():
        return str(int(v))
    return str(v)


def _is_nested(fine: pd.Series, coarse: pd.Series) -> bool:
    ok = fine.notna() & coarse.notna()
    return bool(coarse[ok].groupby(fine[ok]).nunique().max() == 1)


def _arrange(
    terms: List[_Term], data: pd.DataFrame
) -> Tuple[pd.DataFrame, List[str], bool, Dict[str, _Term]]:
    """``(data, levels, crossed, term of every level)``."""
    terms = sorted(terms, key=lambda t: len(t.key))
    chain = all(
        b.key[: len(a.key)] == a.key and len(b.key) == len(a.key) + 1
        for a, b in zip(terms, terms[1:])
    )
    if chain and len(terms[0].key) == 1:
        names = [t.key[-1] for t in terms]
        return data, names, False, dict(zip(names, terms))
    names = [":".join(t.key) for t in terms]
    data = add_interaction_keys(data, names)
    by_name = dict(zip(names, terms))
    if len(names) == 1:
        return data, names, False, by_name
    # the same model whether lme4 calls it nested or crossed; when the labels
    # nest, use the nested likelihood (independent top-level clusters)
    names = sorted(names, key=lambda c: int(data[c].nunique()))
    nested = all(_is_nested(data[b], data[a]) for a, b in zip(names, names[1:]))
    return data, names, not nested, by_name


def translate_formula(
    formula: str, data: pd.DataFrame, func: str, ordinal: bool = False
) -> FormulaCall:
    """Column-name arguments equivalent to an lme4 formula."""
    from ..core.utils import create_design_matrices, raise_if_formula_names_missing
    from ..postestimation._design_levels import _names_in, fitted_factor_levels

    if not isinstance(data, pd.DataFrame):
        raise _refuse(
            func, "a formula needs data= (a DataFrame).", "Pass data=<DataFrame>."
        )
    lhs, _, rhs = formula.partition("~")
    fixed, terms = [], []
    for part in _split_top(rhs, "+"):
        if part.startswith("(") and part.endswith(")") and "|" in part:
            terms.extend(_parse_random(part, func))
        else:
            fixed.append(part)
    if not terms:
        raise _refuse(
            func,
            f"the formula {formula!r} has no random-effects term.",
            "Add one, e.g. '+ (1 | g)', or use sp.regress / sp.logit / "
            "sp.poisson for a model without random effects.",
        )
    if any(p.startswith("offset(") for p in fixed):
        raise _refuse(
            func,
            "offset() is not read from the formula.",
            "Pass the column as offset='<column>'.",
        )
    terms = _merge(terms, func)
    fixed_formula = f"{lhs.strip()} ~ {' + '.join(fixed) or '1'}"
    names = [n for t in terms for n in (*t.key, *t.slopes)]
    missing = [n for n in dict.fromkeys(names) if n not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{func}(): column(s) {missing} of the random part are not in the data.",
            recovery_hint="Check the spelling of the random-effects terms.",
            diagnostics={"missing_columns": missing},
        )
    if re.search(r"(^|\+)\s*0\s*(\+|$)|-\s*1\b", " + ".join(fixed)):
        raise _refuse(
            func,
            "a fixed part without intercept is not supported.",
            "Keep the intercept, and drop the reference level of a factor.",
        )
    source = data
    if ordinal and lhs.strip() in data.columns:
        # patsy would expand a categorical outcome into dummies
        present = data[lhs.strip()].notna().astype(float)
        source = data.assign(**{lhs.strip(): present.where(present > 0)})
    from patsy import PatsyError

    try:
        y_df, X_df = create_design_matrices(fixed_formula, source)
    except MethodIncompatibility:
        raise
    except (
        PatsyError,
        ValueError,
        KeyError,
        NameError,
        TypeError,
        SyntaxError,
        AttributeError,
        IndexError,
    ) as exc:  # what patsy and the terms it evaluates raise
        raise_if_formula_names_missing(fixed_formula, data, exc, context=func)
        raise _refuse(
            func,
            f"could not build {fixed_formula!r} ({type(exc).__name__}: {exc}).",
            "Check the fixed part of the formula.",
        ) from exc
    frame = data.loc[X_df.index].copy()
    if len(frame) != len(X_df):  # repeated index labels: locate by position
        raise _refuse(
            func,
            "the data index has repeated labels.",
            "Pass data.reset_index(drop=True).",
        )
    y_name = str(y_df.columns[0])
    if not (ordinal and y_name in data.columns):
        # an ordered categorical outcome keeps its type
        frame[y_name] = np.asarray(y_df.iloc[:, 0], dtype=float)
    x_names = [str(c) for c in X_df.columns if c != "Intercept"]
    for col in x_names:
        frame[col] = np.asarray(X_df[col], dtype=float)
    frame, levels, crossed, by_name = _arrange(terms, frame)

    args: Dict[str, Any] = {"y": y_name, "x_fixed": x_names}
    no_const = [lev for lev in levels if not by_name[lev].intercept]
    cov = {
        lev: ("unstructured" if by_name[lev].correlated else "diagonal")
        for lev in levels
    }
    slopes = {lev: by_name[lev].slopes for lev in levels}
    if len(levels) == 1:
        args["group"] = levels[0]
        args["x_random"] = slopes[levels[0]] or None
        args["cov_type"] = cov[levels[0]]
    else:
        args["group"] = levels
        if any(slopes.values()):
            args["x_random"] = slopes
        if "diagonal" in cov.values():
            args["cov_type"] = cov
        if crossed:
            args["crossed"] = True
    if no_const:
        args["noconstant"] = no_const
    raw = _names_in(fixed_formula, {str(c) for c in data.columns})
    info = {
        "formula": fixed_formula,
        "mixed_formula": formula,
        "formula_columns": [
            c for c in raw if c not in _names_in(lhs, {str(c) for c in data.columns})
        ],
        "sample_columns": list(dict.fromkeys(raw + names)),
    }
    lv = fitted_factor_levels(getattr(X_df, "design_info", None), data.columns)
    return FormulaCall(frame, args, info, lv)


def _find_formula(args: List[Any], kwargs: Dict[str, Any]) -> Optional[str]:
    """Take an lme4 formula out of the arguments, if there is one."""

    def is_formula(v: Any) -> bool:
        return isinstance(v, str) and "~" in v

    if args and is_formula(args[0]):
        return str(args.pop(0))
    if len(args) > 1 and is_formula(args[1]):
        return str(args.pop(1))
    for name in ("y", "data"):
        if is_formula(kwargs.get(name)):
            return str(kwargs.pop(name))
    return None


def formula_interface(func: _F) -> _F:
    """Accept ``f(data, "y ~ x + (1 | g)")`` and ``f("y ~ ...", data=data)``."""

    name = func.__name__
    ordinal = name in ("meologit", "meoprobit")

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        rest = list(args)
        formula = _find_formula(rest, kwargs)
        if formula is None:
            return func(*args, **kwargs)
        if rest and "data" not in kwargs:
            kwargs["data"] = rest.pop(0)
        if rest:
            raise _refuse(
                name,
                "with a formula only the data may follow as a positional argument.",
                "Pass the other options by keyword.",
            )
        clash = [
            k
            for k in (
                "y",
                "x_fixed",
                "group",
                "x_random",
                "cov_type",
                "crossed",
                "noconstant",
            )
            if k in kwargs
        ]
        if clash:
            raise _refuse(
                name,
                f"{clash} are part of the formula {formula!r}.",
                "Drop them, or use the column-name call without a formula.",
            )
        call = translate_formula(
            formula, kwargs.pop("data", None), name, ordinal=ordinal
        )
        result = func(call.data, **call.args, **kwargs)
        result.model_info = {**(result.model_info or {}), **call.info}
        result.data_info = {"factor_levels": call.factor_levels}
        if hasattr(result, "_sample_columns"):
            extra = [
                kwargs[k] for k in ("trials", "offset", "cluster") if kwargs.get(k)
            ]
            result._sample_columns = list(
                dict.fromkeys(call.info["sample_columns"] + extra)
            )
        return result

    return cast(_F, wrapper)


def records_options(*names: str) -> Callable[[_F], _F]:
    """Keep the resolved value of the options ``names`` on the result.

    Applied below :func:`formula_interface`, so a formula and a column-name
    call record the same thing. Read by ``sp.validation_scope``.
    """

    def deco(func: _F) -> _F:
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = func(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            result._options = {k: bound.arguments[k] for k in names}
            return result

        return cast(_F, wrapper)

    return deco


def require_column_call(func: str, x_fixed: Any, group: Any) -> None:
    """The column-name call needs ``x_fixed`` and ``group``."""
    if x_fixed is None or group is None:
        raise _refuse(
            func,
            "pass y, x_fixed and group, or a formula such as "
            "'y ~ x + (1 | g)' as y.",
            f"E.g. sp.{func}(data, 'y ~ x + (1 | g)').",
        )
