"""Stata's ``noconstant`` and the columns of factor variables in ``sp.stata``.

``i.g`` omits its base level with or without a constant (only ``ibn.g``
keeps every level), while ``C(g) - 1`` in a formula keeps them all.
``sp.stata`` has the data and builds the columns; ``sp.from_stata`` alone
reports ``noconstant`` as untranslated there.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

#: Tools that fit a formula without a constant as Stata's ``noconstant`` does.
FORMULA_TOOLS = (
    "regress",
    "intreg",
    "iv",
    "gee",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "glm",
)
#: Tools the handlers call with column lists: the outcome argument of each.
_LIST_TOOLS = {"tobit": "y", "truncreg": "y", "survreg": "duration"}
_FACTOR = re.compile(r"C\(([^\W\d]\w*)(?:, Treatment\((-?\d+(?:\.\d+)?)\))?\)\Z")


def _terms(formula: str) -> List[str]:
    return [t.strip() for t in formula.split("~", 1)[-1].split(" + ")]


def drop_constant(payload: Dict[str, Any]) -> bool:
    """Write ``noconstant`` into the call. False where the tool has no way."""
    tool, args = str(payload.get("tool")), payload.get("arguments") or {}
    code = str(payload.get("python_code") or "")
    if tool in FORMULA_TOOLS and isinstance(args.get("formula"), str):
        old = args["formula"]
        if (
            _terms(old) == ["1"]
            or re.search(r" - 1\b|\|", old)
            or repr(old) not in code
        ):
            return False
        args["formula"] = f"{old} - 1"
        payload["python_code"] = code.replace(repr(old), repr(args["formula"]), 1)
        return True
    if tool in _LIST_TOOLS and args.get("x"):
        lhs, x = args.pop(_LIST_TOOLS[tool]), args.pop("x")
        rest = dict(args)
        args.clear()
        args["formula"] = f"{lhs} ~ {' + '.join(x)} - 1"
        args.update(rest)
        words = ", ".join(f"{k}={v!r}" for k, v in args.items())
        payload["python_code"] = f"sp.{tool}(data=df, {words})"
        return True
    return False


def base_levels(
    payload: Dict[str, Any], based: List[str]
) -> Tuple[Optional[str], List[str]]:
    """``(error, terms)`` for a call whose formula ends in ``- 1``.

    ``based`` holds the terms written as ``i.g`` / ``ib#.g``; those that
    stand alone in the formula are the ones to code without their base.
    """
    formula = (payload.get("arguments") or {}).get("formula")
    if not isinstance(formula, str) or not formula.endswith(" - 1"):
        return None, []
    if re.search(r"\([^()]* ~ .*C\(", formula):
        return (
            "noconstant with a factor inside the instrument clause is not "
            "translated: Stata omits its base level and the formula keeps it. "
            "Create the indicators you want as columns",
            [],
        )
    terms = _terms(formula[: -len(" - 1")])
    for term in terms:
        if term.count("C(") > 1:
            return (
                f"noconstant with a product of factors ({term}) is not "
                "translated: Stata omits the base cells and the formula keeps "
                "them. Create the indicators you want as columns",
                [],
            )
    return None, [t for t in terms if t in based]


def _indicators(
    data: pd.DataFrame, name: str, base: Optional[str], rows: np.ndarray
) -> Dict[str, np.ndarray]:
    """One 0/1 column per level of ``name`` but the base, NaN where missing."""
    source = data[name]
    levels = sorted(source[rows].dropna().unique())
    if not levels:
        return {}
    omitted = levels[0] if base is None else float(base)
    out = {}
    for level in levels:
        if level == omitted:
            continue
        number = isinstance(level, (int, float, np.number))
        label = f"{level:g}" if number else str(level)
        column = f"_I{name}_{label}".replace(".", "_").replace("-", "m")
        out[column] = np.where(source.isna(), np.nan, (source == level) * 1.0)
    return out


def _complete(data: pd.DataFrame, text: str) -> np.ndarray:
    """Rows without a missing value in the columns ``text`` names."""
    names = [n for n in dict.fromkeys(re.findall(r"[^\W\d]\w*", text)) if n in data]
    return np.asarray(data[names].notna().all(axis=1))


def omit_base(
    data: pd.DataFrame, arguments: Dict[str, Any], terms: List[str]
) -> pd.DataFrame:
    """Replace each of ``terms`` in the formula by its indicator columns."""
    formula = arguments["formula"]
    lhs, rhs = formula[: -len(" - 1")].split("~", 1)
    rows = _complete(data, formula)
    out: List[str] = []
    for term in (t.strip() for t in rhs.split(" + ")):
        m = _FACTOR.match(term) if term in terms else None
        if m is None:
            out.append(term)
            continue
        columns = _indicators(data, m.group(1), m.group(2), rows)
        data = data.assign(**columns)
        out.extend(columns)
    arguments["formula"] = f"{lhs.strip()} ~ {' + '.join(out)} - 1"
    # the factor itself is no longer read: next to its own indicators it
    # looks like a level at which a treatment was assigned
    read = set(re.findall(r"[^\W\d]\w*", str(list(arguments.values()))))
    coded = {m.group(1) for m in map(_FACTOR.match, terms) if m}
    return data.drop(columns=[c for c in coded if c not in read])


def omit_last(data: pd.DataFrame, arguments: Dict[str, Any], names: List[str]) -> None:
    """Code ``ibn.g`` next to a constant as Stata does: without the last level."""
    lhs, rhs = arguments["formula"].split("~", 1)
    rows = _complete(data, arguments["formula"])
    out = []
    for term in (t.strip() for t in rhs.split(" + ")):
        m = _FACTOR.match(term)
        if m is not None and m.group(1) in names and m.group(1) in data.columns:
            levels = sorted(data.loc[rows, m.group(1)].dropna().unique())
            if levels and isinstance(levels[-1], (int, float, np.number)):
                term = f"C({m.group(1)}, Treatment({levels[-1]:g}))"
        out.append(term)
    arguments["formula"] = f"{lhs.strip()} ~ {' + '.join(out)}"


_PIECE = re.compile(
    r"(?:C\([^\W\d]\w*(?:, Treatment\([^()]*\))?\)|[^\W\d]\w*"
    r"|I\(1 \* \(\w+ == \d+\) \+ 0 \* \w+\)|I\(\w+ ?\*\* ?\d+\))\Z"
)


def is_product(text: str) -> bool:
    """Whether ``text`` is a translated term (``x1 + x2 + x1:x2``).

    A list argument can hold other text, such as the constraint ``x2 = 1`` or
    the statistic ``mean``: a bare name is not a term to build.
    """
    if text.isidentifier():
        return False
    pieces = re.split(r" \+ (?!0 \*)", text)
    return all(_PIECE.match(f) for p in pieces for f in p.split(":"))


def product_columns(
    data: pd.DataFrame, terms: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    """Columns for a covariate list with terms that are not columns.

    An estimator that takes a list of names cannot read ``c.x##c.z`` or
    ``i.g#c.x``. The whole list is coded together, so that a product is
    coded given its main effects, as in Stata. A row with a missing value
    is missing in every built column.
    """
    import patsy

    pieces: List[str] = []
    for term in terms:
        for piece in re.split(r" \+ (?!0 \*)", term):
            if piece not in pieces:
                pieces.append(piece)
    frame = data.reset_index(drop=True)
    design = patsy.dmatrix(" + ".join(["1"] + pieces), frame, return_type="dataframe")
    info = design.design_info
    design = design.reindex(range(len(frame)))

    def key(names: Any) -> frozenset:
        return frozenset(str(n).replace(" ", "") for n in names)

    where = {
        key(f.name() for f in term.factors): part
        for term, part in info.term_slices.items()
    }
    names: List[str] = []
    built: Dict[str, np.ndarray] = {}
    for piece in pieces:
        if piece in data.columns:
            names.append(piece)
            continue
        for column in design.columns[where[key(piece.split(":"))]]:
            names.append(str(column))
            built[str(column)] = design[column].to_numpy(dtype=float)
    return data.assign(**built), names
