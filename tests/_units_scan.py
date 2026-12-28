"""Run a function's own example again with the data in other units.

``scan(name, example)`` captures the first call the example makes, multiplies
the outcome, then the continuous covariates, by a power of two, and compares
every number on the result.  An estimate, a standard error or a variance must
come back multiplied by a power of the factor: 1, c, c^2, 1/c or 1/c^2.

A power of two changes the exponent of a floating point number and nothing
else.  So a number that moves in any other way depends on the units of the
data, through an absolute tolerance, a start value, a bound, a fixed ridge or
a penalty on raw covariates; it is not rounding.

Used by ``tests/test_units_contract.py``.  From a shell::

    python -m tests._units_scan mixlogit frontier
"""

from __future__ import annotations

import contextlib
import copy
import doctest
import inspect
import io
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

import statspai as sp

OUTCOME = ("y", "outcome", "depvar", "y_col", "outcome_col")
COVARIATES = (
    "covariates",
    "controls",
    "X",
    "x",
    "exog",
    "covs",
    "covariate",
    "predictors",
    "confounders",
    "x_vars",
    "x_linear",
    "x_fixed",
    "x_random",
    "instruments",
)
FACTORS = (2.0**10, 2.0**-10)
#: a fit in other units may stop elsewhere within its tolerance
RTOL = 1e-4
#: timings, not results
CLOCK = re.compile(r"seconds|elapsed|runtime")
#: an entry this small next to the largest entry of its own array is a
#: rounding zero (an SE that is 0 by construction comes out as 1e-16 on one
#: BLAS and 0 on another), so it carries no units
ROUNDING_ZERO = 1e-10
_INDEX = re.compile(r"\[[^\]]*\]$")


def _rounding_zeros(numbers: Dict[str, float]) -> set:
    scale: Dict[str, float] = {}
    for k, v in numbers.items():
        g = _INDEX.sub("", k)
        scale[g] = max(scale.get(g, 0.0), abs(v))
    return {
        k
        for k, v in numbers.items()
        if _INDEX.search(k) and abs(v) <= ROUNDING_ZERO * scale[_INDEX.sub("", k)]
    }


#: where a result object keeps its numbers
ATTRIBUTES = (
    "estimate",
    "se",
    "ate",
    "att",
    "late",
    "coef",
    "params",
    "std_errors",
    "coefficients",
    "bse",
    "beta",
    "ci",
    "pvalue",
    "tau",
    "effect",
    "effects",
    "cate",
    "weights",
    "estimates",
    "detail",
    "table",
    "lower",
    "upper",
    "bounds",
    "gap",
    "fitted",
    "statistic",
    "stat",
)


class Move(NamedTuple):
    """A number that is not a power of the factor away from where it was."""

    what: str  #: "outcome" or "covariates"
    factor: float
    entry: str
    before: Optional[float]
    after: Optional[float]

    def __str__(self) -> str:
        return (
            f"{self.what} x {self.factor:g}: {self.entry} "
            f"{self.before} -> {self.after}"
        )


def examples() -> Dict[str, str]:
    """The example on the card of every function that has one."""
    path = Path(sp.__file__).parent / "schemas" / "agent_cards.json"
    cards = json.loads(path.read_text(encoding="utf-8"))
    cards = cards.values() if isinstance(cards, dict) else cards
    return {
        c["name"]: c["example"]
        for c in cards
        if isinstance(c, dict) and c.get("example")
    }


class _Captured(Exception):
    """Ends an example once the call it is run for is reached."""


def _first_call(name: str, example: str) -> Optional[Dict[str, Any]]:
    """Bound arguments of the first call to ``sp.<name>`` in the example, or
    in the docstring when the card has a template."""
    real = getattr(sp, name, None)
    if not inspect.isfunction(real):
        return None
    calls: List[Tuple[tuple, dict]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append((copy.deepcopy(args), copy.deepcopy(kwargs)))
        raise _Captured  # what the example does with the result is not needed

    try:
        parts = doctest.DocTestParser().get_examples(real.__doc__ or "")
    except ValueError:  # a result block with uneven indentation
        parts = []
    output = sp.get_frame_output()  # an example may switch tables to polars
    setattr(sp, name, spy)
    try:
        for source in (example, "\n".join(e.source for e in parts)):
            scope = {"sp": sp, "np": np, "pd": pd, "__name__": "__main__"}
            with contextlib.suppress(Exception):
                exec(compile(source, name, "exec"), scope)  # our own examples
            if calls:
                break
    finally:
        setattr(sp, name, real)
        sp.set_frame_output(output)
    if not calls:
        return None
    signature = inspect.signature(real)
    try:
        bound = dict(signature.bind(*calls[0][0], **calls[0][1]).arguments)
    except TypeError:
        return None
    for key in list(bound):
        if signature.parameters[key].kind.name == "VAR_KEYWORD":
            bound.update(bound.pop(key))
    return bound


def _continuous(values: Any) -> bool:
    s = pd.Series(np.asarray(values).ravel())
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    s = s.dropna()
    count = np.allclose(s % 1, 0) and (s >= 0).all()
    return s.nunique() > 12 and not count


def _targets(bound: Dict[str, Any]) -> Dict[str, Tuple[Optional[str], List[str]]]:
    """``{"outcome" | "covariates": (data argument, columns or arguments)}``."""
    out: Dict[str, Tuple[Optional[str], List[str]]] = {}
    frame = next((k for k, v in bound.items() if isinstance(v, pd.DataFrame)), None)
    if frame is None:
        y = [
            k
            for k in OUTCOME + ("Y",)
            if isinstance(bound.get(k), (np.ndarray, pd.Series))
            and _continuous(bound[k])
        ]
        x = [
            k
            for k in COVARIATES
            if isinstance(bound.get(k), (np.ndarray, pd.DataFrame))
            and np.asarray(bound[k]).dtype.kind == "f"
        ]
        return {"outcome": (None, y[:1]), "covariates": (None, x)}
    df = bound[frame]
    columns = [c for c in df.columns if isinstance(c, str)]
    formula = next((v for v in bound.values() if isinstance(v, str) and "~" in v), "")
    left, _, right = formula.partition("~")
    y = [left.strip()] if left.strip() in columns else []
    y += [bound[k] for k in OUTCOME if isinstance(bound.get(k), str)]
    y = [c for c in y if c in columns and _continuous(df[c])][-1:]
    x: List[str] = []
    for key in COVARIATES:
        value = bound.get(key)
        value = [value] if isinstance(value, str) else value
        if isinstance(value, (list, tuple)):
            x += [c for c in value if isinstance(c, str) and c in columns]
    if not x:
        x = [
            c
            for c in columns
            if re.search(rf"(?<![\w.]){re.escape(c)}(?![\w.(])", right)
        ]
    x = [c for c in dict.fromkeys(x) if c not in y and _continuous(df[c])]
    out["outcome"], out["covariates"] = (frame, y), (frame, x)
    return out


def _numbers(result: Any, skip: int = -1) -> Dict[str, float]:
    """The floating point numbers on a result, by a readable path.

    Arrays and tables with ``skip`` rows are left out: one value per row of
    the data, in the order of the rows."""
    out: Dict[str, float] = {}

    def add(path: str, v: Any, depth: int = 0) -> None:
        if depth > 3 or len(out) > 400 or isinstance(v, (bool, np.bool_, str)):
            return
        if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray, list, tuple)):
            if getattr(v, "shape", True) != () and len(v) == skip:
                return
        if isinstance(v, (float, np.floating)):
            if np.isfinite(v):
                out[path] = float(v)
        elif isinstance(v, pd.Series):
            if pd.api.types.is_numeric_dtype(v):
                add(path, v.to_numpy(), depth)
        elif isinstance(v, pd.DataFrame):
            for c in list(v.columns)[:15]:
                if pd.api.types.is_float_dtype(v[c]):
                    add(f"{path}.{c}", v[c].to_numpy(), depth)
        elif isinstance(v, np.ndarray):
            if v.dtype.kind == "f":
                for i, q in enumerate(v.ravel()[:12]):
                    if np.isfinite(q):
                        out[f"{path}[{i}]"] = float(q)
        elif isinstance(v, (list, tuple)):
            for i, q in enumerate(v[:8]):
                add(f"{path}[{i}]", q, depth + 1)
        elif isinstance(v, dict):
            for q in list(v)[:20]:
                add(f"{path}.{q}", v[q], depth + 1)

    plain = (float, np.floating, np.ndarray, pd.DataFrame, pd.Series, dict, tuple, list)
    if isinstance(result, plain):
        add("result", result)
        return out
    for a in ATTRIBUTES:
        with contextlib.suppress(Exception):
            add(a, getattr(result, a))
    if not out:
        for a, v in list(getattr(result, "__dict__", {}).items())[:40]:
            if not a.startswith("_"):
                add(a, v)
    return out


def _run(
    name: str, bound: Dict[str, Any], where: Any = None, c: float = 1.0
) -> Dict[str, float]:
    args = copy.deepcopy(bound)
    if where is not None:
        frame, keys = where
        for k in keys:
            if frame is None:
                args[k] = args[k] * c
            else:
                args[frame][k] = args[frame][k].astype(float) * c
    real = getattr(sp, name)
    kinds = {k: p.kind.name for k, p in inspect.signature(real).parameters.items()}
    positional: List[Any] = []
    keywords: Dict[str, Any] = {}
    for k, v in args.items():
        if kinds.get(k) == "VAR_POSITIONAL":
            positional += list(v)
        elif kinds.get(k) == "POSITIONAL_ONLY":
            positional.append(v)
        else:
            keywords[k] = v
    np.random.seed(0)
    return _numbers(real(*positional, **keywords))


def scan(
    name: str, example: str, factors: Tuple[float, ...] = FACTORS, rtol: float = RTOL
) -> Optional[List[Move]]:
    """Numbers that depend on units, or None when nothing can be rescaled."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        bound = _first_call(name, example)
        if bound is None:
            return None
        targets = {k: w for k, w in _targets(bound).items() if w[1]}
        if not targets:
            return None
        try:
            base, again = _run(name, bound), _run(name, bound)
        except Exception:  # the example needs a file, a network or an extra
            return None
        # a number that changes between two equal calls says nothing here
        base = {
            k: v
            for k, v in base.items()
            if v != 0.0 and abs(again.get(k, np.inf) - v) <= 1e-9 * abs(v)
        }
        for k in _rounding_zeros(base):
            del base[k]
        moves: List[Move] = []
        for what, where in targets.items():
            for c in factors:
                try:
                    new = _run(name, bound, where, c)
                except Exception as exc:
                    moves.append(Move(what, c, repr(exc)[:200], None, None))
                    continue
                for k, v in base.items():
                    if CLOCK.search(k):
                        continue
                    after = new.get(k)
                    powers = (0, 1, 2, -1, -2)
                    if after is None or (
                        min(abs(after / (v * c**p) - 1.0) for p in powers) > rtol
                    ):
                        moves.append(Move(what, c, k, v, after))
        return moves


if __name__ == "__main__":
    import time

    known = examples()
    for wanted in sys.argv[1:] or sorted(known):
        t0 = time.perf_counter()
        found = scan(wanted, known[wanted])
        line = {
            "name": wanted,
            "seconds": round(time.perf_counter() - t0, 2),
            "moves": None if found is None else len(found),
            "moved": sorted({m.what for m in found or []}),
            "first": [str(m) for m in (found or [])[:3]],
        }
        print(json.dumps(line), flush=True)
