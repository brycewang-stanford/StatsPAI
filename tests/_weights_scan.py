"""Run a weighted estimator with missing, zero, negative and infinite weights.

``scan(name)`` takes the call of ``tests/_weights_calls.py`` and gives a few
rows a bad weight. Every number of the result, counts and degrees of freedom
included, is compared with the call on the data without these rows. Used by
``tests/test_weights_contract.py``.  From a shell::

    python -m tests._weights_scan regress cox      # one line of JSON each
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import types
import warnings
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

from tests import _weights_calls
from tests._weights_calls import CALLS, frame

RTOL = 1e-8
#: next to the largest entry of its own array this is a rounding zero
ZERO = 1e-10
#: and so is this next to the largest number of the result (a score at the root)
TINY = 1e-13
#: what says that rows were dropped, a timing, or a copy of the input
SKIP = re.compile(
    r"seconds|elapsed|runtime|timestamp|dropped|zero_weight|n_missing|n_rows|"
    r"n_input|listwise|provenance|hash|missing_by_role|n_total_rows|n_excluded|raw_n",
    re.I,
)
UNIT_FRAMES = {"panel": "id", "two": "id"}
KINDS = {"missing": np.nan, "zero": 0.0, "negative": -1.0, "infinite": np.inf}


class Outcome(NamedTuple):
    """What a call did: ``raised`` or the numbers, and the warnings."""

    raised: str
    message: str
    numbers: Dict[str, float]
    warned: List[str]


def numbers(result: Any, sizes: Tuple[int, ...] = ()) -> Dict[str, float]:
    """Every number on a result by its path, without one-per-row arrays."""
    out: Dict[str, float] = {}
    seen = set()

    def add(path: str, v: Any, depth: int) -> None:
        if len(out) > 3000 or depth > 5 or SKIP.search(path) or v is None:
            return
        if isinstance(v, str):  # a cell of a printed table
            with contextlib.suppress(ValueError):
                out[path] = float(v)
            return
        if isinstance(v, (bool, np.bool_, bytes)):
            return
        if hasattr(v, "get_lines"):  # the axes of a figure
            drawn = [q.get_xydata() for q in v.get_lines()]
            drawn += [np.asarray(q.get_offsets()) for q in v.collections]
            v = [q for q in drawn if len(q) not in sizes]
        if callable(v):
            return
        if isinstance(v, (int, float, np.integer, np.floating)):
            out[path] = float(v)
            return
        if isinstance(v, (pd.Series, pd.Index)):
            v = v.to_numpy()
        if isinstance(v, pd.DataFrame):
            if len(v) not in sizes:
                for c in v.columns:
                    add(f"{path}.{c}", v[c].to_numpy(), depth)
            return
        if isinstance(v, np.ndarray):
            if v.ndim and v.shape[0] in sizes:
                return
            if v.dtype.kind not in "fiu":
                for i, q in enumerate(v.ravel()[:60]):
                    if isinstance(q, (str, int, float, np.number)):
                        add(f"{path}[{i}]", q, depth + 1)
                return
            for i, q in enumerate(v.ravel()[:60]):
                out[f"{path}[{i}]"] = float(q)
            return
        if id(v) in seen:
            return
        seen.add(id(v))
        if isinstance(v, dict):
            for q in list(v)[:80]:
                add(f"{path}.{q}", v[q], depth + 1)
        elif isinstance(v, (list, tuple)):
            if len(v) not in sizes:
                for i, q in enumerate(v[:30]):
                    add(f"{path}[{i}]", q, depth + 1)
        elif type(v).__module__.startswith("statspai"):
            for a, q in list(getattr(v, "__dict__", {}).items()):
                if not a.startswith("_"):
                    add(f"{path}.{a}", q, depth + 1)

    add("r", result, 0)
    if not out:  # everything is behind methods
        for a, q in getattr(result, "__dict__", {}).items():
            if not re.search("provenance|_call|_inputs|_options", a):
                add(f"r.{a}", q, 1)
    return out


def run(name: str, data: pd.DataFrame, sizes: Tuple[int, ...] = ()) -> Outcome:
    np.random.seed(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                result = CALLS[name][1](data.copy())
            except Exception as exc:
                return Outcome(type(exc).__name__, str(exc), {}, [])
    with contextlib.suppress(Exception):
        import matplotlib.pyplot as plt

        plt.close("all")
    said = [str(w.message) for w in caught]
    return Outcome("", "", numbers(result, sizes), said)


_run = run


def bad_rows(name: str, data: pd.DataFrame) -> np.ndarray:
    """A few rows; whole units on a panel, whose weights are per unit."""
    unit = UNIT_FRAMES.get(CALLS[name][0])
    if unit is None:
        rows = np.zeros(len(data), bool)
        rows[[k for k in (3, 10, 17, 40, 77) if k < len(data) / 2]] = True
        return rows
    return data[unit].isin([5, 6]).to_numpy()


def differences(a: Dict[str, float], b: Dict[str, float]) -> List[str]:
    """Entries of ``a`` (rows deleted) that ``b`` does not repeat."""
    group = re.compile(r"\[[^\]]*\]$")
    size: Dict[str, float] = {}
    for k, v in a.items():
        if np.isfinite(v):
            g = group.sub("", k)
            size[g] = max(size.get(g, 0.0), abs(v))
    largest = max(size.values(), default=0.0)
    out = []
    for k in sorted(set(a) | set(b)):
        u, v = a.get(k, np.nan), b.get(k, np.nan)
        if (k in a) != (k in b):
            out.append(f"{k}: {u:.10g} -> {v:.10g} (absent)")
        elif not (np.isfinite(u) or np.isfinite(v)):
            continue
        elif not abs(u - v) <= RTOL * abs(u) + max(
            ZERO * size.get(group.sub("", k), 0.0), TINY * largest
        ):
            out.append(f"{k}: {u:.10g} -> {v:.10g}")
    return out


def said_so(outcome: Outcome, kept: Outcome) -> List[str]:
    """The warnings about the rows: those the call without them does not give."""
    figures = re.compile(r"[-+.\de]*\d")
    known = {figures.sub("#", w) for w in kept.warned}
    return [
        w
        for w in outcome.warned
        if re.search(r"weight|missing|dropped", w, re.I)
        and figures.sub("#", w) not in known
    ]


class _Given:
    """``sp`` whose functions get ``weights="w"`` as the values of the column."""

    def __init__(self, target: Any, state: Dict[str, Any]) -> None:
        self._target, self._state = target, state

    def __getattr__(self, name: str) -> Any:
        found = getattr(self._target, name)
        if callable(found) or isinstance(found, types.ModuleType):
            return _Given(found, self._state)
        return found

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        def given(v: Any) -> Any:
            if not (isinstance(v, str) and v == "w"):
                return v
            self._state["used"] = True
            return self._state["form"](self._state["data"]["w"])

        return self._target(
            *map(given, args), **{k: given(v) for k, v in kwargs.items()}
        )


def run_given(name: str, data: pd.DataFrame, form: Any, sizes: Any = ()) -> Outcome:
    """:func:`run` with ``form(column)`` for the name of the weight column."""
    state = {"data": data, "form": form, "used": False}
    real = _weights_calls.sp
    _weights_calls.sp = _Given(real, state)  # type: ignore[assignment]
    try:
        out = run(name, data, sizes)
    finally:
        _weights_calls.sp = real
    return out if state["used"] else Outcome("NotUsed", "", {}, [])


def takes_values(name: str) -> bool:
    """Whether the call works with the weights as an array."""
    return not run_given(name, frame(CALLS[name][0]), np.asarray).raised


def scan(name: str, form: Any = None) -> Dict[str, Any]:
    """``form``: hand the weights over as ``form(column)``, not by name."""
    data = frame(CALLS[name][0])
    rows = bad_rows(name, data)
    sizes = (len(data), int((~rows).sum()))

    def run(name: str, data: pd.DataFrame, sizes: Tuple[int, ...]) -> Outcome:
        return (
            _run(name, data, sizes)
            if form is None
            else run_given(name, data, form, sizes)
        )

    kept = run(name, data[~rows], sizes)
    out: Dict[str, Any] = {"name": name, "base": kept.raised + kept.message[:200]}
    out["n_numbers"] = len(kept.numbers)
    if kept.raised:
        return out
    again = run(name, data[~rows], sizes)
    fixed = {
        k
        for k in kept.numbers
        if not differences({k: kept.numbers[k]}, {k: again.numbers.get(k, np.nan)})
    }
    out["n_random"] = len(kept.numbers) - len(fixed)
    for kind, value in {**KINDS, "all_zero": 0.0}.items():
        bad = data.copy()
        bad.loc[rows if kind != "all_zero" else np.ones(len(data), bool), "w"] = value
        got = run(name, bad, sizes)
        if got.raised:
            out[kind] = {
                "does": "refuses",
                "error": got.raised,
                "text": got.message[:240],
            }
            continue
        moved = differences(
            {k: v for k, v in kept.numbers.items() if k in fixed},
            {
                k: v
                for k, v in got.numbers.items()
                if k in fixed or k not in kept.numbers
            },
        )
        out[kind] = {
            "does": "differs" if moved else "drops",
            "warns": bool(said_so(got, kept)),
            "moved": moved,
            "n_moved": len(moved),
            "said": [w[:140] for w in said_so(got, kept)][:2],
        }
    return out


if __name__ == "__main__":
    for wanted in sys.argv[1:] or list(CALLS):
        print(json.dumps(scan(wanted)), flush=True)
