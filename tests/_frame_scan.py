"""Run a function's own example again with the same data in another frame.

``scan(name, example)`` captures the first call the example makes and repeats
it on a data frame that holds the same data:

``labels``     the rows carry other, unordered index labels
``repeated``   the index labels repeat, as after ``pd.concat``
``dropped``    the same with a few missing values, so that rows are dropped
               and looked up again (compared with the same holes and
               labels that do not repeat)
``extra``      two more columns the call does not name, one all missing
``columns``    the columns come in the reverse order
``rows``       the rows come in another order

No number may change, and the frame that was passed must not be changed
(``input``).  Used by ``tests/test_frame_contract.py``.  From a shell::

    python -m tests._frame_scan regress did
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import io
import json
import re
import sys
import warnings
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

import numpy as np
import pandas as pd

import statspai as sp
from tests._units_scan import CLOCK, _continuous, _first_call, _numbers, examples

#: the same numbers in the same order go into the estimator, so only the
#: order of a floating point sum may differ
RTOL = 1e-8
#: another order of the rows changes every sum, and where a search stops
RTOL_ROWS = 1e-5
#: next to the largest entry of the result this is a rounding zero
ZERO = 1e-10
#: a draw belongs to a row number, so other rows get it in another order
SEED = re.compile(r"(^|_)(seed|random_state)$")
EXTRA = ("zz_unused_missing", "zz_unused_text")


class Change(NamedTuple):
    """A number that is different although the data are the same."""

    what: str
    entry: str
    before: Optional[float]
    after: Optional[float]

    def __str__(self) -> str:
        return f"{self.what}: {self.entry} {self.before} -> {self.after}"


def _order(n: int) -> np.ndarray:
    return np.random.default_rng(20261223).permutation(n)


def _labels(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_axis(_order(len(df)) + 7, axis=0)


def _repeated(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_axis(np.arange(len(df)) % max(len(df) // 2, 1), axis=0)


def _holes(df: pd.DataFrame) -> pd.DataFrame:
    """Three missing values, each in another row and a continuous column."""
    out = df.copy()
    columns = [c for c in out if _continuous(out[c])]
    for i, row in enumerate((2, len(df) // 3, len(df) // 2 + 1)):
        if columns:
            j = out.columns.get_loc(columns[i % len(columns)])
            out.iloc[row, j] = np.nan
    return out


def _extra(df: pd.DataFrame) -> pd.DataFrame:
    text = np.where(np.arange(len(df)) % 2, "a", "b")
    return df.assign(**{EXTRA[0]: np.nan, EXTRA[1]: text})


def _columns(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.columns[::-1]]


def _rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.iloc[_order(len(df))].reset_index(drop=True)


CHANGES: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "labels": _labels,
    "repeated": _repeated,
    "extra": _extra,
    "columns": _columns,
    "rows": _rows,
}


def _call(name: str, bound: Dict[str, Any]) -> Any:
    real = getattr(sp, name)
    kinds = {k: p.kind.name for k, p in inspect.signature(real).parameters.items()}
    positional: List[Any] = []
    keywords: Dict[str, Any] = {}
    for k, v in bound.items():
        if kinds.get(k) == "VAR_POSITIONAL":
            positional += list(v)
        elif kinds.get(k) == "POSITIONAL_ONLY":
            positional.append(v)
        else:
            keywords[k] = v
    np.random.seed(0)
    return real(*positional, **keywords)


def _other_seed(name: str, bound: Dict[str, Any], key: str) -> Optional[Dict]:
    """The call with another random seed, or None when it takes none."""
    parameters = inspect.signature(getattr(sp, name)).parameters
    seeds = [k for k in parameters if SEED.search(k)]
    if not seeds:
        return None
    args = copy.deepcopy(bound)
    for k in seeds:
        args[k] = 987
    return args


def _dropped(name: str, bound: Dict[str, Any], key: str) -> List[Change]:
    df = _holes(bound[key])
    try:
        base = _numbers(_call(name, {**copy.deepcopy(bound), key: df}), len(df))
        again = _numbers(_call(name, {**copy.deepcopy(bound), key: df}), len(df))
    except Exception:  # missing values are refused
        return []
    # a bootstrap without a seed gives other numbers every time
    base = {k: v for k, v in base.items() if again.get(k) == v}
    try:
        args = {**copy.deepcopy(bound), key: _repeated(df)}
        new = _numbers(_call(name, args), skip=len(df))
    except Exception as exc:
        return [Change("dropped", repr(exc)[:200], None, None)]
    size = max((abs(v) for v in base.values()), default=0.0)
    return [
        Change("dropped", k, v, new.get(k))
        for k, v in base.items()
        if not CLOCK.search(k)
        and (k not in new or abs(new[k] - v) > RTOL * abs(v) + ZERO * size)
    ]


def frame_argument(bound: Dict[str, Any]) -> Optional[str]:
    """The data argument: a frame with a default index, next to no other
    argument that is one value per row."""
    frames = [k for k, v in bound.items() if isinstance(v, pd.DataFrame)]
    if len(frames) != 1:
        return None
    df = bound[frames[0]]
    if not isinstance(df.index, pd.RangeIndex) or len(df) < 4:
        return None
    for k, v in bound.items():
        if k != frames[0] and isinstance(v, (np.ndarray, pd.Series)):
            return None
    return frames[0]


def scan(name: str, example: str) -> Optional[List[Change]]:
    """Numbers that depend on the frame, or None when there is none."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        bound = _first_call(name, example)
        key = None if bound is None else frame_argument(bound)
        if bound is None or key is None:
            return None
        df = bound[key]
        found: List[Change] = []
        try:
            passed = copy.deepcopy(bound)
            base = _numbers(_call(name, passed), skip=len(df))
            again = _numbers(_call(name, copy.deepcopy(bound)), skip=len(df))
        except Exception:  # the example needs a file, a network or an extra
            return None
        if not passed[key].equals(df) or list(passed[key]) != list(df):
            found.append(Change("input", "the data frame was changed", None, None))
        base = {
            k: v
            for k, v in base.items()
            if abs(again.get(k, np.inf) - v) <= 1e-12 * abs(v) and not CLOCK.search(k)
        }
        if not base:
            return found or None
        size = max(abs(v) for v in base.values())

        def differ(new: Dict[str, float], k: str, rtol: float) -> bool:
            after = new.get(k)
            v = base[k]
            return after is None or abs(after - v) > rtol * abs(v) + ZERO * size

        drawn: Set[str] = set()
        for what, change in CHANGES.items():
            args = copy.deepcopy({k: v for k, v in bound.items() if k != key})
            args[key] = change(df.copy())
            args = {k: args[k] for k in bound}
            rtol = RTOL_ROWS if what == "rows" else RTOL
            try:
                new = _numbers(_call(name, args), skip=len(df))
            except Exception as exc:
                found.append(Change(what, repr(exc)[:200], None, None))
                continue
            moved = [k for k in base if differ(new, k, rtol)]
            if what == "rows" and moved:
                seeded = _other_seed(name, bound, key)
                if seeded is not None:
                    other = _numbers(_call(name, seeded), skip=len(df))
                    drawn = {k for k in base if differ(other, k, RTOL)}
            found += [Change(what, k, base[k], new.get(k)) for k in moved]
        found += _dropped(name, bound, key)
        found = [c for c in found if c.what != "rows" or c.entry not in drawn]
        return found


def summary(name: str, found: Optional[List[Change]]) -> Dict[str, Any]:
    first: Dict[str, Tuple[int, str]] = {}
    for c in found or []:
        n, text = first.get(c.what, (0, str(c)))
        first[c.what] = (n + 1, text)
    return {"name": name, "changes": None if found is None else first}


if __name__ == "__main__":
    known = examples()
    for wanted in sys.argv[1:] or sorted(known):
        print(json.dumps(summary(wanted, scan(wanted, known[wanted]))), flush=True)
