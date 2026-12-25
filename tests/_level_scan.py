"""Run a function's own example at three confidence levels.

``scan(name, example)`` repeats the first call of the example with
``alpha`` = 0.10, 0.05 and 0.01 (or the matching ``level`` / ``conf_level``).
Every number that moves is a confidence limit or follows from one. A limit
``centre + q(alpha) * se`` moves by amounts whose ratio

    (v(.01) - v(.05)) / (v(.05) - v(.10))

is 1.954 for the normal distribution and larger for a t distribution, never
smaller, and the centre it implies is a number of the result. ``scan`` tries
the plain, log, logit, Fisher z and log-log scale and returns one ``Limit`` per number that
moved. Used by ``tests/test_level_contract.py``. From a shell::

    python -m tests._level_scan regress did
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import io
import json
import sys
import warnings
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np
from scipy import optimize, stats

import statspai as sp
from tests._frame_scan import _call
from tests._units_scan import CLOCK, _first_call, _numbers, examples

ALPHAS = (0.10, 0.05, 0.01)
NAMES = ("alpha", "level", "conf_level", "ci_level", "confidence", "ci")


def _ratio(q) -> float:
    a, b, c = (q(1 - x / 2) for x in ALPHAS)
    return (c - b) / (b - a)


NORMAL = _ratio(stats.norm.ppf)

SCALES = {
    "plain": lambda v: v,
    "log": np.log,
    "logit": lambda v: np.log(v / (1 - v)),
    "atanh": np.arctanh,
    "loglog": lambda v: np.log(-np.log(v)),
    "sqrt": np.sqrt,
}


class Limit(NamedTuple):
    """A number that moves with the level: its distribution, or ``other``."""

    entry: str
    kind: str
    df: float
    values: tuple


def _df(ratio: float) -> Optional[float]:
    """Degrees of freedom of the t distribution with this ratio."""
    if abs(ratio / NORMAL - 1) < 1e-6:
        return np.inf
    if not NORMAL < ratio < _ratio(lambda p: stats.t.ppf(p, 1)):
        return None

    def gap(x):
        return _ratio(lambda p: stats.t.ppf(p, np.exp(x))) - ratio

    return float(np.exp(optimize.brentq(gap, 0.0, 25.0))) if gap(25.0) < 0 else np.inf


def classify(values, centres: np.ndarray) -> tuple:
    v = np.asarray(values, dtype=float)
    for scale, f in SCALES.items():
        with np.errstate(all="ignore"):
            t = f(v)
            known = f(centres)
        if not np.isfinite(t).all() or t[1] == t[0]:
            continue
        df = _df((t[2] - t[1]) / (t[1] - t[0]))
        if df is None:
            continue
        q = [stats.t.ppf(1 - a / 2, df) for a in ALPHAS]
        se = (t[1] - t[0]) / (q[1] - q[0])
        centre = t[1] - q[1] * se
        known = np.append(known[np.isfinite(known)], 0.0)
        if np.min(np.abs(known - centre)) < 1e-5 * (abs(centre) + abs(se)):
            return scale, df
    return "other", np.nan


def _attributes(result: Any) -> Dict[str, Any]:
    """Public instance attributes and properties of a result object."""
    names = set(getattr(result, "__dict__", {}))
    names |= {k for k, v in inspect.getmembers(type(result)) if isinstance(v, property)}
    out = {}
    for k in sorted(names):
        if not k.startswith("_"):
            with contextlib.suppress(Exception):
                value = getattr(result, k)
                out[k] = value.to_dict() if type(value).__name__ == "Series" else value
    return out


def _read(result: Any) -> Dict[str, float]:
    """``_numbers`` plus every place where a result keeps its limits."""
    out = _numbers(result)
    for a in ("conf_int_lower", "conf_int_upper", "detail", "model_info", "ci_"):
        with contextlib.suppress(Exception):
            part = _numbers({a: getattr(result, a)})
            out.update({k.replace("result.", "", 1): v for k, v in part.items()})
    # every public attribute and property, whatever its name
    named = {} if isinstance(result, (dict, tuple, float)) else _attributes(result)
    for a, value in named.items():
        with contextlib.suppress(Exception):
            part = _numbers({a: value})
            out.update({k.replace("result.", "", 1): v for k, v in part.items()})
    for a in ("conf_int", "tidy"):
        with contextlib.suppress(Exception):
            table = getattr(result, a)()
            table.columns = [
                f"limit{i}" if a == "conf_int" else c
                for i, c in enumerate(table.columns)
            ]
            part = _numbers({f"{a}()": table})
            out.update({k.replace("result.", "", 1): v for k, v in part.items()})
    return out


def level_argument(name: str) -> Optional[str]:
    try:
        known = inspect.signature(getattr(sp, name)).parameters
    except (TypeError, ValueError):
        return None
    for k in NAMES:
        if k in known and isinstance(known[k].default, float):
            return k
    return None


def _value(default: float, alpha: float) -> float:
    if default > 1:  # a percentage
        return 100 * (1 - alpha)
    return alpha if default < 0.5 else 1 - alpha


def scan(name: str, example: str) -> Optional[List[Limit]]:
    """The numbers that move with the level; None when the example cannot run."""
    key = level_argument(name)
    if key is None:
        return None
    default = inspect.signature(getattr(sp, name)).parameters[key].default
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        bound = _first_call(name, example)
        if bound is None:
            return None
        runs: List[Dict[str, float]] = []
        try:
            for a in (*ALPHAS, ALPHAS[1]):
                args = copy.deepcopy(bound)
                args[key] = _value(default, a)
                runs.append(_read(_call(name, args)))
        except Exception:
            return None
    a, b, c, again = runs
    fixed = {k: v for k, v in b.items() if a.get(k) == v == c.get(k)}
    centres = np.array(sorted({v for v in fixed.values() if np.isfinite(v)}))
    out = []
    for k, v in b.items():
        if k in fixed or CLOCK.search(k) or k not in a or k not in c:
            continue
        if not np.isfinite([a[k], v, c[k], again.get(k, np.nan)]).all():
            continue
        # a draw without a seed moves as much between two equal calls as with
        # the level; the quadrature of SciPy < 1.16 only in the eighth digit
        if abs(again[k] - v) > 1e-4 * max(abs(a[k] - v), abs(c[k] - v)):
            continue
        if any(w in k.lower() for w in ("alpha", "level")) and a[k] in (
            _value(default, ALPHAS[0]),
        ):
            continue
        kind, df = classify((a[k], v, c[k]), centres)
        out.append(Limit(k, kind, df, (a[k], v, c[k])))
    return out


def summary(name: str, found: Any) -> Dict[str, Any]:
    if found is None:
        return {"name": name, "n": None}
    other = [f"{x.entry} {x.values}" for x in found if x.kind == "other"]
    kinds = sorted({f"{x.kind}:{x.df:.4g}" for x in found if x.kind != "other"})
    return {
        "name": name,
        "n": len(found),
        "other": len(other),
        "kinds": kinds[:6],
        "first": other[:3],
    }


if __name__ == "__main__":
    known = examples()
    for wanted in sys.argv[1:] or sorted(n for n in known if level_argument(n)):
        print(json.dumps(summary(wanted, scan(wanted, known[wanted]))), flush=True)
