"""Run a function's own example at three confidence levels.

``scan(name, example)`` repeats the first call of the example with
``alpha`` = 0.10, 0.05 and 0.01 (or the matching ``level`` / ``conf_level``).
Every number that moves is a confidence limit or follows from one. A limit
``centre + q(alpha) * se`` moves by amounts whose ratio

    (v(.01) - v(.05)) / (v(.05) - v(.10))

is 1.954 for the normal distribution and larger for a t distribution, never
smaller, and the centre it implies is a number of the result, or the centre of
the other limit of the pair. ``scan`` tries the plain, log, logit, Fisher z,
log-log and square root scale, the scales of ``100 (exp(b) - 1)``, ``1 +
exp(b)``, ``1 - exp(b)`` and ``1 / b``, and the percentiles NumPy computed at
that level. It returns one ``Limit`` per number that moved, and per number that
is named like a limit and did not move (``frozen``). Used by
``tests/test_level_contract.py``. From a shell::

    python -m tests._level_scan regress did
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import io
import itertools
import json
import re
import sys
import warnings
from typing import Any, Dict, Iterator, List, NamedTuple, Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats

import statspai as sp
from tests._frame_scan import _call
from tests._level_calls import CALLS, METHODS, SETUP
from tests._units_scan import CLOCK, _first_call, _numbers, examples

ALPHAS = (0.10, 0.05, 0.01)
NAMES = ("alpha", "level", "conf_level", "ci_level", "confidence", "ci")


def _steps(q) -> float:
    return (q[2] - q[1]) / (q[1] - q[0])


def _ratio(q) -> float:
    return _steps([q(1 - x / 2) for x in ALPHAS])


NORMAL = _ratio(stats.norm.ppf)
#: normal limits whose tail is another share of alpha than one half
TAILS = {"one-sided": 1.0, "halved": 0.25}

SCALES = {
    "plain": lambda v: v,
    "log": np.log,
    "logit": lambda v: np.log(v / (1 - v)),
    "atanh": np.arctanh,
    "loglog": lambda v: np.log(-np.log(v)),
    "sqrt": np.sqrt,
    "percent": lambda v: np.log1p(v / 100),  # 100 (exp(b) - 1)
    "duration": lambda v: np.log(v - 1),  # 1 / (1 - p) with p on the logit scale
    "complement log": lambda v: np.log(1 - v),  # attributable fractions
    "reciprocal": lambda v: 1 / v,  # number needed to treat
}
#: the level itself, or its complement
NAMED_LEVEL = re.compile(
    r"(^|[._])(alpha|level|conf_level|confidence|confidence_level"
    r"|coverage_target|group_coverage_targets\.\w+)(\[\d+\])?$",
    re.I,
)
#: a number with such a name should be a limit
LIMIT = re.compile(
    r"(^|[._])((ci|conf|cband|limit)(\d|[._\[]|$)"
    r"|(?<!se_)(?<!p_)(lower|upper)(\[|$)|(ll|ul)\[)",
    re.I,
)


class Limit(NamedTuple):
    """A number that moves with the level and where it comes from.

    ``kind`` is a scale of ``SCALES`` when the limit is ``centre + q se`` on
    that scale (``df`` is ``inf`` for the normal quantile), with ``one-sided``
    or ``halved`` before it when the tail is ``alpha`` or ``alpha / 4``,
    ``percentile`` and ``critical`` when it follows from a quantile NumPy
    computed at that level (:meth:`_Quantiles.explains`), ``printed`` when only
    ``summary()`` has it, ``unseeded`` when it is random, ``frozen`` when it is
    named like a limit and does not move, ``lost`` when it is finite at one
    level and not at a lower one, else ``other``.
    """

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


class _Fit(NamedTuple):
    scale: str
    df: float
    centre: float
    se: float  # negative for a lower limit


def _fits(values) -> List[_Fit]:
    """Every scale on which the three values are ``centre + q(alpha) se``."""
    v = np.asarray(values, dtype=float)
    out = []
    for scale, f in SCALES.items():
        with np.errstate(all="ignore"):
            t = f(v)
        if not np.isfinite(t).all() or t[1] == t[0]:
            continue
        df = _df((t[2] - t[1]) / (t[1] - t[0]))
        if df is not None:
            q = [stats.t.ppf(1 - a / 2, df) for a in ALPHAS]
            se = (t[1] - t[0]) / (q[1] - q[0])
            out.append(_Fit(scale, df, float(t[1] - q[1] * se), float(se)))
        for name, share in TAILS.items():
            q = [stats.norm.ppf(1 - a * share) for a in ALPHAS]
            if abs((t[2] - t[1]) / (t[1] - t[0]) / _steps(q) - 1) < 1e-6:
                se = (t[1] - t[0]) / (q[1] - q[0])
                centre = float(t[1] - q[1] * se)
                out.append(_Fit(f"{name} {scale}", np.inf, centre, float(se)))
    return out


def _scale(kind: str) -> str:
    """``log`` for ``one-sided log``."""
    head, _, rest = kind.partition(" ")
    return rest if head in TAILS else kind


def classify(values, centres: np.ndarray, others: List[_Fit] = ()) -> tuple:
    """``(kind, df)`` of a number: its centre is one of ``centres`` or that of
    the opposite limit among ``others``."""
    for fit in _fits(values):
        with np.errstate(all="ignore"):
            known = SCALES[_scale(fit.scale)](centres)
        known = np.append(known[np.isfinite(known)], 0.0)
        near = 1e-5 * (abs(fit.centre) + abs(fit.se))
        if np.min(np.abs(known - fit.centre)) < near:
            return fit.scale, fit.df
        for o in others:
            if (
                o.scale == fit.scale
                and abs(o.centre - fit.centre) < near
                and abs(o.se / fit.se + 1) < 1e-4
            ):
                return fit.scale, fit.df
    return "other", np.nan


class _Quantiles:
    """Records what NumPy's quantile functions return at ``alpha / 2``,
    ``1 - alpha / 2``, ``alpha`` and ``1 - alpha`` while a function runs."""

    NAMES = ("quantile", "percentile", "nanquantile", "nanpercentile")

    def __init__(self) -> None:
        #: per level, one dict per tail: which call it was -> what it returned
        self.runs: List[tuple] = []

    @contextlib.contextmanager
    def record(self, alpha: float) -> Iterator[None]:
        tails: tuple = ({}, {}, {}, {})
        calls = itertools.count()
        real = {n: getattr(np, n) for n in self.NAMES}

        def spy(name: str) -> Any:
            unit = 100.0 if "percent" in name else 1.0

            def call(a: Any, q: Any, *args: Any, **kwargs: Any) -> Any:
                number = next(calls)
                out = real[name](a, q, *args, **kwargs)
                probability = np.atleast_1d(np.asarray(q, dtype=float)) / unit
                rows = np.asarray(out, dtype=float)
                rows = rows.reshape(probability.size, -1) if probability.size else rows
                for tail, p in zip(tails, (alpha / 2, 1 - alpha / 2, alpha, 1 - alpha)):
                    for row in rows[np.abs(probability - p) < 1e-9]:
                        tail[number, len(row)] = row[:4000]
                return out

            return call

        try:
            for n in self.NAMES:
                setattr(np, n, spy(n))
            yield
        finally:
            for n in self.NAMES:
                setattr(np, n, real[n])
        self.runs.append(tails)

    def explains(self, values: tuple, centres: np.ndarray) -> Optional[str]:
        """``percentile``: the values are the ``alpha / 2`` or the ``1 - alpha
        / 2`` quantile of one sample at every level, its exponential, or a
        number of the result, or twice one, minus it (basic bootstrap;
        observed minus predicted). ``critical``: they are a centre plus such a
        quantile, or the one at ``1 - alpha``, times a standard error (the
        bootstrap t and the band from the maximum of a process)."""
        v = np.array(values)
        for tail in range(4):
            found = [run[tail] for run in self.runs[: len(ALPHAS)]]
            # a call at a fixed probability is a tail at one level only
            same = [k for k in found[0] if all(k in f for f in found)]
            if not same:
                continue
            q = np.array([np.concatenate([f[k] for k in same]) for f in found])
            if tail < 2:
                with np.errstate(all="ignore"):
                    for w in (v, np.log(v)):
                        if (
                            (np.abs(q - w[:, None]) <= 1e-9 * np.abs(w[:, None]))
                            .all(0)
                            .any()
                        ):
                            return "percentile"
                    total = q + v[:, None]
                level = np.ptp(total, axis=0) <= 1e-9 * (1e-300 + np.abs(v).max())
                for c in total[0, level]:
                    if np.isclose(np.r_[centres, 2 * centres], c, rtol=1e-9).any():
                        return "percentile"
            for s in q.T[:200]:
                if not np.isfinite(s).all() or s[1] == s[0] or not s.all():
                    continue
                scale = (v[1] - v[0]) / (s[1] - s[0])
                centre = v[1] - scale * s[1]
                near = 1e-7 * (abs(centre) + abs(scale * s[1]))
                if (
                    abs(v[2] - centre - scale * s[2]) < near
                    and np.min(np.abs(np.append(centres, 0.0) - centre)) < near
                ):
                    return "critical"
        return None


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
    if isinstance(result, pd.DataFrame):  # _numbers stops after 15 columns
        out.update(_numbers(result.iloc[:, 15:]))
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


#: ``alpha`` is a weight or a tail probability here, not a level
NOT_A_LEVEL = frozenset({"katz_centrality", "pagerank", "neural_causal_plot"})


#: pass ``alpha`` on through ``**kwargs``
LEVEL_IN_KWARGS = frozenset(
    {
        "dml",
        "instrumental_forest",
        "ivreg",
        "match",
        "mecloglog",
        "megamma",
        "melogit",
        "menbreg",
        "meoprobit",
        "mepoisson",
        "meprobit",
        "panel",
        "policy_tree",
        "rdd",
    }
)


def level_argument(name: str) -> Optional[str]:
    if name in NOT_A_LEVEL:
        return None
    if name in LEVEL_IN_KWARGS:
        return "alpha"
    try:
        known = inspect.signature(getattr(sp, name)).parameters
    except (TypeError, ValueError):
        return None
    for k in NAMES:
        if k in known and isinstance(known[k].default, float):
            if known[k].default != 1.0:  # the weight of a mixture, a penalty
                return k
    return None


def level_value(name: str, alpha: float) -> float:
    """``alpha`` in the unit of the level argument of ``sp.<name>``."""
    known = inspect.signature(getattr(sp, name)).parameters
    key = level_argument(name)
    default = known[key].default if key in known else 0.05
    if default > 1:  # a percentage
        return 100 * (1 - alpha)
    return alpha if default < 0.5 else 1 - alpha


@contextlib.contextmanager
def _seeded() -> Iterator[None]:
    """``numpy.random.default_rng()`` without a seed gives the same draws in
    every run."""
    real = np.random.default_rng
    np.random.default_rng = lambda seed=None: real(0 if seed is None else seed)
    try:
        yield
    finally:
        np.random.default_rng = real


def _run(name: str, args: Dict[str, Any]) -> tuple:
    result = _call(name, args)
    out = _read(result)
    if name in METHODS:
        out.update({f"method.{k}": v for k, v in _read(METHODS[name](result)).items()})
    text = ""
    with contextlib.suppress(Exception):
        text = str(result.summary())
    return out, text


def _printed(texts: List[str], numbers: np.ndarray) -> List[Limit]:
    """Limits that only the text of ``summary()`` holds. One is recognised
    when a line ``centre + q se``, ``q`` normal or t, passes through the three
    of them to the last digit printed, and its centre is a number of the result
    or of the text."""
    found = [re.findall(r"(?<![\w.])-?\d+\.\d+(?![\w.%])", s) for s in texts]
    if len({len(f) for f in found}) != 1:
        return []
    shown = [np.array([float(s) for s in row]) for row in zip(*found)]
    centres = np.append(numbers, [v[0] for v in shown if np.ptp(v) == 0])
    headers = [[c * a for a in ALPHAS] for c in (1, 0.5)]
    headers += [[1 - x for x in h] for h in headers]
    out = []
    for i, (v, row) in enumerate(zip(shown, zip(*found))):
        if np.ptp(v) == 0 or any(np.allclose(v, h) for h in headers):
            continue
        half = 0.51 * 10.0 ** -min(len(s.partition(".")[2]) for s in row)
        kind = "other"
        # the second for the t distribution
        for df in (np.inf, _df(_steps(v)) if v[0] != v[1] else None):
            if df is None:
                continue
            q = stats.t.ppf(1 - np.array(ALPHAS) / 2, df)
            se = (v[2] - v[0]) / (q[2] - q[0])
            line = abs(v[1] - v[0] - (q[1] - q[0]) * se) <= 2 * half
            if (
                line
                and (abs(v[0] - q[0] * se - centres) <= 5 * half + 1e-3 * abs(se)).any()
            ):
                kind = "printed"
        out.append(Limit(f"summary[{i}]", kind, np.inf, tuple(map(float, v))))
    return out


@functools.lru_cache(maxsize=4)
def arguments_of(name: str, example: str = "") -> Optional[Dict[str, Any]]:
    """Arguments of the call a function is run with: the one of
    ``tests/_level_calls.py``, else the first of its example. Copy them before
    a call: they are kept for the next caller."""
    source = SETUP + CALLS[name] if name in CALLS else example or examples()[name]
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return _first_call(name, source)


def fit_at(name: str, args: Dict[str, Any], alpha: float) -> Any:
    """The result of ``sp.<name>`` at another level of significance."""
    key = level_argument(name)
    args = {**copy.deepcopy(args), key: level_value(name, alpha)}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with _seeded():
            return _call(name, args)


def scan(name: str, example: str) -> Optional[List[Limit]]:
    """The numbers that move with the level; None when the example cannot run."""
    key = level_argument(name)
    if key is None:
        return None
    bound = arguments_of(name, example)
    if bound is None:
        return None
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        runs: List[Dict[str, float]] = []
        texts: List[str] = []
        quantiles = _Quantiles()
        try:
            for a in (*ALPHAS, ALPHAS[1]):
                args = copy.deepcopy(bound)
                args[key] = level_value(name, a)
                with quantiles.record(a), _seeded():
                    numbers, text = _run(name, args)
                runs.append(numbers)
                texts.append(text)
        except Exception:
            return None
    a, b, c, again = runs
    fixed = {k: v for k, v in b.items() if a.get(k) == v == c.get(k)}
    centres = np.array(sorted({v for v in fixed.values() if np.isfinite(v)}))
    moved: Dict[str, tuple] = {}
    out: List[Limit] = []
    for k, v in b.items():
        if k in fixed or CLOCK.search(k) or NAMED_LEVEL.search(k):
            continue
        values = (a.get(k, np.nan), v, c.get(k, np.nan))
        if not np.isfinite([*values, again.get(k, np.nan)]).all():
            continue
        # a draw without a seed moves as much between two equal calls as with
        # the level; the quadrature of SciPy < 1.16 only in the eighth digit
        move = max(abs(values[0] - v), abs(values[2] - v))
        if move < 1e-10 * abs(v):
            continue
        if abs(again[k] - v) > 1e-4 * move:
            out.append(Limit(k, "unseeded", np.nan, values))
        else:
            moved[k] = values
    others = [f for v in moved.values() for f in _fits(v)]
    for k, v in moved.items():
        kind, df = quantiles.explains(v, centres), np.nan
        if kind is None:
            kind, df = classify(v, centres, others)
        out.append(Limit(k, kind, df, v))
    # finite at one level, missing or infinite at a lower one
    for k in filter(LIMIT.search, {**a, **b, **c}):
        v = tuple(x.get(k, np.nan) for x in runs[: len(ALPHAS)])
        finite = np.isfinite(v)
        if (~finite[:-1] & finite[1:]).any():
            out.append(Limit(k, "lost", np.nan, v))
    if not moved:
        return out + _printed(texts[: len(ALPHAS)], centres[:300])
    out += [
        Limit(k, "frozen", np.nan, (v,) * 3)
        for k, v in fixed.items()
        if LIMIT.search(k) and v not in (0.0, 1.0)
    ]
    return out


#: kinds that need a reason in ``tests/test_level_contract.py``
UNEXPLAINED = ("other", "frozen", "lost", "unseeded")


def summary(name: str, found: Any) -> Dict[str, Any]:
    if found is None:
        return {"name": name, "n": None}
    other = [f"{x.kind} {x.entry} {x.values}" for x in found if x.kind in UNEXPLAINED]
    kinds = sorted({f"{x.kind}:{x.df:.4g}" for x in found if x.kind not in UNEXPLAINED})
    return {
        "name": name,
        "n": len(found),
        "other": len(other),
        "kinds": kinds[:6],
        "first": other[:3],
    }


if __name__ == "__main__":
    known = {**dict.fromkeys(CALLS, ""), **examples()}
    for wanted in sys.argv[1:] or sorted(n for n in known if level_argument(n)):
        print(json.dumps(summary(wanted, scan(wanted, known[wanted]))), flush=True)
