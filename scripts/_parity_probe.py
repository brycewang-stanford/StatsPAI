"""Pytest plugin that measures what a parity test compares.

Loaded by ``scripts/parity_acceptance.py --measure``. It records the relative
gap of every ``assert_allclose`` and ``pytest.approx`` comparison, the values
each argument of the function took, and the files that were read. The
acceptance card is filled from this record, never by hand.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from _pytest import approx as _approx

ROOT = Path(__file__).resolve().parents[1]
#: Gaps below this in absolute terms are rounding around a zero.
ABS_FLOOR = 1e-10

STATE = {"node": "", "phase": "collect"}
TESTS: dict = {}
CALLS: list = []
OPENED: set = set()


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, os.PathLike)):
        OPENED.add(os.path.abspath(os.fspath(args[0])))


def _record(actual, desired):
    try:
        a, b = np.broadcast_arrays(
            np.asarray(actual, dtype=float), np.asarray(desired, dtype=float)
        )
    except (TypeError, ValueError):
        return
    ok = np.isfinite(a) & np.isfinite(b)
    if STATE["phase"] != "call" or not ok.any():
        return
    gap = np.abs(a[ok] - b[ok])
    # Exact zero in the reference has no relative error; the absolute gap
    # stands in for it.
    scale = np.where(b[ok] == 0, 1.0, np.abs(b[ok]))
    rel = gap / scale
    rel = np.where((rel > 1e-6) & (gap <= ABS_FLOOR), 0.0, rel)
    entry = TESTS.setdefault(STATE["node"], {"n": 0, "worst": 0.0})
    entry["n"] += int(ok.sum())
    entry["worst"] = max(entry["worst"], float(rel.max()))


def _describe(value):
    if value is None or isinstance(value, (bool, int, float, str, np.generic)):
        return repr(value.item() if isinstance(value, np.generic) else value)
    return f"<{type(value).__name__}>"


def _watch(sp, name):
    func = getattr(sp, name)
    sig = inspect.signature(func)

    @functools.wraps(func)
    def watched(*args, **kwargs):
        out = func(*args, **kwargs)
        try:
            bound = sig.bind(*args, **kwargs).arguments
        except TypeError:  # an accepted alias of an argument name
            bound = kwargs
        flat = {}
        for key, value in bound.items():
            if sig.parameters.get(key) is not None and (
                sig.parameters[key].kind is inspect.Parameter.VAR_KEYWORD
            ):
                flat.update(value)
            else:
                flat[key] = value
        CALLS.append(
            [STATE["node"], STATE["phase"], {k: _describe(v) for k, v in flat.items()}]
        )
        return out

    setattr(sp, name, watched)


def pytest_addoption(parser):
    parser.addoption("--probe-function")
    parser.addoption("--probe-out")


def pytest_configure(config):
    sys.addaudithook(_audit)
    import statspai as sp

    _watch(sp, config.getoption("--probe-function"))

    allclose = np.testing.assert_allclose

    @functools.wraps(allclose)
    def assert_allclose(actual, desired, *args, **kwargs):
        _record(actual, desired)
        return allclose(actual, desired, *args, **kwargs)

    np.testing.assert_allclose = assert_allclose
    scalar_eq = _approx.ApproxScalar.__eq__

    def eq(self, actual):
        if not isinstance(self.expected, bool):
            _record(actual, self.expected)
        return scalar_eq(self, actual)

    _approx.ApproxScalar.__eq__ = eq


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    STATE.update(node=item.nodeid, phase="setup")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    STATE["phase"] = "call"


def pytest_runtest_logreport(report):
    entry = TESTS.setdefault(report.nodeid, {"n": 0, "worst": 0.0})
    if report.when == "call" or report.outcome != "passed":
        entry["outcome"] = report.outcome


def pytest_sessionfinish(session):
    root = str(ROOT) + os.sep
    # A call made inside a test that compares nothing shows nothing. Calls
    # made by a shared fixture belong to the tests that use it.
    calls = [
        kwargs
        for node, phase, kwargs in CALLS
        if phase != "call" or TESTS.get(node, {}).get("n")
    ]
    payload = {
        "tests": TESTS,
        "calls": calls,
        "opened": sorted(
            p[len(root) :].replace(os.sep, "/") for p in OPENED if p.startswith(root)
        ),
    }
    Path(session.config.getoption("--probe-out")).write_text(
        json.dumps(payload), encoding="utf-8"
    )
