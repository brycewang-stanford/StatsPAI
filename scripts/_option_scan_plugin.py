"""Pytest plugin: which argument values take part in a numeric comparison.

``_parity_probe`` measures one function for its acceptance card. This one
watches every registered estimator at once, for ``scripts/option_coverage.py``.
Each worker writes one JSON file into ``--scan-out``:

``{function: {test file: {argument: [values]}}}``

twice: ``compared`` from the tests that passed through a numpy or pytest
comparison of finite numbers, ``called`` from every test that passed. Many
older tests compare with a plain ``abs(a - b) < tol``, which cannot be seen, so
only what is absent from ``called`` is known never to have been compared.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest
from _pytest import approx as _approx

NODE = {"id": "", "phase": "collect"}
COMPARED: set = set()
FAILED: set = set()
PASSED: set = set()
WATCHED: dict = {}
#: function -> {(node, frozenset of (argument, value))}
CALLS: dict = {}


def _record(actual, desired):
    if NODE["phase"] == "call" and NODE["id"] not in COMPARED:
        try:
            ok = np.isfinite(np.asarray(desired, dtype=float))
        except (TypeError, ValueError):
            return
        if ok.any():
            COMPARED.add(NODE["id"])


def _describe(value):
    if value is None or isinstance(value, (bool, int, float, str, np.generic)):
        text = repr(value.item() if isinstance(value, np.generic) else value)
        return text if len(text) <= 80 else text[:77] + "..."
    return f"<{type(value).__name__}>"


def _watch(sp, name, func):
    sig = inspect.signature(func)

    @functools.wraps(func)
    def watched(*args, **kwargs):
        try:
            bound = dict(sig.bind(*args, **kwargs).arguments)
        except TypeError:  # an accepted alias of an argument name
            bound = dict(kwargs)
        flat = {}
        for key, value in bound.items():
            par = sig.parameters.get(key)
            if par is not None and par.kind is par.VAR_KEYWORD:
                flat.update(value)
            elif isinstance(value, (list, tuple)) and len(value) <= 4:
                flat[key] = value
                for v in value:
                    if isinstance(v, str):
                        flat[f"{key}[]"] = v
            else:
                flat[key] = value
        out = func(*args, **kwargs)
        seen = frozenset((k, _describe(v)) for k, v in flat.items())
        CALLS.setdefault(name, set()).add((NODE["id"], NODE["phase"], seen))
        return out

    setattr(sp, name, watched)
    WATCHED[id(func)] = (func, watched)


def pytest_addoption(parser):
    parser.addoption("--scan-out")


def pytest_configure(config):
    import statspai as sp

    names = json.loads(os.environ["OPTION_SCAN_NAMES"])
    for name in names:
        func = getattr(sp, name, None)
        if inspect.isfunction(func):
            _watch(sp, name, func)

    for attr in ("assert_allclose", "assert_array_almost_equal", "assert_almost_equal"):
        original = getattr(np.testing, attr)

        def patched(actual, desired, *args, _original=original, **kwargs):
            _record(actual, desired)
            return _original(actual, desired, *args, **kwargs)

        setattr(np.testing, attr, functools.wraps(original)(patched))
    scalar_eq = _approx.ApproxScalar.__eq__

    def eq(self, actual):
        _record(actual, self.expected)
        return scalar_eq(self, actual)

    _approx.ApproxScalar.__eq__ = eq


def pytest_collection_finish(session):
    """Also watch what test modules imported by name."""
    for module in {getattr(item, "module", None) for item in session.items}:
        for attr, value in list(vars(module).items()) if module else []:
            func, watched = WATCHED.get(id(value), (None, None))
            if func is value and func is not None:
                setattr(module, attr, watched)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    NODE.update(id=item.nodeid, phase="setup")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    NODE["phase"] = "call"


def pytest_runtest_logreport(report):
    if report.outcome == "failed":
        FAILED.add(report.nodeid)
    elif report.when == "call" and report.outcome == "passed":
        PASSED.add(report.nodeid)


def _collect(good):
    files = {node.partition("::")[0] for node in good}
    out: dict = {}
    for name, calls in CALLS.items():
        for node, phase, seen in calls:
            file = node.partition("::")[0]
            # A fixture's call belongs to the tests of its file.
            if node in good or (phase != "call" and file in files):
                slot = out.setdefault(name, {}).setdefault(file, {})
                for key, value in seen:
                    slot.setdefault(key, set()).add(value)
    return {
        n: {f: {k: sorted(v) for k, v in p.items()} for f, p in d.items()}
        for n, d in out.items()
    }


def pytest_sessionfinish(session):
    target = Path(session.config.getoption("--scan-out"))
    payload = {
        "compared": _collect((COMPARED & PASSED) - FAILED),
        "called": _collect(PASSED - FAILED),
        "n_passed": len(PASSED - FAILED),
        "failed": sorted(FAILED),
    }
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    path = target / f"{worker}-{os.getpid()}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
