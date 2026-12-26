"""pytest conftest — project-wide test configuration.

Defensive imports
-----------------
``scipy.optimize`` is pre-imported at session scope to stabilise the PyO3
type-registry table.  scipy ≥ 1.14 ships ``_highspy._core`` (a PyO3 shared
library) which registers the C++ type ``ObjSense`` at import time via
``pyo3::generic_type``.  If this module is ever removed from ``sys.modules``
and re-imported within the same process, PyO3's global type table rejects
the duplicate registration with::

    ImportError: generic_type: type "ObjSense" is already registered!

This can fire during large pytest sessions (300+ files) when coverage
tracing or the module-import machinery transiently unloads a dependency
chain that includes ``_highspy._core``.

By loading ``scipy.optimize`` (hence ``_highspy._core``) once at conftest
parse time — well before any test-file collection begins — we ensure the
PyO3 type stays registered under a stable ``sys.modules`` key for the
entire process lifetime.
"""

import importlib.util  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import scipy.optimize  # noqa: F401 — stabilise PyO3 type registry

from ._heavy_tests import HEAVY_TESTS, heavy_half  # noqa: E402

_HAS_PYFIXEST = importlib.util.find_spec("pyfixest") is not None


@pytest.fixture(autouse=True)
def _no_leftover_tool_threads():  # type: ignore[no-untyped-def]
    """Wait for MCP tool calls that a test timed out or cancelled on purpose.

    Such a call keeps running in its thread, inside ``redirect_stdout``, and
    puts back the ``sys.stdout`` it found when it ends. That swapped the
    stream under a later test that was reading it with ``capsys`` (Windows,
    2026-12-27: ``test_cli_config_and_write`` read an empty string).
    """
    stdout = sys.stdout
    yield
    runner = sys.modules.get("statspai.agent._runner")
    if runner is not None and runner.orphaned_threads():
        for thread in list(runner._ORPHANS):
            thread.join(timeout=30)
        sys.stdout = stdout


@pytest.fixture(autouse=True)
def _fresh_specification_counter():  # type: ignore[no-untyped-def]
    """Start every test with an empty specification-search count.

    ``sp.regress`` / ``feols`` / ... record each fitted specification in a
    per-process counter, and ``violations()`` reports a
    ``specification_search`` item once an outcome has been fitted more
    than five ways. Without a reset that count leaks from whatever tests
    ran earlier in the same worker, so a test asserting ``violations() ==
    []`` passed or failed with the test order (nightly 2026-10-20, all
    platforms). Only reset when the module is already loaded, so this adds
    no import.
    """
    mod = sys.modules.get("statspai.core._spec_counter")
    if mod is not None:
        mod.reset_specification_counter()
    yield


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):  # type: ignore[no-untyped-def]
    """Mark the tests of ``_heavy_tests.py``, before ``-m`` is applied."""
    for item in items:
        if item.nodeid.split("[", 1)[0] in HEAVY_TESTS:
            item.add_marker(pytest.mark.heavy)
            item.add_marker(getattr(pytest.mark, heavy_half(item.nodeid)))


def pytest_runtest_logreport(report):  # type: ignore[no-untyped-def]
    """On CI, name a failed test at once and not only in the final summary.

    A job that is cancelled at its time limit never prints the summary: the
    full run of 2026-12-26 showed three ``F`` and no names.
    """
    on_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    if on_ci and report.failed and "PYTEST_XDIST_WORKER" not in os.environ:
        last = str(report.longreprtext).strip().splitlines()[-1:] or [""]
        text = f"\nFAILED-NOW {report.nodeid} [{report.when}] {last[0][:300]}\n"
        sys.__stdout__.write(text)
        sys.__stdout__.flush()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):  # type: ignore[no-untyped-def]
    """Skip, rather than fail, a test that needs pyfixest where it cannot be.

    pyfixest is an optional extra, and a pyfixest-backed test is meant to
    skip where it is not installed (a core install, a slim CI job). Many
    tests forgot the ``importorskip`` guard: a full run without pyfixest
    failed 40 of them on ``MissingDependencyError``. This applies the rule
    in one place.

    It fires only when pyfixest is truly absent and the error names it, so
    it cannot hide a failure on an interpreter that has the package, and a
    test that asserts on the missing-dependency error itself (by mocking
    pyfixest away) is untouched: its error is caught inside the test.
    """
    outcome = yield
    if _HAS_PYFIXEST or outcome.excinfo is None:
        return
    exc = outcome.excinfo[1]
    if isinstance(exc, ImportError) and "pyfixest" in str(exc):
        pytest.skip(f"pyfixest is not installed: {exc}")
