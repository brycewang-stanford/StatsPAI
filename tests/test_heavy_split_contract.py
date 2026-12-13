"""The light and the heavy half of a full CI run add up to the whole suite."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._heavy_tests import HEAVY_TESTS

ROOT = Path(__file__).resolve().parents[1]


def _defined(path: Path) -> set[str]:
    """Names pytest gives the tests of a file: ``f`` and ``Class::f``."""
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            names |= {f"{node.name}::{n.name}" for n in node.body if hasattr(n, "name")}
        elif hasattr(node, "name"):
            names.add(node.name)
    return names


def test_every_listed_test_exists():
    """A renamed test would go back to every platform without a word."""
    by_file: dict[str, set[str]] = {}
    for nodeid in HEAVY_TESTS:
        file, name = nodeid.split("::", 1)
        by_file.setdefault(file, set()).add(name)
    gone = [
        f"{file}::{name}"
        for file, names in sorted(by_file.items())
        for name in sorted(names)
        if not (ROOT / file).exists() or name not in _defined(ROOT / file)
    ]
    assert gone == []


def test_listed_tests_carry_the_marker(request):
    for item in request.session.items:
        listed = item.nodeid.split("[", 1)[0] in HEAVY_TESTS
        assert (item.get_closest_marker("heavy") is not None) == listed


def test_the_full_run_selects_both_halves():
    path = ROOT / ".github" / "workflows" / "ci-cd.yml"
    if not path.exists():
        pytest.skip("the workflow is not part of a source distribution")
    workflow = path.read_text(encoding="utf-8")
    assert "'heavy and not slow' || 'not heavy and not slow'" in workflow
    assert workflow.count('"test_scope":"heavy"') == 1
    assert "-m 'not heavy and not slow'" in workflow
