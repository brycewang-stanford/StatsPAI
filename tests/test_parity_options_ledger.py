"""Each verdict of ``scripts/parity_options`` points to something real."""

from __future__ import annotations

import pytest

ledger = pytest.importorskip(
    "scripts.parity_options_ledger", reason="needs a source checkout"
)
HERE = "tests/test_parity_options_ledger.py::test_the_ledger_is_sound"
GOOD = {
    "status": "compared",
    "reference": "R stats 4.5.2",
    "worst": 1e-9,
    "evidence": HERE,
}


def _parameters(name):
    acceptance = pytest.importorskip("scripts.parity_acceptance")
    try:
        return acceptance._parameters(name)
    except Exception:
        return {}


def test_the_ledger_is_sound():
    assert ledger.problems(ledger.load(), _parameters) == []


@pytest.mark.parametrize(
    "change, message",
    [
        ({"status": "fine"}, "unknown status"),
        ({"worst": 1e-3}, "worst"),
        ({"reference": "statsmodels"}, "R or Stata"),
        ({"evidence": "tests/test_parity_options_ledger.py"}, "no such test"),
        ({"evidence": HERE + "_not"}, "no such test"),
        ({"note": "x"}, "unknown fields"),
        ({"status": "no_reference", "reason": " "}, "needs reason"),
    ],
)
def test_an_entry_that_shows_nothing_is_refused(change, message):
    found = ledger.problems(
        {"f": {"a=b": {**GOOD, **change}}}, lambda name: {"a": object()}
    )
    assert any(message in text for text in found), found


def test_an_argument_that_does_not_exist_is_refused():
    found = ledger.problems({"f": {"b": GOOD}}, lambda name: {"a": object()})
    assert found == ["f b: no such argument"]
