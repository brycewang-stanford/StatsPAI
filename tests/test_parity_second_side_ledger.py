"""A function compared with one of R and Stata says what the other gives.

``scripts/parity_second_side`` holds one entry per such function: the second
program was run and agrees, an argument gives its number, its own numerics are
at fault, or no implementation was found and where we looked.
"""

from __future__ import annotations

import json

import pytest

build = pytest.importorskip(
    "scripts.build_parity_index", reason="needs a source checkout"
)
HERE = "tests/test_parity_second_side_ledger.py"
GOOD = {
    "side": "Stata",
    "status": "compared",
    "reference": "Stata qreg",
    "worst": 1e-9,
    "evidence": HERE,
}


def test_no_function_is_silent_on_the_other_program():
    index, _ = build.build_index()
    gaps = build.second_side_gaps(index)
    assert gaps == [], (
        "These estimators are compared with only one of R and Stata. Run the "
        "other, or record where you looked, in scripts/parity_second_side/: "
        f"{gaps}"
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"status": "close"}, "close"),
        ({"side": "SAS"}, "SAS"),
        ({"worst": 1e-3}, "worst"),
        ({"reference": ""}, "reference"),
        ({"status": "convention", "reason": "ddof"}, "switch"),
        ({"status": "convention", "reason": "x", "switch": "none"}, "no argument"),
        ({"status": "no_reference", "reason": "none found"}, "searched"),
        ({"evidence": "tests/no_such_file.py"}, "no evidence file"),
        ({"evidence": HERE + "::test_absent"}, "test_absent"),
        ({"note": "x"}, "unknown fields"),
    ],
)
def test_an_entry_that_shows_nothing_is_refused(tmp_path, monkeypatch, change, message):
    (tmp_path / "a.json").write_text(
        json.dumps({"qreg": {**GOOD, **change}}), encoding="utf-8"
    )
    monkeypatch.setattr(build, "SECOND_SIDE_DIR", tmp_path)
    with pytest.raises(ValueError, match=message):
        build._load_second_side_files()


def test_a_program_that_was_run_joins_the_sides(tmp_path, monkeypatch):
    entry = {**GOOD, "evidence": HERE}
    (tmp_path / "a.json").write_text(json.dumps({"f": entry}), encoding="utf-8")
    monkeypatch.setattr(build, "SECOND_SIDE_DIR", tmp_path)
    by_fn = {"f": {"function": "f", "status": "aligned", "sides": ["py", "R"]}}
    build._attach_second_side(by_fn)
    assert by_fn["f"]["sides"] == ["py", "R", "Stata"]
    assert by_fn["f"]["additional_tests"] == [HERE]
