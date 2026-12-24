"""Every comparison with R or Stata looser than 1e-6 is explained.

``scripts/parity_residuals`` holds one entry per such function: agreement to
1e-6 after all, a definition an argument can switch, or the reference's own
numerics, each with the test that shows it.
"""

from __future__ import annotations

import json

import pytest

build = pytest.importorskip(
    "scripts.build_parity_index", reason="needs a source checkout"
)
HERE = "tests/test_parity_residuals_ledger.py"
GOOD = {"kind": "within", "worst": 1e-9, "reason": "Reran.", "evidence": HERE}


def test_no_comparison_above_the_bar_is_unexplained():
    index, _ = build.build_index()
    gaps = build.residual_gaps(index)
    assert gaps == [], (
        "These comparisons with R / Stata allow more than 1e-6. Tighten them, "
        f"or show the cause in scripts/parity_residuals/: {gaps}"
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"kind": "close_enough"}, "close_enough"),
        ({"worst": 1e-3}, "within"),
        ({"reason": " "}, "reason"),
        ({"kind": "convention"}, "no switch"),
        ({"evidence": "tests/no_such_file.py"}, "no evidence file"),
        ({"evidence": HERE + "::test_absent"}, "test_absent"),
        ({"note": "x"}, "unknown fields"),
    ],
)
def test_an_entry_that_shows_nothing_is_refused(tmp_path, monkeypatch, change, message):
    (tmp_path / "a.json").write_text(
        json.dumps({"qreg": {**GOOD, **change}}), encoding="utf-8"
    )
    monkeypatch.setattr(build, "RESIDUAL_DIR", tmp_path)
    with pytest.raises(ValueError, match=message):
        build._load_residual_files()


def test_stated_slack_reads_the_loosest_number():
    assert build._stated_slack("coef 1e-10, SE 5e-3 (observed 0.002)") == 5e-3
    assert build._stated_slack("exact") is None
