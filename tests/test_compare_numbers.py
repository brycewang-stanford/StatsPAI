"""``scripts/compare_numbers.py`` must notice what it exists to notice."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_numbers.py"
_spec = importlib.util.spec_from_file_location("compare_numbers", SCRIPT)
cn = importlib.util.module_from_spec(_spec)
sys.modules["compare_numbers"] = cn
_spec.loader.exec_module(cn)


def _one(**entries):
    return {"fit": {"params": np.array([1.0, -2.0]), "warnings": [], **entries}}


@pytest.mark.parametrize(
    "new, expected",
    [
        (_one(), "equal"),
        (_one(params=np.array([1.0, -2.0 * (1 + 1e-12)])), "rounding"),
        (_one(params=np.array([1.0, -2.0 * (1 + 1e-6)])), "different"),
        (_one(params=np.array([1.0, np.nan])), "different"),
        (_one(params=np.array([1.0, -2.0, 0.0])), "different"),
        (_one(warnings=["UserWarning: new"]), "different"),
        (_one(error="ValueError: refused"), "different"),
    ],
)
def test_each_kind_of_change_is_counted(new, expected):
    counts = cn.compare(_one(), new, tol=1e-9)["counts"]
    assert counts[expected] >= 1
    others = {"rounding", "different"} - {expected}
    assert all(counts[k] == 0 for k in others)


@pytest.mark.parametrize("family", sorted(cn.FAMILIES))
def test_a_family_repeats_itself_and_mostly_fits(family):
    """The same seed gives the same fits and numbers; a family whose fits are
    all refused would compare nothing."""
    first, again = (
        {name: cn.report(call) for name, call in cn.cases(family, 3, 6)}
        for _ in range(2)
    )
    r = cn.compare(first, again, tol=0.0)
    assert r["counts"]["different"] == r["counts"]["rounding"] == 0, r["other"]
    assert r["failed"] <= 2, [v.get("error") for v in first.values()]
    assert r["counts"]["equal"] >= 20 * (r["fits"] - r["failed"])


def test_one_case_is_the_same_draw_as_in_the_full_run():
    full = [name for name, _ in cn.cases("binary", 0, 5)]
    assert [name for name, _ in cn.cases("binary", 0, 5, only=3)] == [full[3]]


def test_the_command_compares_a_tree_with_itself(capsys):
    code = cn.main(["--base", "HEAD", "--only", "ols", "--draws", "2", "--tol", "1"])
    assert "ols" in capsys.readouterr().out
    assert code in (0, 1)  # HEAD may differ from an edited tree; both sides ran
