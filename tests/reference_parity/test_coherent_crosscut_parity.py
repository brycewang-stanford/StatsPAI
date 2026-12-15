"""``sp.coherent_signed_rank``, ``sp.planned_scheffe`` and ``sp.crosscut_test``
against R DOS2 0.5.2 / sensitivitymult 1.0.2 (run as black boxes)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "coherent_crosscut_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "key, kw",
    [
        ("plain", {}),
        ("g14", dict(gamma=1.4)),
        ("weights", dict(gamma=1.4, outcome_weights=[1, -1, 2])),
        ("scheffe", dict(gamma=1.4, outcome_weights=[1, 2, 0], correction="scheffe")),
        ("u868", dict(gamma=1.4, phi=(8, 6, 8))),
        ("u868_exact", dict(gamma=1.4, phi=(8, 6, 8), exact=True)),
    ],
)
def test_cohere(key, kw):
    d = pd.read_csv(FIX / "coherent_pairs_data.csv")
    res = sp.coherent_signed_rank(d, ["y1", "y2", "y3"], "z", "pair", **kw)
    ours = res.detail.loc[0, ["deviate", "pvalue"]].tolist()
    assert ours == pytest.approx(REF["cohere"][key], rel=1e-10)


@pytest.mark.parametrize(
    "key, k, alpha", [("k2", 2, 0.05), ("k3", 3, 0.1), ("k5", 5, 0.01)]
)
def test_plan_scheffe(key, k, alpha):
    ours = sp.planned_scheffe(k, alpha)
    # R's root search stops when the joint level is within 1e-6 of alpha;
    # tests/test_coherent_crosscut.py checks ours to 1e-10
    assert [ours["critical_planned"], ours["critical_any"]] == pytest.approx(
        REF["planScheffe"][key], rel=1.5e-5
    )


@pytest.mark.parametrize(
    "key, kw",
    [
        ("plain", {}),
        ("third", dict(cut=1 / 3, gamma=1.5)),
        ("ls", dict(cut=0.2, gamma=1.5, exact=False)),
    ],
)
def test_crosscut(key, kw):
    d = pd.read_csv(FIX / "crosscut_data.csv")
    res = sp.crosscut_test("x", "y", d, **kw)
    ref = REF["crosscut"][key]
    assert list(res.cutpoints.values()) == pytest.approx(ref["quantiles"], abs=1e-12)
    assert res.table.to_numpy().tolist() == ref["table"]
    row = res.detail.loc[0]
    ours = [row[k] for k in ("pvalue", "statistic", "expectation", "variance")]
    assert ours[: len(ref["output"])] == pytest.approx(ref["output"], rel=1e-10)
