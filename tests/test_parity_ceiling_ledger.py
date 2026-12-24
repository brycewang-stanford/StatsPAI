"""The ledger of functions that carry no R / Stata grade.

Every estimator ends in one of two states: compared with a named R or Stata
implementation, or listed in ``scripts/parity_ceiling`` with a reason and a
record of what was checked. These tests keep the ledger complete, keep it
from outliving the gaps it explains, and keep it readable from the API.
"""

from __future__ import annotations

import json

import pytest

import statspai as sp
from statspai._parity_taxonomy import CROSS_LANGUAGE_STATUSES

build = pytest.importorskip(
    "scripts.build_parity_index", reason="needs a source checkout"
)


def _write(tmp_path, monkeypatch, payload, name="x.json"):
    (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(build, "CEILING_DIR", tmp_path)


GOOD = {"kind": "no_reference", "reason": "None exists.", "checked": "CRAN, SSC."}


def test_every_estimator_is_compared_or_explained():
    index, _ = build.build_index()
    gaps = build.ceiling_gaps(index)
    assert gaps == [], (
        "These estimators have neither a comparison with R / Stata nor a "
        "ledger entry saying why not. Build the comparison, or record what "
        f"you checked in scripts/parity_ceiling/: {gaps}"
    )


def test_status_returns_the_ledger_entry():
    ledger = build._load_ceiling_files()
    assert ledger
    for name, meta in ledger.items():
        rec = sp.parity_status(name)
        assert rec["status"] not in CROSS_LANGUAGE_STATUSES
        assert rec["no_cross_language"] == meta
        assert meta["reason"] in rec.summary()


def test_summary_counts_the_ledger():
    counts = sp.parity_summary()["no_cross_language_by_kind"]
    assert set(counts) <= set(build.CEILING_KINDS)
    index, _ = build.build_index()
    assert sum(counts.values()) == len(index["no_cross_language"])


@pytest.mark.parametrize(
    "change, message",
    [
        ({"checked": " "}, "empty 'checked'"),
        ({"reason": ""}, "empty 'reason'"),
        ({"kind": "too_hard"}, "kind 'too_hard'"),
        ({"note": "x"}, "unknown fields"),
    ],
)
def test_an_uncheckable_entry_is_refused(tmp_path, monkeypatch, change, message):
    _write(tmp_path, monkeypatch, {"causal_bert": {**GOOD, **change}})
    with pytest.raises(ValueError, match=message):
        build._load_ceiling_files()


def test_an_entry_cannot_be_repeated(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, {"causal_bert": GOOD}, "a.json")
    _write(tmp_path, monkeypatch, {"causal_bert": GOOD}, "b.json")
    with pytest.raises(ValueError, match="repeats"):
        build._load_ceiling_files()


def test_an_entry_cannot_outlive_its_gap(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, {"regress": GOOD})
    with pytest.raises(ValueError, match="Drop the ledger entry"):
        build._attach_ceiling({"regress": {"status": "bit-exact"}}, {"regress"})


def test_an_entry_must_name_a_registered_function(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, {"no_such_fn": GOOD})
    with pytest.raises(ValueError, match="not registered"):
        build._attach_ceiling({}, {"regress"})


def test_composed_references_are_marked_and_counted():
    index, _ = build.build_index()
    recs = {r["function"]: r for r in index["records"]}
    marked = {fn for fn, r in recs.items() if r.get("reference_kind") == "composed"}
    # A name in the set that lost its cross-language promotion is stale.
    assert marked == set(build._COMPOSED_REFERENCES)
    assert all(recs[fn]["status"] in CROSS_LANGUAGE_STATUSES for fn in marked)
    assert sp.parity_summary()["cross_language_composed_reference"] == len(marked)
