"""The scan for new R and Stata packages, without the network."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "parity_catalogue_scan", ROOT / "scripts" / "parity_catalogue_scan.py"
)
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)


@pytest.fixture
def catalogues(monkeypatch, tmp_path):
    """Three small catalogues in place of the real ones."""
    old = {f"p{i}": "tables" for i in range(1000)}
    titles = {"SSC": dict(old), "CRAN": dict(old), "GitHub": {"a/b": "tables"}}
    monkeypatch.setattr(
        scan, "SOURCES", {k: (lambda since, k=k: titles[k]) for k in titles}
    )
    monkeypatch.setattr(scan, "ROOT", tmp_path)
    monkeypatch.setattr(scan, "SEEN", tmp_path / "parity_catalogue" / "seen.json")
    monkeypatch.setattr(scan, "names_without_reference", lambda: ["bayes_garch"])
    assert scan.main(["--update"]) == 0
    return titles


def test_only_new_titles_are_reported(catalogues, capsys):
    capsys.readouterr()
    assert scan.main([]) == 0
    # SSC and GitHub in full, CRAN on our topics only
    catalogues["SSC"]["newcmd"] = "an estimator nobody described well"
    catalogues["CRAN"]["maps"] = "Draw maps"
    catalogues["CRAN"]["bayesgarch2"] = "Bayes GARCH models"
    catalogues["GitHub"]["c/d"] = "Generalized Random Forests for Stata"
    assert scan.main([]) == 1
    out = capsys.readouterr().out
    assert "  newcmd" in out and "* bayesgarch2" in out and "* c/d" in out
    assert "maps" not in out
    assert scan.main(["--update"]) == 0
    seen = json.loads(scan.SEEN.read_text(encoding="utf-8"))
    assert seen["searched_on"] == dt.date.today().isoformat()
    assert scan.main([]) == 0


def test_a_short_or_unreadable_catalogue_is_not_nothing_new(catalogues, monkeypatch):
    for name in list(catalogues["SSC"])[:200]:
        del catalogues["SSC"][name]
    assert scan.main([]) == 2

    def down(since):
        raise OSError("no route")

    monkeypatch.setitem(scan.SOURCES, "SSC", down)
    assert scan.main([]) == 2


def test_committed_snapshot_is_complete():
    seen = json.loads(
        (ROOT / "scripts" / "parity_catalogue" / "seen.json").read_text("utf-8")
    )
    assert dt.date.fromisoformat(seen["searched_on"]) >= dt.date(2026, 12, 31)
    size = {k: v["size"] for k, v in seen["catalogues"].items()}
    assert size["SSC"] > 4000 and size["CRAN"] > 20000 and size["GitHub"] > 1000
    assert "dylantmoore/grf_stata" in seen["catalogues"]["GitHub"]["names"]
