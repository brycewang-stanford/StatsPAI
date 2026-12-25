"""The release gate (scripts/release_gate.py) and the defects it exists for.

1.33.0 / 1.34.0 shipped three things that only a paper's replication archive
found, each costing a patch release: stale registry-census figures in two
documents, a regular expression whose meaning changed under the archive's
ASCII transliteration, and a promotional phrase in a packaged guide.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load_gate():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "release_gate", SCRIPTS / "release_gate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


def test_no_pattern_in_the_package_changes_under_ascii_transliteration():
    assert gate.non_ascii_patterns() == []


def test_packaged_text_carries_no_promotional_wording():
    assert gate.forbidden_wording() == []


def test_the_ascii_gate_catches_a_literal_ellipsis_and_accepts_the_escape():
    literal = 'import re\nP = re.compile(r"a|…|b")\n'
    issues = gate._raw_string_issues("x.py", literal, ast.parse(literal))
    assert len(issues) == 1 and "U+2026" in issues[0]

    escaped = 'import re\nP = re.compile(r"a|\\u2026|b")\n'
    assert gate._raw_string_issues("x.py", escaped, ast.parse(escaped)) == []


def test_the_ascii_gate_sees_a_pattern_kept_in_a_table():
    # agent/remediation.py keeps its patterns in dicts, not in re.compile().
    source = 'RULES = [{"match": r"mean.{0,10}≠"}]\n'
    assert gate._raw_string_issues("x.py", source, ast.parse(source))


def test_a_transliterated_ellipsis_would_match_anything():
    # Why the gate exists: U+2026 -> "..." turns one alternative into
    # "any three characters".
    unicode_pattern = re.compile("etc|…")
    ascii_pattern = re.compile(gate.ascii_source_text("etc|…"))
    text = "Estimand: 'RMST' or 'survival_probability'."
    assert unicode_pattern.search(text) is None
    assert ascii_pattern.search(text) is not None


def test_schema_enrichment_open_set_pattern_survives_transliteration():
    import importlib

    enrich = importlib.import_module("statspai._schema_enrich")
    source = Path(enrich.__file__).read_text(encoding="utf-8")
    start = source.index("_OPEN_SET_RE = re.compile(")
    block = source[start : source.index(")\n", start)]
    assert gate.ascii_source_text(block) == block
    assert enrich._OPEN_SET_RE.search("one, two …")
    assert enrich._OPEN_SET_RE.search("Estimand: 'RMST' or 'x'.") is None


def test_remediation_still_recognises_the_not_equal_sign():
    import importlib

    rem = importlib.import_module("statspai.agent.remediation")
    source = Path(rem.__file__).read_text(encoding="utf-8")
    (pattern,) = [r["match"] for r in rem.REMEDIATIONS if "dml.*bias" in r["match"]]
    # The release rewrites the source in ASCII; the pattern must come out intact.
    rewritten = ast.walk(ast.parse(gate.ascii_source_text(source)))
    assert pattern in [n.value for n in rewritten if isinstance(n, ast.Constant)]
    assert re.search(pattern, "score mean ≠ 0", re.I)
    assert re.search(pattern, "score mean != 0", re.I)


def test_census_fix_rewrites_every_quoted_figure(tmp_path, monkeypatch):
    for rel in sorted({rel for rel, _ in gate.CENSUS_SENTENCES}):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            (REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8"
        )
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    live = {
        "functions": 4321,
        "certified": 11,
        "validated": 22,
        "api_stable": 33,
        "experimental": 4,
        "certified_validated": 33,
        "unbacked_auto": 55,
        "evidence_files": 66,
        "submodules": 77,
        "version": "9.8.7",
        "est_total": 2001,
        "est_r_or_stata": 1902,
        "est_other_only": 13,
        "est_known_only": 85,
        "est_bit_exact": 1503,
        "est_aligned": 412,
        "est_analytical_only": 81,
        "est_external_replication": 5,
        "est_unverified": 1,
    }
    assert gate.census_drift(live)  # the committed figures are not these
    gate.census_drift(live, fix=True)
    assert gate.census_drift(live) == []
    dossier = (tmp_path / gate.DOSSIER).read_text(encoding="utf-8")
    assert "4,321 registered public functions" in dossier
    assert (
        "11 `certified`, 22 `validated`, 33 `api_stable`, and 4 `experimental`"
        in dossier
    )
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "on identical inputs, within a pre-registered tolerance | 11 |" in readme
    assert "In other words, 33 of the 4,321 registered functions" in readme
    readme_cn = (tmp_path / "README_CN.md").read_text(encoding="utf-8")
    assert "4,321 个注册函数中有 33 个带有数值证据" in readme_cn
    index = (tmp_path / gate.DOCS_INDEX).read_text(encoding="utf-8")
    assert "Of the 2,001 estimators, 1,902 have been compared" in index
    assert "StatsPAI 9.8.7)" in index
    claims = (tmp_path / gate.CLAIMS).read_text(encoding="utf-8")
    assert "R or Stata for 1,902 estimators" in claims
    assert "over seeds for a random estimator | 412 |" in claims


def test_the_estimator_figures_add_up():
    """Every estimator has one grade, and the site pages split them the same way."""
    live = gate._estimator_census()
    grades = ("bit_exact", "aligned", "analytical_only", "external_replication")
    verified = sum(live[f"est_{g}"] for g in grades)
    assert verified + live["est_unverified"] == live["est_total"]
    assert (
        live["est_r_or_stata"] + live["est_other_only"] + live["est_known_only"]
        == verified
    )


def test_census_is_current_inside_the_release_window():
    """Between the version bump and the tag the census documents must be current.

    Outside that window ``main`` keeps registering functions and the documents
    describe the last release, so the comparison is skipped.
    """
    if not gate.in_release_window():
        pytest.skip("package version is already tagged: not preparing a release")
    assert (
        gate.census_drift(gate.census()) == []
    ), "run: python scripts/release_gate.py --fix-census"


def _copy_registry_inputs(tmp_path):
    for rel in ("server.json", "README.md", "pyproject.toml"):
        (tmp_path / rel).write_text(
            (REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8"
        )


def test_server_json_names_the_package_version_and_readme_marker():
    """The MCP Registry entry must match the release it describes."""
    assert gate.server_json_drift() == []


def test_server_json_fix_rewrites_both_versions(tmp_path, monkeypatch):
    import json

    _copy_registry_inputs(tmp_path)
    data = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    data["version"] = "0.0.1"
    data["packages"][0]["version"] = "0.0.2"
    (tmp_path / "server.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    issues = gate.server_json_drift()
    assert len(issues) == 2 and all("server.json" in m for m in issues)
    gate.server_json_drift(fix=True)
    assert gate.server_json_drift() == []
    fixed = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert (
        fixed["version"] == fixed["packages"][0]["version"] == gate._package_version()
    )


def test_server_json_requires_the_registry_ownership_marker(tmp_path, monkeypatch):
    _copy_registry_inputs(tmp_path)
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    (tmp_path / "README.md").write_text(
        re.sub(r"<!-- mcp-name: [^>]*-->\n", "", readme), encoding="utf-8"
    )
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    assert any("mcp-name" in m for m in gate.server_json_drift())
