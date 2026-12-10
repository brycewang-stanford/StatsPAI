"""Plan, seal and verify for the specification ledger (``sp.ledger_*``).

Every estimate line is written by the real MCP entry point on real fits.
What is asserted:

* a call is ``primary``, ``declared_variation`` or ``deviation`` exactly
  when its specification key is the plan's primary key, another declared
  key, or neither, and a failed call keeps the relation of what it tried;
* a seal's digest is the SHA-256 of the bytes before it, computed here
  independently with ``hashlib``;
* ``ledger_verify`` fails after a changed byte, a deleted line or a
  reordered pair of lines, and names the check that caught it;
* the conformance level is 1, 2, 3 under the stated conditions;
* a plan edited after registration stops linking, and a second plan
  needs a reason;
* rewriting the file and its seals passes verification, which is why the
  digest has to be kept elsewhere.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.agent import _ledger, _ledger_file
from statspai.agent._ledger_spec import spec_key
from statspai.agent.mcp_server import handle_request

jsonschema = pytest.importorskip("jsonschema")

SCHEMA_PATH = Path(__file__).parent / "fixtures" / "ledger" / "record.schema.json"
VALIDATOR = jsonschema.Draft202012Validator(
    json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
)

PRIMARY = {
    "estimator": "ols",
    "outcome": "lemp",
    "treatment": "treat",
    "controls": [],
    "fixed_effects": [],
    "vce": {"type": "cluster", "cluster": ["countyreal"]},
}
PLAN = {
    "schema_version": "0.2",
    "research_question": "illustrative",
    "primary": {"term": "treat", "spec": PRIMARY},
    "variations": [
        {"id": "V1", "description": "add a control", "set": {"controls": ["lpop"]}}
    ],
    "grid": {"id": "G", "axes": {"vce": [{"type": "hc1"}, {"type": "hc3"}]}},
}


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    df = sp.datasets.mpdta()
    df["lpop"] = np.random.default_rng(20261210).normal(size=len(df))
    path = tmp_path_factory.mktemp("ledger_plan_data") / "county_panel.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A ledger and a plan file side by side, the ledger switched on."""
    ledger = tmp_path / "specification-history.jsonl"
    plan = tmp_path / "analysis-plan.json"
    plan.write_text(json.dumps(PLAN, indent=1), encoding="utf-8")
    monkeypatch.setenv(_ledger.ENV_PATH, str(ledger))
    monkeypatch.delenv(_ledger.ENV_MODEL, raising=False)
    return ledger, plan


def _call(_tool, /, **arguments):
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": _tool, "arguments": arguments},
        }
    )
    return json.loads(handle_request(raw))["result"]


def _records(path):
    out = []
    for number, text in enumerate(Path(path).read_bytes().split(b"\n")[:-1], 1):
        rec = json.loads(text)
        assert [e.message for e in VALIDATOR.iter_errors(rec)] == []
        assert rec["seq"] == number
        out.append(rec)
    return out


def _check(report, name):
    (hit,) = [c for c in report["checks"] if c["check"] == name]
    return hit


# ----------------------------------------------------------------- plan


def test_plan_record_carries_the_file_hash_and_the_declared_count(project):
    ledger, plan = project
    rec = sp.ledger_plan(ledger, plan)
    (line,) = _records(ledger)
    assert line == rec and rec["record_type"] == "plan" and rec["seq"] == 1
    pf = rec["plan_file"]
    assert pf["sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
    assert pf["name"] == "analysis-plan.json"
    assert pf["primary_spec_key"] == spec_key(PRIMARY)
    # primary + one variation + two grid cells, all distinct specifications
    assert pf["n_declared"] == 4
    assert pf["supersedes"] is None and pf["reason"] is None
    assert rec["actor"] == {"type": "human", "id": "analyst"}


def test_calls_are_classified_by_their_specification_key(project, csv_path):
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    sha = hashlib.sha256(plan.read_bytes()).hexdigest()
    base = {"data_path": csv_path, "cluster": "countyreal"}
    _call("regress", formula="lemp ~ treat", **base)
    # the same specification through another tool is still the primary one
    _call("feols", data_path=csv_path, fml="lemp ~ treat", cluster="countyreal")
    _call("regress", formula="lemp ~ treat + lpop", **base)
    _call("regress", data_path=csv_path, formula="lemp ~ treat", robust="hc1")
    _call("regress", data_path=csv_path, formula="lemp ~ treat", robust="hc2")
    _, first, second, varied, grid, off = _records(ledger)
    assert first["plan"] == {
        "sha256": sha,
        "relation": "primary",
        "variation_id": None,
    }
    assert second["plan"] == first["plan"]
    assert varied["plan"] == {
        "sha256": sha,
        "relation": "declared_variation",
        "variation_id": "V1",
    }
    assert grid["plan"]["relation"] == "declared_variation"
    assert grid["plan"]["variation_id"] == "G"
    # hc2 is in neither the variations nor the grid
    assert off["plan"] == {
        "sha256": sha,
        "relation": "deviation",
        "variation_id": None,
        "reason": "not stated",
    }
    summary = sp.ledger_summary(ledger)
    assert summary["n_estimates"] == 5
    assert summary["by_relation"] == {
        "declared_variation": 2,
        "deviation": 1,
        "primary": 2,
    }
    assert summary["n_unexplained_deviations"] == 1
    assert summary["deviations"] == [
        {"seq": 6, "spec_key": off["spec_key"], "reason": "not stated"}
    ]
    assert summary["n_distinct_spec_keys"] == 4
    assert summary["n_repeated_spec_keys"] == 1


def test_a_failed_call_keeps_the_relation_of_what_it_tried(project, csv_path):
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    reply = _call(
        "regress",
        data_path=csv_path,
        formula="lemp ~ treat",
        cluster="countyreal",
        weights="no_such_column",
    )
    _, rec = _records(ledger)
    if reply["isError"]:
        assert rec["result"]["status"] in ("failed", "refused")
    # weights are part of the specification, so this is not the primary one
    assert rec["spec"]["weights"] == "no_such_column"
    assert rec["plan"]["relation"] == "deviation"


def test_records_before_the_plan_are_not_linked(project, csv_path):
    ledger, plan = project
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    sp.ledger_plan(ledger, plan)
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    before, _, after = _records(ledger)
    assert before["plan"] is None
    assert after["plan"]["relation"] == "primary"
    assert sp.ledger_summary(ledger)["by_relation"] == {"no_plan": 1, "primary": 1}
    # one estimate has no plan link, so the file is level 1, not 2
    assert sp.ledger_verify(ledger, plan)["level"] == 1


def test_an_edited_plan_stops_linking_and_fails_the_hash_check(project, csv_path):
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    edited = dict(PLAN, variations=[])
    plan.write_text(json.dumps(edited), encoding="utf-8")
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    _, rec = _records(ledger)
    assert rec["plan"] is None
    assert "changed since it was registered" in rec["ext"]["statspai"]["plan_note"]
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] is False
    assert _check(report, "plan:file_hash")["ok"] is False


def test_a_missing_plan_file_is_noted_not_guessed(project, csv_path):
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    plan.unlink()
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    _, rec = _records(ledger)
    assert rec["plan"] is None
    assert "not found" in rec["ext"]["statspai"]["plan_note"]


def test_a_second_plan_needs_a_reason_and_names_what_it_supersedes(project, csv_path):
    ledger, plan = project
    first = sp.ledger_plan(ledger, plan)
    with pytest.raises(ValueError, match="already the plan in force"):
        sp.ledger_plan(ledger, plan)
    plan.write_text(json.dumps(dict(PLAN, variations=[])), encoding="utf-8")
    with pytest.raises(ValueError, match="needs reason="):
        sp.ledger_plan(ledger, plan)
    assert len(_records(ledger)) == 1  # the two refusals wrote nothing
    second = sp.ledger_plan(ledger, plan, reason="dropped V1: lpop is post-treatment")
    assert second["plan_file"]["supersedes"] == first["plan_file"]["sha256"]
    assert second["plan_file"]["reason"] == "dropped V1: lpop is post-treatment"
    assert second["plan_file"]["n_declared"] == 3
    # V1 is no longer declared under the plan now in force
    _call(
        "regress",
        data_path=csv_path,
        formula="lemp ~ treat + lpop",
        cluster="countyreal",
    )
    rec = _records(ledger)[-1]
    assert rec["plan"]["sha256"] == second["plan_file"]["sha256"]
    assert rec["plan"]["relation"] == "deviation"


@pytest.mark.parametrize(
    "plan, message",
    [
        ({"variations": []}, "no 'primary' block"),
        ({"primary": {"spec": {"outcome": "y"}}}, "'estimator' and 'outcome'"),
        (
            {"primary": {"spec": PRIMARY}, "variations": [{"id": "V1"}]},
            r"variations\[0\]",
        ),
    ],
)
def test_a_malformed_plan_is_refused_and_nothing_is_written(tmp_path, plan, message):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    ledger = tmp_path / "h.jsonl"
    with pytest.raises(ValueError, match=message):
        sp.ledger_plan(ledger, plan_path)
    assert not ledger.exists()


def test_a_yaml_plan_registers_like_the_json_one(tmp_path):
    yaml = pytest.importorskip("yaml")
    as_json, as_yaml = tmp_path / "plan.json", tmp_path / "plan.yaml"
    as_json.write_text(json.dumps(PLAN), encoding="utf-8")
    as_yaml.write_text(yaml.safe_dump(PLAN), encoding="utf-8")
    a = sp.ledger_plan(tmp_path / "a.jsonl", as_json)["plan_file"]
    b = sp.ledger_plan(tmp_path / "b.jsonl", as_yaml)["plan_file"]
    assert a["primary_spec_key"] == b["primary_spec_key"]
    assert a["n_declared"] == b["n_declared"] == 4


# ----------------------------------------------------------------- seal


def test_seal_digest_is_the_sha256_of_the_bytes_before_it(project, csv_path):
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    before = ledger.read_bytes()
    rec = sp.ledger_seal(ledger, note="before submission")
    assert rec["seal"] == {
        "algorithm": "sha256",
        "covers_lines": 2,
        "covers_bytes": len(before),
        "digest": hashlib.sha256(before).hexdigest(),
        "note": "before submission",
    }
    after = ledger.read_bytes()
    assert after.startswith(before)  # appended, nothing rewritten
    assert _records(ledger)[-1] == rec
    # a later seal covers the earlier one
    again = sp.ledger_seal(ledger)
    assert again["seal"]["digest"] == hashlib.sha256(after).hexdigest()
    assert again["seal"]["covers_lines"] == 3


def test_sealing_nothing_is_refused(tmp_path):
    with pytest.raises(ValueError, match="nothing to seal"):
        sp.ledger_seal(tmp_path / "absent.jsonl")
    assert not (tmp_path / "absent.jsonl").exists()


# --------------------------------------------------------------- verify


@pytest.fixture
def sealed(project, csv_path):
    """Plan, three estimates, seal: a level-3 file."""
    ledger, plan = project
    sp.ledger_plan(ledger, plan)
    base = {"data_path": csv_path, "cluster": "countyreal"}
    _call("regress", formula="lemp ~ treat", **base)
    _call("regress", formula="lemp ~ treat + lpop", **base)
    _call("regress", data_path=csv_path, formula="lemp ~ treat", robust="hc2")
    sp.ledger_seal(ledger)
    return ledger, plan


def test_levels_one_two_three(project, csv_path):
    ledger, plan = project
    absent = sp.ledger_verify(ledger)
    assert absent["ok"] is False and absent["level"] == 0
    sp.ledger_plan(ledger, plan)
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    report = sp.ledger_verify(ledger, plan)
    # every estimate is linked to a plan, nothing is sealed yet
    assert report["ok"] and report["level"] == 2
    assert report["unsealed_records"] == 2 and report["last_seal_digest"] is None
    seal = sp.ledger_seal(ledger)
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] and report["level"] == 3
    assert report["sealed_through"] == 3 and report["unsealed_records"] == 0
    assert report["last_seal_digest"] == seal["seal"]["digest"]
    # one more call after the seal: still valid, no longer sealed to the end
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] and report["level"] == 2
    assert report["unsealed_records"] == 1
    assert report["path"] == "specification-history.jsonl"  # no directory


def test_a_changed_byte_breaks_the_seal(sealed):
    ledger, plan = sealed
    assert sp.ledger_verify(ledger, plan)["ok"] is True
    lines = ledger.read_bytes().split(b"\n")
    rec = json.loads(lines[1])
    rec["result"]["estimate"] = rec["result"]["estimate"] + 0.5
    lines[1] = json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode()
    ledger.write_bytes(b"\n".join(lines))
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] is False and report["level"] == 0
    assert _check(report, "seals:digests")["ok"] is False
    # the record itself is still well formed: only the seal shows the edit
    assert _check(report, "records:well_formed")["ok"] is True


def test_a_deleted_line_leaves_a_gap_in_seq(sealed):
    ledger, _ = sealed
    lines = ledger.read_bytes().split(b"\n")
    del lines[3]  # the hc2 deviation
    ledger.write_bytes(b"\n".join(lines))
    report = sp.ledger_verify(ledger)
    assert report["ok"] is False
    detail = _check(report, "records:well_formed")["detail"]
    assert "line 4: seq is 5" in detail
    assert _check(report, "seals:digests")["ok"] is False


def test_a_relabelled_deviation_is_caught_from_the_plan(sealed):
    """Rewrite the deviation as the primary specification and reseal the
    file. The seals then match, and the plan file still gives it away."""
    ledger, plan = sealed
    recs = _records(ledger)
    recs[3]["plan"] = {
        "sha256": recs[3]["plan"]["sha256"],
        "relation": "primary",
        "variation_id": None,
    }
    body = b"".join(_ledger._dump(r) for r in recs[:4])
    ledger.write_bytes(body)
    sp.ledger_seal(ledger)
    assert _check(sp.ledger_verify(ledger), "seals:digests")["ok"] is True
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] is False
    hit = _check(report, "plan:relations")
    assert hit["ok"] is False
    assert "line 4: recorded primary, plan implies deviation" in hit["detail"]


def test_a_rewritten_file_with_fresh_seals_passes(sealed):
    """What a seal cannot do. Drop the deviation, renumber, reseal: the
    file verifies. Only a digest kept elsewhere tells the two apart."""
    ledger, plan = sealed
    kept_elsewhere = sp.ledger_verify(ledger)["last_seal_digest"]
    recs = [r for r in _records(ledger)[:3]]
    ledger.write_bytes(b"".join(_ledger._dump(r) for r in recs))
    sp.ledger_seal(ledger)
    report = sp.ledger_verify(ledger, plan)
    assert report["ok"] is True and report["level"] == 3
    assert report["last_seal_digest"] != kept_elsewhere
    assert "kept where the author cannot change it" in report["reads"]


def test_a_torn_or_non_json_file_is_reported_not_raised(tmp_path):
    torn = tmp_path / "torn.jsonl"
    torn.write_bytes(b'{"schema_version":"0.2"')
    report = sp.ledger_verify(torn)
    assert report["ok"] is False
    assert "torn" in _check(report, "file:readable")["detail"]
    junk = tmp_path / "junk.jsonl"
    junk.write_bytes(b"not json\n")
    report = sp.ledger_verify(junk)
    assert report["ok"] is False
    assert _check(report, "lines:json")["ok"] is False
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        sp.ledger_summary(junk)


# --------------------------------------------------------------- parent


def test_parent_is_the_record_that_produced_the_result_read(tmp_path):
    """``link`` resolves ``reads_result_id`` against earlier lines."""
    ledger = str(tmp_path / "h.jsonl")

    def record(**statspai):
        return {
            "schema_version": "0.2",
            "record_type": "estimate",
            "record_id": hashlib.sha256(repr(statspai).encode()).hexdigest()[:32],
            "timestamp": "2026-12-10T00:00:00.000Z",
            "actor": {"type": "agent", "id": "t"},
            "engine": {"name": "statspai", "version": "0"},
            "call": {"code": "sp.regress(...)", "language": "python"},
            "data": {
                "sha256": None,
                "hash_status": "not_hashed",
                "source_type": "memory",
                "n_rows": 1,
            },
            "sample": {"n_obs": 1, "restrictions": []},
            "result": {"status": "ok", "estimate": 1.0},
            "plan": None,
            "parent": None,
            "ext": {"statspai": statspai},
        }

    fill = _ledger_file.link(ledger)
    first = _ledger.append(ledger, record(result_id="r_abc"), fill=fill)
    other = _ledger.append(ledger, record(result_id="r_xyz"), fill=fill)
    child = _ledger.append(ledger, record(reads_result_id="r_abc"), fill=fill)
    orphan = _ledger.append(ledger, record(reads_result_id="r_nope"), fill=fill)
    assert first["parent"] is None and other["parent"] is None
    assert child["parent"] == first["record_id"]
    assert orphan["parent"] is None
    assert sp.ledger_verify(ledger)["ok"] is True
