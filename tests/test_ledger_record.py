"""Script recording, the CLI and the seal on exit of the specification ledger.

What is asserted:

* ``sp.ledger_record`` writes one line per estimation call made as
  ``sp.<function>(...)``, whose estimate is the number the call returned,
  and the same specification key the MCP server writes for that call;
* the value returned inside the block is the value returned outside it,
  and after the block ``sp.<function>`` is the original object again;
* a call that raises is recorded as failed and raises the same exception;
* a public function that calls another through the namespace leaves one
  record, or the inner ones when the outer call is not an estimation;
* no data value and no array content reaches the file;
* a write that fails warns and leaves the result alone;
* records made in a script are linked to the registered plan;
* the CLI prints what the library returns and exits 1 on a failed check;
* with ``STATSPAI_LEDGER_SEAL_ON_EXIT=1`` a server run that recorded a
  call ends with a seal of the bytes before it, and one that did not
  record anything writes none.
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai import cli
from statspai.agent import _ledger, _ledger_script
from statspai.agent.mcp_server import handle_request, serve_stdio
from statspai.workflow._degradation import WorkflowDegradedWarning

jsonschema = pytest.importorskip("jsonschema")

SCHEMA_PATH = Path(__file__).parent / "fixtures" / "ledger" / "record.schema.json"
VALIDATOR = jsonschema.Draft202012Validator(
    json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
)

SENTINEL_NUMBER = 918273.645


@pytest.fixture(scope="module")
def frame():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = sp.datasets.mpdta()
    rng = np.random.default_rng(20261211)
    df["lpop"] = rng.normal(size=len(df))
    df["w"] = rng.uniform(0.5, 1.5, size=len(df))
    df.loc[df.index[11], "lpop"] = SENTINEL_NUMBER
    return df


@pytest.fixture
def csv_path(frame, tmp_path):
    path = tmp_path / "county_panel.csv"
    frame.to_csv(path, index=False)
    return str(path)


def _records(path):
    out = []
    for number, text in enumerate(Path(path).read_bytes().split(b"\n")[:-1], 1):
        rec = json.loads(text)
        assert [e.message for e in VALIDATOR.iter_errors(rec)] == []
        assert rec["seq"] == number
        out.append(rec)
    return out


def _mcp(_tool, /, **arguments):
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": _tool, "arguments": arguments},
        }
    )
    return json.loads(handle_request(raw))["result"]


# ------------------------------------------------------------ recording


def test_one_line_per_call_with_the_number_the_call_returned(frame, tmp_path):
    ledger = tmp_path / "h.jsonl"
    outside = sp.regress("lemp ~ treat + lpop", data=frame, cluster="countyreal")
    original = sp.regress
    with sp.ledger_record(ledger) as rec:
        assert rec.active and sp.regress is not original
        inside = sp.regress("lemp ~ treat + lpop", data=frame, cluster="countyreal")
        cs = sp.callaway_santanna(
            frame, y="lemp", g="first_treat", t="year", i="countyreal"
        )
        sp.describe_function("regress")  # not an estimation call
    assert sp.regress is original and not rec.active
    assert rec.n_written == 2 and rec.n_failed == 0
    # recording changes nothing about the fit
    assert float(inside.params["treat"]) == float(outside.params["treat"])
    assert float(inside.std_errors["treat"]) == float(outside.std_errors["treat"])
    first, second = _records(ledger)
    assert first["result"]["status"] == "ok"
    assert first["result"]["estimate"] == pytest.approx(
        float(inside.params["treat"]), rel=1e-12
    )
    assert first["result"]["std_error"] == pytest.approx(
        float(inside.std_errors["treat"]), rel=1e-12
    )
    assert first["sample"]["n_obs"] == len(frame)
    assert first["call"]["entrypoint"] == "sp.regress"
    assert first["actor"]["type"] == "script"
    assert "adapter" not in first["engine"]
    assert first["ext"]["statspai"]["entry"] == "library"
    assert first["data"] == {
        "sha256": None,
        "hash_status": "not_hashed",
        "source_type": "memory",
        "note": "a table in memory, not hashed",
        "n_rows": len(frame),
        "n_cols": frame.shape[1],
    }
    assert second["call"]["entrypoint"] == "sp.callaway_santanna"
    assert second["result"]["estimate"] == pytest.approx(float(cs.estimate), rel=1e-12)
    # after the block nothing is recorded
    sp.regress("lemp ~ treat", data=frame)
    assert len(_records(ledger)) == 2


def test_script_and_server_give_one_key_for_one_specification(
    frame, csv_path, tmp_path, monkeypatch
):
    ledger = tmp_path / "h.jsonl"
    with sp.ledger_record(ledger):
        sp.regress("lemp ~ treat + lpop", data=frame, cluster="countyreal")
        sp.feols("lemp ~ treat | countyreal + year", data=frame, vcov="hetero")
    monkeypatch.setenv(_ledger.ENV_PATH, str(ledger))
    _mcp(
        "regress",
        data_path=csv_path,
        formula="lemp ~ treat + lpop",
        cluster="countyreal",
    )
    _mcp(
        "feols",
        data_path=csv_path,
        fml="lemp ~ treat | countyreal + year",
        vcov="hetero",
    )
    a, b, c, d = _records(ledger)
    assert a["spec"] == c["spec"] and a["spec_key"] == c["spec_key"]
    assert b["spec"] == d["spec"] and b["spec_key"] == d["spec_key"]
    assert a["spec_key"] != b["spec_key"]
    assert a["actor"]["type"] == "script" and c["actor"]["type"] == "agent"
    # same specification, same data: the two entries computed one number
    assert a["result"]["estimate"] == pytest.approx(c["result"]["estimate"], rel=1e-9)
    assert b["result"]["estimate"] == pytest.approx(d["result"]["estimate"], rel=1e-9)


def test_a_call_that_raises_is_recorded_and_raises_the_same(frame, tmp_path):
    ledger = tmp_path / "h.jsonl"
    with pytest.raises(Exception) as bare:
        sp.regress("lemp ~ nope", data=frame)
    with sp.ledger_record(ledger):
        with pytest.raises(type(bare.value)) as seen:
            sp.regress("lemp ~ nope", data=frame)
    assert str(seen.value) == str(bare.value)
    (rec,) = _records(ledger)
    assert rec["result"]["status"] in ("failed", "refused")
    assert rec["result"]["estimate"] is None
    assert "nope" in rec["result"]["error"]["message"]
    assert rec["sample"]["n_obs"] is None


def test_arrays_and_data_values_never_reach_the_file(frame, tmp_path):
    ledger = tmp_path / "h.jsonl"
    weights = frame["w"].to_numpy()
    with sp.ledger_record(ledger):
        sp.regress("lemp ~ treat + lpop", data=frame, weights=weights)
    raw = ledger.read_text(encoding="utf-8")
    (rec,) = _records(ledger)
    assert f"<ndarray shape=({len(frame)},)>" in rec["call"]["code"]
    assert "918273" not in raw  # the planted value in lpop
    assert repr(float(weights[0]))[:8] not in raw
    # an array is not a column name, so there is no key for this call
    assert "spec" not in rec and "spec_note" in rec["ext"]["statspai"]


def test_safe_keeps_scalars_and_describes_everything_else():
    safe = _ledger_script._safe
    assert safe(3) == 3 and safe("y ~ x") == "y ~ x" and safe(None) is None
    assert safe(np.float64(0.5)) == 0.5
    assert safe(["a", "b"]) == ["a", "b"]
    assert safe(np.arange(7.0)) == "<ndarray shape=(7,)>"
    assert safe(list(range(51))) == "<list len=51>"
    # options stay readable; a run of raw numbers is data and does not
    assert safe([0.25, 0.5, 0.75]) == [0.25, 0.5, 0.75]
    assert safe([1.5] * 11) == "<list len=11>"
    assert safe(tuple(range(11))) == "<tuple len=11>"
    assert safe([f"x{i}" for i in range(30)]) == [f"x{i}" for i in range(30)]
    assert safe({"k": np.zeros((2, 3))}) == {"k": "<ndarray shape=(2, 3)>"}
    assert safe(len) == "<builtin_function_or_method len>"
    assert safe("x" * 3000).endswith("...") and len(safe("x" * 3000)) == 2003


def test_nested_public_calls_leave_one_record(frame, tmp_path, monkeypatch):
    """An estimator reached through another public function is not a
    second line; a helper that is not an estimation passes it through."""
    ledger = tmp_path / "h.jsonl"

    def outer_estimator(data):
        return sp.regress("lemp ~ treat", data=data, cluster="countyreal")

    def helper(data):
        sp.regress("lemp ~ treat", data=data)
        sp.regress("lemp ~ treat + lpop", data=data)
        return "done"

    monkeypatch.setitem(sp.__dict__, "ivreg", outer_estimator)  # a recorded name
    monkeypatch.setitem(sp.__dict__, "winsor", helper)
    with sp.ledger_record(ledger) as rec:
        sp.ivreg(frame)
        assert rec.n_written == 1
        assert sp.winsor(frame) == "done"
    recs = _records(ledger)
    assert [r["call"]["entrypoint"] for r in recs] == [
        "sp.ivreg",
        "sp.regress",
        "sp.regress",
    ]


def test_a_failed_write_warns_and_leaves_the_result_alone(frame, tmp_path):
    ledger = tmp_path / "torn.jsonl"
    ledger.write_bytes(b'{"half":')  # no newline: the file is refused
    reference = sp.regress("lemp ~ treat", data=frame)
    with sp.ledger_record(ledger) as rec:
        with pytest.warns(WorkflowDegradedWarning, match="specification ledger"):
            fit = sp.regress("lemp ~ treat", data=frame)
    assert float(fit.params["treat"]) == float(reference.params["treat"])
    assert rec.n_written == 0 and rec.n_failed == 1
    assert ledger.read_bytes() == b'{"half":'


def test_one_recording_at_a_time_and_stop_is_idempotent(tmp_path):
    first = sp.ledger_record(tmp_path / "a.jsonl").start()
    try:
        with pytest.raises(ValueError, match="already active"):
            sp.ledger_record(tmp_path / "b.jsonl").start()
    finally:
        first.stop()
    first.stop()
    assert _ledger_script._ACTIVE == []
    assert not getattr(sp.regress, "_statspai_ledger_wrapper", False)
    with pytest.raises(ValueError, match="actor"):
        sp.ledger_record(tmp_path / "a.jsonl", actor={"type": "robot"})


def test_script_records_are_linked_to_the_plan(frame, tmp_path):
    ledger, plan = tmp_path / "h.jsonl", tmp_path / "plan.json"
    spec = {
        "estimator": "ols",
        "outcome": "lemp",
        "treatment": "treat",
        "vce": {"type": "cluster", "cluster": ["countyreal"]},
    }
    plan.write_text(json.dumps({"primary": {"spec": spec}}), encoding="utf-8")
    sp.ledger_plan(ledger, plan)
    with sp.ledger_record(ledger, actor={"type": "human", "id": "ra-1"}):
        sp.regress("lemp ~ treat", data=frame, cluster="countyreal")
        sp.regress("lemp ~ treat + lpop", data=frame, cluster="countyreal")
    _, first, second = _records(ledger)
    assert first["plan"]["relation"] == "primary"
    assert second["plan"]["relation"] == "deviation"
    assert second["plan"]["reason"] == "not stated"
    assert first["actor"]["type"] == "human" and first["actor"]["id"] == "ra-1"
    report = sp.ledger_verify(ledger, plan)
    # linked and well formed, but a table in memory is not hashed: level 2
    sp.ledger_seal(ledger)
    assert report["ok"] and report["level"] == 2
    assert sp.ledger_verify(ledger, plan)["level"] == 2


# ------------------------------------------------------------------ CLI


def test_cli_prints_what_the_library_returns(frame, tmp_path, capsys):
    ledger, plan = tmp_path / "h.jsonl", tmp_path / "plan.json"
    plan.write_text(
        json.dumps({"primary": {"spec": {"estimator": "ols", "outcome": "lemp"}}}),
        encoding="utf-8",
    )
    assert cli.main(["ledger", "plan", str(ledger), str(plan)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (
        printed["plan_file"]["sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
    )
    before = ledger.read_bytes()
    assert cli.main(["ledger", "seal", str(ledger), "--note", "n1"]) == 0
    seal = json.loads(capsys.readouterr().out)["seal"]
    assert seal["digest"] == hashlib.sha256(before).hexdigest()
    assert seal["note"] == "n1"
    assert cli.main(["ledger", "verify", str(ledger), str(plan)]) == 0
    assert json.loads(capsys.readouterr().out) == sp.ledger_verify(ledger, plan)
    assert cli.main(["ledger", "summary", str(ledger)]) == 0
    assert json.loads(capsys.readouterr().out) == sp.ledger_summary(ledger)


def test_cli_exit_codes(tmp_path, capsys):
    ledger, plan = tmp_path / "h.jsonl", tmp_path / "plan.json"
    plan.write_text(
        json.dumps({"primary": {"spec": {"estimator": "ols", "outcome": "y"}}}),
        encoding="utf-8",
    )
    assert cli.main(["ledger", "plan", str(ledger), str(plan)]) == 0
    capsys.readouterr()
    # the same plan again is refused: message on stderr, nothing on stdout
    assert cli.main(["ledger", "plan", str(ledger), str(plan)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "already the plan in force" in captured.err
    cli.main(["ledger", "seal", str(ledger)])
    capsys.readouterr()
    lines = ledger.read_bytes().split(b"\n")
    lines[0] = lines[0].replace(b'"plan.json"', b'"plan.JSON"')
    ledger.write_bytes(b"\n".join(lines))
    assert cli.main(["ledger", "verify", str(ledger)]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert cli.main(["ledger", "seal", str(tmp_path / "absent.jsonl")]) == 1
    assert cli.main(["ledger"]) == 2


# --------------------------------------------------------- seal on exit


def _serve(*calls):
    lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        + "\n"
        for i, (name, arguments) in enumerate(calls, 1)
    ]
    out = io.StringIO()
    serve_stdio(stdin=io.StringIO("".join(lines)), stdout=out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def test_a_server_run_that_recorded_a_call_ends_with_a_seal(
    csv_path, tmp_path, monkeypatch
):
    ledger = tmp_path / "h.jsonl"
    monkeypatch.setenv(_ledger.ENV_PATH, str(ledger))
    monkeypatch.setenv(_ledger.ENV_SEAL_ON_EXIT, "1")
    monkeypatch.setattr(_ledger, "_IS_CHILD", False)
    _serve(("regress", {"data_path": csv_path, "formula": "lemp ~ treat"}))
    estimate, seal = _records(ledger)
    assert estimate["record_type"] == "estimate"
    assert seal["record_type"] == "seal"
    body = ledger.read_bytes().split(b"\n")[0] + b"\n"
    assert seal["seal"]["digest"] == hashlib.sha256(body).hexdigest()
    assert seal["seal"]["note"] == "server exit"
    assert sp.ledger_verify(ledger)["sealed_through"] == 2
    # a second run that records nothing adds no second seal
    _serve(("describe_function", {"name": "regress"}))
    assert len(_records(ledger)) == 2


def test_no_seal_without_the_variable_or_in_a_worker(csv_path, tmp_path, monkeypatch):
    ledger = tmp_path / "h.jsonl"
    monkeypatch.setenv(_ledger.ENV_PATH, str(ledger))
    monkeypatch.delenv(_ledger.ENV_SEAL_ON_EXIT, raising=False)
    monkeypatch.setattr(_ledger, "_IS_CHILD", False)
    call = ("regress", {"data_path": csv_path, "formula": "lemp ~ treat"})
    _serve(call)
    assert [r["record_type"] for r in _records(ledger)] == ["estimate"]
    # a worker started for one isolated call never seals
    monkeypatch.setenv(_ledger.ENV_SEAL_ON_EXIT, "1")
    monkeypatch.setattr(_ledger, "_IS_CHILD", True)
    _serve(call)
    assert [r["record_type"] for r in _records(ledger)] == ["estimate", "estimate"]


def test_seal_on_exit_never_raises(tmp_path, monkeypatch):
    ledger = tmp_path / "torn.jsonl"
    ledger.write_bytes(b'{"half":')
    monkeypatch.setenv(_ledger.ENV_PATH, str(ledger))
    monkeypatch.setenv(_ledger.ENV_SEAL_ON_EXIT, "1")
    monkeypatch.setattr(_ledger, "_IS_CHILD", False)
    with pytest.warns(WorkflowDegradedWarning, match="specification ledger"):
        assert _ledger.seal_on_exit() is None
    assert ledger.read_bytes() == b'{"half":'
