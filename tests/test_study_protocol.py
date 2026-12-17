"""Study protocols: declare, run, approve, verify.

The claims tested are the ones the guide makes. The numbers a protocol
reports are the numbers of the direct call. Calls outside the plan are
counted as not declared. A step waits for a person. Editing any file of a
finished study is detected, and a study forged consistently is detected by
the rerun even without the digest.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent import _ledger_file
from statspai.exceptions import MethodIncompatibility
from statspai.protocol import _engine, _gates, _report

LEDGER = "specification-history.jsonl"
SCHEMA = Path(__file__).parent / "fixtures" / "ledger" / "record.schema.json"


@pytest.fixture(scope="module")
def xs():
    """A cross-section with a known confounder and a valid instrument."""
    rng = np.random.default_rng(7)
    n = 300
    z, u, x1 = rng.normal(size=(3, n))
    d = 0.8 * z + 0.5 * u + 0.3 * x1 + rng.normal(size=n)
    y = 1.0 * d + 0.5 * u + 0.4 * x1 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "z": z, "x1": x1})


@pytest.fixture(scope="module")
def panel():
    """Balanced staggered panel, effect exactly 1 plus noise."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(90):
        g = (0, 4, 6)[i % 3]
        a = rng.normal()
        for t in range(1, 9):
            on = float(g > 0 and t >= g)
            rows.append((i, t, g, a + 0.1 * t + on + 0.3 * rng.normal()))
    return pd.DataFrame(rows, columns=["id", "t", "g", "y"])


def _reg(**kw):
    return sp.analysis_protocol("regression", y="y", treat="d", covariates=["x1"], **kw)


def _records(folder):
    text = (Path(folder) / LEDGER).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture(scope="module")
def finished(xs, tmp_path_factory):
    folder = tmp_path_factory.mktemp("done") / "study"
    run = sp.run_protocol(_reg(title="Demo"), xs, folder=folder)
    return folder, run


@pytest.fixture()
def study(finished, tmp_path):
    """A private copy of the finished study."""
    folder = tmp_path / "study"
    shutil.copytree(finished[0], folder)
    return folder, finished[1]


# ------------------------------------------------------------------ templates


def _cases(xs, panel):
    rng = np.random.default_rng(1)
    r = rng.uniform(-1, 1, 800)
    rd = pd.DataFrame(
        {"r": r, "y": 0.5 * r + 1.0 * (r >= 0) + 0.3 * rng.normal(size=800)}
    )
    return {
        "did": (dict(y="y", id="id", time="t", cohort="g"), panel),
        "iv": (dict(y="y", treat="d", instruments=["z"], covariates=["x1"]), xs),
        "rd": (dict(y="y", running="r", cutoff=0), rd),
        "regression": (dict(y="y", treat="d", covariates=["x1"]), xs),
    }


@pytest.mark.parametrize("design", ["did", "iv", "rd", "regression"])
def test_template_reports_the_direct_call(design, xs, panel, tmp_path):
    columns, data = _cases(xs, panel)[design]
    protocol = sp.analysis_protocol(design, **columns)
    run = sp.run_protocol(protocol, data, folder=tmp_path)
    assert run.status == "complete"
    assert set(run.steps["status"]) == {"done"}
    relations = [s["relation"] for s in run.to_dict()["steps"] if s.get("relation")]
    assert relations.count("primary") == 1
    assert set(relations) <= {"primary", "declared_variation"}
    assert run.to_dict()["ledger"]["n_estimates"] == len(relations)
    # the number in the report is the number of the same call made by hand
    main = protocol.primary
    frame = pd.read_csv(tmp_path / "data.csv")
    direct = getattr(sp, main["call"])(data=frame, **main["args"])
    if design in ("did", "rd"):
        value, se = direct.estimate, direct.se
    else:
        value, se = direct.params["d"], direct.std_errors["d"]
    assert run.estimate == pytest.approx(float(value), rel=1e-10)
    assert run.se == pytest.approx(float(se), rel=1e-10)
    assert sp.verify_protocol(tmp_path, digest=run.digest)["status"] == "verified"


def test_did_protocol_recovers_the_known_effect(panel, tmp_path):
    p = sp.analysis_protocol("did", y="y", id="id", time="t", cohort="g")
    run = sp.run_protocol(p, panel, folder=tmp_path)
    assert run.estimate == pytest.approx(1.0, abs=4 * run.se)
    variations = run.steps.query("role == 'variation'")["estimate"]
    assert np.allclose(variations.astype(float), 1.0, atol=0.2)


def test_template_names_what_is_missing():
    with pytest.raises(MethodIncompatibility, match="needs id, time, cohort"):
        sp.analysis_protocol("did", y="y")


def test_question_gives_the_same_protocol_as_the_columns():
    q = sp.causal_question(
        "g", "y", design="did", id="id", time="t", cohort="g", estimand="ATT"
    )
    a = sp.analysis_protocol(question=q).to_dict()["steps"]
    b = sp.analysis_protocol("did", y="y", id="id", time="t", cohort="g")
    assert a == b.to_dict()["steps"]


# -------------------------------------------------------------------- editing


def test_editing_returns_a_new_protocol_and_leaves_the_old_one():
    p = _reg()
    before = p.to_dict()
    q = p.without("no_covariates").with_step(
        "hc3", call="regress", args={"formula": "y ~ d + x1", "robust": "hc3"}
    )
    assert [s["id"] for s in q.steps] == ["main", "hc3"]
    assert p.to_dict() == before


@pytest.mark.parametrize("name", ["p.yaml", "p.json"])
def test_file_round_trip(name, tmp_path):
    if name.endswith("yaml"):
        pytest.importorskip("yaml")
    p = _reg(checkpoint=True, title='A "quoted" title: 100%')
    p.save(tmp_path / name)
    assert sp.load_protocol(tmp_path / name).to_dict() == p.to_dict()
    folder = p.save(tmp_path / "study")
    assert sp.load_protocol(tmp_path / "study").path == folder


@pytest.mark.parametrize(
    "step, message",
    [
        (dict(call="stata", args={"code": "sum"}), "not an estimator"),
        (dict(call="replication_pack", args={}), "not an estimator"),
        (dict(call="_secret", args={}), "."),
        (dict(call="os.system", args={}), "."),
        (dict(call="regress", args={"formula": "y ~ d", "output_path": "a"}), "file"),
        (dict(call="regress", role="primary", args={"formula": "y ~ d"}), "primary"),
        (
            dict(
                call="regress",
                args={"formula": "y ~ d"},
                gate=[{"metric": "r2", "op": ">", "value": 0}],
            ),
            "without a reason",
        ),
    ],
)
def test_a_step_that_cannot_be_declared_is_refused(step, message):
    with pytest.raises(MethodIncompatibility, match=message):
        _reg().with_step("extra", **step)


# ---------------------------------------------------------------------- gates


@pytest.mark.parametrize(
    "left, op, right, expected",
    [
        (0.05, ">=", 0.05, True),
        (0.049, ">=", 0.05, False),
        ("fail", "not_in", ["fail", "caution"], False),
        ("pass", "!=", "fail", True),
        (3, "in", [1, 2, 3], True),
    ],
)
def test_compare(left, op, right, expected):
    assert _gates.compare(left, op, right) is expected


@pytest.mark.parametrize("value", [None, float("nan")])
def test_a_number_that_is_not_there_does_not_pass(value):
    gate = {
        "metric": "p",
        "op": ">=",
        "value": 0.0,
        "on_fail": "stop",
        "because": "test",
    }
    result = {} if value is None else {"p": value}
    assert _gates.evaluate(gate, result)["outcome"] == "stop"


def _with_gate(value, on_fail):
    gate = {
        "metric": "pvalue",
        "op": ">=",
        "value": value,
        "on_fail": on_fail,
        "because": "chosen for the test",
    }
    return sp.AnalysisProtocol(
        {
            **_reg().to_dict(),
            "steps": [
                {
                    "id": "check",
                    "role": "diagnostic",
                    "call": "anderson_rubin_test",
                    "args": {"y": "y", "endog": "d", "instruments": ["z"]},
                    "gate": [{**gate, "metric": "ar_pvalue"}],
                },
                *_reg().steps,
            ],
        }
    )


def test_a_stop_gate_ends_the_run_before_the_primary_estimate(xs, tmp_path):
    frame = pd.read_csv(_csv(xs, tmp_path / "d.csv"))
    ar = sp.anderson_rubin_test(frame, y="y", endog="d", instruments=["z"])
    assert ar["ar_pvalue"] < 1e-6  # strong instrument, effect 1
    run = sp.run_protocol(_with_gate(0.05, "stop"), xs, folder=tmp_path / "s")
    assert (run.status, run.verdict) == ("stopped", "fail")
    assert list(run.steps["status"]) == ["done", "not_run", "not_run"]
    with pytest.raises(AttributeError):
        run.estimate
    assert run.to_dict()["ledger"]["n_estimates"] == 0
    assert "No result is reported" in run.report()
    with pytest.raises(MethodIncompatibility, match="only a complete run"):
        run.pack(tmp_path / "x.zip")


def test_a_caution_gate_lowers_the_verdict_and_not_the_estimate(xs, tmp_path):
    run = sp.run_protocol(_with_gate(0.05, "caution"), xs, folder=tmp_path / "a")
    plain = sp.run_protocol(_reg(), xs, folder=tmp_path / "b")
    assert (run.status, run.verdict) == ("complete", "caution")
    assert plain.verdict == "pass"
    assert run.estimate == plain.estimate


def _csv(frame, path):
    frame.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- checkpoints


def test_checkpoint_waits_for_an_answer_and_binds_it_to_the_version(xs, tmp_path):
    p = _reg(checkpoint=True)
    run = sp.run_protocol(p, xs, folder=tmp_path)
    assert run.status == run.verdict == "waiting"
    assert not [r for r in _records(tmp_path) if r["record_type"] == "estimate"]
    with pytest.raises(MethodIncompatibility, match="needs a name"):
        sp.approve_step(tmp_path, "main", by=" ")
    with pytest.raises(MethodIncompatibility, match="no checkpoint"):
        sp.approve_step(tmp_path, "no_covariates", by="PI")
    rec = sp.approve_step(tmp_path, "main", by="PI", note="randomised")
    assert rec["actor"] == {"type": "human", "id": "PI"}
    run = sp.run_protocol(tmp_path)
    assert run.status == "complete"
    assert "approved by PI" in run.report()
    # a new version of the protocol opens the question again
    q = sp.load_protocol(tmp_path / run.to_dict()["protocol_file"])
    again = sp.run_protocol(
        q.change("main", args={"robust": "hc3"}), folder=tmp_path, reason="HC3"
    )
    assert again.status == "waiting"


def test_a_rejected_checkpoint_stops_the_run(xs, tmp_path):
    sp.run_protocol(_reg(checkpoint=True), xs, folder=tmp_path)
    sp.approve_step(tmp_path, "main", by="PI", approve=False, note="not random")
    run = sp.run_protocol(tmp_path)
    assert (run.status, run.verdict) == ("stopped", "fail")
    assert "not random" in run.report()


# ------------------------------------------------- repeating and changing a run


def test_repeating_a_run_adds_no_line(study):
    folder, run = study
    before = (folder / LEDGER).read_bytes()
    again = sp.run_protocol(folder)
    assert (folder / LEDGER).read_bytes() == before
    assert again.estimate == run.estimate and again.digest == run.digest


def test_a_late_change_needs_a_reason_and_is_reported(study):
    folder, run = study
    name = run.to_dict()["protocol_file"]
    old = (folder / name).read_bytes()
    q = sp.load_protocol(folder / name).change("main", args={"robust": "hc3"})
    with pytest.raises(MethodIncompatibility, match="changed since"):
        sp.run_protocol(q, folder=folder)
    assert (folder / name).read_bytes() == old  # the refusal wrote nothing
    new = sp.run_protocol(q, folder=folder, reason="small sample")
    assert new.verdict == "caution"
    assert "small sample" in new.report()
    assert "2 estimate(s)" in new.report()
    kept = [p for p in folder.iterdir() if p.read_bytes() == old]
    assert len(kept) == 1 and kept[0].name != name
    check = sp.verify_protocol(folder)
    assert check["status"] == "verified"
    detail = {c["check"]: c["detail"] for c in check["checks"]}["protocol"]
    assert "when 2 estimate(s) had already been made" in detail
    plans = [r for r in _records(folder) if r["record_type"] == "plan"]
    assert {r["actor"]["type"] for r in plans} == {"script"}


def test_an_estimate_outside_the_protocol_is_counted_and_listed(study):
    folder, _ = study
    data = pd.read_csv(folder / "data.csv")
    with sp.ledger_record(folder / LEDGER, reason="referee 2"):
        sp.regress("y ~ d + z", data=data)
    # the seal no longer closes the file, and the check says so
    assert sp.verify_protocol(folder)["ok"] is False
    run = sp.run_protocol(folder)
    assert run.to_dict()["ledger"]["by_relation"]["deviation"] == 1
    assert "reason: referee 2" in run.report()
    assert sp.verify_protocol(folder)["status"] == "verified"


def test_the_declared_call_on_other_rows_is_not_declared(study):
    """The formula is the plan's, so only the numbers tell them apart."""
    folder, run = study
    data = pd.read_csv(folder / "data.csv")
    with sp.ledger_record(folder / LEDGER):
        sp.regress("y ~ d + x1", data=data, robust="robust")
        sp.regress("y ~ d + x1", data=data[data["x1"] > 0], robust="robust")
        sp.regress(
            "y ~ d + x1", data=data.assign(y=data["y"] + data["z"]), robust="robust"
        )
    same, subset, altered = _records(folder)[-3:]
    assert same["spec_key"] == subset["spec_key"] == altered["spec_key"]
    assert same["plan"]["relation"] == "primary"
    assert subset["plan"]["relation"] == altered["plan"]["relation"] == "deviation"
    n = int((data["x1"] > 0).sum())
    assert f"{n} rows instead of 300" in subset["ext"]["statspai"]["plan_note"]
    assert "another estimate" in altered["ext"]["statspai"]["plan_note"]
    assert sp.run_protocol(folder).to_dict()["ledger"]["by_relation"]["deviation"] == 2
    assert sp.verify_protocol(folder)["status"] == "verified"


def test_a_failing_variation_is_reported_and_does_not_stop(xs, tmp_path):
    p = _reg().with_step("bad", call="regress", args={"formula": "y ~ nope"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = sp.run_protocol(p, xs, folder=tmp_path)
    assert (run.status, run.verdict) == ("complete", "caution")
    assert list(run.steps["status"]) == ["done", "done", "failed"]
    assert "nope" in run.report()


def test_sample_restriction_is_the_subset_by_hand(xs, tmp_path):
    p = _reg().with_step(
        "positive",
        call="regress",
        args={"formula": "y ~ d"},
        sample=[{"column": "x1", "op": ">=", "value": 0}],
    )
    run = sp.run_protocol(p, xs, folder=tmp_path)
    frame = pd.read_csv(tmp_path / "data.csv")
    direct = sp.regress("y ~ d", data=frame[frame["x1"] >= 0])
    row = run.steps.set_index("step").loc["positive"]
    assert row["estimate"] == pytest.approx(float(direct.params["d"]), rel=1e-12)
    assert row["relation"] == "declared_variation"


def test_pinned_data_refuses_another_file(xs, tmp_path):
    path = _csv(xs, tmp_path / "d.csv")
    p = _reg(data=path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("1,1,1,1\n")
    with pytest.raises(MethodIncompatibility, match="not the data"):
        sp.run_protocol(p, path, folder=tmp_path / "s")


# --------------------------------------------------------------- verification


def _swap(name, old, new):
    def edit(folder):
        path = folder / name
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    return edit


def _drop_line(folder):
    path = folder / LEDGER
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:2] + lines[3:]), encoding="utf-8")


def test_what_run_json_says_beside_the_numbers_is_sealed_too(study):
    """A title, a warning or a call changed in run.json and in the report."""
    folder, run = study
    clean = run.to_dict()
    for change in (
        lambda s: s.update(title="Better title"),
        lambda s: s["steps"][0].update(code="sp.regress('y ~ d')"),
        lambda s: s["steps"][1].update(warnings=["none"]),
        lambda s: s["steps"].pop(),
    ):
        state = json.loads(json.dumps(clean))
        change(state)
        (folder / "run.json").write_text(json.dumps(state), encoding="utf-8")
        (folder / "report.md").write_text(_report.markdown(state), encoding="utf-8")
        check = sp.verify_protocol(folder)
        bad = {c["check"] for c in check["checks"] if c["ok"] is False}
        assert bad == {"run.json", "report.md"}


@pytest.mark.parametrize(
    "what", ["run.json", "report.md", "ledger", "line", "protocol", "data"]
)
def test_editing_any_file_is_detected(what, study):
    folder, run = study
    number = repr(run.to_dict()["steps"][0]["headline"]["estimate"])
    protocol = run.to_dict()["protocol_file"]
    edit = {
        "run.json": _swap("run.json", number, "0.5"),
        "report.md": _swap("report.md", _report.num(run.estimate), "0.5"),
        "ledger": _swap(LEDGER, number, "0.5"),
        "line": _drop_line,
        "protocol": _swap(protocol, "x1", "z"),
        "data": _swap("data.csv", "0", "1"),
    }[what]
    edit(folder)
    check = sp.verify_protocol(folder)
    assert check["status"] == "failed" and check["ok"] is False


def test_a_consistent_forgery_is_caught_by_the_rerun(study):
    """Every file changed to say 0.5 and the ledger sealed again."""
    folder, run = study
    digest = run.digest
    number = repr(run.to_dict()["steps"][0]["headline"]["estimate"])
    path = folder / LEDGER
    lines = path.read_text(encoding="utf-8").replace(number, "0.5")
    path.write_text("".join(lines.splitlines(keepends=True)[:-2]), encoding="utf-8")
    state = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    state["steps"][0]["headline"]["estimate"] = 0.5
    closing = {
        "step": "run",
        "kind": "run",
        "outcome": "complete",
        "run_sha256": _engine.content_sha256(state),
        "report_sha256": _engine.report_sha256(
            _report.markdown({**state, "seal_digest": None}), None
        ),
    }
    _ledger_file.decide(str(path), closing)
    seal = _ledger_file.seal(str(path))["seal"]["digest"]
    state["seal_digest"] = seal
    (folder / "run.json").write_text(json.dumps(state), encoding="utf-8")
    (folder / "report.md").write_text(_report.markdown(state), encoding="utf-8")
    bad = {c["check"] for c in sp.verify_protocol(folder)["checks"] if c["ok"] is False}
    assert bad == {"rerun"}
    kept = sp.verify_protocol(folder, digest=digest)
    bad = {c["check"] for c in kept["checks"] if c["ok"] is False}
    assert bad == {"digest"}  # and it stops there


def test_a_change_of_wording_does_not_fail_an_old_study(study, monkeypatch):
    """The report is held against its sealed hash, not against the text the
    installed version would write."""
    folder, run = study
    monkeypatch.setattr(_report, "LIMITS", "Another sentence in a later version.")
    assert sp.verify_protocol(folder)["status"] == "verified"
    again = sp.run_protocol(folder)  # writes the new text and seals it
    assert again.digest != run.digest
    assert "Another sentence" in (folder / "report.md").read_text(encoding="utf-8")
    assert sp.verify_protocol(folder, digest=run.digest)["status"] == "verified"
    assert sp.run_protocol(folder).digest == again.digest  # nothing new to seal


def test_a_study_kept_from_the_first_version_still_verifies():
    """tests/fixtures/study_protocol was written once and is not regenerated.
    If this fails, studies people already have would fail as well."""
    pytest.importorskip("yaml")
    kept = Path(__file__).parent / "fixtures" / "study_protocol"
    found = sp.verify_protocol(kept)
    assert found["status"] == "verified", found.summary()


def test_without_pyyaml_the_check_is_not_made(monkeypatch, capsys):
    """A reader who cannot open the file learns that, and is not told that
    the study failed."""
    from statspai import cli

    kept = Path(__file__).parent / "fixtures" / "study_protocol"
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(sp.exceptions.MissingDependencyError, match="pyyaml"):
        sp.verify_protocol(kept)
    assert cli.main(["protocol", "verify", str(kept)]) == 2
    said = capsys.readouterr()
    assert "pip install pyyaml" in said.err and "failed" not in said.out + said.err


def test_without_the_data_the_check_says_it_did_not_rerun(study):
    folder, _ = study
    os.remove(folder / "data.csv")
    assert sp.verify_protocol(folder)["status"] == "not_rerun"


def test_the_pack_is_rerun_by_the_ordinary_checker(study, tmp_path):
    folder, _ = study
    run = sp.run_protocol(folder)
    run.pack(tmp_path / "p.zip")
    assert sp.verify_replication_pack(tmp_path / "p.zip")["status"] == "verified"


def test_records_follow_the_schema_and_hold_no_directory(panel, tmp_path):
    p = sp.analysis_protocol(
        "did", y="y", id="id", time="t", cohort="g", checkpoint=True
    )
    sp.run_protocol(p, panel, folder=tmp_path)
    sp.approve_step(tmp_path, "main", by="PI")
    sp.run_protocol(tmp_path)
    records = _records(tmp_path)
    kinds = [r["record_type"] for r in records]
    assert kinds[0] == "plan" and kinds[-1] == "seal" and "decision" in kinds
    for name in (LEDGER, "run.json", "report.md"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    for r in records:
        assert not list(validator.iter_errors(r)), r["record_type"]


# ------------------------------------------------------------------- the seams


def test_did_workflow_leaves_a_ledger_line(panel, tmp_path):
    with sp.ledger_record(tmp_path / LEDGER):
        wf = sp.did_workflow(panel, y="y", id="id", time="t", cohort="g")
    (rec,) = _records(tmp_path)
    assert rec["call"]["entrypoint"] == "sp.did_workflow"
    assert rec["result"]["estimate"] == pytest.approx(wf.estimate, rel=1e-12)
    assert rec["spec"]["outcome"] == "y"


def test_a_preregistered_question_is_a_plan_and_a_protocol(panel, tmp_path):
    pytest.importorskip("yaml")
    q = sp.causal_question(
        "g", "y", design="did", id="id", time="t", cohort="g", estimand="ATT"
    )
    path = sp.preregister(q, tmp_path / "pap.yaml")
    rec = sp.ledger_plan(tmp_path / LEDGER, path)
    assert rec["plan_file"]["n_declared"] == 4
    args = sp.load_protocol(path).primary["args"]
    with sp.ledger_record(tmp_path / LEDGER):
        sp.did_workflow(panel, **args)
        sp.regress("y ~ t", data=panel)
    _, a, b = _records(tmp_path)
    assert a["plan"]["relation"] == "primary"
    assert b["plan"]["relation"] == "deviation"


def test_a_preregistration_file_can_be_run(panel, tmp_path):
    q = sp.causal_question(
        "g", "y", design="did", id="id", time="t", cohort="g", estimand="ATT"
    )
    path = sp.preregister(q, tmp_path / "pap.json")
    run = sp.run_protocol(path, panel)
    assert run.status == "complete" and run.to_dict()["protocol_file"] == "pap.json"
    assert sp.verify_protocol(tmp_path)["status"] == "verified"


def test_a_question_without_the_columns_says_what_to_add(tmp_path):
    q = sp.causal_question("d", "y", design="did", estimand="ATT")
    path = sp.preregister(q, tmp_path / "pap.json")
    with pytest.raises(ValueError, match="protocol=sp.analysis_protocol"):
        sp.ledger_plan(tmp_path / LEDGER, path)


# ------------------------------------------------------------------------ MCP


def _call(name, **arguments):
    from statspai.agent import mcp_server

    reply = mcp_server._handle_tools_call({"name": name, "arguments": arguments})
    return reply["isError"], reply["structuredContent"]


@pytest.mark.parametrize("via", ["direct", "call_function"])
@pytest.mark.parametrize("name", ["approve_step", "ledger_plan", "ledger_seal"])
def test_the_server_does_not_answer_for_the_analyst(name, via, xs, tmp_path):
    sp.run_protocol(_reg(checkpoint=True), xs, folder=tmp_path)
    before = (tmp_path / LEDGER).read_bytes()
    args = {
        "approve_step": {"folder": str(tmp_path), "step": "main", "by": "PI"},
        "ledger_plan": {"path": str(tmp_path / LEDGER), "plan": "p.yaml"},
        "ledger_seal": {"path": str(tmp_path / LEDGER)},
    }[name]
    if via == "direct":
        error, body = _call(name, **args)
    else:
        error, body = _call("call_function", function=name, arguments=args)
    assert error and body["error_kind"] == "analyst_only"
    assert (tmp_path / LEDGER).read_bytes() == before


def test_the_server_runs_and_checks_a_protocol(xs, tmp_path):
    path = _csv(xs, tmp_path / "d.csv")
    _reg().save(tmp_path / "study" / "protocol.json")
    error, body = _call(
        "call_function",
        function="run_protocol",
        data_path=str(path),
        arguments={"protocol": str(tmp_path / "study")},
    )
    assert not error, body
    assert body["status"] == "complete"
    actors = {
        r["actor"]["type"]
        for r in _records(tmp_path / "study")
        if r["record_type"] != "seal"
    }
    assert actors == {"agent"}
    error, body = _call(
        "call_function",
        function="verify_protocol",
        arguments={"folder": str(tmp_path / "study")},
    )
    assert not error and body["status"] == "verified"


# ------------------------------------------------------------------------ CLI


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "statspai.cli", "protocol", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_command_line_from_draft_to_check(xs, tmp_path):
    data = _csv(xs, tmp_path / "d.csv")
    folder = tmp_path / "study"
    out = _cli(
        *("init", folder, "--design", "regression", "--y", "y"),
        *("--treat", "d", "--covariates", "x1", "--checkpoint"),
    )
    assert out.returncode == 0, out.stderr
    assert _cli("run", folder, "--data", data).returncode == 3
    assert _cli("approve", folder, "main", "--by", "PI").returncode == 0
    assert _cli("run", folder).returncode == 0
    assert _cli("verify", folder).returncode == 0
    _swap("report.md", "main", "x")(folder)
    assert _cli("verify", folder).returncode == 1


# ---------------------------------------------------------- what the guide says

ROOT = Path(__file__).resolve().parents[1]


def test_the_guide_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    """Every Python block in order, in an empty folder."""
    pytest.importorskip("yaml")
    guide = (ROOT / "docs" / "guides" / "study_protocol.md").read_text("utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", guide, flags=re.S | re.M)
    assert len(blocks) == 7
    monkeypatch.chdir(tmp_path)
    space: dict = {}
    out = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter("ignore")
        for block in blocks:
            exec(compile(block, "study_protocol.md", "exec"), space)
    printed = out.getvalue().splitlines()
    for shown in re.findall(r"^```text\n(.*?)^```", guide, flags=re.S | re.M)[:2]:
        for line in shown.splitlines():
            if line and line != "..." and not line.startswith(("seal", "weak_iv")):
                assert line in printed
    check = sp.verify_protocol("study")
    assert check["status"] == "verified"
    assert check["counts"]["by_relation"]["deviation"] == 1


def test_the_demonstration_shows_what_the_guide_says(tmp_path, capsys):
    path = ROOT / "examples" / "protocol_vs_search.py"
    space = runpy.run_path(str(path))
    assert len(space["menu"]()) == 72
    space["four_attempts"](tmp_path, 2)
    text = capsys.readouterr().out
    assert "estimates in the record:  74, 70 undeclared" in text
    assert "protocol registered after 74 estimates" in text
    assert text.count("protocol verify: verified") == 4
    assert text.count("protocol verify: failed report.md") == 1
