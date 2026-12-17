"""The opt-in specification ledger of the MCP server (``STATSPAI_LEDGER``).

Every test drives the real server entry point (``handle_request``) on real
fits. What is asserted:

* with the variable unset no file appears, no ledger code runs, and the
  response is the one a successful ledger write leaves behind (a write
  adds nothing to a reply), byte for byte at ``detail='minimal'``;
* one line per estimation call, whose estimate / SE / CI are the numbers
  in the tool's own reply;
* failed and refused calls are lines too, with a status and an error kind;
* discovery, data, plotting and citation tools write nothing;
* the same specification run through two tools has one ``spec_key``;
* no directory and no data value reaches the file;
* every line validates against the draft record schema;
* processes appending at the same time leave only whole lines;
* a write that fails leaves the numbers alone and says so in the reply.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent import _ledger, mcp_server
from statspai.agent._ledger_spec import spec_from_arguments, spec_key, spec_label
from statspai.agent.mcp_server import handle_request
from statspai.workflow._degradation import WorkflowDegradedWarning

jsonschema = pytest.importorskip("jsonschema")

SCHEMA_PATH = Path(__file__).parent / "fixtures" / "ledger" / "record.schema.json"
VALIDATOR = jsonschema.Draft202012Validator(
    json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
)

#: Values planted in the data. Neither may ever reach the ledger.
SENTINEL_TEXT = "SENTINELq7781zz"
SENTINEL_NUMBER = 918273.645


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    df = sp.datasets.mpdta()
    rng = np.random.default_rng(20261203)
    df["lpop"] = rng.normal(size=len(df))
    df["z"] = 0.5 * df["treat"] + rng.normal(size=len(df))
    df["note"] = "plain"
    df.loc[df.index[7], "note"] = SENTINEL_TEXT
    df.loc[df.index[11], "lpop"] = SENTINEL_NUMBER
    path = tmp_path_factory.mktemp("ledger_data") / "county_panel.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "specification-history.jsonl"
    monkeypatch.setenv(_ledger.ENV_PATH, str(path))
    monkeypatch.delenv(_ledger.ENV_MODEL, raising=False)
    return path


def _line(_tool, /, **arguments):
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": _tool, "arguments": arguments},
        }
    )
    return handle_request(raw)


def _call(_tool, /, **arguments):
    return json.loads(_line(_tool, **arguments))["result"]


def _records(path):
    """Parsed lines of the ledger, each checked against the schema."""
    if not Path(path).exists():
        return []
    raw = Path(path).read_bytes()
    assert raw.endswith(b"\n")
    out = []
    for number, text in enumerate(raw.decode("utf-8").split("\n")[:-1], 1):
        rec = json.loads(text)
        assert [e.message for e in VALIDATOR.iter_errors(rec)] == []
        assert rec["seq"] == number
        out.append(rec)
    return out


def _strings(node):
    """Every string in a parsed record, keys included."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _mask_run(payload):
    """The result card stamps each fit with a run id and a wall time."""
    out = json.loads(json.dumps(payload))
    prov = (out.get("result_card") or {}).get("provenance") or {}
    prov.pop("run_id", None)
    prov.pop("timestamp", None)
    return out


# ------------------------------------------------------------------ off


def test_unset_variable_writes_nothing_and_runs_no_ledger_code(
    csv_path, tmp_path, monkeypatch
):
    monkeypatch.delenv(_ledger.ENV_PATH, raising=False)
    monkeypatch.chdir(tmp_path)

    def _never(*args, **kwargs):
        raise AssertionError("ledger code ran with STATSPAI_LEDGER unset")

    for hook in ("record_call", "begin_capture", "end_capture", "append"):
        monkeypatch.setattr(_ledger, hook, _never)
    monkeypatch.setattr(mcp_server, "_ledger_record", _never)

    ok = _call("regress", data_path=csv_path, formula="lemp ~ treat")
    bad = _call("regress", data_path=csv_path, formula="lemp ~ nope")
    gone = _call("regress", data_path=str(tmp_path / "no.csv"), formula="y ~ x")
    assert ok["isError"] is False and bad["isError"] and gone["isError"]
    assert list(tmp_path.iterdir()) == []
    # and the tool still returns the fit: the same number as a direct call
    direct = sp.regress("lemp ~ treat", data=pd.read_csv(csv_path))
    assert ok["structuredContent"]["estimate"] == pytest.approx(
        float(direct.params["treat"]), rel=1e-10
    )


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("regress", {"formula": "lemp ~ treat", "cluster": "countyreal"}),
        ("regress", {"formula": "lemp ~ nope"}),
        (
            "callaway_santanna",
            {"y": "lemp", "g": "first_treat", "t": "year", "i": "countyreal"},
        ),
    ],
)
def test_response_is_byte_identical_with_and_without_the_ledger(
    name, arguments, csv_path, tmp_path, monkeypatch
):
    """A successful write adds nothing to a reply, so the reply with the
    ledger on is the reply with it off. ``detail='minimal'`` carries no
    run stamp and is compared as bytes; the full reply is compared with
    the run id and wall time of its result card masked."""
    path = tmp_path / "h.jsonl"
    replies = {}
    for mode in ("off", "on"):
        if mode == "on":
            monkeypatch.setenv(_ledger.ENV_PATH, str(path))
        else:
            monkeypatch.delenv(_ledger.ENV_PATH, raising=False)
        replies[mode] = (
            _line(name, data_path=csv_path, detail="minimal", **arguments),
            _call(name, data_path=csv_path, **arguments),
        )
    assert replies["on"][0] == replies["off"][0]
    full_on, full_off = replies["on"][1], replies["off"][1]
    assert _mask_run(full_on["structuredContent"]) == _mask_run(
        full_off["structuredContent"]
    )
    assert full_on["isError"] == full_off["isError"]
    assert len(_records(path)) == 2  # the two calls made with the ledger on


# ------------------------------------------------------------------ records


def test_headline_numbers_are_the_ones_in_the_reply(csv_path, ledger):
    calls = [
        ("regress", {"formula": "lemp ~ treat", "cluster": "countyreal"}),
        (
            "callaway_santanna",
            {"y": "lemp", "g": "first_treat", "t": "year", "i": "countyreal"},
        ),
        (
            "sun_abraham",
            {"y": "lemp", "g": "first_treat", "t": "year", "i": "countyreal"},
        ),
        (
            "did",
            {"y": "lemp", "treat": "first_treat", "time": "year", "id": "countyreal"},
        ),
        ("iv", {"formula": "lemp ~ (treat ~ z)", "vce": "robust"}),
        ("rdrobust", {"y": "lemp", "x": "z", "c": 0.0}),
        ("match", {"y": "lemp", "treat": "treat", "covariates": ["z"]}),
    ]
    replies = [_call(n, data_path=csv_path, **a)["structuredContent"] for n, a in calls]
    records = _records(ledger)
    assert len(records) == len(calls)  # one line per estimation call
    for (name, _), reply, rec in zip(calls, replies, records):
        assert "error" not in reply, reply.get("error")
        res = rec["result"]
        assert rec["record_type"] == "estimate" and res["status"] == "ok"
        assert rec["ext"]["statspai"]["tool"] == name
        assert res["estimate"] == reply["estimate"]
        assert res["std_error"] == reply["se"]
        assert res["ci"] == reply["ci"]
        assert res["p_value"] == reply["pvalue"]
        assert res["ci_level"] == pytest.approx(1 - reply["alpha"], abs=1e-12)
        assert rec["sample"]["n_obs"] == reply["n_obs"]
        assert rec["plan"] is None and rec["parent"] is None
        assert rec["engine"]["name"] == "statspai"
        assert rec["engine"]["version"] == sp.__version__
        report = reply.get("report")
        if report:
            assert res["reporting"]["status"] == report["status"]
            assert res["reporting"]["ci"] == report["ci"]


def test_regression_without_a_focal_term_reports_the_spec_treatment(csv_path, ledger):
    """The reply names no headline for two regressors. The record's
    headline is the coefficient on the spec's treatment (the first
    right-hand-side term), copied from the reply's own table."""
    reply = _call(
        "feols",
        data_path=csv_path,
        fml="lemp ~ treat + z | countyreal + year",
        cluster="countyreal",
    )["structuredContent"]
    assert reply["estimate"] is None and reply["focal_term"] is None
    (rec,) = _records(ledger)
    cell = reply["coefficients"]["treat"]
    res = rec["result"]
    assert rec["spec"]["treatment"] == "treat" and res["term"] == "treat"
    assert res["estimate"] == cell["estimate"]
    assert res["std_error"] == cell["std_error"]
    assert res["ci"] == [cell["conf_low"], cell["conf_high"]]
    assert res["statistic"] == {"name": "t", "value": cell["t_statistic"]}
    assert "headline_rule" in rec["ext"]["statspai"]
    terms = {row["term"]: row["estimate"] for row in res["coefficients"]}
    assert terms == {k: v["estimate"] for k, v in reply["coefficients"].items()}


def test_inference_block_is_the_fit_s_own_rule(csv_path, ledger):
    _call("regress", data_path=csv_path, formula="lemp ~ treat", cluster="countyreal")
    (rec,) = _records(ledger)
    df = sp.datasets.mpdta()
    rule = sp.regress("lemp ~ treat", data=df, cluster="countyreal").inference_rule()
    n_groups = df["countyreal"].nunique()
    inference = rec["result"]["inference"]
    assert inference["distribution"] == rule["distribution"] == "t"
    assert inference["df"] == rule["df"] == n_groups - 1
    assert inference["cluster"] == ["countyreal"]
    assert rec["sample"]["n_clusters"] == {"countyreal": n_groups}
    assert rec["result"]["ci_method"] == "cluster_robust"


def test_data_block_names_the_file_by_hash_and_shape(csv_path, ledger):
    _call("regress", data_path=csv_path, formula="lemp ~ treat")
    (rec,) = _records(ledger)
    digest = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    assert rec["data"] == {
        "sha256": digest,
        "hash_status": "sha256",
        "hash_basis": "file_bytes",
        "source_type": "local",
        "name": "county_panel.csv",
        "n_rows": 2500,
        "n_cols": 8,
    }
    assert rec["call"]["code"] == "sp.regress(data=data, formula='lemp ~ treat')"
    assert rec["call"]["entrypoint"] == "sp.regress"


def test_failed_and_refused_calls_are_recorded(csv_path, ledger, tmp_path):
    missing_column = _call("regress", data_path=csv_path, formula="lemp ~ nope")
    no_data = _call("regress", formula="lemp ~ treat")
    no_file = _call("regress", data_path=str(tmp_path / "gone.csv"), formula="y ~ x")
    replies = [r["structuredContent"] for r in (missing_column, no_data, no_file)]
    records = _records(ledger)
    assert len(records) == 3
    assert [r["result"]["status"] for r in records] == ["failed", "refused", "failed"]
    for reply, rec in zip(replies, records):
        res = rec["result"]
        assert res["estimate"] is None
        assert res["error"]["kind"] == reply["error_kind"]
        assert rec["sample"]["n_obs"] is None
        assert "spec_key" in rec  # a failed call keeps the spec it tried
    assert [r["result"]["error"]["kind"] for r in records] == [
        "column_not_found",
        "missing_data",
        "file_not_found",
    ]
    assert records[1]["data"]["source_type"] == "none"
    assert records[2]["data"]["name"] == "gone.csv"
    assert records[2]["data"]["hash_status"] == "not_hashed"


def test_other_tools_write_nothing(csv_path, ledger):
    fit = _call("regress", data_path=csv_path, formula="lemp ~ treat", as_handle=True)[
        "structuredContent"
    ]
    assert len(_records(ledger)) == 1
    loaded = _call("load_data", data_path=csv_path)["structuredContent"]
    quiet = [
        _call("describe_function", name="did"),
        _call("search_functions", query="difference in differences"),
        _call("describe_data", data_id=loaded["data_id"]),
        _call("bibtex", keys=["callaway2021difference"]),
        _call("plot_from_result", result_id=fit["result_id"]),
        _call("audit_result", result_id=fit["result_id"]),
        _call("call_function", data_path=csv_path, function="describe", arguments={}),
    ]
    assert [r["isError"] for r in quiet] == [False] * len(quiet)
    assert len(_records(ledger)) == 1


def test_call_function_estimators_are_recorded(csv_path, ledger):
    direct = _call("regress", data_path=csv_path, formula="lemp ~ treat + z")
    via = _call(
        "call_function",
        data_path=csv_path,
        function="regress",
        arguments={"formula": "lemp ~ treat + z"},
    )
    logit = _call(
        "call_function",
        data_path=csv_path,
        function="logit",
        arguments={"formula": "treat ~ z"},
    )["structuredContent"]
    assert not direct["isError"] and not via["isError"]
    first, second, third = _records(ledger)
    assert first["spec_key"] == second["spec_key"]
    assert second["ext"]["statspai"]["function"] == "regress"
    # an estimator outside the hand-maintained set: its arguments as given,
    # under a name that says so
    assert third["spec"]["estimator"] == "x-logit"
    assert third["spec_key"] == spec_key(third["spec"]) != first["spec_key"]
    assert third["call"]["entrypoint"] == "sp.logit"
    assert third["result"]["estimate"] == logit["estimate"]
    fitted = sp.logit("treat ~ z", data=pd.read_csv(csv_path))
    assert third["result"]["estimate"] == pytest.approx(
        float(fitted.params["z"]), rel=1e-8
    )
    assert third["result"]["inference"]["distribution"] == "z"


# ------------------------------------------------------------------ spec key


def test_same_specification_through_two_tools_has_one_key(csv_path, ledger):
    _call("regress", data_path=csv_path, formula="lemp ~ treat + z + lpop")
    _call("feols", data_path=csv_path, fml="lemp ~ treat + lpop + z")
    _call("regress", data_path=csv_path, formula="lemp ~ treat + z")
    _call(
        "regress", data_path=csv_path, formula="lemp ~ treat + z + lpop", robust="hc1"
    )
    _call("feols", data_path=csv_path, fml="lemp ~ treat + z + lpop", vcov="hetero")
    a, b, fewer, robust_a, robust_b = _records(ledger)
    assert a["spec_key"] == b["spec_key"]  # same formula, control order aside
    assert a["spec"] == b["spec"]
    assert fewer["spec_key"] != a["spec_key"]  # a different control set
    assert robust_a["spec_key"] == robust_b["spec_key"] != a["spec_key"]
    # equal keys make the numbers comparable: OLS is OLS in both tools
    assert a["result"]["estimate"] == pytest.approx(b["result"]["estimate"], rel=1e-9)
    assert a["result"]["std_error"] == pytest.approx(b["result"]["std_error"], rel=1e-9)


def test_staggered_did_tools_share_a_key(csv_path, ledger):
    _call(
        "callaway_santanna",
        data_path=csv_path,
        y="lemp",
        g="first_treat",
        t="year",
        i="countyreal",
    )
    _call(
        "did",
        data_path=csv_path,
        y="lemp",
        treat="first_treat",
        time="year",
        id="countyreal",
        method="cs",
    )
    _call(
        "did",
        data_path=csv_path,
        y="lemp",
        treat="first_treat",
        time="year",
        id="countyreal",
    )
    _call(
        "sun_abraham",
        data_path=csv_path,
        y="lemp",
        g="first_treat",
        t="year",
        i="countyreal",
    )
    cs, did_cs, did_auto, sa = _records(ledger)
    assert cs["spec_key"] == did_cs["spec_key"] == did_auto["spec_key"]
    assert cs["result"]["estimate"] == did_cs["result"]["estimate"]
    assert sa["spec"]["estimator"] == "did_sa" and sa["spec_key"] != cs["spec_key"]


def test_spec_label_and_key_follow_the_grammar():
    spec, why = spec_from_arguments(
        "feols", {"fml": "lemp ~ treat | county + year", "cluster": "county"}
    )
    assert why is None
    label = (
        "est=ols | y=lemp:level | d=treat:level | x=none | fe=county+year | "
        "iv=none | vce=cluster/county | w=none | s=full | o=none"
    )
    assert spec_label(spec) == label
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()
    assert spec_key(spec) == "sk1:" + digest[:16]


@pytest.mark.parametrize(
    "tool, left, right",
    [
        # an explicit default is the default
        (
            "regress",
            {"formula": "y ~ d + x"},
            {"formula": "y~d+x", "robust": "nonrobust"},
        ),
        (
            "regress",
            {"formula": "y ~ d + x", "cluster": "g"},
            {"formula": "y ~ d + x", "vce": "cluster g"},
        ),
        (
            "feols",
            {"fml": "y ~ d | a + b", "vcov": {"CRV1": "g"}},
            {"fml": "y ~ d | b + a", "cluster": "g"},
        ),
        ("feols", {"fml": "log(y) ~ d + a:b"}, {"fml": "np.log(y) ~ d + b:a"}),
        (
            "rdrobust",
            {"y": "y", "x": "r"},
            {"y": "y", "x": "r", "c": 0.0, "kernel": "triangular"},
        ),
        (
            "iv",
            {"formula": "y ~ x + (d ~ z1 + z2)"},
            {"formula": "y ~ (d ~ z2 + z1) + x", "method": "2sls"},
        ),
    ],
)
def test_equivalent_arguments_give_one_key(tool, left, right):
    a, _ = spec_from_arguments(tool, left)
    b, _ = spec_from_arguments(tool, right)
    assert a is not None and a == b and spec_key(a) == spec_key(b)


@pytest.mark.parametrize(
    "tool, left, right",
    [
        ("regress", {"formula": "y ~ d + x"}, {"formula": "y ~ d"}),
        (
            "regress",
            {"formula": "y ~ d + x"},
            {"formula": "y ~ d + x", "robust": "hc3"},
        ),
        ("regress", {"formula": "y ~ d + x"}, {"formula": "y ~ d + x", "weights": "w"}),
        ("regress", {"formula": "y ~ d + x"}, {"formula": "log(y) ~ d + x"}),
        ("feols", {"fml": "y ~ d | a"}, {"fml": "y ~ d | a + b"}),
        ("rdrobust", {"y": "y", "x": "r"}, {"y": "y", "x": "r", "c": 1.5}),
        ("rdrobust", {"y": "y", "x": "r"}, {"y": "y", "x": "r", "h": 0.25}),
        (
            "iv",
            {"formula": "y ~ (d ~ z)"},
            {"formula": "y ~ (d ~ z)", "method": "liml"},
        ),
        (
            "did",
            {"y": "y", "treat": "g", "time": "t", "id": "i", "method": "cs"},
            {"y": "y", "treat": "g", "time": "t", "id": "i", "method": "sa"},
        ),
    ],
)
def test_different_specifications_give_different_keys(tool, left, right):
    a, _ = spec_from_arguments(tool, left)
    b, _ = spec_from_arguments(tool, right)
    assert a is not None and b is not None and spec_key(a) != spec_key(b)


def test_arguments_that_cannot_be_restated_leave_a_record_without_spec(
    csv_path, ledger
):
    assert spec_from_arguments("feols", {"fml": "y ~ sw(a, b)"}) == (
        None,
        "the formula asks for several estimations",
    )
    spec, why = spec_from_arguments("dml", {"y": "y"})
    assert why is None and spec["estimator"] == "x-dml" and spec["outcome"] == "y"
    reply = _call("regress", data_path=csv_path, formula="lemp ~ treat + I(z + lpop)")
    assert reply["isError"] is False
    (rec,) = _records(ledger)
    assert "spec" not in rec and "spec_key" not in rec
    assert "spec_note" in rec["ext"]["statspai"]
    # no spec, so no term to call the headline: the terms are all listed
    assert rec["result"]["status"] == "ok" and rec["result"]["estimate"] is None
    direct = sp.regress("lemp ~ treat + I(z + lpop)", data=pd.read_csv(csv_path))
    listed = {row["term"]: row["estimate"] for row in rec["result"]["coefficients"]}
    assert listed["treat"] == pytest.approx(float(direct.params["treat"]), rel=1e-10)
    assert len(listed) == len(direct.params)


# ------------------------------------------------------------------ privacy


def test_no_directory_and_no_data_value_reaches_the_file(csv_path, ledger, tmp_path):
    folder = str(Path(csv_path).parent)
    rows = [
        {"y": 1.0, "x": 2.0, "tag": SENTINEL_TEXT},
        {"y": 2.5, "x": SENTINEL_NUMBER, "tag": "a"},
        {"y": 3.5, "x": 4.0, "tag": "b"},
        {"y": 0.5, "x": 3.0, "tag": "c"},
    ]
    loaded = _call("load_data", data_path=csv_path)["structuredContent"]
    kept = _call(
        "transform_data",
        data_id=loaded["data_id"],
        operations=[{"op": "filter", "expr": f"note != '{SENTINEL_TEXT}'"}],
    )["structuredContent"]
    assert "error" not in kept, kept
    replies = [
        _call("regress", data_path=csv_path, formula="lemp ~ treat + lpop"),
        _call("regress", data_path=csv_path, formula="lemp ~ treat + note"),
        _call("regress", data_path=csv_path, formula="lemp ~ nope"),
        _call("regress", data_path=str(Path(folder) / "absent.csv"), formula="y ~ x"),
        _call("regress", data_records=rows, formula="y ~ x"),
        _call(
            "regress",
            data_id=kept["data_id"],
            formula="lemp ~ treat",
            data_sample_n=500,
        ),
        _call("rdrobust", data_path=csv_path, y="lemp", x="z"),
    ]
    assert len(replies) == 7
    records = _records(ledger)
    assert len(records) == 7
    text = Path(ledger).read_text(encoding="utf-8")
    strings = list(_strings(records))  # decoded, so escaping cannot hide a path
    for secret in (
        folder,
        str(tmp_path),
        os.path.expanduser("~"),
        SENTINEL_TEXT,
        str(SENTINEL_NUMBER),
        "918273",
    ):
        if len(secret) < 2:  # a home directory of "/" is not a secret
            continue
        assert secret not in text
        assert not [value for value in strings if secret in value]
    # the reply itself does carry the path: the ledger is what is scrubbed
    # (decoded strings: json.dumps doubles the backslashes of a Windows path)
    assert any(folder in value for value in _strings(replies[0]["structuredContent"]))
    assert {r["data"].get("name") for r in records} == {
        "county_panel.csv",
        "absent.csv",
        None,
    }
    inline, handle = records[4], records[5]
    assert inline["data"]["source_type"] == "inline"
    assert inline["data"]["hash_basis"] == "engine_defined"
    assert handle["data"]["source_type"] == "handle"
    assert [step["op"] for step in handle["data"]["lineage"]] == [
        "load_data",
        "transform_data",
        "sample",
    ]
    assert handle["data"]["n_rows"] == 500


# ------------------------------------------------------------------ actor


def test_actor_comes_from_the_client_and_the_model_variable(
    csv_path, ledger, monkeypatch
):
    handle_request(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "ledger-test-client", "version": "3.1"},
                },
            }
        )
    )
    _call("regress", data_path=csv_path, formula="lemp ~ treat")
    monkeypatch.setenv(_ledger.ENV_MODEL, "some-model-id")
    _call("regress", data_path=csv_path, formula="lemp ~ treat")
    first, second = _records(ledger)
    assert first["actor"]["type"] == "agent"
    assert first["actor"]["id"] == "ledger-test-client/3.1"
    assert "model" not in first["actor"]  # never guessed
    assert second["actor"]["model"] == "some-model-id"
    assert first["actor"]["session"] == second["actor"]["session"]
    assert first["record_id"] != second["record_id"]


# ------------------------------------------------------------------ appending


def test_appending_never_changes_earlier_bytes(csv_path, ledger):
    _call("regress", data_path=csv_path, formula="lemp ~ treat")
    before = Path(ledger).read_bytes()
    _call("regress", data_path=csv_path, formula="lemp ~ nope")
    _call("feols", data_path=csv_path, fml="lemp ~ treat | year")
    after = Path(ledger).read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == before.count(b"\n") + 2
    assert not Path(str(ledger) + ".lock").exists()


_WRITER = """
import sys
from statspai.agent import _ledger

path, tag, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
for i in range(count):
    _ledger.append(
        path,
        {
            "schema_version": _ledger.SCHEMA_VERSION,
            "record_type": "estimate",
            "record_id": f"{tag}-{i:08d}",
            "ext": {"statspai": {"pad": tag * 6000}},
        },
    )
"""


def _deny_lock(monkeypatch, times):
    """``os.open`` refuses the first ``times`` attempts on a lock file."""
    real, left = os.open, [times]

    def fake(path, *args, **kwargs):
        if str(path).endswith(".lock") and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Permission denied", path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(_ledger.os, "open", fake)


def test_windows_lock_being_deleted_is_waited_for(tmp_path, monkeypatch):
    path = tmp_path / "l.jsonl"
    monkeypatch.setattr(_ledger, "_WINDOWS", True)
    _deny_lock(monkeypatch, 3)
    assert _ledger.append(str(path), {"record_type": "estimate"})["seq"] == 1
    assert path.read_bytes().count(b"\n") == 1


@pytest.mark.parametrize("windows", [True, False])
def test_a_lock_that_stays_denied_is_reported(tmp_path, monkeypatch, windows):
    monkeypatch.setattr(_ledger, "_WINDOWS", windows)
    monkeypatch.setattr(_ledger._Lock, "denied_grace", 0.05)
    _deny_lock(monkeypatch, 10**9)
    with pytest.raises(PermissionError):
        _ledger.append(str(tmp_path / "l.jsonl"), {"record_type": "estimate"})


def test_processes_appending_together_leave_only_whole_lines(tmp_path):
    path = tmp_path / "shared.jsonl"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(sp.__file__).resolve().parents[1]), env.get("PYTHONPATH", "")]
    )
    writers, per_writer = ("a", "b", "c"), 25
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(path), tag, str(per_writer)],
            env=env,
            stderr=subprocess.PIPE,
        )
        for tag in writers
    ]
    for proc in procs:
        _, err = proc.communicate(timeout=300)
        assert proc.returncode == 0, err.decode("utf-8", "replace")
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    lines = raw.split(b"\n")[:-1]
    assert len(lines) == len(writers) * per_writer
    recs = [json.loads(line) for line in lines]  # every line is whole JSON
    assert [r["seq"] for r in recs] == list(range(1, len(lines) + 1))
    assert len({r["record_id"] for r in recs}) == len(lines)
    for tag in writers:
        own = [r["record_id"] for r in recs if r["record_id"].startswith(tag)]
        assert own == sorted(own) and len(own) == per_writer
        assert all(
            r["ext"]["statspai"]["pad"] == tag * 6000
            for r in recs
            if r["record_id"].startswith(tag)
        )
    assert not Path(str(path) + ".lock").exists()


def test_a_torn_last_line_is_not_extended(tmp_path):
    path = tmp_path / "torn.jsonl"
    path.write_bytes(b'{"seq":1}\n{"seq":2,"half')
    with pytest.raises(_ledger.LedgerError, match="torn"):
        _ledger.append(str(path), {"record_type": "estimate"})
    assert path.read_bytes() == b'{"seq":1}\n{"seq":2,"half'


# ------------------------------------------------------------------ failure


def test_a_failed_write_leaves_the_result_alone_and_says_so(
    csv_path, tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv(_ledger.ENV_PATH, raising=False)
    plain = _call("regress", data_path=csv_path, formula="lemp ~ treat")
    plain_error = _call(
        "regress", data_path=str(tmp_path / "gone.csv"), formula="y ~ x"
    )

    target = tmp_path / "no_such_directory" / "history.jsonl"
    monkeypatch.setenv(_ledger.ENV_PATH, str(target))
    with pytest.warns(WorkflowDegradedWarning, match="specification ledger"):
        noted = _call("regress", data_path=csv_path, formula="lemp ~ treat")
    with pytest.warns(WorkflowDegradedWarning, match="specification ledger"):
        noted_error = _call(
            "regress", data_path=str(tmp_path / "gone.csv"), formula="y ~ x"
        )
    assert not target.exists() and not target.parent.exists()

    # the fit's reply: same numbers, same everything, plus one visible entry
    assert noted["isError"] is False
    got, want = noted["structuredContent"], plain["structuredContent"]
    (entry,) = got["degradations"]
    assert entry["section"] == "specification ledger"
    assert entry["error_type"] == "FileNotFoundError"
    assert "not recorded in history.jsonl" in entry["detail"]
    assert "STATSPAI_LEDGER" in entry["detail"]
    assert want["degradations"] == []
    for key in ("estimate", "se", "ci", "pvalue", "n_obs", "coefficients", "report"):
        assert got.get(key) == want.get(key)
    got_rest = _mask_run({k: v for k, v in got.items() if k != "degradations"})
    want_rest = _mask_run({k: v for k, v in want.items() if k != "degradations"})
    assert got_rest == want_rest

    # the failed call's reply: the same error, plus the same entry
    got_err, want_err = (
        noted_error["structuredContent"],
        plain_error["structuredContent"],
    )
    assert noted_error["isError"] is True
    assert got_err["degradations"][0]["section"] == "specification ledger"
    assert {k: v for k, v in got_err.items() if k != "degradations"} == want_err

    assert "specification ledger: record not written" in capsys.readouterr().err
