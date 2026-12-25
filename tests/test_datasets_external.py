"""``sp.load_dataset("<provider>:<name>")``: data other packages maintain.

The routing, the pin and the error paths run offline everywhere. The
provider tests need the optional ``wooldridge`` / ``causaldata`` packages
(skipped when absent); the Rdatasets test needs network and runs only with
``STATSPAI_FETCH_DATASETS`` set, as for the other fetched datasets.
"""

import os
import urllib.error

import pandas as pd
import pytest

import statspai as sp
from statspai.datasets import _external
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from tests._remote_data import host_unreachable, load_or_skip

# ---------------------------------------------------------------------------
# offline
# ---------------------------------------------------------------------------


def test_frame_hash_tracks_values_and_column_names():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3, 4]})
    h = _external.frame_sha256(df)
    assert len(h) == 64
    assert _external.frame_sha256(df.copy()) == h
    assert _external.frame_sha256(df.rename(columns={"b": "c"})) != h
    changed = df.copy()
    changed.loc[1, "a"] = 2.5
    assert _external.frame_sha256(changed) != h


def test_sha256_pin_on_a_bundled_dataset():
    df = sp.load_dataset("card_1995")
    full = _external.frame_sha256(df)
    pinned = sp.load_dataset("card_1995", sha256=full[:16])
    assert pinned.attrs["sha256"] == full
    with pytest.raises(DataInsufficient) as err:
        sp.load_dataset("card_1995", sha256="0" * 12)
    assert err.value.diagnostics["actual"] == full


@pytest.mark.parametrize("bad", ["abc", "z" * 12, ""])
def test_sha256_pin_must_be_twelve_or_more_hex_characters(bad):
    with pytest.raises(ValueError):
        sp.load_dataset("card_1995", sha256=bad)


@pytest.mark.parametrize(
    "name",
    ["woolridge:wage1", "stata:auto", "wooldridge:", "rdatasets:AER", "rdatasets:/x"],
)
def test_malformed_or_unknown_provider_names_refuse(name):
    with pytest.raises(MethodIncompatibility):
        sp.load_dataset(name)


def test_unknown_provider_suggests_the_close_one():
    with pytest.raises(MethodIncompatibility) as err:
        sp.load_dataset("woolridge:wage1")
    assert "wooldridge" in err.value.recovery_hint


def test_provider_names_take_no_loader_arguments():
    with pytest.raises(TypeError):
        sp.load_dataset("wooldridge:wage1", simulated=False)


def test_provenance_is_stamped_from_the_loader(monkeypatch):
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    monkeypatch.setitem(
        _external._LOADERS,
        "wooldridge",
        (lambda name: (frame, "https://example.org/" + name), "statsmodels"),
    )
    df = sp.load_dataset("wooldridge:toy")
    assert df.attrs["dataset"] == "wooldridge:toy"
    assert df.attrs["simulated"] is False
    assert df.attrs["origin"] == "https://example.org/toy"
    assert df.attrs["shape"] == (3, 1)
    assert df.attrs["sha256"] == _external.frame_sha256(frame)
    assert df.attrs["licence_note"] == _external.LICENCE_NOTE
    # the provider's frame is not modified
    assert frame.attrs == {}


def test_a_file_name_in_the_licence_field_is_not_reported_as_a_licence(monkeypatch):
    class Meta(dict):
        def get_all(self, key):
            return []

    monkeypatch.setattr(_external._md, "metadata", lambda dist: Meta(License="LICENSE"))
    assert _external._declared_licence("x").startswith("not stated")
    monkeypatch.setattr(_external._md, "metadata", lambda dist: Meta(License="MIT"))
    assert _external._declared_licence("x") == "MIT"


def test_rdatasets_is_not_listed_offline():
    with pytest.raises(MethodIncompatibility):
        sp.datasets.list_external("rdatasets")


# ---------------------------------------------------------------------------
# provider packages (optional)
# ---------------------------------------------------------------------------


def test_wooldridge_wage1():
    pytest.importorskip("wooldridge")
    df = sp.load_dataset("wooldridge:wage1")
    # WAGE1 in Introductory Econometrics: 526 workers, 24 variables
    assert df.shape == (526, 24)
    assert {"wage", "educ", "exper", "tenure"} <= set(df.columns)
    assert df.attrs["provider"] == "wooldridge"
    assert df.attrs["bib_key"] == "wooldridge2020introductory"
    assert "wage1" in sp.datasets.list_external("wooldridge")
    with pytest.raises(MethodIncompatibility) as err:
        sp.load_dataset("wooldridge:wage")
    assert err.value.diagnostics["did_you_mean"]


def test_causaldata_castle():
    pytest.importorskip("causaldata")
    df = sp.load_dataset("causaldata:castle")
    assert df.shape[0] == 550  # 50 states x 11 years, 2000-2010
    assert df.attrs["provider"] == "causaldata"
    assert df.attrs["bib_key"] is None
    assert "castle" in sp.datasets.list_external("causaldata")


@pytest.mark.skipif(
    not os.environ.get("STATSPAI_FETCH_DATASETS"),
    reason="Rdatasets needs network; set STATSPAI_FETCH_DATASETS=1 to run",
)
def test_rdatasets_cps1985_is_fetched_and_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("STATSPAI_DATA_DIR", str(tmp_path))
    df = load_or_skip(lambda: sp.load_dataset("rdatasets:AER/CPS1985"))
    assert df.shape == (534, 11)  # "534 observations on 11 variables" (AER docs)
    assert (tmp_path / "rdatasets").is_dir()
    again = sp.load_dataset("rdatasets:AER/CPS1985", sha256=df.attrs["sha256"][:12])
    pd.testing.assert_frame_equal(df, again)
    with pytest.raises(MethodIncompatibility):
        load_or_skip(lambda: sp.load_dataset("rdatasets:AER/NoSuchItem"))


def test_a_busy_rdatasets_server_is_reported_as_a_failed_download(
    tmp_path, monkeypatch
):
    import statsmodels.datasets as smd

    def busy(*args, **kwargs):
        raise urllib.error.HTTPError("http://x", 503, "max_conn reached", {}, None)

    monkeypatch.setenv("STATSPAI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(smd, "get_rdataset", busy)
    with pytest.raises(DataInsufficient) as err:
        sp.load_dataset("rdatasets:AER/CPS1985")
    assert host_unreachable(err.value)
    assert "503" in err.value.diagnostics["error"]


def test_numbers_printed_in_the_textbook_data_guide():
    # docs/guides/textbook_data.md; the pin is for wooldridge 0.5.0
    pytest.importorskip("wooldridge")
    assert sp.datasets.list_external("wooldridge")[:3] == [
        "401k",
        "401ksubs",
        "admnrev",
    ]
    if _external._version("wooldridge") == "0.5.0":
        wage1 = sp.load_dataset("wooldridge:wage1", sha256="b6d9962f945f")
        assert wage1.shape == (526, 24)


def test_every_provider_bib_key_is_in_the_master_bibliography():
    from pathlib import Path

    bib = (Path(__file__).resolve().parents[1] / "paper.bib").read_text(
        encoding="utf-8"
    )
    for key in _external.BIB_KEYS.values():
        assert "{" + key + "," in bib


# ---------------------------------------------------------------------------
# through the MCP server: load_data(dataset="provider:name")
# ---------------------------------------------------------------------------


def _mcp_load(arguments):
    import json

    from statspai.agent.mcp_server import handle_request

    raw = handle_request(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "load_data", "arguments": arguments},
            }
        )
    )
    return json.loads(raw)["result"]["structuredContent"]


def test_mcp_load_data_carries_the_provider_provenance(monkeypatch):
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 0.0]})
    monkeypatch.setitem(
        _external._LOADERS,
        "wooldridge",
        (lambda name: (frame, "https://example.org/" + name), "statsmodels"),
    )
    out = _mcp_load({"dataset": "wooldridge:toy", "detail": "minimal"})
    prov = out["data_provenance"]
    assert prov["source_type"] == "external_dataset"
    assert prov["provider"] == "wooldridge"
    assert prov["origin"] == "https://example.org/toy"
    assert prov["sha256"] == _external.frame_sha256(frame)
    assert prov["bib_key"] == "wooldridge2020introductory"
    assert out["simulated"] is False


def test_mcp_load_data_reports_a_missing_provider_package(monkeypatch):
    from statspai.exceptions import MissingDependencyError

    def absent(name):
        raise MissingDependencyError.for_package("causaldata")

    monkeypatch.setitem(_external._LOADERS, "causaldata", (absent, "causaldata"))
    out = _mcp_load({"dataset": "causaldata:castle"})
    assert out["error_kind"] == "missing_dependency"
    assert out["install"] == "pip install causaldata"


def test_mcp_load_data_reports_an_unknown_provider():
    out = _mcp_load({"dataset": "woolridge:wage1"})
    assert out["error_kind"] == "unknown_dataset"


def test_mcp_load_data_of_a_bundled_dataset_is_unchanged():
    out = _mcp_load({"dataset": "card_1995", "detail": "minimal"})
    assert out["data_provenance"]["source_type"] == "builtin_dataset"
    assert "provider" not in out["data_provenance"]
