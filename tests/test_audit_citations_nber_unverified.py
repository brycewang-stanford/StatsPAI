"""An NBER page without citation metadata is "not verified", not "missing".

From the GitHub runner nber.org served pages without any citation meta
(0/10 resolved on 2026-12-10 while the same pages load elsewhere), and the
audit failed as if ten working papers did not exist. No network here: the
fetcher is replaced.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import audit_citations as ac  # noqa: E402

_REAL_PAGE = b"""<html><head>
<meta name="citation_title" content="A Working Paper">
<meta name="citation_author" content="Doe, Jane">
<meta name="citation_publication_date" content="2018/09/01">
</head></html>"""

_BOT_CHECK = b"<html><head><title>Just a moment...</title></head></html>"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "CACHE_DIR", tmp_path)
    return tmp_path


def test_page_without_meta_is_transient_and_not_cached(monkeypatch, cache_dir):
    pages = {"1": _REAL_PAGE, "2": _BOT_CHECK}

    def fake_get(url, **kwargs):
        wp = url.rsplit("w", 1)[1]
        ac._cache_put(url, pages[wp])  # what _http_get does on success
        return pages[wp]

    monkeypatch.setattr(ac, "_http_get", fake_get)
    transient: set = set()
    got = ac.verify_nber(["1", "2"], transient=transient)

    assert set(got) == {"1"}
    assert got["1"].authors == ["Doe, Jane"] and got["1"].year == 2018
    assert transient == {"2"}
    # the real page stays cached, the bot check does not
    assert ac._cache_get("https://www.nber.org/papers/w1") == _REAL_PAGE
    assert ac._cache_get("https://www.nber.org/papers/w2") is None


def test_report_lists_unverified_apart_from_unresolved():
    def verdict(kind, id_, status):
        c = ac.Citation(
            kind=kind,
            id=id_,
            file="src/x.py",
            line=1,
            claim_block="",
            same_line="",
            claimed_year=None,
        )
        return ac.Verdict(citation=c, truth=None, status=status)

    verdicts = [
        verdict("nber", "2", "unresolved"),
        verdict("doi", "10.1/x", "unresolved"),
    ]
    report = ac.build_report(verdicts, {("nber", "2")})

    head = report.splitlines()[2]
    assert "NOT VERIFIED: **1**" in head and "nber" in head
    unverified = report.split("## 🚫 NOT VERIFIED")[1].split("## ")[0]
    unresolved = report.split("## ❓ UNRESOLVED")[1].split("## ")[0]
    assert "`2`" in unverified and "`10.1/x`" not in unverified
    assert "`10.1/x`" in unresolved and "`2`" not in unresolved
    # without transient ids the report is as before
    plain = ac.build_report(verdicts)
    assert "NOT VERIFIED" not in plain
