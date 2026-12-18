"""The docs-site hooks: per-page descriptions and the published llms.txt."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "seo", ROOT / "scripts" / "mkdocs_seo_hooks.py"
)
seo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seo)


def test_description_is_the_first_prose_paragraph_in_plain_text():
    md = (
        "# Title\n\n> a note\n\n```python\nx = 1\n```\n\n"
        "**StatsPAI** runs [DiD](x.md) with `sp.did` and *robust* errors.\n"
        "Second line.\n\nNext paragraph."
    )
    assert (
        seo.describe(md)
        == "StatsPAI runs DiD with sp.did and robust errors. Second line."
    )


def test_description_is_cut_at_a_word_and_short_text_is_ignored():
    long = "# T\n\n" + "word " * 60
    out = seo.describe(long)
    assert len(out) <= seo.MAX_LEN and out.endswith("…") and "  " not in out
    assert seo.describe("# T\n\nToo short.") == ""


def test_llms_links_become_absolute():
    text = (
        "- [A](AGENTS.md): x\n- [B](docs/guides/agent_api.md#mcp)\n"
        "- [C](docs/index.md)\n- [D](https://example.org/)\n"
    )
    out = seo.absolutize_llms(text, "https://h.io/S/")
    assert (
        "[A](https://github.com/brycewang-stanford/StatsPAI/blob/main/AGENTS.md)" in out
    )
    assert "[B](https://h.io/S/guides/agent_api/#mcp)" in out
    assert "[C](https://h.io/S/)" in out
    assert "[D](https://example.org/)" in out


def test_every_relative_link_in_llms_txt_resolves_in_the_repo():
    import re

    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s#]+)", text):
        if "://" not in target:
            assert (ROOT / target).exists(), target


def test_site_version_is_the_package_version():
    # read without tomllib, which Python 3.10 lacks
    import types

    import statspai as sp

    config = types.SimpleNamespace(extra={})
    seo.on_config(config)
    assert config.extra["statspai_version"] == sp.__version__


SITE = "https://example.org/StatsPAI/"
PAGE = '<html lang="en" class="no-js"><head><title>t</title></head><body></body></html>'


def test_chinese_twin_is_tagged_zh_and_both_twins_point_at_each_other():
    zh = seo.localize(PAGE, "zh/tasks/iv-2sls.md", SITE, twin_exists=True)
    en = seo.localize(PAGE, "tasks/iv-2sls.md", SITE, twin_exists=True)
    assert zh.startswith('<html lang="zh-CN"')
    assert en.startswith('<html lang="en"')
    for html in (zh, en):
        assert f'hreflang="en" href="{SITE}tasks/iv-2sls/"' in html
        assert f'hreflang="zh-CN" href="{SITE}zh/tasks/iv-2sls/"' in html
        assert f'hreflang="x-default" href="{SITE}tasks/iv-2sls/"' in html
        assert html.count("hreflang=") == 3


def test_index_pages_map_to_directory_urls_and_pages_without_twin_are_untouched():
    zh = seo.localize(PAGE, "zh/tasks/index.md", SITE, twin_exists=True)
    assert f'hreflang="zh-CN" href="{SITE}zh/tasks/"' in zh
    assert seo.localize(PAGE, "guides/synth.md", SITE, twin_exists=False) == PAGE
    lone_zh = seo.localize(PAGE, "zh/notes.md", SITE, twin_exists=False)
    assert lone_zh.startswith('<html lang="zh-CN"') and "hreflang" not in lone_zh


def test_every_chinese_task_page_has_an_english_twin():
    zh_pages = sorted((ROOT / "docs" / "zh" / "tasks").glob("*.md"))
    assert zh_pages
    for p in zh_pages:
        assert (ROOT / "docs" / "tasks" / p.name).exists(), p.name
