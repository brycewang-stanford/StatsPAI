"""Run the task pages in docs/tasks/ exactly as a reader would.

These pages are the entry points search engines and AI assistants are most
likely to quote, so a stale number or a renamed argument there does the most
damage. Each page's ```python blocks run in order in one namespace, inside a
temporary directory; every non-``...`` line of each ```text block must then
appear, in order, in the printed output. Blocks fenced as ```py are shown
but not run (shell-dependent or agent-side snippets).

The Chinese pages in docs/zh/tasks/ carry the same code and output blocks
byte for byte, so they run through the same checks.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings
from pathlib import Path

import pytest

import statspai as sp

DOCS = Path(__file__).resolve().parents[1] / "docs"
TASKS = DOCS / "tasks"
ZH_TASKS = DOCS / "zh" / "tasks"
EN_PAGES = sorted(TASKS.glob("*.md"))
ZH_PAGES = sorted(ZH_TASKS.glob("*.md"))
PAGES = EN_PAGES + ZH_PAGES


def _page_id(page: Path) -> str:
    return f"zh-{page.stem}" if page.parent == ZH_TASKS else page.stem


def _blocks(text: str, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)\n```", text, flags=re.DOTALL)


def _norm(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def test_task_pages_exist():
    assert len(EN_PAGES) >= 8, [p.name for p in EN_PAGES]


def test_every_task_page_has_a_chinese_twin_with_the_same_code():
    assert [p.name for p in ZH_PAGES] == [p.name for p in EN_PAGES]
    for en, zh in zip(EN_PAGES, ZH_PAGES):
        en_text = en.read_text(encoding="utf-8")
        zh_text = zh.read_text(encoding="utf-8")
        assert re.findall(r"```.*?```", zh_text, flags=re.DOTALL) == re.findall(
            r"```.*?```", en_text, flags=re.DOTALL
        ), zh.name
        assert f"](../../tasks/{en.name})" in zh_text, zh.name


@pytest.mark.parametrize("page", PAGES, ids=_page_id)
def test_task_page_runs_and_prints_what_it_shows(page, tmp_path, monkeypatch):
    text = page.read_text(encoding="utf-8")
    code = _blocks(text, "python")
    if not code:
        pytest.skip("no runnable blocks")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    buf = io.StringIO()
    ns: dict = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(buf):
        warnings.simplefilter("ignore")
        for block in code:
            exec(compile(block, str(page), "exec"), ns)  # noqa: S102 - our own docs
    import matplotlib.pyplot as plt

    plt.close("all")
    out = [_norm(line) for line in buf.getvalue().splitlines() if line.strip()]
    for block in _blocks(text, "text"):
        pos = 0
        for want in (_norm(x) for x in block.splitlines()):
            if not want or want == "...":
                continue
            hits = [i for i in range(pos, len(out)) if want in out[i]]
            assert hits, f"{page.name}: {want!r} not printed (after line {pos})"
            pos = hits[0] + 1


@pytest.mark.parametrize("page", PAGES, ids=_page_id)
def test_task_page_names_and_links_resolve(page):
    text = page.read_text(encoding="utf-8")
    missing = []
    for dotted in sorted(set(re.findall(r"`sp\.([A-Za-z_][\w.]*)", text))):
        obj = sp
        for part in dotted.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                missing.append(dotted)
                break
    assert not missing, missing
    for target in re.findall(r"\]\(([^)#:]+\.md)(?:#[^)]*)?\)", text):
        assert (page.parent / target).resolve().exists(), target
