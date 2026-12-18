"""Load a dataset that is fetched on demand, or skip when its host is down.

The nightly run sets ``STATSPAI_FETCH_DATASETS=1`` and downloads the
gallery data from the original hosts. When a host cannot be reached
(pped.org timed out from the GitHub runners on 2026-12-16 and 12-17,
while it answered from elsewhere), the test cannot say anything about
StatsPAI, so it skips and names the file, the URL and the error.

Only a failed download skips. A file whose bytes do not match the pinned
SHA-256 still fails: that is a changed upstream file, and someone has to
look at it.
"""

from __future__ import annotations

from typing import Callable, TypeVar

import pytest

from statspai.exceptions import DataInsufficient

T = TypeVar("T")


def host_unreachable(exc: DataInsufficient) -> bool:
    """The loader raised because the download failed, not for another reason."""
    return exc.diagnostics.get("reason") == "download_failed"


def skip_reason(exc: DataInsufficient) -> str:
    d = exc.diagnostics
    return (
        f"could not download {d.get('dataset_file')} from {d.get('url')} "
        f"({d.get('error')}); the host is down or blocks this machine, "
        "so this test says nothing about StatsPAI"
    )


def load_or_skip(load: Callable[[], T]) -> T:
    """``load()``, or ``pytest.skip`` when it failed to download its file."""
    try:
        return load()
    except DataInsufficient as exc:
        if host_unreachable(exc):
            pytest.skip(skip_reason(exc))
        raise
