"""``tests/_remote_data.load_or_skip``: skip on a failed download, fail on the rest."""

from __future__ import annotations

import pytest

from statspai.exceptions import DataInsufficient

from ._remote_data import load_or_skip


def _raise(reason):
    def load():
        raise DataInsufficient(
            "x",
            diagnostics={
                "reason": reason,
                "dataset_file": "f.dta",
                "url": "http://h/f.dta",
                "error": "URLError: timed out",
            },
        )

    return load


def test_a_failed_download_skips_and_names_file_url_and_error():
    with pytest.raises(pytest.skip.Exception) as info:
        load_or_skip(_raise("download_failed"))
    for needle in ("f.dta", "http://h/f.dta", "timed out"):
        assert needle in str(info.value)


@pytest.mark.parametrize("reason", ["checksum_mismatch", "not_cached"])
def test_every_other_reason_still_fails(reason):
    with pytest.raises(DataInsufficient):
        load_or_skip(_raise(reason))


def test_a_successful_load_returns_its_value():
    assert load_or_skip(lambda: 42) == 42
