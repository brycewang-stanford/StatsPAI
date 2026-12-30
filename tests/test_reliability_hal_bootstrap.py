"""The study of the two ``sp.hal_tmle`` intervals: what it supports.

``tests/reliability/hal_bootstrap.py`` counts how often the 95% interval of
each ``se_method`` holds the effect with 300 rows. This file holds the
statements of the docstring and of ``tests/reliability/README.md`` to the
stored numbers and their Monte Carlo error. The bootstrap itself is compared
with R in ``reference_parity/test_opt27_tmle_R_parity.py``.
"""

import json
import re
from pathlib import Path

import pytest

import statspai as sp

RESULTS = Path(__file__).parent / "reliability" / "hal_bootstrap_results.json"


@pytest.fixture(scope="module")
def cells():
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert (stored["n"], stored["n_boot"], stored["level"]) == (300, 60, 0.95)
    return {c["shape"]: c for c in stored["cells"]}


def test_design(cells):
    assert set(cells) == {"linear", "curved"}
    assert all(c["B"] == 300 for c in cells.values())


@pytest.mark.parametrize("design", ["linear", "curved"])
def test_the_influence_interval_covers_too_little_the_bootstrap_does_not(cells, design):
    influence = cells[design]["influence"]
    assert influence["coverage"] < 0.95 - 2 * influence["mc_se"]
    for kind in ("bootstrap_percentile", "bootstrap_normal"):
        interval = cells[design][kind]
        assert abs(interval["coverage"] - 0.95) < 2 * interval["mc_se"]


def test_the_standard_errors(cells):
    ratio = {
        d: (
            c["influence"]["mean_se"] / c["sd_of_estimates"],
            c["bootstrap_normal"]["mean_se"] / c["sd_of_estimates"],
        )
        for d, c in cells.items()
    }  # the SD has a Monte Carlo error of 4%
    assert ratio["curved"][0] < 1 - 2 * 0.041
    assert abs(ratio["linear"][0] - 1) < 2 * 0.041
    assert 1.05 < ratio["curved"][1] < 1.16
    assert 1.05 < ratio["linear"][1] < 1.16


def test_the_docstring_quotes_the_study(cells):
    text = re.sub(r"\s+", " ", sp.hal_tmle.__doc__)
    for kind in ("influence", "bootstrap_percentile"):
        for design in ("linear", "curved"):
            assert f"{100 * cells[design][kind]['coverage']:.0f}%" in text
