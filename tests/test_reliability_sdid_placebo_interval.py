"""The SDID placebo-interval study: reproducible, and what it supports.

``tests/reliability/sdid_placebo_interval.py`` asks whether the 0.928 of the
Track B row ``sp.sdid`` (placebo SE, one treated unit) is Monte Carlo error
and whether ``ci_method='placebo'`` covers better. This file checks the
stored design, recomputes a prefix, and holds the statements of
``tests/reliability/README.md`` to their Monte Carlo error.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "reliability" / "sdid_placebo_interval.py"
RESULTS = ROOT / "reliability" / "sdid_placebo_interval_results.json"
TRACK_B = ROOT / "coverage_monte_carlo" / "results_b1000" / "coverage_b1000.json"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("sdid_placebo_interval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cells():
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert (stored["truth"], stored["level"]) == (3.0, 0.95)
    return {c["design"]: c for c in stored["cells"]}


def test_file_has_the_declared_design(study, cells):
    assert list(cells) == list(study.DESIGNS)
    for name, (n_co, n_tr, errors, _, reps) in study.DESIGNS.items():
        c = cells[name]
        assert (c["controls"], c["treated"], c["errors"], c["B"]) == (
            n_co,
            n_tr,
            errors,
            reps,
        )


def test_a_design_reproduces_its_stored_prefix(study, cells):
    for name in ("track_b", "heavy_tails"):
        fresh = study.summarise(name, [study.fit(name, s) for s in range(study.PREFIX)])
        for interval in ("normal", "normal_100", "placebo"):
            assert (
                fresh[interval]["prefix_hits"] == cells[name][interval]["prefix_hits"]
            )


def test_normal_100_is_the_interval_of_the_track_b_row(study):
    for seed in (0, 7):
        r = sp.sdid(
            study.draw("track_b", seed),
            outcome="y",
            unit="u",
            time="t",
            treated_unit=0,
            treatment_time=study.T0,
            se_method="placebo",
            n_reps=100,
            seed=seed,
        )
        half = (r.ci[1] - r.ci[0]) / 2
        assert half == pytest.approx(study.fit("track_b", seed)["normal_100"], rel=1e-9)


def test_the_first_thousand_panels_are_the_track_b_row(cells):
    rows = json.loads(TRACK_B.read_text(encoding="utf-8"))
    (row,) = [r for r in rows if "sp.sdid" in r["name"]]
    fresh = cells["track_b"]["normal_100"]["coverage_first_1000"]
    # Same panels and seeds. The row was recorded on another version, and a
    # draw whose interval ends within rounding of the truth could change.
    assert fresh == pytest.approx(row["rate"], abs=0.0015)


def test_the_shortfall_is_not_monte_carlo_error(cells):
    """Ten times the draws leave the interval short of 95%, by more than six
    standard errors, although the estimate is unbiased and the SE is right on
    average: what is wrong is 1.96 for an SE that varies by a fifth."""
    c = cells["track_b"]
    for interval in ("normal", "normal_100"):
        assert 0.95 - c[interval]["coverage"] > 6 * c[interval]["mc_se"]
    assert abs(c["bias"]) < 3 * c["mc_sd"] / np.sqrt(c["B"])
    assert 0.95 < c["se_sd_ratio"] < 1.02
    assert 0.15 < c["cv_of_se"] < 0.30


def test_with_several_treated_units_the_placebo_interval_does_not_help(cells):
    c = cells["treated_3"]
    gap = c["placebo"]["coverage"] - c["normal"]["coverage"]
    assert abs(gap) < c["normal"]["mc_se"]
    assert 0.95 - c["placebo"]["coverage"] > 3 * c["placebo"]["mc_se"]


def test_the_placebo_interval_covers_more_at_a_price_in_length(cells):
    for name, c in cells.items():
        if c["treated"] == 1:
            assert c["placebo"]["coverage"] > c["normal"]["coverage"], name
            assert c["placebo"]["mean_length"] > c["normal"]["mean_length"], name
