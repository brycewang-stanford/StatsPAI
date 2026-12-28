"""Why two Track B rows miss 95%: what the stored comparisons with R say.

``mechanisms/sdid_placebo_reference.py`` (R ``synthdid`` 0.0.9) and
``mechanisms/dml_plr_boosting.py`` (R ``DoubleML`` 1.0.2) run both programs on
the 1,000 datasets of the recorded rows. The statements of
``tests/coverage_monte_carlo/FINDINGS.md`` are held here to the stored numbers
and their Monte Carlo error; the DML script is also re-run on one dataset.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

HERE = Path(__file__).resolve().parent / "coverage_monte_carlo" / "mechanisms"


def _load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sdid():
    return _load("results_sdid_placebo_reference.json")


@pytest.fixture(scope="module")
def dml():
    return _load("results_dml_plr_boosting.json")


def test_sdid_programs_agree_draw_by_draw(sdid):
    assert sdid["n_draws"] == 1000 and sdid["synthdid_version"] == "0.0.9"
    assert sdid["max_rel_diff_estimate"] < 1e-12
    assert sdid["max_abs_diff_placebo_estimates"] < 1e-11
    assert sdid["max_rel_diff_sd_of_all_placebos"] < 1e-12
    assert sdid["same_draws_covered_all_placebos"] is True


def test_sdid_shortfall_is_shared_and_has_the_size_theory_gives(sdid):
    mc_se = np.sqrt(0.93 * 0.07 / 1000)
    gap = sdid["coverage_statspai_own_draws"] - sdid["coverage_synthdid_own_draws"]
    assert abs(gap) < mc_se
    # A normal error over the sd (divisor 20) of 20 other normals is a t with
    # 19 degrees of freedom times sqrt(20 / 19).
    exact = 1 - 2 * stats.t.sf(1.959963984540054 * np.sqrt(19 / 20), 19)
    shape = sdid["shape"]["coverage_sd_from_20_normals"]
    assert shape == pytest.approx(exact, abs=4 * np.sqrt(exact * (1 - exact) / 1e6))
    assert abs(sdid["coverage_statspai_all_placebos"] - exact) < 2 * mc_se


def test_dml_shortfall_is_shared(dml):
    ref = dml["reference"]
    for key in ("statspai", "doubleml_same_folds", "doubleml_own_folds"):
        r = ref[key]
        assert r["B"] == 1000 and 0.95 - r["coverage"] > 6 * r["mc_se"], key
        assert -0.55 < r["bias_over_sd"] < -0.45, key
    # same folds, two implementations of the same trees
    assert ref["correlation_same_folds"] > 0.995
    assert abs(ref["mean_difference"]) < 0.02 * ref["statspai"]["mc_sd"]
    assert ref["draws_where_only_one_covers"] < 20


def test_dml_bias_is_the_product_of_the_nuisance_errors(dml):
    mean = dict(zip(dml["bias"]["terms"], dml["bias"]["mean"]))
    err = dict(zip(dml["bias"]["terms"], dml["bias"]["mc_se"]))
    # the four parts add up to the error of the estimate
    assert sum(mean.values()) == pytest.approx(
        dml["reference"]["statspai"]["bias"], abs=1e-12
    )
    for term in ("v e", "v dg", "dm e"):
        assert abs(mean[term]) < 3 * err[term], term
    assert mean["dm dg"] < -40 * err["dm dg"]
    zero = dml["bias"]["theta_0"]
    assert abs(zero["bias"]) < 3 * zero["mc_sd"] / np.sqrt(zero["B"])


def test_dml_what_helps_and_what_does_not(dml):
    trees = {r["trees"]: r for r in dml["trees"]}
    assert max(trees, key=lambda t: trees[t]["oof_r2_d"]) == 20
    assert trees[100]["oof_r2_d"] < dml["linear_regression"]["oof_r2_d"]
    for r in (trees[20], trees[30], dml["tuned"], dml["variants"]["iv_type"]):
        assert abs(r["coverage"] - 0.95) < 2 * r["mc_se"]
    # fewer is not safer
    assert trees[10]["coverage"] < 0.8
    base = dml["variants"]["default_same_draws"]
    for key in ("folds_10", "n_rep_5"):
        r = dml["variants"][key]
        assert r["bias"] == pytest.approx(base["bias"], abs=0.003), key
    assert dml["variants"]["folds_2"]["bias"] < base["bias"] - 0.005


def test_dml_script_is_sp_dml():
    spec = importlib.util.spec_from_file_location(
        "dml_plr_boosting", HERE / "dml_plr_boosting.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fresh = module.one(0)
    assert fresh["check"] < 1e-12
    est = fresh["trees"][-1][0]
    assert sum(fresh["parts"]) == pytest.approx(est - module.TRUTH, abs=1e-12)
