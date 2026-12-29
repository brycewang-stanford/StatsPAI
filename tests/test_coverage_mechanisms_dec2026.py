"""Why two Track B rows miss 95%: what the stored comparisons with R say.

``reliability/mechanisms/sdid_placebo_reference.py`` (R ``synthdid`` 0.0.9) and
``reliability/mechanisms/dml_plr_boosting.py`` (R ``DoubleML`` 1.0.2) run both programs on
the 1,000 datasets of the recorded rows. The statements of
``tests/coverage_monte_carlo/FINDINGS.md`` are held here to the stored numbers
and their Monte Carlo error; the DML script is also re-run on one dataset.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

HERE = Path(__file__).resolve().parent / "reliability" / "mechanisms"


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


def test_dml_shortfall_is_half_bias_and_half_standard_error(dml):
    """Both programs: either defect alone leaves about 0.92, together 0.88."""
    z = stats.norm.ppf(0.975)

    def coverage(bias, ratio):
        return stats.norm.cdf(z * ratio - bias) - stats.norm.cdf(-z * ratio - bias)

    for key in ("statspai", "doubleml_same_folds", "doubleml_own_folds"):
        r = dml["reference"][key]
        bias, ratio = r["bias_over_sd"], r["se_sd_ratio"]
        assert 0.88 < ratio < 0.90, key
        assert coverage(bias, ratio) == pytest.approx(r["coverage"], abs=r["mc_se"])
        assert coverage(bias, 1.0) == pytest.approx(0.92, abs=0.006), key
        assert coverage(0.0, ratio) == pytest.approx(0.92, abs=0.006), key
    # Without a treatment effect the bias goes and the standard error stays.
    zero = dml["bias"]["theta_0"]
    assert zero["se_sd_ratio"] < 0.92 and 0.95 - zero["coverage"] > 3 * zero["mc_se"]
    # With 20 trees neither is there.
    (r20,) = [r for r in dml["trees"] if r["trees"] == 20]
    assert r20["se_sd_ratio"] == pytest.approx(1.0, abs=0.03)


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


def test_dml_recorded_row_and_script_differ_in_the_last_bit_of_y_only():
    """0.883 against 0.882: seed 812, whose outcome the two sum differently.

    On either outcome the script's refit is ``sp.dml``.
    """
    spec = importlib.util.spec_from_file_location(
        "dml_plr_boosting", HERE / "dml_plr_boosting.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    z = module.draw(812)
    X, d = z["X"], z["d"]
    recorded = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] ** 2 + z["e"]  # run_b1000
    np.testing.assert_allclose(recorded, z["y"], rtol=0, atol=1e-14)
    splits = module.folds(812, X)
    d_resid = d - module.staged(X, d, splits)[-1]
    for y in (z["y"], recorded):
        refit = module.plr(y - module.staged(X, y, splits)[-1], d_resid)
        df = pd.DataFrame({"y": y, "d": d, "x1": X[:, 0], "x2": X[:, 1]})
        fit = sp.dml(
            df,
            y="y",
            treat="d",
            covariates=["x1", "x2"],
            model="plr",
            ml_g="gbm",
            ml_m="gbm",
            random_state=812,
        )
        np.testing.assert_allclose([fit.estimate, fit.se], refit, rtol=1e-12)
