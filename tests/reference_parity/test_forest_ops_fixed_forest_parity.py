"""Reference parity: forest post-fit operators against grf, forest held fixed.

Fixture ``_fixtures/forest_ops_R.json`` is written by
``_fixtures/_generate_forest_ops_R.R`` (R 4.5.2, grf 2.6.1; versions inside
the fixture) from ``_fixtures/ml_causal_cate.csv``. The R script grows one
``grf::causal_forest`` (2000 trees) and writes its out-of-bag ``tau.hat``,
``Y.hat`` and ``W.hat``. A forest cannot be pinned across implementations,
but everything computed FROM those three vectors can: the tests hand them to
StatsPAI through a stand-in forest that replaces only the tree growing, and
call the public functions.

* ``sp.forest_group_effects`` (pooled forest, AIPW scores) vs
  ``grf::average_treatment_effect(subset=)``, for supplied labels and for
  quartiles of the out-of-bag prediction.
* ``sp.calibrate_cate`` vs ``grf::test_calibration`` (HC3): both
  coefficients, their standard errors, and the calibrated predictions
  ``b_mean * mean(tau) + b_diff * (tau - mean(tau))`` built in R from grf's
  coefficients.
* ``sp.honest_variance`` on a GRF-engine forest with ``X`` omitted vs
  ``grf::average_treatment_effect``: estimate and standard error.
* ``sp.forest_diagnostics`` vs base R (``mean``, ``sd``, ``IQR`` (type 7),
  ``range``, counts) on the same vectors.

Tolerance 1e-10 relative: closed-form sums and least squares on identical
doubles (observed 1e-15; the calibrated predictions reach 4e-11 where a
prediction is close to zero).

One convention differs and is pinned rather than hidden: the group standard
errors. grf scales the variance of a subset mean by ``n_g / (n_g - 1)`` with
``n_g`` the subset size; StatsPAI estimates all groups jointly and scales
their covariance matrix by ``n / (n - 1)`` with ``n`` the number of rows, so
that the single all-rows group reproduces ``average_treatment_effect``. The
ratio of the two is asserted exactly.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_REF = json.loads((_FIX / "forest_ops_R.json").read_text(encoding="utf-8"))
_DATA = pd.read_csv(_FIX / "ml_causal_cate.csv")

# closed-form operators on identical doubles
REL = 1e-10


class _GrfOutputs:
    """Stand-in for a fitted GRF-engine forest carrying grf's own outputs.

    Only the stochastic factor (tree growing) is replaced; the operators
    under test run their real code on these arrays.
    """

    fitted_ = True
    honest = True
    _engine = object()

    def __init__(self):
        self._X_original = _DATA[[f"x{j}" for j in range(1, 6)]].to_numpy(float)
        self._Y_original = _DATA["y"].to_numpy(float)
        self._T_original = _DATA["w"].to_numpy(float)
        self._m_insample = np.asarray(_REF["y_hat"], dtype=float)
        self._e_insample = np.asarray(_REF["w_hat"], dtype=float)
        self._oob_tau = np.asarray(_REF["tau_hat"], dtype=float)

    def effect(self, X):
        assert np.array_equal(np.asarray(X, dtype=float), self._X_original)
        return self._oob_tau.copy()


@pytest.fixture(scope="module")
def forest():
    return _GrfOutputs()


def test_fixture_versions():
    assert _REF["meta"]["grf"] == "2.6.1"
    assert _REF["meta"]["n"] == len(_DATA) == 1000


def _grf_factor(n_group, n):
    # grf: n_g / (n_g - 1); StatsPAI: n / (n - 1) on the joint covariance
    return np.sqrt((n_group / (n_group - 1)) / (n / (n - 1)))


def test_forest_group_effects_supplied_labels_match_grf_subset_ate(forest):
    ref = _REF["group_effects"]["by_label"]
    out = sp.forest_group_effects(forest, by=np.asarray(_REF["label"]))
    assert list(out.index) == sorted(ref)
    n = len(_DATA)
    for label, r in ref.items():
        row = out.loc[label]
        assert int(row["n_rows"]) == r["n"]
        assert row["estimate"] == pytest.approx(r["estimate"], rel=REL)
        assert row["forest_mean"] == pytest.approx(r["forest_mean"], rel=REL)
        assert row["se"] * _grf_factor(r["n"], n) == pytest.approx(r["se"], rel=REL)


def test_forest_group_effects_cate_quartiles_match_grf_subset_ate(forest):
    ref = _REF["group_effects"]["by_quartile"]
    out = sp.forest_group_effects(forest, by="cate_quantile", n_groups=4)
    n = len(_DATA)
    for q, r in enumerate(ref):
        row = out.loc[f"Q{q + 1}"]
        assert int(row["n_rows"]) == r["n"]
        assert row["estimate"] == pytest.approx(r["estimate"], rel=REL)
        assert row["se"] * _grf_factor(r["n"], n) == pytest.approx(r["se"], rel=REL)
    # disjoint groups: the last-minus-first contrast adds the two variances
    diff = out.attrs["tests"]["last_minus_first"]
    assert diff["estimate"] == pytest.approx(
        ref[3]["estimate"] - ref[0]["estimate"], rel=REL
    )
    assert diff["se"] == pytest.approx(
        np.hypot(ref[3]["se"], ref[0]["se"]) / _grf_factor(ref[0]["n"], n), rel=REL
    )


def test_forest_group_effects_single_group_is_grf_ate(forest):
    out = sp.forest_group_effects(forest)
    assert out["estimate"].iloc[0] == pytest.approx(
        _REF["ate_all"]["estimate"], rel=REL
    )
    assert out["se"].iloc[0] == pytest.approx(_REF["ate_all"]["se"], rel=REL)


def test_calibrate_cate_matches_grf_test_calibration(forest):
    ref = _REF["calibration"]
    assert ref["rows"] == ["mean.forest.prediction", "differential.forest.prediction"]
    out = sp.calibrate_cate(forest)
    assert out["beta_mean"] == pytest.approx(ref["coef"][0], rel=REL)
    assert out["beta_differential"] == pytest.approx(ref["coef"][1], rel=REL)
    assert out["beta_mean_se"] == pytest.approx(ref["se"][0], rel=REL)
    assert out["beta_differential_se"] == pytest.approx(ref["se"][1], rel=REL)
    assert out["mean_oob_prediction"] == pytest.approx(ref["tau_bar"], rel=REL)
    table = out["calibration"]
    np.testing.assert_allclose(table["p_one_sided"], ref["p_one_sided"], rtol=1e-8)
    # absolute: predictions cross zero, the calibrated values are O(1)
    np.testing.assert_allclose(out["cate"], ref["calibrated"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(out["raw_cate"], _REF["tau_hat"])
    assert out["heterogeneity_detected"] is True


def test_honest_variance_grf_path_is_grf_ate(forest):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = sp.honest_variance(forest)
    assert out["method"] == "aipw"
    assert out["ate"] == pytest.approx(_REF["ate_all"]["estimate"], rel=REL)
    assert out["se"] == pytest.approx(_REF["ate_all"]["se"], rel=REL)
    assert out["plug_in_mean"] == pytest.approx(_REF["describe"]["cate_mean"], rel=REL)
    # the function clips propensities at 0.01; grf does not clip. Inert here.
    assert min(_REF["w_hat"]) > 0.01 and max(_REF["w_hat"]) < 0.99


def test_forest_diagnostics_matches_base_r(forest):
    ref = _REF["describe"]
    out = sp.forest_diagnostics(forest, propensity_bounds=(0.3, 0.7))
    for key in ("cate_mean", "cate_sd", "cate_iqr"):
        assert out[key] == pytest.approx(ref[key], rel=REL)
    for key in ("cate_min", "cate_max", "pscore_min", "pscore_max"):
        assert out[key] == ref[key]
    for key in ("n_treated", "n_control", "n_low_pscore", "n_high_pscore"):
        assert out[key] == ref[key]
    assert out["overlap_share"] == pytest.approx(ref["overlap_share"], rel=1e-14)
    assert out["n"] == _REF["meta"]["n"]
