"""Group-fairness metrics and feature residualisation against R.

The reference numbers are in ``_fixtures/fairness_metrics_R.json``, written
by ``_fixtures/_generate_fairness_metrics_R.R`` on the bytes of
``_fixtures/fairness_metrics_data.csv`` (480 rows; a three-level and a
binary protected attribute).

* ``sp.demographic_parity``: the positive-prediction rate of each group is
  ``fairness::prop_parity``'s ``Proportion`` row; the gap (largest minus
  smallest rate) is ``mlr3fairness``'s ``fairness.cv``.
* ``sp.equalized_odds``: the per-group true- and false-positive rates are
  ``fairness::equal_odds`` (``Sensitivity``) and ``fairness::fpr_parity``
  (``FPR``); the two gaps are ``mlr3fairness``'s ``fairness.tpr`` and
  ``fairness.fpr``. StatsPAI's headline is the larger of the two gaps.
  ``mlr3fairness``'s ``fairness.eod`` is their mean, a documented different
  summary of the same two numbers: the test pins both readings.
* ``sp.fairness_audit``: the same numbers through the dashboard.
* ``sp.orthogonal_to_bias``: the residualised features are the residuals of
  ``stats::lm`` of each feature on the protected attribute (a factor when
  it has more than two levels), and the decorrelated predictors implied by
  the auxiliary regression of ``fairml::frrm``.

Everything is a ratio of counts or a least-squares residual, so the two
sides agree to rounding. Rates are compared at 1e-12 relative (observed
2e-16); residuals at 1e-10 absolute (observed 9e-15), looser because the
two sides solve the least-squares problem by different factorisations (QR
in R, SVD in LAPACK ``gelsd``) on features of order one.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "fairness_metrics_R.json").read_text(encoding="utf-8"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # pandas 4 deprecates the argument
    DATA = pd.read_csv(FX / "fairness_metrics_data.csv", float_precision="round_trip")

RATE_TOL = 1e-12
RESID_TOL = 1e-10
GROUPS = ["g3", "g3n", "g2"]


def _by_label(mapping) -> dict:
    """Group label (as text) -> value, for either side's mapping."""
    return {str(k): float(v) for k, v in mapping.items()}


def _assert_rates(got: dict, ref: dict) -> None:
    got, ref = _by_label(got), _by_label(ref)
    assert sorted(got) == sorted(ref)
    for key, value in ref.items():
        assert got[key] == pytest.approx(value, rel=RATE_TOL), key


def test_fixture_covers_the_data():
    assert REF["n"] == len(DATA) == 480
    assert sorted(REF["metrics"]) == sorted(GROUPS)


@pytest.mark.parametrize("group", GROUPS)
def test_demographic_parity_equals_fairness_and_mlr3fairness(group):
    ref = REF["metrics"][group]
    res = sp.demographic_parity(DATA, predictions="pred", protected=group)
    _assert_rates(res.per_group, ref["rate"])
    assert res.value == pytest.approx(ref["gap"]["rate"], rel=RATE_TOL)
    assert res.passes == (ref["gap"]["rate"] <= 0.1)


@pytest.mark.parametrize("group", GROUPS)
def test_equalized_odds_equals_fairness_and_mlr3fairness(group):
    ref = REF["metrics"][group]
    res = sp.equalized_odds(DATA, predictions="pred", labels="label", protected=group)
    tpr = {k[4:-1]: v for k, v in res.per_group.items() if k.startswith("TPR[")}
    fpr = {k[4:-1]: v for k, v in res.per_group.items() if k.startswith("FPR[")}
    _assert_rates(tpr, ref["tpr"])
    _assert_rates(fpr, ref["fpr"])
    tpr_gap = max(tpr.values()) - min(tpr.values())
    fpr_gap = max(fpr.values()) - min(fpr.values())
    assert tpr_gap == pytest.approx(ref["gap"]["tpr"], rel=RATE_TOL)
    assert fpr_gap == pytest.approx(ref["gap"]["fpr"], rel=RATE_TOL)
    # headline: the worse of the two violations
    assert res.value == pytest.approx(
        max(ref["gap"]["tpr"], ref["gap"]["fpr"]), rel=RATE_TOL
    )
    # mlr3fairness's fairness.eod summarises the same two gaps by their mean
    assert (tpr_gap + fpr_gap) / 2 == pytest.approx(
        ref["gap"]["eod_mean"], rel=RATE_TOL
    )


@pytest.mark.parametrize("group", GROUPS)
def test_fairness_audit_reports_the_reference_numbers(group):
    ref = REF["metrics"][group]
    audit = sp.fairness_audit(DATA, predictions="pred", protected=group, labels="label")
    assert audit.n == REF["n"]
    _assert_rates(audit.demographic_parity.per_group, ref["rate"])
    assert audit.demographic_parity.value == pytest.approx(
        ref["gap"]["rate"], rel=RATE_TOL
    )
    assert audit.equalized_odds.value == pytest.approx(
        max(ref["gap"]["tpr"], ref["gap"]["fpr"]), rel=RATE_TOL
    )
    assert audit.counterfactual_fairness is None


@pytest.mark.parametrize(
    "group,source",
    [("g3", "lm"), ("g3", "fairml"), ("g3n", "lm"), ("g2", "lm"), ("g2", "fairml")],
)
def test_orthogonal_to_bias_equals_r_residuals(group, source):
    ref = REF["residuals"][group][source]
    out = sp.orthogonal_to_bias(DATA, features=["x1", "x2"], protected=group)
    for feature in ("x1", "x2"):
        np.testing.assert_allclose(
            out[feature].to_numpy(), np.asarray(ref[feature]), rtol=0, atol=RESID_TOL
        )
    # everything else is returned untouched
    pd.testing.assert_frame_equal(
        out.drop(columns=["x1", "x2"]), DATA.drop(columns=["x1", "x2"])
    )
