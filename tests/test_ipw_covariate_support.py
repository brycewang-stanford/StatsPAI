"""``sp.ipw`` warns when covariate overlap fails, whatever the fitted score.

Each assertion is a fact of the data by construction: which units have no
comparison unit is fixed by where ``sp.dgp_observational(overlap_violation=c)``
puts the controls, or by a dummy that only treated units carry.
"""

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning
from statspai.inference._covariate_support import covariate_support_gap


def _fit(df, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sp.ipw(df, y="y", treat="treatment", covariates=["x1", "x2"], **kw)
    support = [
        w
        for w in caught
        if issubclass(w.category, AssumptionWarning)
        and ("no controls" in str(w.message) or "no treated units" in str(w.message))
    ]
    return res, support


def test_no_warning_and_no_key_when_overlap_holds():
    res, support = _fit(sp.dgp_observational(n=2000, seed=0), seed=0)
    assert support == []
    assert "covariate_support" not in res.model_info


def test_overlap_violation_is_flagged_for_the_ate_and_the_att():
    df = sp.dgp_observational(n=2000, seed=0, overlap_violation=0.5)
    treated = df["treatment"].to_numpy() == 1
    # every unit with x1 > 0.5 is treated, so an empty-of-controls bin lies
    # wholly above 0.5: the share cannot exceed that of treated with x1 > 0.5
    upper = np.mean(df.loc[treated, "x1"] > 0.5)
    for estimand in ("ATE", "ATT"):
        res, support = _fit(df, estimand=estimand, seed=0)
        assert len(support) == 1
        gap = res.model_info["covariate_support"]
        assert gap["covariate"] == "x1"
        assert gap["side"] == "treated"
        assert gap["value_min"] > 0.5
        # one bin of the pooled sample is the most the edge can cost
        slack = (len(df) / gap["n_bins"]) / treated.sum()
        assert upper - slack <= gap["share"] <= upper


def test_the_atc_is_not_flagged_when_every_control_has_treated_neighbours():
    # controls only exist where x1 <= 0.5, and treated units exist there too
    df = sp.dgp_observational(n=2000, seed=0, overlap_violation=0.5)
    res, support = _fit(df, estimand="ATC", seed=0)
    assert support == []
    assert "covariate_support" not in res.model_info


def test_a_dummy_only_treated_units_carry_gives_its_exact_share():
    rng = np.random.default_rng(1)
    T = rng.integers(0, 2, 600)
    z = np.zeros(600)
    on = np.flatnonzero(T == 1)[:40]
    z[on] = 1.0
    X = np.c_[rng.normal(size=600), z]
    gap = covariate_support_gap(X, ["x", "z"], T, "ATT")
    assert gap["covariate"] == "z"
    assert gap["share"] == pytest.approx(40 / T.sum(), abs=0)
    assert gap["n_units"] == 40
    assert covariate_support_gap(X, ["x", "z"], T, "ATC") is None


@pytest.mark.parametrize("estimand", ["ATO", "ATM"])
def test_overlap_estimands_are_not_checked(estimand):
    df = sp.dgp_observational(n=2000, seed=0, overlap_violation=0.5)
    res, support = _fit(df, estimand=estimand, seed=0)
    assert support == []


def test_a_known_propensity_is_not_checked():
    # with a known score in (0, 1) positivity holds by design
    df = sp.dgp_observational(n=2000, seed=0, overlap_violation=0.5)
    res, support = _fit(df, propensity=0.5, seed=0)
    assert support == []


def test_the_check_does_not_touch_the_estimate(monkeypatch):
    # same fit with the warning switched off: estimate and SE are identical
    from statspai.inference import _covariate_support

    df = sp.dgp_observational(n=2000, seed=0, overlap_violation=0.5)
    on, support = _fit(df, seed=0, se_method="sandwich")
    assert len(support) == 1
    monkeypatch.setattr(_covariate_support, "WARN_SHARE", 2.0)
    off, support_off = _fit(df, seed=0, se_method="sandwich")
    assert support_off == []
    assert on.estimate == off.estimate
    assert on.se == off.se
