"""Options of ``sp.survival_tmle`` against R.

``_fixtures/_generate_opt27_survival_tmle.R`` on ``opt27_tmle_curves.csv`` (480
units, six periods, dependent censoring, unbalanced clusters, sampling weights,
two and three arms). R survtmle has none of these options, so its hazard TMLE is
composed from ``glm`` and ``survey::svymean``; the generator stops unless the
composition equals survtmle at two horizons.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_survival_tmle_R.json").read_text(encoding="utf-8"))
OLD = json.loads((FX / "parts_m2_te_R.json").read_text(encoding="utf-8"))["survtmle"]
DATA = pd.read_csv(FX / "opt27_tmle_curves.csv")
KEY = ["quantity", "arm", "time"]
# Both sides iterate until the mean influence function is zero up to rounding
# (1e-14 in R). The rows of a difference are close to zero, hence not tighter.
ESTIMATE, SE = 1e-8, 1e-8


def _fit(event="any", treat="a2", **options):
    kw = dict(
        outcome_learner="linear",
        propensity_learner="linear",
        censoring_learner="linear",
        propensity_bounds=(0.0, 1.0),
        n_folds=1,
    )
    kw.update(options)
    return sp.survival_tmle(DATA, "time", event, treat, ["x", "z"], **kw)


def _compare(fit, ref):
    ref = pd.DataFrame(ref)
    got = fit.detail.astype({"arm": str}).set_index(KEY)
    ref = ref.astype({"arm": str, "time": float}).set_index(KEY)
    assert len(got) == len(ref)
    got = got.loc[ref.index]
    np.testing.assert_allclose(got["estimate"], ref["estimate"], rtol=ESTIMATE)
    np.testing.assert_allclose(got["se"], ref["se"], rtol=SE)
    return got


@pytest.mark.parametrize(
    "case, options",
    [
        ("plain", {}),
        ("onestep", dict(estimator="onestep")),
        ("weights", dict(weights="wt")),
        ("onestep_weights", dict(estimator="onestep", weights="wt")),
        ("folds", dict(fold_indices=DATA["fold"])),
        ("cluster", dict(cluster="cl")),
        ("reference", dict(reference=1, times=[2, 4])),
    ],
)
def test_one_event_type(case, options):
    assert R["gap_to_survtmle"] < 5e-7
    fit = _fit(**options)
    got = _compare(fit, R[case])
    last = got.loc["survival_diff"].iloc[-1]
    assert (fit.estimate, fit.se) == (last["estimate"], last["se"])


def test_three_arms_with_weights_clusters_and_a_reference():
    fit = _fit(treat="a3", reference="none", times=[3, 5], weights="wt", cluster="cl")
    _compare(fit, R["three_arms"])


def test_times_between_periods_mean_the_last_period_before():
    a, b = _fit(times=[2, 4]), _fit(times=[2.5, 4.9])
    pd.testing.assert_frame_equal(a.detail, b.detail)


@pytest.mark.parametrize("cause", [1, 2])
def test_cause_picks_the_headline(cause):
    """survtmle's cumulative incidences of the two event types."""
    d = pd.read_csv(FX / "survival_tmle.csv")
    d.loc[d["t2"] > 3, "e2"] = 0
    d["t2"] = d["t2"].clip(upper=3)
    fit = sp.survival_tmle(
        d,
        "t2",
        "e2",
        "a",
        ["w1", "w2"],
        cause=cause,
        outcome_learner="linear",
        propensity_learner="linear",
        censoring_learner="linear",
        n_folds=1,
        propensity_bounds=(1e-6, 1 - 1e-6),
        censoring_bound=1e-3,
        time_grid=[1, 2, 3],
        fluctuation="conditional",
    )
    ref = pd.DataFrame(OLD["fixed"])
    ref = ref[(ref["t0"] == 3) & (ref["cause"] == cause)].set_index("arm")["est"]
    # 1e-7: survtmle stops its one-dimensional search at 1e-15 of the deviance
    np.testing.assert_allclose(fit.estimate, ref[1] - ref[0], atol=1e-7)
    assert fit.estimand.startswith(f"F{cause}(")


def test_max_iter_is_a_stopping_rule():
    """A loose limit warns; past convergence the limit is irrelevant."""
    a, b = _fit(max_iter=30), _fit(max_iter=300)
    pd.testing.assert_frame_equal(a.detail, b.detail)
    with pytest.warns(sp.exceptions.AssumptionWarning, match="did not converge"):
        _fit(max_iter=0)
