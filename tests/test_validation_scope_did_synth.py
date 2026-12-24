"""Configuration-level evidence for eleven estimators of the DiD family's
second line: ``sp.metalearner``, ``sp.lp_did``, ``sp.bacon_decomposition``,
``sp.drdid``, ``sp.ddd``, ``sp.stacked_did``, ``sp.gsynth``, ``sp.augsynth``,
``sp.rdbwselect``, ``sp.mccrary_test`` and ``sp.cic``
(``statspai/_validation_scope_did_synth.py``).

Each case is a real fit: the map must recognise the function, read the options
from what the fit recorded, and say ``not_covered`` where no reference ran.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"

pytestmark = pytest.mark.filterwarnings("ignore")


@functools.lru_cache(maxsize=None)
def data(name):
    return pd.read_csv(FIX / f"{name}.csv")


def two(fn, *extra, **kw):
    return fn(data("scope_did2_two_period"), "y", "treat", "post", *extra, **kw)


def lp(treatment="entered", **kw):
    p = data("lp_did_nonabsorbing_panel").sort_values(["unit", "time"])
    p["entered"] = p.groupby("unit").d.cummax()
    p["w"] = 1.0 + p.unit % 3
    return sp.lp_did(p, "y", "unit", "time", treatment, horizons=(-3, 3), **kw)


def ml(outcome=None, propensity=None, treat="d", **kw):
    m = data("scope_did2_learner").iloc[:300]
    return sp.metalearner(
        m,
        "y",
        treat,
        ["x1", "x2"],
        outcome_model=outcome,
        propensity_model=propensity,
        **kw,
    )


def linear():
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


def logit(C=np.inf):
    from statspai.core._sklearn_compat import logistic_regression

    return logistic_regression(C=C, max_iter=2000)


def stacked(**kw):
    s = data("stacked_did_panel").assign(region=lambda f: f.id % 12)
    kw = {"first_treat": "first_treat", "window": (-3, 3), **kw}
    return sp.stacked_did(s, y="y", group="id", time="year", **kw)


def bacon(**kw):
    return sp.bacon_decomposition(
        data("scope_did2_bacon"), "y", "d", "t", "id", balance="drop_units", **kw
    )


def gs(**kw):
    kw = {"treat": "D", "inference": "none", **kw}
    return sp.gsynth(data("yuksel_aydede_gsynth"), "Y", "id", "time", **kw)


def aug(**kw):
    a = data("synth_family_asc")
    return sp.augsynth(a[a.unit != 2], "y", "unit", "time", 1, 14, placebo=False, **kw)


def rd(**kw):
    return sp.rdbwselect(data("scope_did2_rd"), "y", "x", **kw)


def mccrary(**kw):
    return sp.mccrary_test(data("scope_did2_rd"), "x", c=0, **kw)


CASES = {
    # --- metalearner: only the least-squares / logit nuisances were compared
    "ml default learners": (
        lambda: ml(learner="t"),
        "metalearner",
        "not_covered",
    ),
    "ml linear": (
        lambda: ml(linear(), logit(), learner="t"),
        "metalearner",
        "covered",
    ),
    "ml linear, clusters, default folds": (
        lambda: ml(linear(), logit(), learner="dr", cluster="g", weights="w"),
        "metalearner",
        "covered",
    ),
    "ml penalized propensity": (
        lambda: ml(linear(), logit(C=1.0), learner="t"),
        "metalearner",
        "not_covered",
    ),
    "ml continuous": (
        lambda: ml(linear(), linear(), treat="a", learner="r"),
        "metalearner",
        "covered",
    ),
    # --- lp_did
    "lp default": (lambda: lp(), "lp_did", "covered"),
    "lp weights": (lambda: lp(weights="w"), "lp_did", "covered"),
    "lp cluster above the unit": (lambda: lp(cluster="st"), "lp_did", "covered"),
    "lp no period effects": (lambda: lp(time_fe=False), "lp_did", "not_covered"),
    "lp weights and cluster": (
        lambda: lp(weights="w", cluster="st"),
        "lp_did",
        "not_covered",
    ),
    "lp fixed sample on spells": (
        lambda: lp("d", nonabsorbing=4, fixed_sample=True),
        "lp_did",
        "not_covered",
    ),
    # --- bacon
    "bacon drop units": (lambda: bacon(), "bacon_decomposition", "covered"),
    "bacon drop units, weights": (
        lambda: bacon(weights="w"),
        "bacon_decomposition",
        "not_covered",
    ),
    # --- drdid
    "drdid panel, weights": (
        lambda: two(sp.drdid, ["x1"], id="id", weights="w"),
        "drdid",
        "covered",
    ),
    "drdid rc trad, default variance": (
        lambda: two(sp.drdid, ["x1"], method="trad"),
        "drdid",
        "not_covered",
    ),
    "drdid twfe without covariates": (
        lambda: two(sp.drdid, id="id", est_method="twfe"),
        "drdid",
        "estimate_only",
    ),
    "drdid weights and cluster": (
        lambda: two(sp.drdid, ["x1"], id="id", weights="w", cluster="cl"),
        "drdid",
        "not_covered",
    ),
    "drdid other trimming": (
        lambda: two(sp.drdid, ["x1"], trim_level=0.9),
        "drdid",
        "not_covered",
    ),
    # --- ddd
    "ddd": (lambda: two(sp.ddd, "sub"), "ddd", "covered"),
    "ddd cluster": (lambda: two(sp.ddd, "sub", cluster="cl"), "ddd", "covered"),
    "ddd dr": (
        lambda: two(sp.ddd, "sub", ["x1"], id="id", method="dr"),
        "ddd",
        "estimate_only",
    ),
    # --- stacked_did
    "stacked": (lambda: stacked(), "stacked_did", "covered"),
    "stacked pooled": (lambda: stacked(spec="pooled"), "stacked_did", "covered"),
    "stacked cluster above the unit x stack": (
        lambda: stacked(cluster="region", cluster_stack=True),
        "stacked_did",
        "not_covered",
    ),
    "stacked linear with extra effects": (
        lambda: stacked(absorb="region#year", spec="pooled"),
        "stacked_did",
        "not_covered",
    ),
    # --- synthetic control
    "gsynth fixed r": (lambda: gs(n_factors=1), "gsynth", "estimate_only"),
    "gsynth several units, cv, no covariates": (
        lambda: gs(max_factors=2),
        "gsynth",
        "not_covered",
    ),
    "augsynth default": (lambda: aug(), "augsynth", "estimate_only"),
    "augsynth without the SCM step": (
        lambda: aug(scm=False),
        "augsynth",
        "not_covered",
    ),
    "augsynth fixed lambda and unit effects": (
        lambda: aug(ridge_lambda=0.5, fixedeff=True),
        "augsynth",
        "not_covered",
    ),
    # --- rdbwselect
    "bw default": (lambda: rd(), "rdbwselect", "covered"),
    "bw all, clusters": (lambda: rd(all=True, cluster="g"), "rdbwselect", "covered"),
    "bw covariate, p = 3": (lambda: rd(covs=["z"], p=3), "rdbwselect", "not_covered"),
    "bw bwcheck": (lambda: rd(bwcheck=20), "rdbwselect", "not_covered"),
    "bw two tuning options": (
        lambda: rd(nnmatch=5, scaleregul=0),
        "rdbwselect",
        "not_covered",
    ),
    # --- mccrary_test
    "mccrary default": (lambda: mccrary(), "mccrary_test", "covered"),
    "mccrary given bandwidth, rule bins": (
        lambda: mccrary(bw=0.3),
        "mccrary_test",
        "not_covered",
    ),
    # --- cic
    "cic factor": (
        lambda: two(sp.cic, covariates=["C(sub)"], n_boot=20),
        "cic",
        "estimate_only",
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_status_of_a_fit(case):
    fit, function, status = CASES[case]
    scope = sp.validation_scope(fit())
    assert scope["function"] == function
    assert scope["status"] == status, scope["configuration"]
    assert not scope["unchecked"]


@pytest.mark.parametrize(
    "fit",
    [
        lambda: lp(crit_dist="normal"),
        lambda: two(sp.ddd, "sub", cluster="cl", crit_dist="residual"),
    ],
)
def test_intervals_without_a_reference_are_not_claimed(fit):
    """t(G - 1) in Stata / fixest, normal or t(N - K) in these calls."""
    interval = sp.validation_scope(fit())["outputs"].get("interval")
    assert interval is None or interval["status"] != "reference"


@pytest.mark.parametrize(
    "fit",
    [
        lambda: lp(),
        lambda: two(sp.ddd, "sub", cluster="cl"),
        lambda: two(sp.drdid, ["x1"], id="id", est_method="ipw"),
    ],
)
def test_default_intervals_have_a_reference(fit):
    assert sp.validation_scope(fit())["outputs"]["interval"]["status"] == "reference"


def test_synth_front_end_reaches_the_estimators_own_map():
    a = data("synth_family_asc")
    fit = sp.synth(
        a[a.unit != 2],
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=1,
        treatment_time=14,
        method="gsynth",
    )
    assert sp.validation_scope(fit)["function"] == "gsynth"


def test_every_row_lists_values_of_its_domains():
    import sys

    scopes = sys.modules["statspai.validation_scope"].SCOPES
    for name in {function for _, function, _ in CASES.values()}:
        scope = scopes[name]
        for row in scope.rows:
            assert set(row.config) == set(scope.domains)
            for dim, values in row.config.items():
                assert values <= set(scope.domains[dim]), (name, dim)
