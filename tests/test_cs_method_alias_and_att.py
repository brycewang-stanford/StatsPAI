"""``sp.callaway_santanna(method=)`` in Stata csdid's names, and ``.att``.

Both come from code that AI assistants write from R ``did`` / Stata
``csdid`` habits (GEO browser probe, 2026-12-17): ``method='dripw'`` and
``result.att``. Each spelling must give the very number of the canonical
one, and must refuse where the habit would be wrong.
"""

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.core.results import _is_att_label
from statspai.did.callaway_santanna import _ESTIMATORS, CSDID_METHODS
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def panel():
    df = sp.dgp_did(n_units=200, n_periods=6, staggered=True, seed=7)
    rng = np.random.default_rng(7)
    # A unit-level covariate that shifts trends, so the five estimators
    # give five different numbers and a wrong mapping cannot pass.
    x_unit = rng.normal(size=df["unit"].nunique())
    df["x"] = x_unit[df["unit"].to_numpy()]
    df["y"] = df["y"] + 0.3 * df["x"] * df["time"]
    df["first_treat"] = df["first_treat"].fillna(0)
    return df


KW = dict(y="y", g="first_treat", t="time", i="unit", x=["x"])


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.callaway_santanna(df, **KW, **kw)


@pytest.mark.parametrize("method,estimator", sorted(CSDID_METHODS.items()))
def test_method_equals_mapped_estimator(panel, method, estimator):
    a = _fit(panel, method=method)
    b = _fit(panel, estimator=estimator)
    assert a.estimate == b.estimate
    assert a.se == b.se


def test_csdid_ipw_is_abadie_not_stabilized(panel):
    # csdid's method(ipw) is Abadie (2005); estimator='ipw' is R did's
    # stabilized IPW. The two are different estimators on covariates.
    assert CSDID_METHODS["ipw"] == "ipw_abadie"
    a = _fit(panel, method="ipw")
    b = _fit(panel, estimator="ipw_abadie")
    assert a.estimate == b.estimate


def test_table_targets_are_estimators():
    assert set(CSDID_METHODS.values()) <= set(_ESTIMATORS)


def test_method_case_insensitive(panel):
    assert _fit(panel, method="DRIPW").estimate == _fit(panel).estimate


@pytest.mark.parametrize(
    "kw",
    [
        dict(method="dripw", estimator="dr"),
        dict(method="dripw", est_method="dr"),
        dict(method="aipw"),
    ],
)
def test_method_conflicts_and_unknown_raise(panel, kw):
    with pytest.raises(MethodIncompatibility):
        _fit(panel, **kw)


def test_stata_translation_uses_same_table(panel):
    out = sp.from_stata(
        "csdid y x, ivar(unit) time(time) gvar(first_treat) method(ipw)"
    )
    assert "ipw_abadie" in str(out)


def test_att_on_att_result(panel):
    r = _fit(panel)
    agg = sp.aggte(r, type="simple")
    assert agg.estimand == "ATT"
    assert agg.att == agg.estimate
    assert hasattr(agg, "att")


def test_att_refused_for_other_estimands():
    df = sp.dgp_observational(n=400, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.ipw(
            df,
            y="y",
            treat="treatment",
            covariates=["x1", "x2"],
            estimand="ATE",
            se_method="sandwich",
        )
    assert r.estimand == "ATE"
    assert not hasattr(r, "att")
    with pytest.raises(AttributeError, match="estimate"):
        r.att


@pytest.mark.parametrize(
    "label,ok",
    [
        ("ATT", True),
        ("ATET", True),
        ("att", True),
        ("ATT (avg post)", True),
        ("Overall ATT (no unit FE)", True),
        ("ATE", False),
        ("LATE", False),
        ("ATT(g) per cohort", False),
        ("ATT(d) averaged over treated dose support", False),
        ("ATT_DDD aggregated across cohort × time", False),
    ],
)
def test_att_label_rule(label, ok):
    assert _is_att_label(label) is ok
