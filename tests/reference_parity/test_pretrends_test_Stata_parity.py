"""``sp.pretrends_test`` against Stata's joint pre-trend tests.

Reference: ``_fixtures/pretrends_test_Stata.json``, written by
``_fixtures/_generate_pretrends_test_Stata.do`` (Stata 18 MP, reghdfe
6.13.1, did_imputation of November 22, 2023).

A. ``sp.event_study`` on ``_fixtures/event_study_grid.csv``: Stata fits the
   same two-way fixed-effects regression on event-time dummies with
   ``reghdfe ..., absorb(unit time) vce(cluster unit)`` and tests the leads
   with ``testparm``, which reports ``F(K, G - 1)``. Four cases: staggered
   adoption; a sub-window of the leads (``window=``); one adoption date with
   a covariate; another reference period with unit weights.
B. ``sp.did_imputation(pretrends=3)`` on Track A module 05's CSV: Stata
   ``did_imputation`` reports ``e(pre_F)``, ``e(pre_p)`` and ``e(pre_df)``
   from its auxiliary regression on the untreated observations.

The chi-squared form (``type='wald'``) has no separate Stata number: it is
``K * F`` by definition, asserted below against the same reference with the
chi-squared tail computed here.

Tolerances: 1e-9 relative on the statistic and on the p-value. Observed
4e-14 (A) and 1e-13 (B); the p-value is a smooth function of F and the
integer degrees of freedom, which are compared exactly.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "_fixtures"
RTOL = 1e-9

# case -> (single adoption date, event_study kwargs, pretrends_test kwargs)
CASES = {
    "stag_w4_ref1": (False, dict(window=(-4, 4)), {}),
    "stag_w4_ref1_win32": (False, dict(window=(-4, 4)), dict(window=(-3, -2))),
    "single_w35_ref1_x": (True, dict(window=(-3, 5), covariates=["x"]), {}),
    "stag_w4_ref2_w": (False, dict(window=(-4, 4), ref_period=-2, weights="w"), {}),
}
_LEADS = {"d_m4": -4, "d_m3": -3, "d_m2": -2, "d_m1": -1}


@pytest.fixture(scope="module")
def ref():
    return json.loads((_FIX / "pretrends_test_Stata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def panel():
    d = pd.read_csv(_FIX / "event_study_grid.csv", float_precision="round_trip")
    d["treat_time"] = d["g"].where(d["g"] > 0, np.nan)
    return d


def _event_study(panel, case):
    single, es_kw, _ = CASES[case]
    d = panel[panel["g"].isin([0, 7])] if single else panel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.event_study(
            d, y="y", treat_time="treat_time", time="time", unit="unit", **es_kw
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_event_study_lead_test_matches_testparm(ref, panel, case):
    want = ref[case]
    es = _event_study(panel, case)
    assert es.n_obs == want["N"]
    out = sp.pretrends_test(es, **CASES[case][2])
    assert out["type"] == "f"
    assert out["pre_periods"] == [_LEADS[v] for v in want["tested"].split()]
    assert out["df"] == want["df"]
    assert out["stat_label"] == f"F({want['df']}, {want['df_r']})"
    assert out["statistic"] == pytest.approx(want["F"], rel=RTOL)
    assert out["pvalue"] == pytest.approx(want["p"], rel=RTOL)


@pytest.mark.parametrize("case", sorted(CASES))
def test_wald_form_is_k_times_the_reference_f(ref, panel, case):
    want = ref[case]
    out = sp.pretrends_test(_event_study(panel, case), type="wald", **CASES[case][2])
    chi2 = want["df"] * want["F"]
    assert out["statistic"] == pytest.approx(chi2, rel=RTOL)
    assert out["pvalue"] == pytest.approx(stats.chi2.sf(chi2, want["df"]), rel=RTOL)


def test_did_imputation_lead_test_matches_stata_pre_f(ref):
    """Stata tests the three leads on e(pre_df) = 374 denominator degrees of
    freedom (clusters of the auxiliary regression less one). Before 1.60.1
    sp.pretrends_test used n_obs - K = 2497 here: p = 0.51619, not 0.51682."""
    want = ref["bjs_mpdta_pre3"]
    mp = pd.read_csv(_HERE.parent / "r_parity" / "data" / "05_sunab.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.did_imputation(
            mp,
            y="lemp",
            group="countyreal",
            time="year",
            first_treat="first_treat",
            horizon=[0, 1, 2, 3],
            pretrends=3,
        )
    out = sp.pretrends_test(fit)
    assert out["type"] == "f" and out["df"] == 3
    assert out["stat_label"] == f"F(3, {want['df']})"
    assert out["pre_periods"] == [-3, -2, -1]
    assert out["statistic"] == pytest.approx(want["F"], rel=RTOL)
    assert out["pvalue"] == pytest.approx(want["p"], rel=RTOL)
