"""Causes of the Track A gaps above 1e-6 that sit on the reference's side
(``compare.py::ROW_GAP_NOTES``), shown by moving the reference's own controls
(``_fixtures/_generate_parts_c1_track_a_causes.R``) or by its objective.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

TESTS = Path(__file__).resolve().parents[1]
FIX = TESTS / "reference_parity" / "_fixtures"


def _rows(path):
    d = json.loads((TESTS / path).read_text(encoding="utf-8"))
    return {r["statistic"]: r for r in d["rows"]}


@pytest.fixture(scope="module")
def ref():
    path = FIX / "parts_c1_track_a_causes_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_lme4_laplace_gap_is_its_inner_iteration_tolerance(ref):
    """Module 26: 1.7e-4 at lme4's defaults and still with a tight optimiser;
    tightening the penalised IRLS tolerance as well closes it."""
    py = _rows("r_parity/results/26_glmm_logit_py.json")
    b = np.array([py[k]["estimate"] for k in ("beta_intercept", "beta_x1")])
    se = np.array([py[k]["se"] for k in ("beta_intercept", "beta_x1")])
    ll = py["logLik"]["estimate"]
    g = ref["glmm_logit"]
    for loose in ("default", "tight_optimizer"):
        assert np.max(np.abs(np.array(g[loose]["beta"]) / b - 1)) > 1e-4
        assert g[loose]["logLik"] < ll - 1e-4
    tight = g["tight_both"]
    assert np.max(np.abs(np.array(tight["beta"]) / b - 1)) < 1e-6
    assert tight["logLik"] == pytest.approx(ll, rel=1e-8)
    # vcov() is a finite-difference Hessian in lme4
    assert np.max(np.abs(np.array(tight["se"]) / se - 1)) < 5e-6


def test_frontier_stops_short_of_the_optimum(ref):
    """Module 29: from its own start frontier::sfa stops 1.3e-6 away at a lower
    log-likelihood; started at StatsPAI's optimum it stays there."""
    py = _rows("r_parity/results/29_panel_sfa_py.json")
    names = ("beta_intercept", "beta_lnk", "beta_lnl", "sigma_u", "sigma_v")
    ours = np.array([py[k]["estimate"] for k in names])
    own, there = (ref["panel_sfa"][k] for k in ("own_start", "statspai_start"))
    assert np.max(np.abs(np.array(own["value"]) / ours - 1)) > 1e-6
    np.testing.assert_allclose(there["value"], ours, rtol=1e-12)
    assert own["logLik"] < there["logLik"]


def test_basque_nested_search_of_r_synth_stops_above_the_optimum():
    """Module 07: the predictors are the fifteen pre-period outcomes, so the
    nested search minimises the pre-period RMSE over donor weights, a convex
    problem whose unique solution (certified in
    ``test_synth_basque_equal_v_parity.py``) the equal-V fit gives. StatsPAI's
    nested search reaches it; R Synth's stops at a higher RMSE."""
    d = pd.read_csv(TESTS / "r_parity" / "data" / "07_scm.csv")
    best = sp.synth(
        d,
        outcome="gdppc",
        unit="region",
        time="year",
        treated_unit="Basque Country",
        treatment_time=1970,
        placebo=False,
    )
    wide = d.pivot(index="year", columns="region", values="gdppc")
    pre = wide[wide.index < 1970]

    def rmse(w):
        gap = pre["Basque Country"] - pre[list(w)] @ pd.Series(w)
        return float(np.sqrt(np.mean(gap**2)))

    def committed(path):
        rows = _rows(path)
        w = {k[7:]: r["estimate"] for k, r in rows.items() if k.startswith("weight_")}
        return rows["avg_post_gap"]["estimate"], rmse(w)

    w = best.model_info["weights"]
    floor = rmse(dict(zip(w["unit"], w["weight"])))
    ours, ours_rmse = committed("r_parity/results/07_scm_py.json")
    _, r_rmse = committed("r_parity/results/07_scm_R.json")
    _, stata_rmse = committed("stata_parity/results/07_scm_Stata.json")
    assert ours == pytest.approx(best.estimate, rel=1e-6)
    assert ours_rmse == pytest.approx(floor, rel=1e-9)
    assert r_rmse > floor * (1 + 1e-3)
    assert floor < stata_rmse < floor * (1 + 1e-5)
