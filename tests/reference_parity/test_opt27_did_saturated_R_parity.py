"""``sp.wooldridge_did`` on an unbalanced panel against R.

Fixture: ``_fixtures/_generate_opt27_did_saturated_R.R``, the cohort x period
saturated regression with unit effects from ``etwfe::etwfe(ivar =,
cgroup = "never")`` + ``emfx`` and, with a covariate, from ``fixest::feols``.

Until 1.66 ``wooldridge_did`` took unit and period means off once, which is
the two-way projection on a balanced panel only: on this panel the ATT was
1.0716 where R has 1.0582.

Estimates are held to 1e-9. Standard errors from ``emfx`` are held to 5e-7:
``marginaleffects`` differentiates numerically (largest seen 1.6e-7); those
read off ``feols`` are held to 1e-9.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "opt27_did_saturated_R.json").read_text(encoding="utf-8"))

pytestmark = pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "opt27_did_panel.csv")


def _fit(df, **kw):
    kw.setdefault("cluster", "state")
    return sp.wooldridge_did(df, "y", "id", "year", "g", **kw)


def _check_atts(fit, ref):
    assert fit.n_obs == ref["n"]
    np.testing.assert_allclose(fit.estimate, ref["att"], rtol=1e-9)
    np.testing.assert_allclose(fit.se, ref["se"], rtol=5e-7)
    detail = fit.detail.sort_values("cohort")
    np.testing.assert_allclose(detail["att"], ref["att_g"], rtol=1e-9)
    np.testing.assert_allclose(detail["se"], ref["se_g"], rtol=5e-7)


@pytest.mark.parametrize("cluster", ["id", "state"])
def test_unbalanced_panel_matches_etwfe(panel, cluster):
    # emfx weights every treated row equally.
    fit = _fit(panel, cluster=cluster, cohort_weighting="treated")
    _check_atts(fit, R[cluster])


def test_periods_two_years_apart(panel):
    df = panel[panel["year"] % 2 == 1]
    df = df[df["g"].isin([0, 2005, 2007])]
    _check_atts(_fit(df, cohort_weighting="treated"), R["gaps"])


def test_covariate_cells_match_feols(panel):
    fit = _fit(panel, controls=["x1"])
    ref = R["x1"]
    assert fit.n_obs == ref["n"]
    es = fit.model_info["event_study"]
    es.index = [f"{g}_{g + e}" for g, e in zip(es["cohort"], es["rel_time"])]
    assert set(es.index) == set(ref["cell"])
    got = es.loc[ref["cell"]]
    np.testing.assert_allclose(got["estimate"], ref["b"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got["se"], ref["se"], rtol=1e-9)
