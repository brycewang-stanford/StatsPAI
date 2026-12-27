"""Reference periods, frozen covariates, placebo contrasts and dose grids.

Fixture: ``_fixtures/_generate_opt27_did_cells_R.R``.

* ``sp.harvest_did(reference=-2)``: every cell against
  ``DRDID::reg_did_panel`` on the two outcomes and the comparison group of the
  cell. ``did::att_gt`` cannot run it: with one period of anticipation it also
  drops the cohorts treated next period from the comparison group.
* ``sp.did_timevarying_covariates(baseline_offset=-2)``: the cells of
  ``DRDID::reg_did_panel`` with the covariate read two periods before
  treatment.
* ``sp.did_few_treated(covariates=)``: Conley and Taber's coefficient from
  ``fixest::feols`` and the contrast of each comparison state from its
  residuals.
* ``sp.cgs_continuous_did(dose_grid=)`` against ``contdid::cont_did(dvals=)``.

All are linear algebra on both sides: 1e-9.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "opt27_did_cells_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "opt27_did_panel.csv").dropna(subset=["y"])


HARVEST = dict(unit="id", time="year", outcome="y", horizons=[-3, -1, 0, 1])


def test_harvest_with_an_earlier_reference_period(panel):
    fit = sp.harvest_did(panel, cohort="g", reference=-2, **HARVEST)
    ours = fit.detail.sort_values(["cohort", "t2"]).reset_index(drop=True)
    ref = pd.DataFrame(R["harvest"]).sort_values(["g", "t"])
    ref = ref[ref["t"].isin(range(2001, 2010))].reset_index(drop=True)
    assert ours[["cohort", "t2"]].to_numpy().tolist() == ref[["g", "t"]].values.tolist()
    np.testing.assert_array_equal(ours["n_treated"], ref["n_treated"])
    np.testing.assert_array_equal(ours["n_treated"] + ours["n_control"], ref["n"])
    np.testing.assert_allclose(ours["att"], ref["att"], rtol=1e-9)
    np.testing.assert_allclose(ours["se"], ref["se"], rtol=1e-9)


def test_harvest_reads_the_cohort_from_the_treatment(panel):
    a = sp.harvest_did(panel, cohort="g", **HARVEST)
    # A unit whose first treated year is missing would get a later cohort.
    whole = panel[panel.groupby("id")["year"].transform("size") == 9]
    b = sp.harvest_did(whole, treat="d", **HARVEST)
    b0 = sp.harvest_did(whole, cohort="g", **HARVEST)
    never = panel.assign(g=panel["g"].astype(object).where(panel["g"] > 0, "never"))
    c = sp.harvest_did(never, cohort="g", never_value="never", **HARVEST)
    assert (b.estimate, b.se) == (b0.estimate, b0.se)
    assert (c.estimate, c.se) == (a.estimate, a.se)


def _frozen(panel, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # small cells
        return sp.did_timevarying_covariates(
            panel,
            "y",
            unit="id",
            time="year",
            cohort="g",
            covariates=["x1"],
            vce="analytic",
            **kw,
        )


def test_covariates_read_two_periods_before_treatment(panel):
    fit = _frozen(panel, baseline_offset=-2, aggregation="simple")
    ours = fit.detail.sort_values(["cohort", "time"]).reset_index(drop=True)
    ref = pd.DataFrame(R["frozen"]).sort_values(["g", "t"]).reset_index(drop=True)
    assert ours["cohort"].tolist() == ref["g"].tolist()
    assert ours["time"].tolist() == ref["t"].tolist()
    np.testing.assert_array_equal(ours["n_treated"] + ours["n_control"], ref["n"])
    np.testing.assert_allclose(ours["att_gt"], ref["att"], rtol=1e-9)
    np.testing.assert_allclose(ours["se_gt"], ref["se"], rtol=1e-9)
    weight = ref["n_treated"] / ref["n_treated"].sum()
    np.testing.assert_allclose(fit.estimate, weight @ ref["att"], rtol=1e-9)


def test_frozen_covariates_never_treated_code(panel):
    a = _frozen(panel)
    b = _frozen(panel.assign(g=panel["g"].replace(0, 9999)), never_value=9999)
    assert (a.estimate, a.se) == (b.estimate, b.se)


def test_multiplier_standard_error_is_the_spread_of_weighted_influence(panel):
    """Random weights on the influence function whose norm is the analytic
    standard error: 4,000 draws put it within 4 Monte Carlo errors (4.5%)."""
    analytic = _frozen(panel).se
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drawn = sp.did_timevarying_covariates(
            panel,
            "y",
            unit="id",
            time="year",
            cohort="g",
            covariates=["x1"],
            vce="multiplier",
            n_boot=4000,
            seed=3,
        ).se
    assert abs(drawn / analytic - 1) < 4 / np.sqrt(2 * 4000)


def test_conley_taber_with_a_covariate():
    states = pd.read_csv(FIX / "did_few_treated_fp_panel.csv")
    states["size"] = np.log(states["P_jt"])
    fit = sp.did_few_treated(
        states, "employed", "state", "year", "DD", covariates=["size"]
    )
    ref = R["few"]
    np.testing.assert_allclose(fit.estimate, ref["b"], rtol=1e-9)
    # Conley and Taber's code takes the residuals of the fitted model, which
    # imposes the estimate itself as the null.
    kw = dict(covariates=["size"], null_value=fit.estimate)
    fit = sp.did_few_treated(states, "employed", "state", "year", "DD", **kw)
    draws = fit.detail.set_index("groups")["w"].loc[ref["state"]]
    np.testing.assert_allclose(draws, ref["W"], rtol=1e-9, atol=1e-13)


@pytest.fixture(scope="module")
def dosed():
    return pd.read_csv(FIX / "contdid_two_period_panel.csv")


DOSE = dict(y="Y", dose="D", time="time_period", unit="id", cohort="G")


def test_curve_on_a_dose_grid(dosed):
    ref = R["dose"]
    fit = sp.cgs_continuous_did(
        dosed, num_knots=2, dose_grid=ref["grid"], control_group="notyettreated", **DOSE
    )
    np.testing.assert_allclose(fit.att_d, ref["att_d"], rtol=1e-9)
    np.testing.assert_allclose(fit.acrt_d, ref["acrt_d"], rtol=1e-9)
    by_knots = sp.cgs_continuous_did(
        dosed, knots=list(fit.knots), dose_grid=ref["grid"], **DOSE
    )
    np.testing.assert_allclose(by_knots.att_d, ref["att_d"], rtol=1e-9)


def test_not_yet_treated_units_join_the_comparison(dosed):
    """In period 2 a cohort treated in period 3 is as good as never treated."""
    later = dosed[(dosed["G"] == 0)]["id"].unique()[:200]
    g = dosed["G"].mask(dosed["id"].isin(later), 3)
    d = dosed["D"].mask(dosed["id"].isin(later), 0.5)
    grid = [0.1, 0.5, 0.9]  # the default grid follows the doses in the data
    fit = sp.cgs_continuous_did(
        dosed.assign(G=g, D=d), control_group="notyettreated", dose_grid=grid, **DOSE
    )
    base = sp.cgs_continuous_did(dosed, dose_grid=grid, **DOSE)
    np.testing.assert_allclose(fit.att_d, base.att_d, rtol=1e-12)
    assert fit.overall_acrt == pytest.approx(base.overall_acrt, rel=1e-12)
