"""Pre-trend, honest-DiD and balance options no earlier fixture ran.

Fixture: ``_fixtures/_generate_opt27_did_pretests_R.R``.

* ``sp.pretrends_test(sigma=)`` and ``sp.pretrends_slope_for_power(
  test='joint')`` against base R (``pchisq`` with a noncentrality), on the
  leads of HonestDiD's ``BCdata_EventStudy``. R's ``pretrends`` has the
  coefficient-by-coefficient test only.
* ``sp.did_balance`` for a chosen cohort, base and comparison period and
  comparison group against ``cobalt::col_w_smd`` and, weighted,
  ``stats::cov.wt``.
* arguments that pass a sensitivity analysis on: ``window``, ``breakdown``,
  ``num_pre_periods``, ``event_times`` and the C-F breakdown value are held to
  the call they stand for, which other files compare with HonestDiD.

Closed forms: 1e-9. The slope is a root both programs bracket to the last
bits: 1e-9.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "opt27_did_pretests_R.json").read_text(encoding="utf-8"))
BC = json.loads((FIX / "honest_did_options_R.json").read_text(encoding="utf-8"))[
    "inputs"
]["bc"]
BETA, SIGMA, TIMES = np.array(BC["betahat"]), np.array(BC["sigma"]), BC["times"]
K = sum(t < 0 for t in TIMES)


def test_joint_wald_from_moments():
    out = sp.pretrends_test(BETA, sigma=SIGMA, event_times=TIMES)
    np.testing.assert_allclose([out["statistic"], out["pvalue"]], R["wald"], rtol=1e-9)
    by_number = sp.pretrends_test(BETA, sigma=SIGMA, num_pre_periods=K)
    assert by_number["pvalue"] == out["pvalue"]


@pytest.mark.parametrize("key,power,alpha", [("half", 0.5, 0.05), ("eighty", 0.8, 0.1)])
def test_slope_for_the_joint_test(key, power, alpha):
    out = sp.pretrends_slope_for_power(
        BETA,
        sigma=SIGMA,
        event_times=TIMES,
        target_power=power,
        alpha=alpha,
        test="joint",
    )
    np.testing.assert_allclose(out["slope"], R["slope"][key], rtol=1e-9)


@pytest.mark.parametrize("group", ["nevertreated", "notyettreated"])
def test_balance_of_a_chosen_cohort_and_periods(group):
    panel = pd.read_csv(FIX / "opt27_did_panel.csv")
    ref = pd.DataFrame(R["balance"])
    ref = ref[ref["group"] == group].set_index(["variable", "panel"])
    fit = sp.did_balance(
        panel,
        ["x1", "wt", "xc"],
        g="g",
        t="year",
        i="id",
        weights="w",
        cohort=2005,
        base_period=2002,
        comparison_period=2006,
        control_group=group,
        threshold=0.1,
    )
    got = fit.table.set_index(["covariate", "panel"])
    checked = 0
    for key, want in ref.iterrows():
        if key == ("xc", "changes"):
            # Constant within units: 0/0 in cobalt, no imbalance here.
            assert got.loc[key, "norm_diff"] == 0
            continue
        for column in (
            "norm_diff",
            "w_mean_treated",
            "w_mean_comparison",
            "w_norm_diff",
        ):
            assert got.loc[key, column] == pytest.approx(want[column], rel=1e-9)
        assert bool(got.loc[key, "flagged"]) == (abs(want["w_norm_diff"]) > 0.1)
        checked += 1
    assert checked == 5


def _moments(**kw):
    kw.setdefault("honestdid_method", "Conditional")
    kw.setdefault("method", "relative_magnitude")
    return sp.honest_did_from_moments(BETA, SIGMA, m_grid=[0.5, 1.0], **kw)


def test_window_keeps_the_event_times_inside_it():
    keep = [k for k, t in enumerate(TIMES) if -4 <= t <= 1]
    cut = sp.honest_did_from_moments(
        BETA[keep],
        SIGMA[np.ix_(keep, keep)],
        event_times=[TIMES[k] for k in keep],
        m_grid=[0.5, 1.0],
        method="relative_magnitude",
        honestdid_method="Conditional",
    )
    windowed = _moments(event_times=TIMES, window=(-4, 1))
    pd.testing.assert_frame_equal(windowed, cut)


@pytest.mark.slow  # two bisections over inverted tests, minutes
def test_breakdown_flag_only_adds_the_breakdown_value():
    off, on = (_moments(event_times=TIMES, breakdown=b) for b in (False, True))
    np.testing.assert_array_equal(off.to_numpy(), on.to_numpy())
    assert "breakdown_m" not in off.attrs or off.attrs["breakdown_m"] is None
    direct = sp.breakdown_m(
        BETA,
        method="relative_magnitude",
        honestdid_method="Conditional",
        sigma=SIGMA,
        event_times=TIMES,
    )
    assert on.attrs["breakdown_m"] == direct


def test_breakdown_from_the_number_of_leads():
    kw = dict(method="smoothness", honestdid_method="FLCI", sigma=SIGMA)
    assert sp.breakdown_m(BETA, num_pre_periods=K, **kw) == sp.breakdown_m(
        BETA, event_times=TIMES, **kw
    )


@pytest.mark.slow
def test_cf_breakdown_is_where_the_cf_set_first_holds_zero():
    m_star = sp.breakdown_m(
        BETA,
        method="smoothness",
        honestdid_method="C-F",
        sigma=SIGMA,
        event_times=TIMES,
    )
    assert np.isfinite(m_star) and m_star > 0
    table = sp.honest_did_from_moments(
        BETA,
        SIGMA,
        event_times=TIMES,
        method="smoothness",
        honestdid_method="C-F",
        m_grid=[0.0, 0.5 * m_star, 0.997 * m_star, 1.003 * m_star],
    )
    assert table["rejects_zero"].tolist() == [True, True, True, False]


def test_sensitivity_rr_takes_event_times():
    kw = dict(sigma=SIGMA, Mbar=[0.5], honestdid_method="Conditional")
    a = sp.sensitivity_rr(BETA, event_times=TIMES, **kw)
    b = sp.sensitivity_rr(BETA, num_pre_periods=K, l_vec="average", **kw)
    c = sp.honest_did_from_moments(
        BETA,
        SIGMA,
        event_times=TIMES,
        m_grid=[0.5],
        method="relative_magnitude",
        honestdid_method="Conditional",
        l_vec=np.full(len(TIMES) - K, 1 / (len(TIMES) - K)),
    )
    np.testing.assert_allclose(a.ci_lower, b.ci_lower, rtol=1e-12)
    np.testing.assert_allclose(a.ci_lower, c["ci_lower"], rtol=1e-12)
    np.testing.assert_allclose(a.ci_upper, c["ci_upper"], rtol=1e-12)
