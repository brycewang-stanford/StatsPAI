"""``sp.cohort_anchored_event_study`` point estimates against R ``did``.

For each cohort ``g`` and relative time ``k`` the function takes the change
in the mean outcome from period ``g - 1`` to ``g + k`` for cohort ``g`` minus
the same change for the never-treated units, then averages over cohorts with
cohort-size weights at each ``k``; the headline is the unweighted mean over
``k >= 0``. On a balanced panel without covariates that is exactly

    att_gt(control_group = "nevertreated", base_period = "universal",
           est_method = "reg")  ->  aggte(type = "dynamic", min_e, max_e)

of Callaway and Sant'Anna's R package, which
``_fixtures/_generate_cohort_anchored_R.R`` runs as a black box on the first
48 units of ``_fixtures/design_robust_es_data.csv`` (cohorts first treated
at 4, 6 and 8 plus never-treated units, 10 periods).

What is and is not compared
---------------------------
* Event-time estimates and the headline: compared, relative 1e-10.
* Standard errors: not compared as parity. ``did`` reports the analytic
  influence-function standard error; this function reports the standard
  deviation of a cluster bootstrap (``n_boot`` draws, fixed seed), which is
  random by construction and has no reference to pin. Measured once on
  2026-12-20 with the default 200 draws: the ratio to R's analytic standard
  error was between 0.92 and 1.05 on every event time of four panels (this
  one, the full 150-unit file with unit and with state clusters, and
  ``mpdta``). One test below repeats that screen on the 48-unit panel with
  a bound stated in advance; the others run with a small ``n_boot`` to stay
  fast and assert only what does not depend on it.
* Unbalanced panels: not covered. ``did`` then switches to its repeated
  cross-section estimator; this function keeps differences of cell means.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
REF = json.loads((_FIX / "cohort_anchored_R.json").read_text(encoding="utf-8"))
CASES = REF["cases"]

# Differences of cell means and a weighted average of them on both sides:
# observed gap 4e-15. 1e-10 covers summation order on another platform.
RTOL = 1e-10
_KW = dict(y="y", treat="g", time="t", id="id")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    with open(_FIX / "design_robust_es_data.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    df = pd.DataFrame(
        {name: [float(r[j]) for r in rows[1:]] for j, name in enumerate(rows[0])}
    )
    for col in ("id", "st", "t", "g"):
        df[col] = df[col].astype(int)
    return df[df["id"] <= 48].reset_index(drop=True)


@pytest.fixture(scope="module")
def fits(panel) -> dict:
    return {
        cid: sp.cohort_anchored_event_study(
            panel,
            leads=case["leads"],
            lags=case["lags"],
            cluster=case["cluster"],
            n_boot=4,
            **_KW,
        )
        for cid, case in CASES.items()
    }


def test_reference_versions_are_recorded():
    assert REF["_meta"]["did"] == "2.5.1"
    assert REF["_meta"]["R"].startswith("R version 4.5.2")
    assert sorted(CASES) == ["sub_l1_g5_state", "sub_w2"]


@pytest.mark.parametrize("cid", sorted(CASES))
def test_panel_is_the_one_r_used(panel, cid):
    assert panel["id"].nunique() == CASES[cid]["n_units"] == 48
    assert len(panel) == 48 * 10  # balanced: the equivalence needs it


@pytest.mark.parametrize("cid", sorted(CASES))
def test_event_time_estimates_match_did_aggte_dynamic(fits, cid):
    case = CASES[cid]
    es = fits[cid].model_info["event_study"]
    assert es["rel_time"].tolist() == case["rel_time"]
    np.testing.assert_allclose(es["att"], case["att"], rtol=RTOL, atol=1e-13)


@pytest.mark.parametrize("cid", sorted(CASES))
def test_headline_matches_did_overall_att(fits, cid):
    assert fits[cid].estimate == pytest.approx(CASES[cid]["overall_att"], rel=RTOL)


def test_reference_period_is_exactly_zero_as_in_did(fits):
    """Universal base period: relative time -1 is the normalisation."""
    es = fits["sub_w2"].model_info["event_study"].set_index("rel_time")
    ref = dict(zip(CASES["sub_w2"]["rel_time"], CASES["sub_w2"]["att"]))
    assert es.loc[-1, "att"] == 0.0 == ref[-1]


def test_point_estimates_do_not_depend_on_the_cluster_or_n_boot(panel, fits):
    """The cluster and ``n_boot`` only enter the bootstrap."""
    other = sp.cohort_anchored_event_study(
        panel, leads=2, lags=2, cluster="st", n_boot=2, **_KW
    )
    a = fits["sub_w2"].model_info["event_study"]["att"].to_numpy()
    b = other.model_info["event_study"]["att"].to_numpy()
    assert np.array_equal(a, b)
    assert other.estimate == fits["sub_w2"].estimate


def test_cluster_may_name_the_unit_column(panel, fits):
    """``cluster='id'`` is the default spelled out; it used to raise."""
    explicit = sp.cohort_anchored_event_study(
        panel, leads=2, lags=2, cluster="id", n_boot=4, **_KW
    )
    default = fits["sub_w2"]
    assert explicit.estimate == default.estimate
    # Same clusters, same seed, same draws: the bootstrap is identical too.
    assert explicit.se == default.se


def test_bootstrap_se_screen_against_did_analytic_se(panel):
    """A screen (S), not parity: one 200-draw bootstrap against R's formula.

    Bound stated before looking at this panel's ratios: the standard
    deviation of 200 draws has a Monte Carlo error of about 5%, and with 12
    units per cohort the bootstrap and the influence-function standard error
    need not agree better than that. A ratio outside [0.8, 1.25] would mean
    a different variance, not noise. Observed here: 0.97 to 1.04.
    """
    case = CASES["sub_w2"]
    fit = sp.cohort_anchored_event_study(panel, leads=2, lags=2, **_KW)
    es = fit.model_info["event_study"].set_index("rel_time")
    for k, se_r in zip(case["rel_time"], case["se_analytic"]):
        if se_r is None:  # the normalised reference period
            assert es.loc[k, "se"] == 0.0
            continue
        assert 0.8 <= es.loc[k, "se"] / se_r <= 1.25, k
    assert 0.8 <= fit.se / case["overall_se_analytic"] <= 1.25


@pytest.mark.parametrize("bad", [1, 0, 2.5])
def test_n_boot_must_be_an_integer_of_at_least_two(panel, bad):
    with pytest.raises(sp.MethodIncompatibility, match="n_boot"):
        sp.cohort_anchored_event_study(panel, leads=1, lags=1, n_boot=bad, **_KW)
