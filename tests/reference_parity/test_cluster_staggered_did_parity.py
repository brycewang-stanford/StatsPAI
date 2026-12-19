"""``sp.cluster_staggered_rollout`` against R ``did`` 2.5.1 (T2).

On the cluster-period means, each cohort is compared with the
never-treated clusters, relative to the period before its first treated
one. That is ``did::att_gt(control_group = "nevertreated", base_period =
"universal", est_method = "reg")`` without covariates, run as a black box
on the same bytes (``_fixtures/cluster_staggered_data.csv``: 54 clusters of
three to six members, 9 periods, cohorts starting in periods 4 and 6;
reference by ``_generate_cluster_staggered_R.R``).

Compared at 1e-9 relative (observed 6e-15 on the estimates, 2e-14 on the
standard errors):

* the event-study effects for event times -3..4 against
  ``aggte(type = "dynamic", min_e = -3, max_e = 4)``, and the overall
  effect (their mean over event times 0..4) against its ``overall.att``.
  The three cohorts have 18 clusters each, so ``did``'s cohort-size weights
  are equal weights here;
* the bootstrap standard errors. ``sp.cluster_staggered_rollout`` resamples
  clusters 100 times from ``numpy.random.default_rng(0)``. R cannot draw
  those, so ``cluster_staggered_resamples.json`` records them, the R side
  runs ``att_gt`` on each resample and the standard deviation across
  resamples is the reference. The estimates and the standard errors are
  therefore both ``did``'s numbers on identical inputs.

Conventions the numbers depend on:

* Aggregation over cohorts is the **equal-weight** mean of ATT(g, g + e).
  ``did::aggte`` weights cohorts by size. The two coincide on the full
  sample (equal cohorts); in the resamples, where cohorts are unequal, the
  reference aggregates ``att_gt``'s group-time effects with equal weights.
* The standard error is the cluster bootstrap's, not ``did``'s analytic
  one (0.1257 for the overall effect here, against 0.1320); the fixture
  keeps the analytic value for the record.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "cluster_staggered_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(_FIX / "cluster_staggered_data.csv", float_precision="round_trip")
RESAMPLES = json.loads(
    (_FIX / "cluster_staggered_resamples.json").read_text(encoding="utf-8")
)
# differences of group means on both sides; rounding only
RTOL = 1e-9


@pytest.fixture(scope="module")
def fit():
    return sp.cluster_staggered_rollout(
        DATA,
        y="y",
        cluster="cluster",
        time="time",
        first_treat="first_treat",
        leads=3,
        lags=4,
    )


def test_fixture():
    assert REF["did"] == "2.5.1"
    assert REF["rel_time"] == REF["aggte_egt"] == list(range(-3, 5))
    # the recorded resamples are the ones the function draws
    g = np.random.default_rng(RESAMPLES["seed"])
    assert RESAMPLES["n_boot"] == 100
    assert [g.integers(0, 54, size=54).tolist() for _ in range(100)] == RESAMPLES[
        "index"
    ]


def test_event_study_equals_did_dynamic_aggregation(fit):
    es = fit.event_study
    assert es["rel_time"].tolist() == REF["aggte_egt"]
    # 1e-12 absolute for the reference period, which is 0 on both sides
    np.testing.assert_allclose(es["att"], REF["aggte_att"], rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(es["att"], REF["equal_weight"], rtol=RTOL, atol=1e-12)
    assert fit.overall_att == pytest.approx(REF["aggte_overall"], rel=RTOL)
    assert fit.n_clusters == 54


def test_event_study_is_the_equal_weight_mean_of_att_gt(fit):
    gt = pd.DataFrame(REF["att_gt"])
    gt["e"] = gt["time"] - gt["group"]
    mean = gt.groupby("e")["att"].mean()
    for _, row in fit.event_study.iterrows():
        assert row["att"] == pytest.approx(
            mean.loc[row["rel_time"]], rel=RTOL, abs=1e-12
        )


def test_bootstrap_standard_errors_equal_did_on_the_same_resamples(fit):
    np.testing.assert_allclose(
        fit.event_study["se"], REF["boot_se"], rtol=RTOL, atol=1e-12
    )
    assert fit.overall_se == pytest.approx(REF["boot_overall_se"], rel=RTOL)
    z = 1.959963984540054
    np.testing.assert_allclose(
        fit.event_study["ci_low"],
        np.asarray(REF["aggte_att"]) - z * np.asarray(REF["boot_se"]),
        rtol=RTOL,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fit.event_study["ci_high"],
        np.asarray(REF["aggte_att"]) + z * np.asarray(REF["boot_se"]),
        rtol=RTOL,
        atol=1e-12,
    )
