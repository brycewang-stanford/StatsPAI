"""``sp.bjs_pretrend_joint`` against R ``didimputation`` 0.5.1 on identical
resamples.

The statistic is a Wald test of the pre-treatment leads whose covariance is
a cluster bootstrap of the imputation estimator. No package offers that
test, but every part of it is deterministic once the resamples are known:
``_generate_bjs_pretrend_boot_data.py`` records the clusters that
``numpy.random.default_rng(seed)`` draws, ``_generate_bjs_pretrend_boot_R.R``
refits ``didimputation::did_imputation(pretrends = -3:-1)`` on each of the
120 resamples, and the covariance, the Wald form and the chi-squared
p-value are base R's on those refits. Two cases: units as clusters, and 16
regions of three units.

Compared at 1e-8 relative: the leads on the full data (observed 2e-14), the
bootstrap covariance (4e-15), the statistic and the p-value (2e-10). The
last two carry the 1e-10 relative ridge with which StatsPAI stabilises the
inverse, which is what the tolerance allows for.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "data": "bjs_pretrend_boot_data.csv",
    "draws": "bjs_pretrend_boot_draws.json",
    "R": "bjs_pretrend_boot_R.json",
}
DATA = pd.read_csv(_FIX / FILES["data"])
DRAWS = json.loads((_FIX / FILES["draws"]).read_text(encoding="utf-8"))
REF = json.loads((_FIX / FILES["R"]).read_text(encoding="utf-8"))
COLS = dict(y="y", group="unit", time="time", first_treat="first")
RTOL = 1e-8


def _fit(data, **kw):
    with warnings.catch_warnings():
        # few treated clusters: the design is small on purpose
        warnings.simplefilter("ignore")
        return sp.did_imputation(data, horizon=list(range(-3, 3)), **COLS, **kw)


def _joint(fit, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.bjs_pretrend_joint(fit, data, **COLS, **kw)


def _leads(fit):
    es = fit.model_info["event_study"]
    return es.loc[es["relative_time"] < 0, "att"].to_numpy()


@pytest.mark.parametrize("case", sorted(DRAWS))
def test_the_recorded_clusters_are_the_ones_drawn(case):
    rec = DRAWS[case]
    ids = pd.Index(DATA[rec["cluster"]].unique())
    rng = np.random.default_rng(rec["seed"])
    drawn = [
        rng.choice(ids, size=len(ids), replace=True).tolist()
        for _ in range(rec["n_boot"])
    ]
    assert drawn == rec["picks"]


@pytest.mark.parametrize("case", sorted(DRAWS))
def test_joint_test_equals_didimputation_on_the_same_resamples(case):
    rec, ref = DRAWS[case], REF[case]
    fit = _fit(DATA, cluster=rec["cluster"])
    # 1e-10: the larger side of R's own demeaning tolerance (1e-11)
    np.testing.assert_allclose(_leads(fit), REF["estimate"], rtol=1e-10)
    out = _joint(
        fit, DATA, cluster=rec["cluster"], n_boot=rec["n_boot"], seed=rec["seed"]
    )
    assert out["n_boot"] == rec["n_boot"] and out["df"] == ref["df"] == 3
    np.testing.assert_allclose(out["pre_cov"], ref["cov"], rtol=RTOL)
    assert out["statistic"] == pytest.approx(ref["statistic"], rel=RTOL)
    assert out["pvalue"] == pytest.approx(ref["pvalue"], rel=RTOL)


def test_the_statistic_does_not_depend_on_the_unit_of_the_outcome():
    """A Wald statistic is scale free. Until 1.60.0 a fixed 1e-10 was added
    to every variance, which turned 0.497 into 0.044 at a unit of 1e-5."""
    stat = {}
    for unit in (1.0, 1e-6):
        data = DATA.assign(y=DATA["y"] * unit)
        stat[unit] = _joint(_fit(data), data, n_boot=20, seed=3)["statistic"]
    assert stat[1e-6] == pytest.approx(stat[1.0], rel=RTOL)


def test_the_covariance_belongs_to_the_leads_that_are_tested():
    """In-sample leads are residual averages, with a variance three times
    smaller than the default leads' here. The analytic cluster-robust
    standard errors of the same fit are the yardstick: 48 clusters and 100
    draws leave the bootstrap within 30% of them, while the default leads'
    covariance, used until 1.60.0, is 2.5 to 4 times as large."""
    fit = _fit(DATA, pretrend_method="in-sample")
    es = fit.model_info["event_study"]
    se = es.loc[es["relative_time"] < 0, "se"].to_numpy()
    out = _joint(fit, DATA, n_boot=100, seed=5)
    np.testing.assert_allclose(np.sqrt(np.diag(out["pre_cov"])), se, rtol=0.3)


def test_a_refit_that_is_another_estimator_is_refused():
    data = DATA.assign(x=np.sin(np.arange(len(DATA))))
    fit = _fit(data, controls=["x"])
    with pytest.raises(MethodIncompatibility, match="does not return the leads"):
        _joint(fit, data, n_boot=20, seed=1)
    out = _joint(fit, data, controls=["x"], n_boot=20, seed=1)
    assert out["df"] == 3
