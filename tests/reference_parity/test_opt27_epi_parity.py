"""Options of the marginal structural model and the survival g-formula against R.

Both references are composed (``_fixtures/_generate_opt27_epi.R``): ``ipwtm``
weights with ``lm`` and ``vcovCL``, and a pooled logit with ``vcovCL`` and the
delta method.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_epi_R.json").read_text(encoding="utf-8"))
KW = dict(id="id", time="t", time_varying=["l"], baseline=["v"])


@pytest.fixture(scope="module")
def long():
    return pd.read_csv(FX / "teffects_long.csv")


CASES = {
    "per_period": dict(treat="a", trim=0.05, trim_per_period=True),
    "last": dict(treat="a", outcome_rows="last"),
    "last_trimmed": dict(treat="a", outcome_rows="last", trim=0.05),
    "ml": dict(treat="ac", density_sd="ml"),
    "ml_per_period": dict(treat="ac", density_sd="ml", trim=0.05, trim_per_period=True),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_msm_options(long, case):
    fit = sp.msm(long, y="y", **KW, **CASES[case])
    np.testing.assert_allclose(
        fit.detail["estimate"], R["msm"][case]["coef"], rtol=1e-8
    )
    np.testing.assert_allclose(fit.detail["se"], R["msm"][case]["se"], rtol=1e-8)


def test_stabilized_weights_trimmed_in_each_period(long):
    w = sp.stabilized_weights(long, treat="a", trim_per_period=0.05, **KW)
    np.testing.assert_allclose(w, R["msm"]["per_period_weights"], rtol=1e-8)


@pytest.mark.parametrize(
    "case, horizon, cluster",
    [
        ("h6_household", 6, "house"),
        ("h6_person", 6, None),
        ("h12_household", None, "house"),
    ],
)
def test_survival_g_formula_horizon_and_clusters(case, horizon, cluster):
    d = pd.read_csv(FX / "opt27_gsurv.csv")
    fit = sp.gformula_survival(
        d,
        duration="dur",
        event="event",
        treat="a",
        formula="a * k + I(k**2)",
        horizon=horizon,
        id=cluster,
        time_var="k",
    )
    c = fit.curves.set_index("time").iloc[1:]
    for column, want in R["survival"][case].items():
        np.testing.assert_allclose(c[column], want, rtol=1e-7)
