"""sp.survival_tmle vs R survtmle 1.1.3.9000 (method = 'hazard')."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "survival_tmle.csv")
REF = pd.read_csv(FIX / "survival_tmle_r.csv")


def _fit(i, t0):
    """Periods up to t0; survtmle's gtol = 1e-3 bounds the censoring weight."""
    d = DATA.copy()
    d.loc[d[f"t{i}"] > t0, f"e{i}"] = 0
    d[f"t{i}"] = d[f"t{i}"].clip(upper=t0)
    r = sp.survival_tmle(
        d,
        f"t{i}",
        f"e{i}",
        "a",
        ["w1", "w2"],
        outcome_learner="linear",
        propensity_learner="linear",
        censoring_learner="linear",
        n_folds=1,
        propensity_bounds=(1e-6, 1 - 1e-6),
        censoring_bound=1e-3,
        time_grid=range(1, t0 + 1),
    )
    return r.detail[r.detail["time"] == t0]


@pytest.mark.parametrize("t0", [1, 3, 5])
def test_one_event_type(t0):
    got = _fit(1, t0)
    got = got[got["quantity"] == "survival"].set_index("arm")
    ref = REF[(REF["case"] == "one") & (REF["t0"] == t0)].set_index("arm")
    n = len(DATA)
    # 5e-7: both sides iterate until the mean influence function is small
    # (survtmle stops at 1e-9 or after 40 steps, the glm fits at 1e-8)
    np.testing.assert_allclose(1 - got["estimate"], ref["est"], atol=5e-7)
    # survtmle divides the variance by n, not by n - 1
    np.testing.assert_allclose(got["se"] * np.sqrt((n - 1) / n), ref["se"], rtol=1e-6)


@pytest.mark.parametrize("t0", [1, 3, 5])
def test_two_event_types(t0):
    """The targeting steps split the two hazards differently: the estimates
    agree to a tenth of a standard error, the standard errors to 0.1 percent."""
    got = _fit(2, t0)
    got = got[got["quantity"] == "cuminc"].set_index(["arm", "cause"])
    ref = REF[(REF["case"] == "two") & (REF["t0"] == t0)].set_index(["arm", "cause"])
    got = got.loc[ref.index]
    assert (np.abs(got["estimate"] - ref["est"]) < 0.1 * ref["se"]).all()
    n = len(DATA)
    np.testing.assert_allclose(got["se"] * np.sqrt((n - 1) / n), ref["se"], rtol=1e-3)
