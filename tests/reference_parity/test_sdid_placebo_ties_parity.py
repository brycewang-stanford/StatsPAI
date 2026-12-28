"""Rounded outcomes: ``synthdid``'s answer depends on the order of the controls.

synthdid finds its weights by Frank-Wolfe steps towards the unit with the
smallest gradient, and stops before convergence. On this integer panel (26
controls, 10 periods) two units tie, so rounding decides which one is taken
and the path that follows. Refitted by R under 40 orders of the same controls
(``_fixtures/_generate_sdid_placebo_ties_R.R``), the estimate itself moves by
1.1e-5 in relative terms. A comparison with one of those orders at 1e-6 would
test the order, not the method; what R determines is the range.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).resolve().parent / "_fixtures"
R = json.loads((_FIX / "sdid_placebo_ties_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fit():
    df = pd.read_csv(_FIX / "sdid_placebo_ties_panel.csv")
    treated = df[df["d"] == 1]
    return sp.sdid(
        df.sample(frac=1.0, random_state=0),
        outcome="y",
        unit="u",
        time="t",
        treated_unit=treated["u"].iloc[0],
        treatment_time=treated["t"].min(),
        ci_method="placebo",
        n_reps=2,
        seed=0,
    )


def test_r_itself_is_not_unique_at_the_standard():
    lo, hi = R["estimate"]
    assert R["orders"] == 40 and R["provenance"]["synthdid"] == "0.0.9"
    assert (hi - lo) / lo > 5e-6
    spread = np.subtract(R["placebo_max"], R["placebo_min"])
    assert spread.max() > 1e-5 * np.abs(R["placebo_max"]).max()


def test_our_numbers_are_among_those_of_r(fit):
    placebo = fit.model_info["placebo_distribution"].loc[R["controls"]].to_numpy()
    ours = np.r_[fit.estimate, placebo]
    lo = np.r_[R["estimate"][0], R["placebo_min"]]
    hi = np.r_[R["estimate"][1], R["placebo_max"]]
    # 1e-6 of the largest placebo: the standard, on top of R's own range.
    slack = 1e-6 * np.abs(hi).max()
    assert (ours >= lo - slack).all() and (ours <= hi + slack).all()
