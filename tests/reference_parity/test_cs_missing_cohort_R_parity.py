"""Never-treated units with a missing cohort vs R ``did`` 2.5.1.

R takes the code 0 (or ``Inf``) for never-treated units; ``sp`` documents a
missing value as a third code. The castle-doctrine panel has 29 states with an
empty ``effyear``. R gets them as 0, ``sp`` as they are, on repeated
cross-sections and on an unbalanced panel. Same numbers to rounding error.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning

FIX = pathlib.Path(__file__).parent / "_fixtures"
KEYS = dict(y="l_homicide", g="effyear", t="year", i="sid")
R = json.loads((FIX / "cs_missing_cohort_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def castle():
    return pd.read_csv(FIX / "cs_missing_cohort.csv")


@pytest.mark.parametrize("group", ["nevertreated", "notyettreated"])
@pytest.mark.parametrize("design", ["cross_section", "unbalanced"])
def test_missing_cohort_is_the_code_zero_of_r_did(castle, design, group):
    ref = R[design][group]
    if design == "cross_section":
        data, options = castle, {"panel": False}
    else:
        data = castle.drop(castle.index[[3, 40, 77]])
        options = {"allow_unbalanced_panel": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.callaway_santanna(
            data, control_group=group, base_period="varying", **KEYS, **options
        )
    np.testing.assert_allclose([fit.estimate, fit.se], [ref["att"], ref["se"]], 1e-9)
    ours = fit.detail.set_index(["group", "time"])[["att", "se"]]
    cells = pd.MultiIndex.from_arrays([ref["g"], ref["t"]])
    np.testing.assert_allclose(ours.loc[cells, "att"], ref["att_gt"], atol=1e-9)
    np.testing.assert_allclose(ours.loc[cells, "se"], ref["se_gt"], rtol=1e-7)


def test_rows_with_a_missing_cohort_are_counted_and_a_mixture_is_reported(castle):
    n_missing = int(castle["effyear"].isna().sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.callaway_santanna(castle, **KEYS)
        zero = sp.callaway_santanna(castle.fillna({"effyear": 0}), **KEYS)
    assert fit.model_info["n_rows_missing_cohort"] == n_missing > 0
    assert zero.model_info["n_rows_missing_cohort"] == 0
    # both codes in one column: a missing value may be an unknown date
    never = castle.loc[castle["effyear"].isna(), "sid"].unique()
    mixed = castle.copy()
    mixed.loc[mixed["sid"].isin(never[:10]), "effyear"] = 0
    with pytest.warns(AssumptionWarning, match="rows have a missing 'effyear'"):
        sp.callaway_santanna(mixed, **KEYS)
