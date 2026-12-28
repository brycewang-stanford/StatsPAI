"""``sp.aggte(balance_e=)`` against R ``did`` when periods are not one unit apart.

A cohort is kept when the last period is at least ``balance_e`` after its first
treatment, on the calendar. The earlier rule asked for a cell at every integer
event time from 0 to ``balance_e``: biennial data raised for any positive value
and unevenly spaced years kept too few cohorts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
PANEL = pd.read_csv(FIX / "aggte_balance_e_panel.csv")
R = pd.read_csv(FIX / "aggte_balance_e_R.csv")
CASES = list(R.groupby(["design", "anticipation", "balance_e"]).groups)


def _fit(design, anticipation):
    return sp.callaway_santanna(
        PANEL[PANEL["design"] == design],
        y="y",
        g="g",
        t="year",
        i="id",
        control_group="notyettreated",
        anticipation=anticipation,
        base_period="varying",
        estimator="reg",
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("design,anticipation,balance_e", CASES)
def test_balance_e_matches_did(design, anticipation, balance_e):
    ref = R[
        (R["design"] == design)
        & (R["anticipation"] == anticipation)
        & (R["balance_e"] == balance_e)
    ].sort_values("e")
    got = sp.aggte(
        _fit(design, anticipation),
        type="dynamic",
        balance_e=int(balance_e),
        bstrap=False,
        cband=False,
    )
    table = got.detail.sort_values("relative_time")
    assert table["relative_time"].tolist() == ref["e"].tolist()
    np.testing.assert_allclose(table["att"], ref["att"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(table["se"], ref["se"], rtol=1e-9)
    np.testing.assert_allclose(got.estimate, ref["overall_att"].iloc[0], rtol=1e-9)
    np.testing.assert_allclose(got.se, ref["overall_se"].iloc[0], rtol=1e-9)
