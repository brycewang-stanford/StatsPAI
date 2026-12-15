"""``sp.did_multiplegt_dyn(parity="stata")`` on panels with holes.

Stata ``did_multiplegt_dyn`` and R ``DIDmultiplegtDYN`` 2.3.4 drop a group
that has lost its switch period (no unswitched group with its starting
treatment is observed then) and is back at its starting treatment when
controls reappear. ``parity="stata"`` applies that rule; the default keeps the group
as a control until it switches. Panel 1 also has a group whose switch is not
dated (the row before it is missing), which Stata keeps; R 2.3.4 counts two
more switchers than Stata at the second effect of that panel, so only panels
2 and 3 are compared with R.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "dcdh_holes.csv")
REF = {
    "stata": pd.read_csv(FIX / "dcdh_holes_Stata.csv"),
    "r": pd.read_csv(FIX / "dcdh_holes_R.csv"),
}
# Stata keeps the outcome differences in float storage: 1e-7 of outcomes of
# order one. R works in double.
ATOL = {"stata": 5e-7, "r": 1e-10}
HORIZON = {"Effect_1": 0, "Effect_2": 1, "Placebo_1": -1, "Placebo_2": -2}


def _fit(panel, data=DATA, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.did_multiplegt_dyn(
            data[data.panel == panel],
            "y",
            group="g",
            time="t",
            treatment="d",
            dynamic=1,
            placebo=2,
            **kw,
        )


@pytest.mark.parametrize(
    "panel, program",
    [(1, "stata"), (2, "stata"), (3, "stata"), (2, "r"), (3, "r")],
)
def test_parity_sample_rule(panel, program):
    fit = _fit(panel, parity="stata")
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = REF[program]
    seen = 0
    for row in ref[ref.panel == panel].itertuples():
        if row.name == "Av_tot_eff":
            got = (fit.estimate, fit.se)
        else:
            h = HORIZON[row.name]
            got = (es.loc[h, "att"], es.loc[h, "se"])
            if h >= 0:
                assert es.loc[h, "n_switchers"] == row.n_switchers
        np.testing.assert_allclose(got, (row.b, row.se), rtol=0, atol=ATOL[program])
        seen += 1
    assert seen >= 4


def test_parity_is_the_default_without_the_listed_groups():
    for panel, dropped in ((1, 13), (2, 28), (3, 13)):
        fit = _fit(panel, parity="stata")
        listed = fit.model_info["groups_reference_drops"]
        assert listed == [dropped]
        # the default keeps it, and a switcher that only it can be matched with
        kept = _fit(panel).model_info
        assert kept["groups_reference_drops"] == listed and kept["parity"] is None
        by_hand = _fit(panel, DATA[~DATA.g.isin(listed)])
        np.testing.assert_allclose(fit.estimate, by_hand.estimate, rtol=1e-12)
        np.testing.assert_allclose(fit.se, by_hand.se, rtol=1e-12)
        assert by_hand.model_info["groups_reference_drops"] == []


def test_parity_changes_nothing_without_holes():
    rng = np.random.default_rng(4)
    rows = [
        (1, g, t, d, 0.3 * t + d + rng.normal())
        for g in range(30)
        for t in range(1, 8)
        for d in [int(t >= 2 + g % 8) * (1 + (t > 5))]
    ]
    full = pd.DataFrame(rows, columns=["panel", "g", "t", "d", "y"])
    a, b = _fit(1, full), _fit(1, full, parity="stata")
    assert a.estimate == b.estimate and a.se == b.se


def test_parity_with_trends_nonparam_uses_the_cells():
    """Two stacked copies of a panel in separate cells: the same groups go."""
    one = DATA[DATA.panel == 2].assign(cell=0)
    two = one.assign(cell=1, g=one.g + 100)
    both = pd.concat([one, two], ignore_index=True)
    fit = _fit(2, both, parity="stata", trends_nonparam=["cell"])
    listed = _fit(2).model_info["groups_reference_drops"]
    assert fit.model_info["groups_reference_drops"] == [
        *listed,
        *[g + 100 for g in listed],
    ]
    np.testing.assert_allclose(
        fit.estimate, _fit(2, parity="stata").estimate, rtol=1e-12
    )


def test_parity_name_is_checked():
    with pytest.raises(MethodIncompatibility, match="parity must be"):
        _fit(1, parity="sas")
