"""Never-treated units may be coded 0, missing or infinite.

``sp.callaway_santanna`` documents the three as the same thing. Its repeated
cross-section and unbalanced-panel estimators dropped the rows with a missing
cohort before they read it, so the comparison group was gone: with
``control_group='notyettreated'`` the castle-doctrine effect came out as -0.036
instead of 0.109, without a word. ``sp.design_robust_event_study`` lost them in
the same way, and four other estimators refused the data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

CODES = {"zero": 0.0, "missing": np.nan, "infinite": np.inf}


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    n, periods = 90, 8
    g = rng.choice([4.0, 6.0, 0.0], size=n)
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(n), periods),
            "t": np.tile(np.arange(1, periods + 1), n),
            "g": np.repeat(g, periods),
            "s": np.repeat(rng.integers(0, 2, n), periods),
            "x": rng.normal(size=n * periods),
        }
    )
    effect = np.where((df["g"] > 0) & (df["t"] >= df["g"]), 1.0, 0.0)
    df["y"] = (
        np.repeat(rng.normal(size=n), periods)
        + 0.2 * df["t"]
        + effect * (1 + df["s"])
        + rng.normal(size=len(df))
    )
    return df


COLUMNS = {"y": "y", "time": "t", "id": "i"}
CALLS = {
    "cs_repeated_cross_sections": lambda d: sp.callaway_santanna(
        d, y="y", g="g", t="t", i="i", panel=False
    ),
    "cs_not_yet_treated": lambda d: sp.callaway_santanna(
        d, y="y", g="g", t="t", i="i", panel=False, control_group="notyettreated"
    ),
    "cs_unbalanced": lambda d: sp.callaway_santanna(
        d.drop(d.index[[3, 40, 77]]),
        y="y",
        g="g",
        t="t",
        i="i",
        allow_unbalanced_panel=True,
        control_group="notyettreated",
    ),
    "design_robust": lambda d: sp.design_robust_event_study(d, treat="g", **COLUMNS),
    "cohort_anchored": lambda d: sp.cohort_anchored_event_study(
        d, treat="g", n_boot=20, **COLUMNS
    ),
    "misclassified": lambda d: sp.did_misclassified(d, treat="g", **COLUMNS),
    "ddd": lambda d: sp.ddd_heterogeneous(
        d, y="y", unit="i", time="t", cohort="g", subgroup="s", se="analytic"
    ),
    "ddd_not_yet_treated": lambda d: sp.ddd_heterogeneous(
        d,
        y="y",
        unit="i",
        time="t",
        cohort="g",
        subgroup="s",
        se="analytic",
        control_group="notyettreated",
    ),
    "time_varying": lambda d: sp.did_timevarying_covariates(
        d, y="y", unit="i", time="t", cohort="g", covariates=["x"], n_boot=20, seed=1
    ),
    "wooldridge": lambda d: sp.wooldridge_did(
        d, y="y", group="i", time="t", first_treat="g"
    ),
    "twfe_decomposition": lambda d: sp.twfe_decomposition(
        d, y="y", group="i", time="t", first_treat="g"
    ),
}


@pytest.mark.parametrize("call", sorted(CALLS))
def test_the_three_codes_give_one_answer(panel, call):
    fits = {}
    for name, code in CODES.items():
        d = panel.assign(g=panel["g"].where(panel["g"] > 0, code))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[name] = CALLS[call](d)
        # the caller's frame keeps its coding
        assert d["g"].isna().any() == (name == "missing")
    want = fits["zero"]
    assert want.se > 0
    for name in ("missing", "infinite"):
        np.testing.assert_allclose(
            [fits[name].estimate, fits[name].se], [want.estimate, want.se], rtol=1e-12
        )


def test_the_density_test_bins_over_the_never_treated_too(panel):
    tables = [
        sp.functional_form_test(
            panel.assign(g=panel["g"].where(panel["g"] > 0, code)),
            y="y",
            g="g",
            t="t",
            i="i",
            random_state=1,
        ).table["implied_density"]
        for code in CODES.values()
    ]
    np.testing.assert_allclose(tables[1], tables[0], rtol=1e-12)
    np.testing.assert_allclose(tables[2], tables[0], rtol=1e-12)


def test_the_repeated_cross_section_effect_is_that_of_the_panel():
    """On a balanced panel both estimators have the same point estimate."""
    df = sp.datasets.castle_doctrine()
    assert df["effyear"].isna().any()
    keys = dict(y="l_homicide", g="effyear", t="year", i="sid")
    keys["control_group"] = "notyettreated"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.callaway_santanna(df, **keys)
        b = sp.callaway_santanna(df, panel=False, **keys)
    np.testing.assert_allclose(a.estimate, b.estimate, rtol=1e-12)
