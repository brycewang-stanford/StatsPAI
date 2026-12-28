"""``sp.did_multiplegt_dyn`` with missing treatments, outcomes, covariates and
weights, against R DIDmultiplegtDYN and Stata did_multiplegt_dyn.

Fixtures: ``_fixtures/_generate_opt27_dcdh_missing_{R.R,Stata.do}``, a
discrete treatment on a panel with holes. Until 1.66 a missing treatment
counted as a change of treatment, so a group with one was a switcher in that
period: on this panel the average effect was 0.17 where the reference has 0.47.
And a row whose covariate was missing still dated the switch; the reference has
no such row.

The second panel has groups first seen after their change and changes that no
pair of consecutive rows dates. The reference uses a group of the second kind
as one not seen to switch, up to its last unchanged period; ``never_treated``
left it out (effects 3 to 8% off here). Covariates within cells left the
cells without a comparison in the slopes (1.6% on the first effect).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_dcdh_missing_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FX / "opt27_dcdh_missing_Stata.csv").set_index(["key", "name"])
OPTIONS = {
    "plain": {},
    "normalized": dict(normalized=True),
    "weights": dict(weights="w"),
    "controls": dict(controls=["x"]),
    "controls_weights": dict(controls=["x"], weights="w"),
    "cluster": dict(cluster="st"),
    "controls_cluster": dict(controls=["x"], cluster="st"),
}
UNDATED = {
    "never": dict(control="never_treated"),
    "never_controls": dict(control="never_treated", controls=["x", "x2"]),
    "cells": dict(trends_nonparam=["reg"]),
    "cells_controls": dict(trends_nonparam=["reg"], controls=["x"], weights="w"),
}
# With covariates and either clusters or cells, R and Stata, by the same
# authors, part in the standard error by less than 1%. Ours is Stata's.
SE_OF_STATA = {"controls_cluster", "cells_controls"}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FX / "opt27_dcdh_missing_panel.csv")


@pytest.fixture(scope="module")
def undated():
    return pd.read_csv(FX / "opt27_dcdh_undated_panel.csv")


def _fit(data, **kw):
    columns = dict(y="y", group="id", time="t", treatment="d")
    fit = sp.did_multiplegt_dyn(data, **columns, dynamic=2, placebo=1, **kw)
    return fit, fit.model_info["event_study"].set_index("relative_time")


# Differences of means and a small least-squares fit on both sides: 1e-9.
@pytest.mark.parametrize("key", [*OPTIONS, *UNDATED])
def test_matches_r(panel, undated, key):
    options = (OPTIONS | UNDATED)[key]
    fit, es = _fit(panel if key in OPTIONS else undated, **options)
    ref = R[key]
    effects = es.loc[[0, 1, 2]]
    np.testing.assert_allclose(effects["att"], ref["effects"]["b"], rtol=1e-9)
    np.testing.assert_allclose(es.loc[-1, "att"], ref["placebo"][0], rtol=1e-9)
    np.testing.assert_allclose(fit.estimate, ref["ate"][0], rtol=1e-9)
    if key not in SE_OF_STATA:  # held to Stata below
        np.testing.assert_allclose(effects["se"], ref["effects"]["se"], rtol=1e-9)
        np.testing.assert_allclose(es.loc[-1, "se"], ref["placebo"][1], rtol=1e-9)
        np.testing.assert_allclose(fit.se, ref["ate"][1], rtol=1e-9)
    if "weights" not in options or key in UNDATED:
        # with a missing weight R still counts the switcher, at weight zero
        assert effects["n_switchers"].tolist() == ref["effects"]["switchers"]


@pytest.mark.parametrize("key", ["plain", "controls_cluster", *UNDATED])
def test_matches_stata(panel, undated, key):
    options = (OPTIONS | UNDATED)[key]
    fit, es = _fit(panel if key in OPTIONS else undated, **options)
    ref = STATA.loc[key]
    rows = {"effect_1": 0, "effect_2": 1, "effect_3": 2, "placebo_1": -1}
    for name, k in rows.items():
        got = es.loc[k, ["att", "se"]].astype(float)  # object in pandas 2
        np.testing.assert_allclose(got, ref.loc[name], rtol=1e-9)
    np.testing.assert_allclose([fit.estimate, fit.se], ref.loc["ate"], rtol=1e-9)
    if key in SE_OF_STATA:
        gap = np.abs(es.loc[[0, 1, 2], "se"] / R[key]["effects"]["se"] - 1)
        assert 1e-5 < gap.max() < 1e-2


def test_a_change_without_a_date(undated):
    fit, _ = _fit(undated)
    assert fit.model_info["n_undated_switchers"] == 27
    # no row in period 2: the change came in 2 or in 3
    small = pd.DataFrame(
        {
            "id": [1, 1, 1, 2, 2, 2, 2],
            "t": [1, 3, 4, 1, 2, 3, 4],
            "d": [0, 1, 1] + [0] * 4,
        }
    )
    from statspai.did._dcdh_reference_sample import cut_undated_switchers

    out, n = cut_undated_switchers(small, group="id", time="t", treatment="d")
    assert n == 1 and out.loc[out["id"] == 1, "t"].tolist() == [1]


def test_which_missing_treatments_are_filled_in(panel):
    fit, _ = _fit(panel)
    info = fit.model_info
    n_missing = int(panel["d"].isna().sum())
    assert info["n_treatment_filled"] > 0 and info["n_dropped_treatment_unknown"] > 0
    assert info["n_treatment_filled"] + info["n_dropped_treatment_unknown"] == n_missing
    whole, _ = _fit(panel[panel["d"].notna()])
    assert whole.model_info["n_treatment_filled"] == 0
    # a treatment that may have begun in the missing year is not dated
    small = pd.DataFrame(
        {
            "id": np.repeat([1, 2, 3, 4], 5),
            "t": np.tile(range(1, 6), 4),
            "d": [0, np.nan, 0, 1, np.nan]  # filled: 0 and 1
            + [0, 0, np.nan, 1, 1]  # unknown: may have started in 3
            + [np.nan, 0, 0, 0, np.nan]  # unknown on both sides
            + [0, 0, 0, 0, 0],
        }
    )
    from statspai.did._dcdh_reference_sample import fill_missing_treatment

    out, filled, dropped = fill_missing_treatment(
        small, group="id", time="t", treatment="d"
    )
    assert (filled, dropped) == (2, 3)
    assert out.loc[out["id"] == 1, "d"].tolist() == [0, 0, 0, 1, 1]
    assert out.loc[out["id"] == 2, "t"].tolist() == [1, 2, 4, 5]
    assert out.loc[out["id"] == 3, "t"].tolist() == [2, 3, 4]
