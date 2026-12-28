"""The rows that ``sp.functional_form_test`` and ``sp.distributional_did`` cut
into bins, against R ``didFF`` 0.1.0 on ``did`` 2.5.1.

didFF hands the data to ``did::pre_process_did`` first and cuts what is left.
The panel holds an extreme outcome on a row whose covariate is missing
(``y_na``, ``x1_na``) and another one on a unit treated in the first year
(``y_early``, ``g_early``). Neither row enters an ATT(g, t), so neither may set
the edges of the bins.

Fixture: ``_fixtures/_generate_didff_dr_R.R``. The improved doubly robust
estimator has one variance convention, so these cases need no switch.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "didff_dr_R.json").read_text(encoding="utf-8"))
KEYS = dict(g="g", t="year", i="unit", n_bins=6, estimator="drimp")
CASES = {
    "missing_none": (
        dict(y="y_na", x1="x1_na"),
        dict(allow_unbalanced_panel=True),
    ),
    "early": (dict(y="y_early", g="g_early"), {}),
    "nobody_never": ({}, dict(control_group="notyettreated")),
}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "didff_dr_panel.csv")


def _data(panel, key):
    columns, options = CASES[key]
    data = panel.assign(**{new: panel[old] for new, old in columns.items()})
    if key == "nobody_never":
        data = data[data["g"] > 0]
    return data, options


def _upper_edges(ref):
    return [float(level.split(",")[1].rstrip("]")) for level in ref["level"]]


@pytest.mark.parametrize("key", list(CASES))
@pytest.mark.parametrize(
    "function, name, column",
    [
        (sp.functional_form_test, "didff", "implied_density"),
        (sp.distributional_did, "distdd", "estimate"),
    ],
)
def test_bins_are_cut_from_the_rows_the_estimator_uses(
    panel, key, function, name, column
):
    data, options = _data(panel, key)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = function(data, "y", x=["x1", "x2"], **KEYS, **options)
    ref = R[f"{key}|drimp|x"][name]
    np.testing.assert_allclose(fit.table["level"], _upper_edges(ref), rtol=1e-12)
    np.testing.assert_allclose(fit.table[column], ref["estimate"], rtol=1e-9)
    np.testing.assert_allclose(fit.table["se"], ref["se"], rtol=1e-9)


@pytest.mark.parametrize("x", ["x1", "~ x1 + I(x2**2)"])
def test_rows_with_a_missing_value_are_left_out_with_a_warning(panel, x):
    data = panel.assign(y=panel["y_na"], x1=panel["x1_na"])
    used = data.dropna(subset=["y", "x1"])
    keys = dict(KEYS, x=x, allow_unbalanced_panel=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sp.distributional_did(data, "y", **keys)
        dropped_by_hand = sp.distributional_did(used, "y", **keys)
    assert any("dropped" in str(w.message) for w in caught)
    assert fit.diagnostics["n_rows_missing"] == len(data) - len(used)
    pd.testing.assert_frame_equal(fit.table, dropped_by_hand.table)


FUNCTIONS = pytest.mark.parametrize(
    "function", [sp.functional_form_test, sp.distributional_did], ids=["ff", "dd"]
)


def _with_warnings(function, data, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = function(data, "y", x=["x1", "x2"], **KEYS, **options)
    return fit, [str(w.message) for w in caught]


@FUNCTIONS
def test_rows_without_a_weight_are_counted_and_announced(panel, function):
    data = panel.assign(w=panel["w"].where(panel["row"] % 29 != 0))
    n_gone = int(data["w"].isna().sum())
    options = dict(weights="w", balance="none")
    fit, said = _with_warnings(function, data, **options)
    by_hand, quiet = _with_warnings(function, data.dropna(subset=["w"]), **options)
    assert n_gone == 34
    assert [m for m in said if f"dropped {n_gone} of {len(data)} rows" in m]
    assert fit.diagnostics["n_rows_missing"] == n_gone
    assert not [m for m in quiet if "dropped" in m]
    assert by_hand.diagnostics["n_rows_missing"] == 0
    pd.testing.assert_frame_equal(fit.table, by_hand.table)


@FUNCTIONS
@pytest.mark.parametrize("nobody_never", [False, True])
def test_units_dropped_by_balance_full_are_announced_once(
    panel, function, nobody_never
):
    data = panel[panel["keep"] == 1]
    options = {}
    years = 5
    if nobody_never:
        # 2005 is not used, so a unit that misses only 2005 is complete
        data = data[data["g"] > 0]
        options["control_group"] = "notyettreated"
        years = 4
    seen = data[data["year"] <= 2000 + years].groupby("unit")["year"].nunique()
    gone = int((seen < years).sum())
    fit, said = _with_warnings(function, data, balance="full", **options)
    assert 0 < gone < len(seen)
    expected = f"balance='full' dropped {gone} of {len(seen)} units"
    assert len([m for m in said if expected in m]) == 1
    assert fit.diagnostics["n_units_unbalanced"] == gone
    assert fit.n_units <= len(seen) - gone
    pair, quiet = _with_warnings(function, data, balance="pair", **options)
    assert pair.diagnostics["n_units_unbalanced"] == 0
    assert not [m for m in quiet if "balance='full'" in m]


def test_no_untreated_period_is_refused(panel):
    data = panel[panel["g"] > 0].assign(g=2001)
    with pytest.raises(sp.exceptions.DataInsufficient, match="from the first period"):
        sp.functional_form_test(data, "y", **KEYS)


@pytest.mark.parametrize(
    "function", [sp.functional_form_test, sp.distributional_did], ids=["ff", "dd"]
)
def test_dates_give_the_numbers_of_years(panel, function):
    dates = panel.assign(
        year=pd.to_datetime(panel["year"].astype(str), format="%Y"),
        g=pd.to_datetime(
            panel["g"].where(panel["g"] > 0).astype("Int64").astype("string"),
            format="%Y",
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        years = function(panel, "y", x=["x1", "x2"], **KEYS)
        dated = function(dates, "y", x=["x1", "x2"], **KEYS)
    np.testing.assert_allclose(dated.table["se"], years.table["se"], rtol=1e-12)
    np.testing.assert_allclose(
        dated.table.iloc[:, 3], years.table.iloc[:, 3], rtol=1e-12
    )
