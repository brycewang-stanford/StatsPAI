"""``sp.functional_form_test`` and ``sp.distributional_did`` for every 2x2
estimator, against R ``didFF`` 0.1.0 (``did`` 2.5.1, ``DRDID`` 1.3.0) and
Stata ``csdid`` 1.81 run on the indicator of each bin.

Data: 200 units over five years, shuffled rows, string units, two covariates
that move the cohort choice (``_fixtures/_generate_didff_dr_data.py``).

R (``_generate_didff_dr_R.R``) covers the panel, the rows as repeated
cross-sections, the unbalanced panel after dropping the incomplete units
(``full``) and with all rows (``none``), each with ``dr``, ``ipw``, ``reg``,
``drimp`` and Abadie's IPW, with and without covariates; then weights, other
aggregations, anticipation, missing values and a panel without never-treated
units, complete and with incomplete units. The authors' function is run
unchanged except that it also returns the standard errors, the statistic, and
the standard error ``did::aggte`` reports for the same bin.

The two standard errors of R differ where some units do not enter the
estimate: didFF divides by the units with a nonzero influence function, did by
all of them. ``variance_convention='didff'`` is the first. The default is the
second, which is also that of Stata ``csdid``; there only ``estimator='dr'``
with covariates on unmatched rows needs ``variance_convention='reference'``.

Tolerances: relative 1e-7 against R, 1e-6 against Stata, whose tilting and
logit iterations stop earlier (largest seen 3e-10 and 4e-8). Shares below
1e-10 are zero. One case needs 1e-6 against R (``STOPPING_RULE``).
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
STATA = pd.read_csv(FIX / "didff_dr_Stata.csv", keep_default_na=False)
EDGES = [-10, -1, 0.5, 2, 12]
# An effect of 0.00064, the difference of cells near 0.1, is 2.2e-10 away from R
# (3.3e-7 relative). R's glm stops at epsilon = 1e-8: the formula of Sant'Anna
# and Zhao evaluated in R gives R's number to 1e-16 with that epsilon and ours
# to 1e-16 with 1e-14.
STOPPING_RULE = {"nobody_never_full|dr|x": 1e-6}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "didff_dr_panel.csv")


def _call(panel, key):
    """Data and options of one case of the R script."""
    sample, estimator, cov = key.split("|")
    data = panel
    options = dict(i="unit", estimator=estimator, variance_convention="delta")
    options["x"] = ["x1", "x2"] if cov == "x" else None
    if sample.startswith("missing"):
        data = data.assign(y=data["y_na"], x1=data["x1_na"])
    if sample == "early":
        data = data.assign(y=data["y_early"], g=data["g_early"])
    incomplete = ["full", "none", "none_w"]
    if sample.startswith("nobody_never"):
        data = data[data["g"] > 0]
        options["control_group"] = "notyettreated"
        incomplete += [s for s in (sample,) if "_full" in s or "_none" in s]
    if sample in incomplete:
        data = data[data["keep"] == 1]
    unmatched = "rows" in sample or "none" in sample
    if "rows" in sample:
        options.update(i="row", panel=False)
    elif "none" in sample:
        options["balance"] = "none"
    else:
        options["balance"] = "full"
    if unmatched and estimator == "dr" and cov == "x":
        options["variance_convention"] = "reference"
    if sample in ("panel_w", "rows_w"):
        options["control_group"] = "notyettreated"
    if sample.endswith("_w"):
        options["weights"] = "w_row" if sample == "rows_w" else "w"
    if sample.endswith("zero"):
        options["weights"] = "w_zero"
    if sample.endswith("_anticipation"):
        options["anticipation"] = 1
    aggregation = sample.split("_")[-1]
    if aggregation in ("simple", "dynamic", "calendar"):
        options["aggregation"] = aggregation
    if aggregation == "late":
        options.update(aggregation="dynamic", min_e=2)
    return data, options


def _fit(function, data, options, **more):
    if function is sp.functional_form_test:
        more["n_sims"] = 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(data, "y", g="g", t="year", **options, **more)


def _close(got, want, rtol):
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-10)


@pytest.mark.parametrize("key", list(R))
def test_implied_density_matches_didff(panel, key):
    data, options = _call(panel, key)
    options["variance_convention"] = "didff"
    fit = _fit(sp.functional_form_test, data, options, n_bins=6)
    ref = R[key]["didff"]
    _close(fit.table["implied_density"], ref["estimate"], 1e-7)
    _close(fit.table["se"], ref["se"], 1e-7)
    _close(fit.statistic, ref["statistic"], 1e-7)
    assert fit.n_units == ref["n_units"]


@pytest.mark.parametrize("key", list(R))
def test_distributional_effects_match_distdd(panel, key):
    data, options = _call(panel, key)
    options["variance_convention"] = "didff"
    fit = _fit(sp.distributional_did, data, options, n_bins=6)
    ref = R[key]["distdd"]
    _close(fit.table["estimate"], ref["estimate"], STOPPING_RULE.get(key, 1e-7))
    _close(fit.table["se"], ref["se"], 1e-7)
    assert fit.n_units == ref["n_units"]


@pytest.mark.parametrize("key", list(R))
def test_standard_errors_match_did_aggte(panel, key):
    data, options = _call(panel, key)
    test = _fit(sp.functional_form_test, data, options, n_bins=6)
    effects = _fit(sp.distributional_did, data, options, n_bins=6)
    _close(test.table["se"], R[key]["didff"]["did_se"], 1e-7)
    _close(effects.table["se"], R[key]["distdd"]["did_se"], 1e-7)


@pytest.mark.parametrize("estimator", ["dr", "drimp"])
def test_units_of_weight_zero_change_nothing(panel, estimator):
    options = dict(i="unit", estimator=estimator, x=["x1", "x2"], weights="w_zero")
    options["binpoints"] = EDGES
    everyone = _fit(sp.functional_form_test, panel, options)
    weighted = _fit(sp.functional_form_test, panel[panel["w_zero"] > 0], options)
    assert everyone.n_units < panel["unit"].nunique()
    _close(everyone.table["se"], weighted.table["se"], 1e-9)
    _close(everyone.statistic, weighted.statistic, 1e-9)


@pytest.mark.parametrize("convention", ["delta", "reference"])
def test_convention_is_the_one_of_callaway_santanna(panel, convention):
    # doubly robust on rows: the two differ, and each bin's standard error is
    # the one of aggte on the bin indicator
    options = dict(i="row", panel=False, x=["x1", "x2"], estimator="dr")
    options["variance_convention"] = convention
    fit = _fit(sp.distributional_did, panel, options, binpoints=EDGES)
    for row in fit.table.itertuples():
        inside = (panel["y"] > row.bin_lower) & (panel["y"] <= row.bin_upper)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = sp.callaway_santanna(
                panel.assign(y=inside.astype(float)), "y", g="g", t="year", **options
            )
            group = sp.aggte(cs, type="group", bstrap=False, cband=False)
        _close(row.estimate, group.estimate, 1e-9)
        _close(row.se, group.se, 1e-9)


def test_unknown_convention_is_refused(panel):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="variance_conv"):
        _fit(
            sp.distributional_did,
            panel,
            dict(i="unit", variance_convention="r"),
            n_bins=6,
        )


@pytest.mark.parametrize(
    "arguments, key",
    [
        ("", "full|dr|none"),
        (", allow_unbalanced_panel = TRUE", "none|dr|none"),
    ],
)
def test_translated_call_gives_the_numbers_of_r(panel, arguments, key):
    call = sp.from_r(
        "distDD(data = d, yname = 'y', tname = 'year', idname = 'unit',"
        f" gname = 'g', nbins = 6{arguments})"
    )
    assert call["complete"]
    fit = _fit_translated(call, panel[panel["keep"] == 1])
    _close(fit.table["estimate"], R[key]["distdd"]["estimate"], 1e-7)
    _close(fit.table["se"], R[key]["distdd"]["se"], 1e-7)


def _fit_translated(call, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eval(call["python_code"], {"sp": sp, "df": data})


_CSDID = {
    "dripw": "dr",
    "drimp": "drimp",
    "reg": "reg",
    "stdipw": "ipw",
    "ipw": "ipw_abadie",
}


@pytest.mark.parametrize("function", ["dd", "ff"])
@pytest.mark.parametrize("cov", ["none", "x"])
@pytest.mark.parametrize("method", list(_CSDID))
@pytest.mark.parametrize("aggregation", ["simple", "calendar"])
def test_panel_matches_csdid_on_the_bin_indicators(
    panel, aggregation, method, cov, function
):
    ref = STATA.query(
        "sample == 'panel' and method == @method and cov == @cov"
        " and agg == @aggregation and fn == @function"
    ).sort_values("bin")
    assert len(ref) == 4
    options = dict(
        i="unit",
        estimator=_CSDID[method],
        x=["x1", "x2"] if cov == "x" else None,
        aggregation=aggregation,
        balance="pair",
    )
    name, column = {
        "dd": (sp.distributional_did, "estimate"),
        "ff": (sp.functional_form_test, "implied_density"),
    }[function]
    fit = _fit(name, panel, options, binpoints=EDGES)
    _close(fit.table[column], ref["b"].astype(float), 1e-6)
    _close(fit.table["se"], ref["se"].astype(float), 1e-6)


@pytest.mark.parametrize("function", ["dd", "ff"])
@pytest.mark.parametrize("method", ["dripw", "drimp"])
@pytest.mark.parametrize("sample", ["late", "zero", "pair", "rows"])
def test_part_of_the_units_matches_csdid(panel, sample, method, function):
    # units that do not enter the estimate: cohorts without a second year of
    # treatment, weights of zero, units without the needed pair of periods,
    # rows of a year that no cell uses
    ref = STATA.query(
        "sample == @sample and agg == 'simple'"
        if sample != "late"
        else "sample == 'panel' and agg == 'late'"
    )
    ref = ref.query("method == @method and fn == @function").sort_values("bin")
    assert len(ref) == 4
    data = panel
    options = dict(i="unit", x=["x1", "x2"], aggregation="simple")
    options["estimator"] = _CSDID[method]
    if sample == "late":
        options.update(aggregation="dynamic", min_e=2, max_e=2)
    if sample == "zero":
        options["weights"] = "w_zero"
    if sample in ("pair", "rows"):
        data = data[data["g"].isin([0, 2003]) & (data["year"] <= 2003)]
    if sample == "pair":
        data = data[data["keep"] == 1]
        options["balance"] = "pair"
    if sample == "rows":
        options.update(i="row", panel=False, weights="w_row")
        options["variance_convention"] = "reference"
    name, column = {
        "dd": (sp.distributional_did, "estimate"),
        "ff": (sp.functional_form_test, "implied_density"),
    }[function]
    fit = _fit(name, data, options, binpoints=EDGES)
    assert fit.n_units < data[options["i"]].nunique()
    _close(fit.table[column], ref["b"].astype(float), 1e-6)
    _close(fit.table["se"], ref["se"].astype(float), 1e-6)
