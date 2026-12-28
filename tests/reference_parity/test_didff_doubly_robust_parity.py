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
units. The authors' function is run unchanged except that it also returns the
standard errors and the statistic.

Only ``estimator='dr'`` with covariates on unmatched rows needs
``variance_convention='reference'``; every other case is run with the default.

Tolerances: relative 1e-7 against R, 1e-6 against Stata, whose tilting and
logit iterations stop earlier (largest seen 3e-10 and 4e-8). Shares below
1e-10 are zero.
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
#: Part of the units do not enter these estimates.
PARTIAL = ("late", "rows_late", "zero", "rows_zero")
FULL_USE = [key for key in R if key.split("|")[0] not in PARTIAL]
EDGES = [-10, -1, 0.5, 2, 12]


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
    if sample.startswith("nobody_never"):
        data = data[data["g"] > 0]
    if sample in ("full", "none", "none_w"):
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
    if sample in ("panel_w", "rows_w", "nobody_never", "nobody_never_rows"):
        options["control_group"] = "notyettreated"
    if sample.endswith("_w"):
        options["weights"] = "w_row" if sample == "rows_w" else "w"
    if sample.endswith("zero"):
        options["weights"] = "w_zero"
    if sample == "rows_anticipation":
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


@pytest.mark.parametrize("key", FULL_USE)
def test_implied_density_matches_didff(panel, key):
    data, options = _call(panel, key)
    fit = _fit(sp.functional_form_test, data, options, n_bins=6)
    ref = R[key]["didff"]
    _close(fit.table["implied_density"], ref["estimate"], 1e-7)
    _close(fit.table["se"], ref["se"], 1e-7)
    _close(fit.statistic, ref["statistic"], 1e-7)
    assert fit.n_units == ref["n_units"]


@pytest.mark.parametrize("key", FULL_USE)
def test_distributional_effects_match_distdd(panel, key):
    data, options = _call(panel, key)
    fit = _fit(sp.distributional_did, data, options, n_bins=6)
    ref = R[key]["distdd"]
    _close(fit.table["estimate"], ref["estimate"], 1e-7)
    _close(fit.table["se"], ref["se"], 1e-7)
    assert fit.n_units == ref["n_units"]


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
