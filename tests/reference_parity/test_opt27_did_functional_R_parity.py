"""Options of ``sp.functional_form_test`` and ``sp.distributional_did`` that no
earlier fixture ran, against R ``didFF`` 0.1.0 / ``did`` 2.5.1.

Fixture: ``_fixtures/_generate_opt27_did_functional_R.R`` on the unbalanced
panel ``opt27_did_panel.csv``: Abadie's IPW (``DRDID::ipw_did_panel`` handed to
didFF as ``est_method``), one period of anticipation, the rows as a repeated
cross-section, and all units kept although some periods are missing.

Without ``allow_unbalanced_panel`` did drops every unit that misses a period
and ``sp.callaway_santanna`` (``balance='pair'``) only drops it from the cells
it cannot enter, so those two cases use the units seen in all nine periods.
``variance_convention='didff'`` sets didFF's divisor of the standard errors, the
number of units that enter the estimate. The doubly robust estimator with
covariates is in ``test_didff_doubly_robust_parity.py``.

Seven bins: with five, the outcome (two decimals) has values on an edge, and
the last bit of the edge decides their bin.

Deterministic on both sides; the propensity scores are logits iterated to
their optimum. Densities, estimates and standard errors to 1e-8 absolute
(they are shares; largest seen 3e-11).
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
R = json.loads((FIX / "opt27_did_functional_R.json").read_text(encoding="utf-8"))

CASES = {
    "abadie": dict(x=["xc"], estimator="ipw_abadie"),
    "anticipation": dict(anticipation=1),
    "unbalanced": dict(allow_unbalanced_panel=True, x=["xc"], estimator="reg"),
    "unbalanced_w": dict(
        allow_unbalanced_panel=True, weights="w", control_group="notyettreated"
    ),
    "rows": dict(panel=False, x=["xc"], estimator="ipw"),
    "rows_anticipation": dict(panel=False, anticipation=1, weights="wt"),
}


@pytest.fixture(scope="module")
def panel():
    df = pd.read_csv(FIX / "opt27_did_panel.csv").dropna(subset=["y"])
    return df.assign(row=np.arange(len(df)))


def _run(function, panel, key):
    if key in ("abadie", "anticipation"):
        panel = panel[panel.groupby("id")["year"].transform("size") == 9]
    unit = "row" if CASES[key].get("panel") is False else "id"
    with warnings.catch_warnings():
        # Two small cells of the panel make did, and sp.callaway_santanna,
        # warn about few treated units.
        warnings.simplefilter("ignore")
        return function(
            panel,
            "y",
            g="g",
            t="year",
            i=unit,
            n_bins=7,
            variance_convention="didff",
            **CASES[key],
        )


def _numbers(values):
    return np.array([float(v) for v in values])


@pytest.mark.parametrize("key", list(CASES))
def test_implied_density_matches_didff(panel, key):
    fit = _run(sp.functional_form_test, panel, key)
    want = _numbers(R["didff"][key]["implied_density"])
    np.testing.assert_allclose(fit.table["implied_density"], want, rtol=0, atol=1e-8)


@pytest.mark.parametrize("key", list(CASES))
def test_distributional_effects_match_distdd(panel, key):
    fit = _run(sp.distributional_did, panel, key)
    ref = R["distdd"][key]
    for column, name in (("estimate", "estimates"), ("se", "se")):
        name = name if name in ref else f"test.{name}"
        np.testing.assert_allclose(
            fit.table[column], _numbers(ref[name]), rtol=0, atol=1e-8
        )
