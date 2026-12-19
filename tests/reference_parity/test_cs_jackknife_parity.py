"""``sp.cs_jackknife`` against R ``didjack`` and Stata ``csdidjack``.

The delete-one-cluster jackknife of a Callaway-Sant'Anna aggregate is
deterministic: drop a cluster, re-estimate, take the CV3 variance of the
replicates. The authors' two implementations therefore give numbers to
compare at machine precision, and the fixture holds them for the locked
castle-doctrine panel of Cheng and Hoekstra (2013) (50 states, 2000-2010):

* R ``didjack`` 0.1.0 (commit 818c72b7) on ``did`` 2.3.0: sixteen aggregates
  (never-treated and not-yet-treated controls, with and without population
  weights, four aggregation types);
* Stata ``csdidjack`` 0.5.2 (commit 9906b28e) on ``csdid`` 1.81: the twelve
  of those it implements (it has no event-time aggregation).

Eight of the sixteen R rows and six of the twelve Stata rows are run here
(weighted never-treated and unweighted not-yet-treated, every aggregation
type); ``tests/test_cs_jackknife_reference.py`` runs all of them.

The fixture ``tests/fixtures/cs_jackknife/castle_reference.json`` was written
by the replication scripts ``jackknife_R.R`` / ``jackknife_Stata.do`` of the
DiD paper repository and records the package versions and the SHA-256 of the
panel. ``tests/test_cs_jackknife_reference.py`` reads the same file; this
module puts the comparison where the parity index looks for it and adds the
replicate-level identity.

Tolerance: 1e-10 relative on the aggregate, its standard error and every
delete-one replicate. Both sides solve the same least-squares problems in
double precision and agree to about 4e-15; the budget only allows for another
BLAS. Stata reads the CSV ``asdouble`` (its default float storage opens a
2e-7 gap) and then shares the budget.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).resolve().parents[1] / "fixtures" / "cs_jackknife"
REF = json.loads((_FIX / "castle_reference.json").read_text(encoding="utf-8"))
RTOL = 1e-10


@lru_cache(maxsize=None)
def _fit(spec: str, agg: str):
    df = pd.read_csv(_FIX / "castle.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.cs_jackknife(
            df,
            y="l_homicide",
            g="gvar",
            t="year",
            i="sid",
            type=agg,
            estimator="reg",
            control_group=(
                "nevertreated" if spec.startswith("never") else "notyettreated"
            ),
            base_period="universal",
            weights="popwt" if spec.endswith("_wt") else None,
        )


#: Two of the four specifications (one weighted, one per control group) keep
#: this module to eight jackknives; tests/test_cs_jackknife_reference.py runs
#: all sixteen against the same fixture.
_SPECS = ("never_wt", "notyet_unw")


def _rows(side: str):
    return [
        pytest.param(row, id=f"{side}-{row['spec']}-{row['type']}")
        for row in REF[side]["rows"]
        if row["spec"] in _SPECS
    ]


def test_fixture_is_the_locked_panel_and_names_its_versions():
    digest = hashlib.sha256((_FIX / "castle.csv").read_bytes()).hexdigest()
    assert digest == REF["data_sha256"]
    assert REF["R"]["provenance"]["didjack"] == "0.1.0"
    assert len(REF["R"]["rows"]) == 16 and len(REF["Stata"]["rows"]) == 12
    assert len(_rows("R")) == 8 and len(_rows("Stata")) == 6


@pytest.mark.parametrize("row", _rows("R") + _rows("Stata"))
def test_aggregate_se_and_replicates_match_reference(row):
    jk = _fit(row["spec"], row["type"])
    assert jk.estimate == pytest.approx(row["att"], rel=RTOL)
    assert jk.se == pytest.approx(row["se"], rel=RTOL)
    assert jk.model_info["df"] == row["df"]
    np.testing.assert_allclose(
        jk.detail["att"].to_numpy(), np.asarray(row["atts"]), rtol=RTOL, atol=0
    )


@pytest.mark.parametrize("row", _rows("R"))
def test_se_is_the_cv3_variance_of_the_reference_replicates(row):
    """CV3: (G - 1) / G times the squared deviations from the full estimate."""
    reps = np.asarray(row["atts"], dtype=float)
    g = reps.size
    cv3 = np.sqrt((g - 1) / g * np.sum((reps - row["att"]) ** 2))
    assert row["se"] == pytest.approx(cv3, rel=1e-12)  # the reference's own rule
    assert _fit(row["spec"], row["type"]).se == pytest.approx(cv3, rel=RTOL)
