"""``sp.influence_functions`` / ``sp.aggte_from_influence`` against R ``did``.

Reference: ``_fixtures/cs_influence_R.json``, written by
``_fixtures/_generate_cs_influence_R.R`` (R 4.5.2, did 2.5.1) on the bundled
Cheng-Hoekstra castle panel, the same CSV bytes this test reads::

    att_gt(yname = "l_homicide", tname = "year", idname = "sid",
           gname = "gvar", control_group = "nevertreated", est_method = "dr",
           base_period = "universal", bstrap = FALSE)

The fixture holds ``att_gt``'s influence-function matrix (``inffunc``, one
row per unit, one column per group-time cell) and ``did::aggte`` of every
type. Two things are compared:

* the export: every entry of the exported influence function equals R's
  entry for the same unit and cell;
* the round trip: ``sp.aggte_from_influence`` on the exported frame (also
  after a CSV round trip) returns ``did::aggte``'s overall and per-cell
  estimates and analytic standard errors.

Conventions. R lists the base period ``t = g - 1`` as a cell with ATT 0, no
standard error and a zero influence function; StatsPAI leaves it out. R's
rows follow its preprocessed data (sorted by cohort, then unit), so the
fixture carries the unit of each row. Not covered: covariates, repeated
cross-sections, clustering above the unit, the multiplier bootstrap.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_HERE = Path(__file__).resolve().parent
_FIXTURE = _HERE / "_fixtures" / "cs_influence_R.json"
_CSV = _HERE.parents[1] / "src" / "statspai" / "datasets" / "data" / "castle_2013.csv"

#: Observed worst gaps (macOS arm64, 2026-12-20): 2.2e-14 absolute on an
#: influence-function entry (entries are up to 6.6 in magnitude), 7e-16
#: relative on an aggregate or its standard error. 1e-10 leaves room for
#: another BLAS's summation order in the doubly robust regressions.
ATOL_IF = 1e-10
RTOL = 1e-10

_KEY = {"dynamic": "relative_time", "group": "group", "calendar": "time"}
_AGG = {
    "simple": ("simple", {}),
    "dynamic": ("dynamic", {}),
    "group": ("group", {}),
    "calendar": ("calendar", {}),
    "dynamic_m3_4": ("dynamic", {"min_e": -3, "max_e": 4}),
}


@pytest.fixture(scope="module")
def ref():
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rif():
    df = pd.read_csv(_CSV, float_precision="round_trip")
    df["gvar"] = df["effyear"].fillna(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = sp.callaway_santanna(
            df,
            y="l_homicide",
            g="gvar",
            t="year",
            i="sid",
            control_group="nevertreated",
        )
    return sp.influence_functions(cs)


def _se(result) -> float:
    se = result.std_errors
    return float(se.iloc[0]) if hasattr(se, "iloc") else float(se)


def test_fixture_is_the_declared_reference(ref):
    assert ref["_meta"]["did"] == "2.5.1"
    assert len(ref["unit"]) == 50 and len(ref["inffunc"]) == 55


def test_exported_influence_functions_equal_r_inffunc(ref, rif):
    wide = rif.pivot(index="unit", columns=["group", "time"], values="influence")
    att = rif.drop_duplicates(["group", "time"]).set_index(["group", "time"])["att"]
    n_cells = 0
    for g, t, r_att, r_col in zip(
        ref["group"], ref["time"], ref["att"], ref["inffunc"]
    ):
        r_col = np.asarray(r_col, dtype=float)
        if t == g - 1:
            # R's universal base period: a zero cell StatsPAI does not list.
            assert (g, t) not in wide.columns
            assert r_att == 0 and not r_col.any()
            continue
        n_cells += 1
        ours = wide[(g, t)].loc[ref["unit"]].to_numpy()
        np.testing.assert_allclose(ours, r_col, rtol=0, atol=ATOL_IF)
        assert att[(g, t)] == pytest.approx(r_att, rel=RTOL, abs=1e-14)
    assert n_cells == wide.shape[1] == 50


def test_cell_standard_errors_follow_from_the_export(ref, rif):
    """se(g, t) = sqrt(mean(psi^2) / n), R's analytic standard error."""
    n = rif["unit"].nunique()
    se = np.sqrt(
        rif.groupby(["group", "time"])["influence"].agg(lambda v: (v**2).mean()) / n
    )
    for g, t, r_se in zip(ref["group"], ref["time"], ref["se"]):
        if t != g - 1:
            assert se[(g, t)] == pytest.approx(r_se, rel=RTOL)


@pytest.mark.parametrize("case", sorted(_AGG))
def test_aggte_from_influence_matches_r_aggte(ref, rif, case, tmp_path):
    agg_type, kwargs = _AGG[case]
    want = ref["aggte"][case]
    path = tmp_path / "rif.csv"
    rif.to_csv(path, index=False)
    for source in (rif, path):
        out = sp.aggte_from_influence(
            source, type=agg_type, bstrap=False, cband=False, **kwargs
        )
        assert float(out.estimate) == pytest.approx(want["overall_att"], rel=RTOL)
        assert _se(out) == pytest.approx(want["overall_se"], rel=RTOL)
        if agg_type == "simple":
            continue
        got = out.detail.set_index(_KEY[agg_type])
        n_cells = 0
        for e, r_att, r_se in zip(want["egt"], want["att_egt"], want["se_egt"]):
            if r_se is None:
                # the base event time: 0 with no standard error in R
                assert e == -1 and r_att == 0 and e not in got.index
                continue
            n_cells += 1
            assert float(got.loc[e, "att"]) == pytest.approx(r_att, rel=RTOL, abs=1e-14)
            assert float(got.loc[e, "se"]) == pytest.approx(r_se, rel=RTOL)
        assert n_cells == len(got)
