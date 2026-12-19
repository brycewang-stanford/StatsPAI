"""``sp.cardinality_match`` against R ``designmatch::cardmatch`` (optimum size).

``sp.cardinality_match`` keeps every treated unit and selects the largest
set of controls whose covariate means are within ``smd_tolerance`` standard
deviations of the treated means. ``designmatch::cardmatch`` selects
equal-sized sets from both arms, so in general it solves another program.
With ``mom = list(covs, tols, targets)`` and the targets set to the means
of all treated units, its control side is the same program, and the two
optimal sizes coincide whenever the optimum is smaller than the treated
group (and that many treated units lie within the tolerance of their own
mean, which holds in the fixture: cardmatch returns as many treated units
as controls).

Fixture: eight cells of ``_fixtures/cardinality_match_data.csv`` (120
treated, 60 to 100 shifted controls, tolerances 0.02 to 0.2), solved by
designmatch 0.5.5 with GLPK in exact mode
(``_generate_cardinality_match_R.R`` -> ``cardinality_match_R.json``).

Compared: the optimal number of matched controls, an integer, exactly. The
set attaining it is not unique (and the effect estimate depends on the
set), so sets are not compared; instead each side's set is checked against
the other's constraints: designmatch's controls satisfy StatsPAI's balance
constraint and have StatsPAI's size, and vice versa. Standard errors are
not part of the comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "cardinality_match_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "cardinality_match_data.csv")
COVS = ["x1", "x2"]
CELLS = {c["cell"]: c for c in REF["cells"]}


def _cell(k: int) -> pd.DataFrame:
    return DATA[DATA.cell == k].reset_index(drop=True).assign(y=0.0)


@pytest.fixture(scope="module")
def fits():
    out = {}
    for k, ref in CELLS.items():
        out[k] = sp.cardinality_match(
            _cell(k), "t", "y", COVS, smd_tolerance=float(ref["tol"])
        )
    return out


def test_fixture_is_in_the_regime_where_the_programs_coincide():
    for ref in CELLS.values():
        assert ref["n_matched"] == ref["obj"] < ref["n_treated"]
        assert ref["max_gap_over_tol"] <= 1.0 + 1e-9


@pytest.mark.parametrize("k", sorted(CELLS))
def test_optimal_size_equals_cardmatch(fits, k):
    assert fits[k].n_matched_pairs == CELLS[k]["n_matched"]


@pytest.mark.parametrize("k", sorted(CELLS))
def test_tolerances_are_the_ones_given_to_cardmatch(k):
    """StatsPAI's tolerance is smd_tolerance x the SD of the whole sample
    with divisor n: the vector passed to cardmatch."""
    s = _cell(k)
    tol = CELLS[k]["tol"] * s[COVS].to_numpy().std(axis=0)
    np.testing.assert_allclose(tol, CELLS[k]["tols"], rtol=1e-12)
    np.testing.assert_allclose(
        s.loc[s.t == 1, COVS].mean().to_numpy(), CELLS[k]["targets"], rtol=1e-12
    )


@pytest.mark.parametrize("k", sorted(CELLS))
def test_each_sides_set_is_feasible_for_the_other(fits, k):
    s, ref = _cell(k), CELLS[k]
    tols = np.asarray(ref["tols"])
    target = np.asarray(ref["targets"])
    theirs = s.iloc[np.asarray(ref["control_rows"]) - 1]
    assert (theirs.t == 0).all()
    # 1e-9 relative slack: both solvers work to a feasibility tolerance
    assert np.all(np.abs(theirs[COVS].mean().to_numpy() - target) <= tols * (1 + 1e-9))
    bal = fits[k].balance
    assert (bal["|SMD|"] <= ref["tol"] * (1 + 1e-9)).all()
