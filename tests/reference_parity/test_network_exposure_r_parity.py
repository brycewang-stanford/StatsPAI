"""``sp.network_exposure`` point estimates against R ``interference`` 0.1.0.

``interference`` (GitHub ``szonszein/interference``, MIT) is the software of
the authors of the exposure-mapping estimator. Its ``estimates()`` returns
the Horvitz-Thompson and Hajek totals of the outcome under each of the four
exposure cells and each cell's effect against "no exposure". It was run as
a black box (``_fixtures/_generate_network_exposure_R.R``) on the 14-node
network of ``network_exposure_nodes.csv`` / ``network_exposure_edges.csv``.

Exposure probabilities. ``sp.network_exposure`` computes them exactly for a
Bernoulli design (binomial number of treated neighbours). The package's own
``make_exposure_prob`` estimates them from sampled assignments with additive
smoothing, so it never returns the exact values. The generator therefore
enumerates all 2^14 assignments with their Bernoulli probabilities and
hands ``estimates()`` the exact marginal and joint probabilities; the
exposure indicators still come from the package's ``make_exposure_map_AS``.

Compared, for three realised assignments and p = 0.5 and 0.3:

* the exposure cell of every unit (``c11`` = ``dir_ind1``, ``c10`` =
  ``isol_dir``, ``c01`` = ``ind1``, ``c00`` = ``no``);
* the smallest exposure probability of each cell;
* the Horvitz-Thompson mean and the Hajek mean of each cell (the package
  reports totals, ``N`` times the mean);
* the three contrasts against ``c00``.

Tolerance 1e-9 relative (observed 2e-13: the R side sums 16,384 weighted
indicator products, StatsPAI evaluates the binomial formula).

NOT compared: standard errors. The package estimates the Aronow-Samii
variance bound from joint exposure probabilities; StatsPAI reports the
dependency-graph estimator ``v'Gv / n^2`` (or its positive semidefinite
version). They are different estimators of the randomisation variance, so
the function is graded aligned on point estimates, not bit-exact.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "network_exposure_R.json").read_text(encoding="utf-8"))
NODES = pd.read_csv(_FIX / "network_exposure_nodes.csv", float_precision="round_trip")
EDGES = pd.read_csv(_FIX / "network_exposure_edges.csv")
N = len(NODES)
CELL = {"c11": "dir_ind1", "c10": "isol_dir", "c01": "ind1", "c00": "no"}
CONTRAST = {
    "direct (c10 - c00)": "isol_dir",
    "spillover (c01 - c00)": "ind1",
    "composite (c11 - c00)": "dir_ind1",
}
RTOL = 1e-9


def _adjacency():
    A = np.zeros((N, N), dtype=int)
    for a, b in zip(EDGES["from"], EDGES["to"]):
        A[a - 1, b - 1] = A[b - 1, a - 1] = 1
    return A


def _fit(case, estimator):
    with warnings.catch_warnings():
        # 14 units: the small-probability warning is expected here
        warnings.simplefilter("ignore", sp.exceptions.AssumptionWarning)
        return sp.network_exposure(
            NODES["y"].to_numpy(),
            NODES[case["z"]].to_numpy(),
            _adjacency(),
            p_treat=case["p"],
            estimator=estimator,
        )


_IDS = [f"{c['z']}-p{c['p']}" for c in REF["cases"]]


def test_fixture():
    assert REF["interference"] == "0.1.0" and len(REF["cases"]) == 6
    assert all(c["n"] == N == 14 for c in REF["cases"])


@pytest.mark.parametrize("case", REF["cases"], ids=_IDS)
def test_exposure_cells_and_probabilities(case):
    res = _fit(case, "ht")
    assert res.n_eligible == N and res.detail["exposure_probabilities"] == "exact"
    table = res.estimates.set_index("exposure")
    for cell, theirs in CELL.items():
        assert table.loc[cell, "n_at_level"] == case["exposure"].count(theirs)
        assert table.loc[cell, "min_prob"] == pytest.approx(
            min(case["prob"][f"{theirs},{theirs}"]), rel=RTOL
        )
    # the four cells as the docstring defines them (own treatment by any
    # treated neighbour) are the package's cells unit by unit
    Z = NODES[case["z"]].to_numpy()
    any_nb = (_adjacency() @ Z) > 0
    mine = [f"c{z}{int(a)}" for z, a in zip(Z, any_nb)]
    assert [CELL[m] for m in mine] == case["exposure"]


@pytest.mark.parametrize("estimator, total", [("ht", "yT_ht"), ("hajek", "yT_h")])
@pytest.mark.parametrize("case", REF["cases"], ids=_IDS)
def test_cell_means_equal_interference_estimates(case, estimator, total):
    table = _fit(case, estimator).estimates.set_index("exposure")
    for cell, theirs in CELL.items():
        assert table.loc[cell, "mean_Y(d)"] * N == pytest.approx(
            case[total][theirs], rel=RTOL
        ), cell


@pytest.mark.parametrize("estimator, tau", [("ht", "tau_ht"), ("hajek", "tau_h")])
@pytest.mark.parametrize("case", REF["cases"], ids=_IDS)
def test_contrasts_equal_interference_effects(case, estimator, tau):
    table = _fit(case, estimator).contrasts.set_index("contrast")
    for label, theirs in CONTRAST.items():
        # 1e-12 absolute: a contrast is a difference of two means of order
        # one, so its relative error is that of the means over the contrast
        assert table.loc[label, "estimate"] == pytest.approx(
            case[tau][theirs], rel=RTOL, abs=1e-12
        ), label
