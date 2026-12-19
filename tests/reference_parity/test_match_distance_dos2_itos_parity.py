"""``sp.match_distance`` against R ``DOS2`` and ``iTOS`` (Rosenbaum), T2.

Same bytes on both sides: ``_fixtures/match_distance_data.csv`` (60 units,
16 treated, written by ``_generate_match_distance_data.py``). The reference
matrices are in ``_fixtures/match_distance_R.json``, written by
``_generate_match_distance_R.R`` with DOS2 0.5.2 and iTOS 1.0.3 (GPL-2, run
as black boxes). Every documented term type is compared entry by entry on
the full 16 x 44 matrix:

* ``DOS2::mahal`` / ``DOS2::smahal`` / ``iTOS::addMahal`` (Mahalanobis and
  rank-based Mahalanobis, squared);
* ``DOS2::addcaliper`` (linear penalty beyond a caliper in SD units);
* ``DOS2::addalmostexact`` (penalty = mult x largest earlier entry);
* ``iTOS::addNearExact``, ``iTOS::addcaliper`` (default 0.2 SD, symmetric,
  asymmetric, one- and two-step), ``iTOS::addinteger``, ``iTOS::addquantile``;
* a chain of five iTOS terms, which pins the order of accumulation.

Tolerance 1e-12 relative (absolute below 1): the penalty terms are exact
integers times a penalty and agree to the last bit, the Mahalanobis terms
differ only by the rounding of a 2 x 2 inverse (observed 1.4e-14).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "match_distance_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FX / "match_distance_data.csv")

M = {"type": "mahalanobis", "on": ["x1", "x2"], "rank": False}
S = {"type": "mahalanobis", "on": ["x1", "x2"]}
CASES = {
    "dos2_mahal": [M],
    "dos2_smahal": [S],
    "dos2_addcaliper": [
        M,
        {"type": "caliper", "on": "p", "sd": 0.5, "linear": True, "penalty": 1000},
    ],
    # DOS2's default caliper is 0.1 SD
    "dos2_addcaliper_default": [
        S,
        {"type": "caliper", "on": "p", "sd": 0.1, "linear": True},
    ],
    "dos2_addalmostexact": [M, {"type": "near_exact", "on": "f", "mult": 10}],
    "dos2_addalmostexact_m3": [S, {"type": "near_exact", "on": "f", "mult": 3}],
    "itos_addMahal": [S],
    "itos_addNearExact": [{"type": "near_exact", "on": "f", "penalty": 50}],
    "itos_addNearExact_default": [S, {"type": "near_exact", "on": "f"}],
    "itos_addcaliper_default": [{"type": "caliper", "on": "p"}],
    "itos_addcaliper_width": [
        {"type": "caliper", "on": "p", "width": 0.15, "penalty": 20}
    ],
    "itos_addcaliper_asym": [
        {"type": "caliper", "on": "p", "width": (-0.05, 0.2), "penalty": 20}
    ],
    "itos_addcaliper_onestep": [
        {"type": "caliper", "on": "p", "width": 0.15, "penalty": 20, "two_step": False}
    ],
    "itos_addinteger": [{"type": "integer", "on": "iscore", "penalty": 7}],
    "itos_addquantile_default": [{"type": "quantile", "on": "p"}],
    "itos_addquantile_pct": [
        {"type": "quantile", "on": "x1", "probs": [0.1, 0.5, 0.75], "penalty": 30}
    ],
    "itos_chain": [
        S,
        {"type": "near_exact", "on": "f", "penalty": 40},
        {"type": "caliper", "on": "p", "width": 0.1, "penalty": 25},
        {"type": "integer", "on": "iscore", "penalty": 3},
        {"type": "quantile", "on": "p", "penalty": 11},
    ],
}


def test_fixture_and_cases_cover_the_same_references():
    assert set(CASES) == set(R) - {"meta"}
    assert R["meta"]["shape"] == [int(D.z.sum()), int((1 - D.z).sum())]


@pytest.mark.parametrize("name", sorted(CASES))
def test_match_distance_equals_reference(name):
    got = sp.match_distance(D, "z", CASES[name])
    assert list(got.index) == list(D.index[D.z == 1])
    assert list(got.columns) == list(D.index[D.z == 0])
    ref = np.asarray(R[name], dtype=float).reshape(R["meta"]["shape"])
    np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-12, atol=1e-12)


def test_penalty_terms_are_exercised():
    """Guards the fixture: each pure penalty term charges some pairs, not all."""
    pure = [k for k, terms in CASES.items() if terms[0]["type"] != "mahalanobis"]
    assert len(pure) == 8
    for name in pure:
        ref = np.asarray(R[name], dtype=float)
        assert 0 < np.count_nonzero(ref) < ref.size
