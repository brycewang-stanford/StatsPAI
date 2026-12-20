"""Where ``sp.mmhc`` ends, judged by ``bnlearn`` 5.2.1 on both sides.

``test_mmhc_bnlearn_parity.py`` shows that the restriction step is
bnlearn's on all 24 data sets (the skeletons of ``mmpc`` and
``si.hiton.pc`` are equal) and that the BIC StatsPAI reports is never below
the one ``bnlearn::mmhc`` reaches. This module closes what that leaves
open, with bnlearn as a black box
(``_fixtures/_generate_mmhc_endpoints_bnlearn.R``):

* the BIC ``sp.mmhc`` reports for its graph is ``bnlearn::score`` of that
  same graph (relative 1e-10; observed 3e-15), on all 48 fits. So "higher"
  below is bnlearn's own verdict, not a difference between two score
  functions;
* on 18 of the 24 data sets (both restriction steps) the two searches end
  in the same equivalence class: the CPDAG of StatsPAI's graph equals
  ``bnlearn::cpdag`` of bnlearn's, arc for arc, and the score is equal;
* on the other 6 (``d02 d05 d07 d10 d11 d19``) bnlearn's search stops on a
  score plateau: an arc it placed early cannot be reversed at a gain, and
  the arc that would make the reversal pay is not worth adding before it.
  ``sp.hill_climb`` tries the score-neutral reversals of a plateau before
  stopping and ends 3.8 to 161.5 BIC units higher. The gap is the
  reference's local optimum, so those six are pinned as "strictly higher
  by bnlearn's score", not as equal.

That is why ``sp.mmhc`` is in the ledger of functions without a parity row
(kind ``stochastic``) and not graded: every deterministic piece (tests,
candidate set, score) is bnlearn's, and the end graph is where a greedy search
stops, not a quantity the data determine.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "mmhc_endpoints_bnlearn_R.json").read_text(encoding="utf-8"))
CASES = REF["cases"]
_spec = importlib.util.spec_from_file_location(
    "_generate_mmhc_data", FIX / "_generate_mmhc_data.py"
)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)
DATA = _gen.datasets()
NAMES = sorted(CASES)
HIGHER = {"d02", "d05", "d07", "d10", "d11", "d19"}


def _class_of(result):
    g = result["cpdag"]
    directed, undirected = set(), set()
    for a in g.index:
        for b in g.columns:
            if g.loc[a, b] and g.loc[b, a]:
                undirected.add(frozenset((a, b)))
            elif g.loc[a, b]:
                directed.add((a, b))
    return directed, undirected


def _ref_class(entry):
    return (
        {tuple(e) for e in entry["directed"]},
        {frozenset(e) for e in entry["undirected"]},
    )


def test_fixture():
    assert REF["bnlearn"] == "5.2.1" and len(NAMES) == 24 and HIGHER < set(NAMES)


@pytest.mark.parametrize("restrict", ["mmpc", "hiton"])
@pytest.mark.parametrize("name", NAMES)
def test_endpoint_against_bnlearn(name, restrict):
    ref = CASES[name][restrict]
    out = sp.mmhc(DATA[name], restrict=restrict)
    # the graph bnlearn scored is the graph sp.mmhc returns today
    assert sorted(list(e) for e in out["edges"]) == ref["sp_arcs"]
    # 1e-10 relative: the same Gaussian / multinomial log-likelihood and
    # the same penalty, summed in another order (observed 3e-15)
    assert out["score"] == pytest.approx(ref["sp_graph_score"], rel=1e-10)
    # StatsPAI's equivalence class of its graph is bnlearn's cpdag() of it
    assert _class_of(out) == _ref_class(ref["sp_graph_class"])
    if name in HIGHER:
        # bnlearn's own score ranks its endpoint strictly below this one
        assert ref["sp_graph_score"] > ref["bnlearn_score"] + 3.0
        assert _class_of(out) != _ref_class(ref["bnlearn_class"])
    else:
        assert out["score"] == pytest.approx(ref["bnlearn_score"], rel=1e-10)
        assert _class_of(out) == _ref_class(ref["bnlearn_class"])
