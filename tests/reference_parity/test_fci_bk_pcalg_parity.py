"""``sp.fci`` with categorical tests and background knowledge vs ``pcalg::fci``.

* Categorical tests: 8 data sets of 6 categorical variables with two hidden
  common causes (``fci_discrete_data.csv``). pcalg runs with an
  ``indepTest`` returning ``bnlearn::ci.test(test = "x2-adf" / "mi-adf")``,
  the statistic of ``ci_test='chi-square'`` / ``'g-test'``; conditioning
  sets are capped at 2 on both sides (bnlearn's adf tests fall back to
  "independent" in thinner strata, a rule sp does not have). The PAGs agree
  mark for mark, bidirected edges and Possible-D-SEP removals included.
* Background knowledge on the 12 latent-variable Gaussian data sets of
  ``fci_latent_data.csv``: ``forbidden=[('v0', 'v1')]`` against
  ``fixedGaps`` and ``required=[('v2', 'v3')]`` against ``fixedEdges``.
  The skeletons agree in every case. pcalg has no separating set for a
  fixed gap and so orients a collider at every common neighbour of the
  pair; sp.fci does not (as ``sp.pc_algorithm``), so the marks agree
  exactly when the forbidden pair has no common neighbour.

Reference: ``_fixtures/fci_bk_pcalg_R.json`` from
``_fixtures/_generate_fci_bk_pcalg.R`` (pcalg 2.7-12, bnlearn 5.2.1).
pcalg and bnlearn are GPL; black box on the output side only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
KIND = {"x2-adf": "chi-square", "mi-adf": "g-test"}


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "fci_bk_pcalg_R.json").read_text(encoding="utf-8"))


def _case(frame, case):
    d = frame[frame["case"] == case].drop(columns="case")
    return d.dropna(axis=1, how="all").reset_index(drop=True)


def test_categorical_pag_equals_pcalg_with_bnlearn_tests(ref):
    data = pd.read_csv(FIX / "fci_discrete_data.csv")
    bidirected = removed = 0
    assert len(ref["discrete"]) == 16
    for c in ref["discrete"]:
        d = _case(data, c["case"])
        assert d.shape == (c["n"], c["p"])
        out = sp.fci(d, alpha=c["alpha"], ci_test=KIND[c["test"]], max_cond_size=2)
        expected = np.array(c["fci"]).reshape(c["p"], c["p"])
        np.testing.assert_array_equal(
            out.pag_right.values, expected, err_msg=f"{c['case']} {c['test']}"
        )
        bidirected += int(((expected == 2) & (expected.T == 2)).sum() // 2)
        removed += out.n_removed_by_possible_dsep
    # the fixture exercises latent confounding and the second pass
    assert bidirected >= 10 and removed >= 5


def test_forbidden_matches_fixed_gaps(ref):
    data = pd.read_csv(FIX / "fci_latent_data.csv")
    exact = 0
    for c in ref["background"]:
        d = _case(data, c["case"])
        p = c["p"]
        expected = np.array(c["fixed_gaps"]).reshape(p, p)
        out = sp.fci(d, alpha=c["alpha"], forbidden=[("v0", "v1")])
        sk = out.skeleton.values
        np.testing.assert_array_equal(sk, (expected != 0).astype(int))
        assert sk[0, 1] == 0
        if not any(sk[0, k] and sk[1, k] for k in range(p)):
            np.testing.assert_array_equal(out.pag_right.values, expected)
            exact += 1
    assert exact == 5


def test_required_adjacency_matches_fixed_edges(ref):
    data = pd.read_csv(FIX / "fci_latent_data.csv")
    for c in ref["background"]:
        d = _case(data, c["case"])
        p = c["p"]
        expected = np.array(c["fixed_edges"]).reshape(p, p)
        out = sp.fci(d, alpha=c["alpha"], required=[("v2", "v3")])
        np.testing.assert_array_equal(out.skeleton.values, (expected != 0).astype(int))
        # v2 -> v3: tail at v2, arrowhead at v3
        assert out.pag_right.values[2, 3] == 2 and out.pag_right.values[3, 2] == 3
