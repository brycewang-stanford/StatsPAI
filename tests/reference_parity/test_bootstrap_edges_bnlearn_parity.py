"""``sp.bootstrap_edges`` against ``bnlearn`` 5.2.1 (T2).

``bnlearn::boot.strength`` refits a structure learner on bootstrap
resamples and hands the fitted networks to ``custom.strength``, which
counts, for every ordered pair, ``strength`` (share of networks in which
the two nodes are adjacent) and ``direction`` (share of those in which the
arc runs ``from -> to``; an edge the equivalence class leaves undirected
counts one half each way). Two comparisons, both on frozen R output
(``_fixtures/_generate_bootstrap_edges_bnlearn.R``, bnlearn run as a black
box):

1. **The counting rule alone.** Three fixed lists of partially directed
   graphs (``bootstrap_edges_graphs.json``: 25, 60 and 7 graphs on four to
   six nodes, with arcs and undirected edges) go through
   ``sp.bootstrap_edges`` by way of a callable that returns them in turn,
   and through ``custom.strength(cpdag = FALSE)``. Every strength and
   direction is equal (1e-12 absolute: both are ratios of small counts).

2. **The whole procedure on identical resamples.** ``boot.strength`` draws
   from R's generator, which numpy cannot reproduce, so the resamples are
   fixed instead: ``bootstrap_edges_resamples.json`` holds the row indices
   ``sp.bootstrap_edges(seed=...)`` draws (the test checks that it still
   draws them), and the R side refits ``hc`` and ``mmhc`` on those rows and
   calls ``custom.strength(cpdag = TRUE)``, as ``boot.strength`` does.
   With ``hill_climb`` on both data sets and ``mmhc`` on the Gaussian one
   every strength and direction is equal.

   With ``mmhc`` on the categorical data the tables differ in the
   strength of one pair (``u - v``) and the direction of its neighbour
   (``v - w``), and the reason is the search, not the counting: on 5 of the 40
   resamples ``bnlearn::mmhc`` stops on a score plateau (``v -> w`` cannot
   be reversed at a gain, and ``u -> v`` only pays once it is) that
   ``sp.mmhc`` leaves, ending at a BIC more than 100 higher with ``u`` and
   ``v`` adjacent. The test pins exactly that: the per-resample BIC is
   never below bnlearn's, the strength of ``u - v`` is the share of
   resamples on which it is higher, every other strength is equal, and so
   is the direction of the pair the plateau does not touch.

Not covered: ``method='pc'``, ``'ges'``, ``'fci'``, ``'lingam'`` and
``'notears'`` go through the same counting rule (comparison 1) but were
not refitted in R on the resamples.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "bootstrap_edges_bnlearn_R.json").read_text(encoding="utf-8"))
GRAPHS = json.loads((_FIX / "bootstrap_edges_graphs.json").read_text(encoding="utf-8"))
RESAMPLES = json.loads(
    (_FIX / "bootstrap_edges_resamples.json").read_text(encoding="utf-8")
)

# both sides divide the same small integer (or half-integer) counts
ATOL = 1e-12


def _table(frame):
    return {
        (r["from"], r["to"]): (float(r["strength"]), float(r["direction"]))
        for _, r in frame.iterrows()
    }


def _reference(rows):
    """bnlearn lists every ordered pair; sp only pairs adjacent at least once."""
    return {
        (r["from"], r["to"]): (r["strength"], r["direction"])
        for r in rows
        if r["strength"] > 0
    }


def _data(name):
    return pd.read_csv(_FIX / f"bootstrap_edges_{name}.csv")


def test_fixture_version():
    assert REF["bnlearn"] == "5.2.1"
    assert sorted(REF["procedure"]) == [
        "discrete_hc",
        "discrete_mmhc",
        "gaussian_hc",
        "gaussian_mmhc",
    ]


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_counting_rule_equals_custom_strength(name):
    nodes, graphs = GRAPHS[name]["nodes"], GRAPHS[name]["graphs"]
    feed = iter(graphs)

    def learner(_sample):
        g = next(feed)
        return {
            "cpdag": None,
            "edges": [tuple(a) for a in g["arcs"]],
            "undirected_edges": [tuple(u) for u in g["undirected"]],
        }

    frame = pd.DataFrame(np.zeros((4, len(nodes))), columns=nodes)
    out = sp.bootstrap_edges(frame, learner, n_boot=len(graphs), seed=0)
    assert out.attrs["n_boot"] == len(graphs) and out.attrs["n_failed"] == 0
    got, ref = _table(out), _reference(REF["counting"][name])
    assert set(got) == set(ref)
    for pair, (strength, direction) in ref.items():
        assert got[pair][0] == pytest.approx(strength, abs=ATOL), pair
        assert got[pair][1] == pytest.approx(direction, abs=ATOL), pair


@pytest.mark.parametrize("name", ["gaussian", "discrete"])
def test_fixture_resamples_are_the_ones_the_seed_draws(name):
    spec = RESAMPLES[name]
    seen = []

    def learner(sample):
        seen.append(sample)
        return {"cpdag": None, "edges": [], "undirected_edges": []}

    frame = _data(name)
    tagged = frame.assign(_row=np.arange(len(frame)))
    sp.bootstrap_edges(tagged, learner, n_boot=spec["n_boot"], seed=spec["seed"])
    assert [s["_row"].tolist() for s in seen] == spec["index"]


@pytest.mark.parametrize(
    "name, method, key",
    [
        ("gaussian", "hill_climb", "gaussian_hc"),
        ("gaussian", "mmhc", "gaussian_mmhc"),
        ("discrete", "hill_climb", "discrete_hc"),
    ],
)
def test_procedure_equals_bnlearn_on_the_same_resamples(name, method, key):
    ref = REF["procedure"][key]
    out = sp.bootstrap_edges(
        _data(name), method, n_boot=ref["n_boot"], seed=ref["seed"]
    )
    assert out.attrs["n_boot"] == ref["n_boot"]
    got, want = _table(out), _reference(ref["strength"])
    assert set(got) == set(want)
    for pair, (strength, direction) in want.items():
        assert got[pair][0] == pytest.approx(strength, abs=ATOL), pair
        assert got[pair][1] == pytest.approx(direction, abs=ATOL), pair
    # the stable flag is the strength at the default threshold of one half
    assert out["stable"].tolist() == (out["strength"] >= 0.5).tolist()


def test_mmhc_on_categorical_resamples_differs_only_where_the_search_does():
    ref = REF["procedure"]["discrete_mmhc"]
    frame = _data("discrete")
    scores = np.array(
        [
            sp.mmhc(frame.iloc[idx].reset_index(drop=True))["score"]
            for idx in RESAMPLES["discrete"]["index"]
        ]
    )
    theirs = np.asarray(ref["scores"])
    # 1e-6 absolute on a BIC near -1,200: the same log-likelihood terms
    # summed in another order
    assert (scores >= theirs - 1e-6).all()
    higher = scores > theirs + 1e-6
    assert higher.sum() == 5 and (scores[higher] - theirs[higher]).min() > 100

    out = sp.bootstrap_edges(frame, "mmhc", n_boot=ref["n_boot"], seed=ref["seed"])
    got, want = _table(out), _reference(ref["strength"])
    # bnlearn never joins u and v; sp does on the resamples it scores higher
    assert ("u", "v") not in want and ("v", "u") not in want
    assert got[("u", "v")][0] == pytest.approx(higher.mean(), abs=ATOL)
    assert set(got) - {("u", "v"), ("v", "u")} == set(want)
    for pair, (strength, _direction) in want.items():
        assert got[pair][0] == pytest.approx(strength, abs=ATOL), pair
    # w - x is not touched by the plateau: its direction is equal too
    assert got[("w", "x")][1] == pytest.approx(want[("w", "x")][1], abs=ATOL)
