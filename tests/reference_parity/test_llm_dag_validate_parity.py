"""``sp.llm_dag_validate`` against R ``pcalg`` and ``bnlearn``.

Every declared edge ``a -> b`` is tested with the Fisher-z partial
correlation test of ``a`` and ``b`` given the other declared parents of
``b``. ``pcalg::gaussCItest`` (the test inside the PC algorithm) and
``bnlearn::ci.test(test = "zf")`` return that p-value; the fixture
``_fixtures/llm_dag_validate_R.json`` holds both for the eight edges of
``_fixtures/llm_dag_validate_edges.csv`` on
``_fixtures/llm_dag_validate_data.csv`` (generators next to them). The
language-model part of the workflow proposes the graph and has no number of
its own; the graph is given here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "llm_dag_validate_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "llm_dag_validate_data.csv", float_precision="round_trip")
EDGES = [
    tuple(r)
    for r in pd.read_csv(FX / "llm_dag_validate_edges.csv").itertuples(index=False)
]
# p-values range from 0.9 to 1e-40. The statistic agrees to about 1e-14; a
# normal tail probability at z = 13 magnifies that by z**2 = 170.
RTOL_P = 1e-9


@pytest.mark.parametrize("graph", ["edge_list", "dict", "sp_dag"])
def test_edge_p_values_equal_pcalg_and_bnlearn(graph):
    if graph == "edge_list":
        dag = EDGES
    elif graph == "dict":
        dag = {}
        for a, b in EDGES:
            dag.setdefault(a, []).append(b)
    else:
        dag = sp.dag("; ".join(f"{a} -> {b}" for a, b in EDGES))
    res = sp.llm_dag_validate(dag, DATA, alpha=0.05)
    got = {
        tuple(e): p
        for e, p in zip(res.edge_evidence["edge"], res.edge_evidence["ci_pvalue"])
    }
    assert len(got) == len(REF["edges"]) == 8
    supported = 0
    for row in REF["edges"]:
        p = got[(row["parent"], row["child"])]
        np.testing.assert_allclose(p, float(row["p_pcalg"]), rtol=RTOL_P)
        np.testing.assert_allclose(p, float(row["p_bnlearn"]), rtol=RTOL_P)
        supported += float(row["p_pcalg"]) <= 0.05
    assert res.n_supported == supported
    assert res.n_unsupported == 8 - supported
    assert res.n_untestable == 0


def test_unsupported_edges_are_those_the_reference_does_not_reject():
    # Two declared edges have no direct effect in the data-generating system
    # (x1 -> x6, x3 -> x5) and x1 -> x4 is weak (0.15, reference p = 0.051):
    # the edges reported as unsupported are exactly those whose reference
    # p-value exceeds alpha.
    weak = {
        (r["parent"], r["child"]) for r in REF["edges"] if float(r["p_pcalg"]) > 0.05
    }
    assert weak == {("x1", "x6"), ("x3", "x5"), ("x1", "x4")}
    res = sp.llm_dag_validate(EDGES, DATA, alpha=0.05)
    ev = res.edge_evidence
    assert {tuple(e) for e in ev.loc[~ev["supported"], "edge"]} == weak
