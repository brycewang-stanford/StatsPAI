"""Stata side of the network functions (first compared with R igraph, sna
and ergm).

Reference: Grund's ``nwcommands`` 3.62.0 (``nwdegree``, ``nwbetween``,
``nwcloseness``, ``nwclustering``, ``nwevcent``, ``nwkatz``, ``nwsummarize``,
``nwgeodesic``, ``nwqap``) and ``nwergm`` 1.22.3, SSC ``centpow``, and the
official ``regress`` / ``logit`` on the dyads.
``_fixtures/_generate_side_s3_network.do`` writes
``side_s3_network_Stata.csv`` at 17 digits.

Tolerance 1e-9 relative, 1e-12 absolute, unless the test says otherwise.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def _matrix(name):
    return np.loadtxt(FIX / f"network_{name}.csv", delimiter=",")


@pytest.fixture(scope="module")
def S():
    d = pd.read_csv(
        FIX / "side_s3_network_Stata.csv", skipinitialspace=True, na_values="."
    )
    return dict(zip(d["key"], d["value"]))


GRAPHS = {
    "karate": sp.karate_club(),
    "direc": sp.network_graph(_matrix("directed"), directed=True),
    "disc": sp.network_graph(_matrix("disconnected"), directed=False),
}
NETS = list(GRAPHS)


def _nodes(S, key):
    out, i = [], 1
    while f"{key}.{i}" in S:
        out.append(S[f"{key}.{i}"])
        i += 1
    return np.array(out)


def _bse(S, key, order):
    b = [S[f"{key}.b.{j}"] for j in order]
    return b, [S[f"{key}.se.{j}"] for j in order]


def close(ours, ref, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(np.asarray(ours, float), ref, rtol=rtol, atol=atol)


def test_degree_centrality_matches_nwdegree(S):
    for net in ("karate", "disc"):
        g = GRAPHS[net]
        close(sp.degree_centrality(g), _nodes(S, f"{net}.degs"))
        close(sp.degree_centrality(g, normalized=False), _nodes(S, f"{net}.deg"))
    for mode in ("in", "out"):
        got = sp.degree_centrality(GRAPHS["direc"], mode=mode, normalized=False)
        close(got, _nodes(S, f"direc.{mode}deg"))
    close(
        sp.degree_centrality(GRAPHS["karate"], normalized=False),
        _nodes(S, "centpow.degree"),
    )


@pytest.mark.parametrize("net", NETS)
def test_betweenness_centrality_matches_nwbetween(S, net):
    g = GRAPHS[net]
    close(sp.betweenness_centrality(g), _nodes(S, f"{net}.bts"))
    close(sp.betweenness_centrality(g, normalized=False), _nodes(S, f"{net}.bt"))


@pytest.mark.parametrize("net", NETS)
def test_closeness_centrality_matches_nwcloseness(S, net):
    ref = _nodes(S, f"{net}.cl")
    if net == "disc":
        # nwcloseness stops at reachable / farness and leaves isolates
        # missing; the Wasserman-Faust score here is that times
        # reachable / (n - 1), and 0 for an isolate
        A = _matrix("disconnected") + np.eye(30)
        reach = (np.linalg.matrix_power(A, 29) > 0).sum(axis=1) - 1
        assert np.array_equal(np.isnan(ref), reach == 0)
        ref = np.nan_to_num(ref) * reach / 29
    close(sp.closeness_centrality(GRAPHS[net]), ref)


def test_eigenvector_centrality_matches_nwevcent(S):
    # power iteration on our side: 1e-8
    close(sp.eigenvector_centrality(GRAPHS["karate"]), _nodes(S, "karate.ev"), 1e-8)
    got = sp.eigenvector_centrality(GRAPHS["direc"], mode="in")
    close(got, _nodes(S, "direc.evin"), 1e-8)


def test_katz_centrality_matches_nwkatz(S):
    got = sp.katz_centrality(GRAPHS["karate"], alpha=0.1, normalized=False)
    close(got, _nodes(S, "karate.katz"))


def test_bonacich_power_matches_nwkatz_and_centpow(S):
    g = GRAPHS["karate"]
    close(sp.bonacich_power(g, beta=0.1), _nodes(S, "karate.bonpow"))
    close(sp.bonacich_power(g, beta=-0.1), _nodes(S, "karate.bonpow_neg"))
    # centpow, normalize goes through single precision: observed 3e-8
    close(sp.bonacich_power(g, beta=0.1), _nodes(S, "centpow.betacent_n"), 1e-7)


def test_centrality_table_matches_the_stata_commands(S):
    s = sp.centrality(
        GRAPHS["karate"], kind=["degree", "betweenness", "closeness", "eigenvector"]
    ).scores
    close(s["degree"], _nodes(S, "karate.degs"))
    close(s["betweenness"], _nodes(S, "karate.bts"))
    close(s["closeness"], _nodes(S, "karate.cl"))
    close(s["eigenvector"], _nodes(S, "karate.ev"), 1e-8)


@pytest.mark.parametrize("net", NETS)
def test_clustering_matches_nwclustering(S, net):
    # fewer than two neighbours: 0 here (igraph isolates = "zero"), missing
    # in Stata, whose average leaves those nodes out
    ref = _nodes(S, f"{net}.cc")
    got = sp.clustering(GRAPHS[net]).to_numpy()
    close(got, np.nan_to_num(ref))
    close(got[~np.isnan(ref)].mean(), S[f"{net}.cc_avg"])


@pytest.mark.parametrize("net", NETS)
def test_transitivity_matches_nwclustering(S, net):
    close(sp.transitivity(GRAPHS[net]), S[f"{net}.cc_global"])


def test_network_summary_matches_nwsummarize_and_nwgeodesic(S):
    r = sp.network_summary(GRAPHS["karate"])
    close(r.density, S["karate.density"])
    assert r.diameter == S["karate.diameter"]
    close(r.average_path_length, S["karate.avgpath"])
    close(r.transitivity, S["karate.transitivity"])
    # Stata averages the 33 nodes with two or more neighbours
    close(r.average_clustering, S["karate.cc_avg"] * 33 / 34)


QAP = {"x1": _matrix("qap_X1"), "x2": _matrix("qap_X2")}


@pytest.mark.parametrize(
    "fn, y, key", [("netlm", "Y", "lm"), ("netlogit", "Yb", "logit")]
)
def test_network_regression_matches_nwqap_and_the_dyads(S, fn, y, key):
    # permutation p-values are random on both sides
    got = getattr(sp, fn)(_matrix(f"qap_{y}"), QAP, directed=True, nperm=5, seed=0)
    out = got.coefficients.set_index("variable").loc[["x1", "x2", "(Intercept)"]]
    b, se = _bse(S, f"dyad.{key}", (1, 2, 3))
    close(out["coef"], b)
    close(out["se"], se)
    close(out["coef"], _bse(S, f"qap.{key}", (1, 2, 3))[0])


def test_ergm_matches_nwergm_mple(S):
    at = pd.read_csv(FIX / "network_karate_attrs.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        und = sp.ergm(
            GRAPHS["karate"],
            terms=["edges", "nodematch:grp", "nodecov:x", "absdiff:x", "triangles"],
            node_attrs={c: at[c].to_numpy() for c in ("grp", "x")},
        ).coefficients
        dirc = sp.ergm(GRAPHS["direc"], terms=["edges", "mutual"]).coefficients
    for got, key in ((und, "ergm.und"), (dirc, "ergm.dir")):
        b, se = _bse(S, key, range(1, len(got) + 1))
        close(got["estimate"], b)
        close(got["se"], se)
