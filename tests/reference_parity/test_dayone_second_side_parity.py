"""The second program of twenty-three functions that the ledger had called
without a reference, because the search had not covered GitHub, the current
SSC catalogue or packages of the last months.

Stata (``_fixtures/_generate_dayone_{net,ts,causal}.do``, written at 17
digits; the packages are named there) and R
(``_generate_dayone_{formulaiv,dyad_R,fairlie}.R``) on the data
of ``_generate_dayone_data.py``. Tolerance 1e-9 relative, 1e-12 absolute,
unless the test says otherwise.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
WEIGHTS = pd.DataFrame(
    [
        [0, 0.5, 0.3, 0.2],
        [0.4, 0, 0.4, 0.2],
        [0.25, 0.25, 0, 0.5],
        [0.6, 0.2, 0.2, 0],
    ],
    [1, 2, 3, 4],
    [1, 2, 3, 4],
)


class Ref(dict):
    """The ``key,value`` file of a Stata run; ``vec`` and ``mat`` collect
    ``key.1, key.2, ...`` and ``key.i.j``."""

    def __init__(self, name):
        d = pd.read_csv(FIX / name, skipinitialspace=True, na_values=".")
        super().__init__(zip(d["key"], d["value"]))

    def vec(self, key):
        out = []
        while f"{key}.{len(out) + 1}" in self:
            out.append(self[f"{key}.{len(out) + 1}"])
        return np.array(out)

    def mat(self, key):
        out = []
        while f"{key}.{len(out) + 1}.1" in self:
            out.append(self.vec(f"{key}.{len(out) + 1}"))
        return np.array(out)


@pytest.fixture(scope="module")
def NET():
    return Ref("dayone_net_Stata.csv")


@pytest.fixture(scope="module")
def TS():
    return Ref("dayone_ts_Stata.csv")


@pytest.fixture(scope="module")
def CA():
    return Ref("dayone_causal_Stata.csv")


def data(name):
    return pd.read_csv(FIX / f"dayone_{name}.csv")


def close(ours, ref, rtol=1e-9, atol=1e-12):
    ref = np.asarray(ref, float)
    assert ref.size and np.asarray(ours).shape == ref.shape
    np.testing.assert_allclose(np.asarray(ours, float), ref, rtol=rtol, atol=atol)


def _graphs():
    read = lambda n, skip=0: np.loadtxt(FIX / n, delimiter=",", skiprows=skip)
    return {
        "karate": sp.karate_club(),
        "direc": sp.network_graph(read("network_directed.csv"), directed=True),
        "disc": sp.network_graph(read("network_disconnected.csv"), directed=False),
        "wdir": sp.network_graph(
            read("dayone_net_wdir.csv", 1), directed=True, weighted=True
        ),
    }


GRAPHS = _graphs()
NETS = list(GRAPHS)


# --------------------------------------------------------------------------
#  Networks: nwcommands 3.66.0
# --------------------------------------------------------------------------


@pytest.mark.parametrize("net", NETS)
def test_pagerank_matches_nwpagerank(NET, net):
    kw = {"tol": 1e-15, "max_iter": 5000}
    g = GRAPHS[net]
    close(sp.pagerank(g, **kw), NET.vec(f"{net}.pr"))
    close(sp.pagerank(g, alpha=0.7, **kw), NET.vec(f"{net}.pr7"))
    close(sp.pagerank(g, weighted=False, **kw), NET.vec(f"{net}.prb"))


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("weighted, tail", [(None, ""), (False, "b")])
def test_hits_matches_nwhits(NET, net, weighted, tail):
    # nwhits scales the scores to unit length, sp.hits to unit sum
    h = sp.hits(GRAPHS[net], weighted=weighted, tol=1e-14, max_iter=20000)
    for column, key in (("hub", "hub"), ("authority", "aut")):
        ref = NET.vec(f"{net}.{key}{tail}")
        close(h[column], ref / ref.sum())


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("connection", ["weak", "strong"])
def test_network_components_matches_nwcomponents(NET, net, connection):
    r = sp.network_components(GRAPHS[net], connection=connection)
    assert r.n_components == NET[f"{net}.ncomp_{connection}"]
    pairs = set(zip(r.membership, NET.vec(f"{net}.c{connection}")))
    assert len(pairs) == r.n_components


@pytest.mark.parametrize("net", NETS)
def test_assortativity_matches_nwassortativity(NET, net):
    close(sp.assortativity(GRAPHS[net]), NET[f"{net}.assort"])


@pytest.mark.parametrize("net", NETS)
def test_reciprocity_matches_nwdyads(NET, net):
    # nwdyads counts pairs, M / (M + A); sp.reciprocity (and igraph) count
    # ties, 2M / (2M + A). One gives the other exactly.
    pairs = NET[f"{net}.recip"]
    close(sp.reciprocity(GRAPHS[net]), 2 * pairs / (1 + pairs))


def test_network_modularity_matches_nwmodularity(NET):
    grp = pd.read_csv(FIX / "network_karate_attrs.csv")["grp"].to_numpy()
    g = GRAPHS["karate"]
    close(sp.network_modularity(g, grp), NET["karate.modul"])
    close(sp.network_modularity(g, grp, resolution=0.6), NET["karate.modul6"])


def test_community_detection_reaches_the_partitions_of_nwcommunity(NET):
    # The algorithms visit the nodes in random order, so a single run proves
    # nothing: score the partitions of Stata, and look for its best one among
    # our seeds.
    g = GRAPHS["karate"]
    for a in ("louvain", "leiden", "labelprop"):
        part = NET.vec(f"karate.{a}").astype(int)
        close(sp.network_modularity(g, part), NET[f"karate.{a}.Q"])
    ours = [sp.community_detection(g, seed=s) for s in range(200)]
    q = np.array([r.modularity for r in ours])
    best = ours[int(q.argmax())]
    assert q.max() == pytest.approx(NET["karate.leiden.Q"], rel=1e-12)
    assert np.isclose(q, NET["karate.louvain.Q"], rtol=1e-12).any()
    pairs = set(zip(best.membership, NET.vec("karate.leiden")))
    assert len(pairs) == best.n_communities


def test_the_bundled_networks_are_those_of_nwcommands():
    ties = pd.read_csv(FIX / "dayone_net_ties_Stata.csv")

    def stata(net):
        t = ties[ties["net"] == net]
        return {frozenset(p) for p in zip(t["ego"], t["alter"])}

    def ours(g, name):
        A = g.adjacency_matrix()
        return {frozenset((name(i), name(j))) for i, j in np.argwhere(A != 0)}

    flo = sp.florentine_families()
    assert ours(flo, lambda i: flo.labels[i].lower()) == stata("florentine")
    ends = {0: "Mr Hi", 33: "John A"}
    karate = ours(sp.karate_club(), lambda i: ends.get(i, f"Actor {i + 1}"))
    assert karate == stata("zachary") and len(karate) == 78


# --------------------------------------------------------------------------
#  Time series
# --------------------------------------------------------------------------


def test_eacf_matches_stata_eacf_without_demeaning(TS):
    d = data("eacf")
    r = sp.eacf(d, "y", ar_max=5, ma_max=8, demean_filtered=False)
    close(r.table.to_numpy(), TS.mat("eacf"), rtol=1e-9, atol=1e-11)
    # the default, R TSA, keeps the small mean out of each filtered series
    gap = np.abs(sp.eacf(d, "y", ar_max=5, ma_max=8).table.to_numpy() - TS.mat("eacf"))
    assert gap[0].max() < 1e-12  # row 0 filters nothing
    assert 1e-6 < gap[1:].max() < 0.02


def test_midas_lags_matches_mfcollapse(TS):
    lags = sp.midas_lags(data("midas_m")["x"], 3, 6)
    for k in range(6):
        close(lags.iloc[:, k], TS.vec(f"lag{k}"))


def test_midas_umidas_matches_umidas(TS):
    low = data("midas_q")
    # umidas regresses y on the block of the quarter before (horizon 1)
    d = sp.midas_lags(data("midas_m")["x"], 3, 4).shift(1)
    x = list(d.columns)
    d["y"], d["ylag"] = low["y"], low["y"].shift(1)
    r = sp.midas(d.dropna(), "y", x, weights="umidas", exog=["ylag"])
    order = [f"x:lag{k}" for k in range(1, 5)] + ["ylag", "(Intercept)"]
    idx = range(1, 7)
    close(r.params[order], [TS[f"umidas.b.{j}"] for j in idx])
    close(r.std_errors[order], [TS[f"umidas.se.{j}"] for j in idx])


def test_tvar_matches_regress_at_the_least_squares_threshold(TS):
    f = sp.tvar(data("tvar"), ["y1", "y2"], lags=2, delay=1, trim=0.15)
    close(f.threshold, TS["tvar.threshold"])
    close(f.ssr, TS["tvar.ssr"])
    order = ["L1.y1", "L2.y1", "L1.y2", "L2.y2", "_cons"]
    for regime in ("low", "high"):
        assert f.n_regime[regime] == TS[f"tvar.n_{regime}"]
        for v in ("y1", "y2"):
            ref = [TS[f"tvar.{regime}.{v}.b.{j}"] for j in range(1, 6)]
            close(f.coefs[regime][v][order], ref)


@pytest.mark.parametrize("modes", [1, 2, 3])
def test_silverman_critical_bandwidth_matches_stata(TS, modes):
    # Bisection in Stata on a grid of 1/2000 for the modes, which misses a bump
    # narrower than that: 2e-7 relative, always below
    h = sp.silverman_test(data("modes")["x"], modes=modes, n_boot=9).statistic
    np.testing.assert_allclose(h, TS[f"modes{modes}.exact"], rtol=5e-7)
    # official kdensity just below and just above
    assert TS[f"modes{modes}.kd999"] == modes + 1
    assert TS[f"modes{modes}.kd1001"] == modes
    # critiband1 (SSC): the last bandwidth of its grid of 0.001 with more modes
    if modes < 3:
        assert TS[f"modes{modes}.warp"] == pytest.approx(np.floor(h * 1e3) / 1e3)


@pytest.mark.parametrize("p", [1, 2])
def test_gvar_matches_stata_gvar_at_full_rank(TS, p):
    # A VECMX* of full rank with an unrestricted constant is the levels model
    units = list(WEIGHTS)
    g = sp.gvar(
        data("gvar"),
        ["y", "p"],
        WEIGHTS,
        id="unit",
        time="t",
        lags={u: p for u in units},
        foreign_lags={u: 1 for u in units},
    )
    ref = np.sort(TS.mat(f"gvar{p}.eigen").ravel())
    ours = np.sort(np.abs(np.asarray(g.eigenvalues)))[-ref.size :]
    close(ours, ref, rtol=1e-8, atol=1e-10)
    r = g.girf((1, "y"), periods=8)
    ours = r.pivot(index="period", columns=["unit", "variable"], values="girf")
    order = [(u, v) for u in units for v in ("y", "p")]
    close(ours[order].to_numpy(), TS.mat(f"gvar{p}.girf"))


# --------------------------------------------------------------------------
#  Causal
# --------------------------------------------------------------------------


@pytest.mark.parametrize("design", ["und", "dir"])
def test_dyadic_regression_multiway_matches_dyadclust_and_sandwich(CA, design):
    d = data(f"dyad_{design}")
    c = sp.dyadic_regression(d, "y", ["x1", "x2"], "i", "j", vce="multiway")
    c = c.coefficients.set_index("variable").loc[["x1", "x2", "(Intercept)"]]
    close(c["coef"], [CA[f"dyad_{design}.b.{j}"] for j in (1, 2, 3)])
    close(c["se_dyadic"], [CA[f"dyad_{design}.se.{j}"] for j in (1, 2, 3)])
    R = pd.read_csv(FIX / "dayone_dyad_R.csv").set_index("key")
    R = R.loc[[f"{design}.{v}" for v in c.index]]
    close(c["coef"], R["b"])
    close(c["se_dyadic"], R["se"])
    z = 1.959963984540054
    close(c["ci_low"], R["b"] - z * R["se"])
    close(c["ci_high"], R["b"] + z * R["se"])


@pytest.mark.parametrize("design", ["und", "dir"])
def test_dyadic_regression_dyadic_matches_dyadrobust(design):
    R = json.loads((FIX / "network_R.json").read_text(encoding="utf-8"))
    d = pd.read_csv(FIX / f"network_dyad_{design}.csv")
    c = sp.dyadic_regression(d, "y", ["x"], "i", "j", vce="dyadic").coefficients
    close(c["coef"], R[f"dyad_{design}"]["coef"])
    close(c["se_dyadic"], R[f"dyad_{design}"]["se"])


def test_cgs_continuous_did_matches_contdid(CA):
    att, acrt = CA.mat("attd"), CA.mat("acrt")
    r = sp.cgs_continuous_did(
        data("cont"),
        "y",
        dose="d",
        time="t",
        unit="id",
        cohort="g",
        degree=3,
        num_knots=0,
        dose_grid=att[:, 0].tolist(),
    )
    close(r.att_d, att[:, 1])
    close(r.acrt_d, acrt[:, 1])


def test_conformal_split_matches_conformalpred(CA):
    d, train = data("conf"), CA.vec("conf.train") == 1
    n, seed = len(d), 4
    # Put the training sample of Stata where our split will look for it
    perm = np.random.default_rng(seed).permutation(n)
    order = np.empty(n, dtype=int)
    order[perm] = np.r_[np.flatnonzero(train), np.flatnonzero(~train)]
    kw = dict(
        formula="y ~ x1 + x2",
        data=d.iloc[order].reset_index(drop=True),
        newdata=d,
        method="split",
        alpha=0.1,
        train_frac=train.sum() / n,
        seed=seed,
    )
    for out in (sp.conformal_regression(**kw), sp.conformal("regression", **kw)):
        close(out["lower"], CA.vec("conf.lower"))
        close(out["upper"], CA.vec("conf.upper"))


def test_bunching_counterfactual_matches_polbunch(CA):
    r = sp.bunching(
        data("bunch"),
        "z",
        50,
        bin_width=0.5,
        n_bins=39,
        poly_order=5,
        bunch_region=(48.5, 51.5),
        n_bootstrap=2,
    )
    t = r.detail
    close(t["observed"], CA.vec("bunch.n"))
    close(r.model_info["counterfactual_at_threshold"], CA["bunch.h0"])
    poly, scale = CA.mat("bunch.poly").ravel(), CA["bunch.xscale"]
    h0 = np.polynomial.Polynomial(np.r_[poly[5], poly[:5]])
    close(t["counterfactual"], h0((t["bin_center"] - 50) / scale))
    # The excess mass: polbunch subtracts the integral of the counterfactual
    # over the bunching region, sp.bunching (as the R packages) its value at
    # the bin centres. The integral of our polynomial is its number.
    inside = t["in_bunching_region"]
    H = h0.integ()
    integral = (H(1.5 / scale) - H(-1.5 / scale)) * scale / 0.5
    close(t.loc[inside, "observed"].sum() - integral, CA["bunch.B"])
    close(r.model_info["excess_mass_raw"], CA["bunch.B"], rtol=2e-4)


@pytest.mark.parametrize("simplex, key", [(True, "disco_s"), (False, "disco_n")])
def test_discos_matches_stata_disco(CA, simplex, key):
    d = data("disco")
    r = sp.discos(
        d,
        "y",
        "id",
        "time",
        1,
        5,
        method="quantile",
        n_quantiles=49,
        M=200,
        simplex=simplex,
        q_nodes=np.linspace(0, 1, 200),
    )
    mi = r.model_info
    close(list(mi["weights"].values()), CA.mat(f"{key}.w").ravel())
    close(r.pvalue, CA[f"{key}.p"])
    q = mi["quantile_effects_by_period"]
    q = q.pivot(index="quantile", columns="time", values="effect")
    ref = CA.mat(f"{key}.qd")
    close(q.loc[:, 5:].to_numpy(), ref[:, 4:], atol=1e-11)
    # Before treatment Stata uses the weights of each period, sp.discos their
    # average; model_info["period_weights"] gives its numbers
    grid = np.linspace(0, 1, 50)
    Q = {k: np.quantile(g["y"], grid) for k, g in d.groupby(["id", "time"])}
    W = np.asarray(mi["period_weights"])
    for t in range(1, 5):
        synth = sum(W[t - 1, j] * Q[j + 2, t] for j in range(7))
        close(Q[1, t] - synth, ref[:, t - 1], atol=1e-11)


def test_recentered_iv_matches_formulaiv():
    d = data("fiv")
    R = pd.read_csv(FIX / "dayone_formulaiv_R.csv").set_index("key")["value"]
    draws = [c for c in d if c.startswith("f")]
    for cov, key in ((None, "beta"), (["w"], "beta_w")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sp.recentered_iv(d, "y", "x", "z", draws, covariates=cov, ri=False)
        close(r.estimate, R[key])


def test_gvar_contemporaneous_effects_and_their_standard_errors(TS):
    # Same coefficients. The standard errors of the Stata command take the
    # estimated cointegrating vectors as known (its help says so): regressors
    # are the constant, the changes of the foreign variables and Pi z_{t-1}.
    # sp.gvar counts every level, so its standard errors are larger.
    d = data("gvar")
    g = sp.gvar(d, ["y", "p"], WEIGHTS, id="unit", time="t")
    X = np.stack([d.pivot(index="t", columns="unit", values=v) for v in ("y", "p")])
    star = np.einsum("ij,vtj->vti", WEIGHTS.to_numpy(), X)
    contemp = TS.mat("gvar1.contemp")  # unit, variable, coefficient, SE, ...
    for u in range(1, 5):
        own, fo = X[:, :, u - 1].T, star[:, :, u - 1].T
        z = np.column_stack([own[:-1], fo[:-1]])
        dy, dfo = np.diff(own, axis=0), np.diff(fo, axis=0)
        one = np.ones((len(z), 1))
        full = np.column_stack([one, dfo, z])
        Pi = np.linalg.lstsq(full, dy, rcond=None)[0][3:]
        D = np.column_stack([one, dfo, z @ Pi])
        XX = np.linalg.inv(D.T @ D)
        for e, v in enumerate(("y", "p")):
            ref = contemp[2 * (u - 1) + e]
            assert tuple(ref[:2]) == (u, e + 1)
            close(g.params[f"{u}.{v}:{v}*"], ref[2])
            b = XX @ D.T @ dy[:, e]
            res = dy[:, e] - D @ b
            se = np.sqrt(res @ res / (len(z) - D.shape[1]) * XX[e + 1, e + 1])
            close(se, ref[3])
            assert g.std_errors[f"{u}.{v}:{v}*"] > ref[3]


@pytest.mark.parametrize("reference", [0, 1])
def test_fairlie_matches_fairlier(reference):
    """Two groups of the same size, so neither program draws a subsample."""
    ref = pd.read_csv(FIX / "dayone_fairlie_R.csv")
    ref = ref[ref["reference"] == reference]
    names = ["x1", "x2", "x3"]
    assert list(ref["variable"]) == names
    ours = sp.fairlie(data("fairlie"), "y", "g", names, reference=reference).detailed
    np.testing.assert_allclose(ours["contribution"], ref["coef"], rtol=1e-9)
    np.testing.assert_allclose(ours["se"], ref["se"], rtol=1e-6)
