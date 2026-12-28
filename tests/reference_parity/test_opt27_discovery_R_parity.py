"""Options of the causal-discovery functions against R.

Reference numbers: ``_fixtures/_generate_opt27_discovery.R`` (pcalg 2.7-12,
bnlearn 5.2.1, InvariantCausalPrediction 0.8, mgcv, CompQuadForm) on
``opt27_discovery_data.csv``.

Graphs are compared entry by entry. ``sp.pc_algorithm(required=)`` did not
apply Meek's fourth rule with the default ``collider_conflict="first"``
before 1.67: on the kite of data set ``g0`` a required edge left ``a - b``
undirected that ``pcalg::addBgKnowledge`` directs.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

import statspai as sp
from statspai.causal_discovery._icp_nonlinear import ResidualTester

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "opt27_discovery_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "opt27_discovery_data.csv")
KEY = {"ids": lambda c: c["case"]}


def _part(case):
    d = DATA[DATA["case"] == case].drop(columns="case")
    return d.dropna(axis=1, how="all").reset_index(drop=True)


def _pc(case, **kw):
    # "last" is the collider rule of pcalg::pc
    kw = {"alpha": 0.01, "collider_conflict": "last", **kw}
    return sp.pc_algorithm(_part(case), **kw)


# ------------------------------------------------- background knowledge
@pytest.mark.parametrize("ref", REF["bk"], **KEY)
@pytest.mark.parametrize("rule", ["first", "last"])
def test_required_edge_gives_the_graph_of_add_bg_knowledge(ref, rule):
    plain = _pc(ref["case"], collider_conflict=rule)
    if rule == "first" and plain["orientation_conflicts"]:
        return  # pcalg resolves the clash the other way; "last" covers it
    np.testing.assert_array_equal(plain["cpdag"], np.array(ref["cpdag"]))
    names = plain["variables"]
    for known in ref["known"]:
        if not known["ok"]:
            continue  # contradicts the graph, pcalg returns nothing
        edge = (names[known["from"]], names[known["to"]])
        got = _pc(ref["case"], collider_conflict=rule, required=[edge])
        np.testing.assert_array_equal(got["cpdag"], np.array(known["cpdag"]))


def test_background_knowledge_on_an_unknown_variable_warns():
    plain = _pc("g0")
    for option in ("required", "forbidden"):
        with pytest.warns(sp.AssumptionWarning, match="v_typo"):
            got = _pc("g0", **{option: [("v0", "v_typo")]})
        np.testing.assert_array_equal(got["cpdag"], plain["cpdag"])


def test_the_kite_needs_meeks_fourth_rule():
    ref = REF["bk"][0]
    known = {(k["from"], k["to"]): np.array(k["cpdag"]) for k in ref["known"]}
    assert ref["cpdag"][0][3] == ref["cpdag"][3][0] == 1
    # c -> e (1 -> 2) directs e -> b (2 -> 3) and then a -> b (0 -> 3)
    assert known[(1, 2)][0, 3] == 1 and known[(1, 2)][3, 0] == 0
    assert sum(k["ok"] for b in REF["bk"] for k in b["known"]) >= 28


@pytest.mark.parametrize("ref", REF["bk"], **KEY)
def test_required_edge_survives_as_with_fixed_edges(ref):
    names = _pc(ref["case"])["variables"]
    a, b = (names[i] for i in ref["fixed"])
    got = _pc(ref["case"], required=[(a, b)])["skeleton"]
    np.testing.assert_array_equal(got, np.array(ref["fixed_skeleton"]))


@pytest.mark.parametrize("ref", REF["bk"], **KEY)
def test_forbidden_pair_gives_the_skeleton_of_fixed_gaps(ref):
    names = _pc(ref["case"])["variables"]
    a, b = (names[i] for i in ref["gap"])
    got = _pc(ref["case"], forbidden=[(a, b)])
    want = np.array(ref["gap_cpdag"])
    np.testing.assert_array_equal(got["skeleton"], (want + want.T > 0) * 1)


def test_fixed_gaps_of_pcalg_draws_a_collider_the_data_reject():
    """The one difference in the arrows. In the chain a -> c -> b the pair
    (a, b) is separated by c. With the pair fixed as a gap ``pcalg::pc`` has
    no separating set and takes c for a collider; ``sp`` leaves the edges
    undirected, which is the graph of the data without the restriction."""
    chain = pd.read_csv(FIX / "opt27_discovery_chain.csv")
    ref = REF["chain"]
    assert ref["p_given_c"] > 0.5  # a _||_ b | c is accepted by pcalg's test
    got = sp.pc_algorithm(
        chain, alpha=0.01, collider_conflict="last", forbidden=[("a", "b")]
    )
    np.testing.assert_array_equal(got["cpdag"], np.array(ref["plain"]))
    assert ref["fixed_gap"] == [[0, 1, 0], [0, 0, 0], [0, 1, 0]]


# -------------------------------------------------------- Cressie-Read
@pytest.mark.parametrize("ref", REF["cr"], **KEY)
def test_cressie_read_graphs(ref):
    d = _part(ref["case"])
    pc = sp.pc_algorithm(d, ci_test="cressie-read", collider_conflict="last")
    np.testing.assert_array_equal(pc["cpdag"], np.array(ref["cpdag"]))
    pag = sp.fci(d, ci_test="cressie-read")
    marks = np.zeros((d.shape[1], d.shape[1]), dtype=int)
    code = {"o": 1, ">": 2, "<": 2, "-": 3}
    at = {c: i for i, c in enumerate(d.columns)}
    for a, mark, b in pag.edges:
        # pcalg: [i, j] is the mark at j; the generator stores the transpose
        marks[at[a], at[b]] = code[mark[-1]]
        marks[at[b], at[a]] = code[mark[0]]
    np.testing.assert_array_equal(marks.T, np.array(ref["pag"]))


@pytest.mark.parametrize("ref", REF["cr"], **KEY)
def test_cressie_read_p_values(ref):
    from statspai.causal_discovery._ci import discrete_pvalue

    X = _part(ref["case"]).to_numpy().astype(int)
    for key, args in (
        ("p01", (0, 1, [])),
        ("p01_2", (0, 1, [2])),
        ("p23_01", (2, 3, [0, 1])),
    ):
        got = discrete_pvalue(X, *args, "cressie-read")
        assert got == pytest.approx(ref[key], rel=1e-9)


# --------------------------------------------- additive-noise regressions
@pytest.mark.parametrize("ref", REF["noise"], **KEY)
@pytest.mark.parametrize("regressor", ["linear", "spline"])
@pytest.mark.parametrize("test", ["hsic", "kci"])
def test_anm_and_resit_test_the_residuals_of_lm(ref, regressor, test):
    """The p-values are those of ``sp.hsic_test`` (compared with dHSIC) and
    ``sp.kci_test`` on the residuals of R ``lm``."""
    d = _part(ref["case"])
    z = (d - d.mean()) / d.std(ddof=0)
    r = ref[regressor]

    def of(residual, others):
        frame = z[others].assign(r=np.array(residual))
        fn = sp.hsic_test if test == "hsic" else sp.kci_test
        return fn(frame, others if len(others) > 1 else others[0], "r")

    # y = v0, x = v1: forward regresses v0 on v1
    res = sp.anm(d, "v1", "v0", regressor=regressor, test=test)
    fwd, back = of(r["forward"], ["v1"]), of(r["backward"], ["v0"])
    assert res.statistic_forward == pytest.approx(fwd.statistic, rel=1e-8)
    assert res.pvalue_forward == pytest.approx(fwd.pvalue, rel=1e-7)
    assert res.statistic_backward == pytest.approx(back.statistic, rel=1e-8)
    assert res.pvalue_backward == pytest.approx(back.pvalue, rel=1e-7)

    # The graph is a -> b -> c, a -> c with v0 = c: v0 on the other two is
    # the residual whose dependence is reported when v0 comes last.
    fit = sp.resit(d, regressor=regressor, test=test, alpha=1 - 1e-12)
    if fit.order[-1] == "v0":
        full = of(r["v0_on_v1_v2"], ["v1", "v2"])
        got = fit.residual_tests.set_index("child").loc["v0"]
        assert got["statistic"] == pytest.approx(full.statistic, rel=1e-8)
        assert got["pvalue"] == pytest.approx(full.pvalue, rel=1e-7)
    else:
        assert regressor == "linear"  # a straight line gets the order wrong


def test_resit_finds_the_order_with_the_spline():
    for case, test in itertools.product(("n0", "n1"), ("hsic", "kci")):
        fit = sp.resit(_part(case), regressor="spline", test=test)
        assert fit.order == ["v2", "v1", "v0"]


def test_anm_split_fits_on_one_half_and_tests_on_the_other():
    d = _part("n0")
    z = (d - d.mean()) / d.std(ddof=1)
    order = np.random.default_rng(4).permutation(len(d))
    a, b = np.sort(order[: len(d) // 2]), np.sort(order[len(d) // 2 :])
    slope, const = np.polyfit(z["v1"].iloc[a], z["v0"].iloc[a], 1)
    held = z.iloc[b].assign(r=lambda f: f["v0"] - const - slope * f["v1"])
    want = sp.hsic_test(held, "v1", "r")
    res = sp.anm(d, "v1", "v0", regressor="linear", split=True, seed=4)
    assert res.pvalue_forward == pytest.approx(want.pvalue, rel=1e-9)


# ------------------------------------------------ simulated null laws
def test_spectral_p_values_are_the_tail_of_the_weighted_chi_square():
    """Imhof's integral of the same mixture. 200,000 draws have a standard
    error of 7.5e-4 at p = 0.13; the bound is five of them."""
    d = _part("g6").head(60)
    for ref, res in (
        ("hsic", sp.hsic_test(d, "v1", "v3", method="spectral", n_perm=200_000)),
        ("kci", sp.kci_test(d, "v1", "v3", method="spectral", n_null=200_000)),
        (
            "kci_given_v0",
            sp.kci_test(d, "v1", "v3", "v0", method="spectral", n_null=200_000),
        ),
    ):
        want = REF["mixture"][ref]
        assert res.statistic == pytest.approx(want["stat"], rel=1e-8)
        assert res.pvalue == pytest.approx(want["p"], abs=3.8e-3)


def test_permutation_p_value_against_all_permutations():
    """Seven rows: the p-value over all 5,040 permutations is known."""
    from statspai.causal_discovery.kernel_tests import _permutation_pvalue

    d = _part("g6").head(7)
    H = np.eye(7) - 1 / 7

    def kernel(v):  # bandwidth 1
        return np.exp(-((v[:, None] - v[None]) ** 2) / 2)

    Kx, y = kernel(d["v0"].to_numpy()), d["v4"].to_numpy()

    def stat(v):
        return np.trace(H @ Kx @ H @ kernel(v)) / 7

    every = np.array([stat(y[list(p)]) for p in itertools.permutations(range(7))])
    exact = (every >= stat(y) - 1e-12).mean()
    rng = np.random.default_rng(0)
    got = _permutation_pvalue([Kx, kernel(y)], stat(y), 40_000, rng)
    res = sp.hsic_test(
        _part("g6").head(40), "v0", "v4", method="permutation", n_perm=99
    )
    assert res.pvalue * 100 == pytest.approx(round(res.pvalue * 100), abs=1e-9)
    # Monte Carlo: five standard errors
    assert got == pytest.approx(exact, abs=5 * np.sqrt(exact * (1 - exact) / 4e4))


# --------------------------------------------------------------- icp
def test_max_subset_size_keeps_the_small_sets_of_icp():
    frame = pd.read_csv(FIX / "icp_data.csv")
    kept = 0
    for ref in REF["icp"]:
        rows = frame[frame["case"] == ref["case"]]
        args = rows[ref["columns"]], rows["y"].to_numpy(), rows["env"].to_numpy()
        for cap in (0, 1, 2):
            res = sp.icp(*args, test="normal", max_subset_size=cap)
            want = [s for s in ref["accepted"] if len(s) <= cap]
            assert sorted(sorted(s) for s in res.accepted_subsets) == sorted(
                sorted(s) for s in want
            )
            both = set.intersection(*(set(s) for s in want)) if want else set()
            assert res.parents == both
            kept += len(want)
    assert kept >= 20


@pytest.mark.parametrize("ref", REF["gam_k"], ids=lambda r: f"{r['case']}{r['x']}")
def test_gam_k_is_the_basis_size_of_mgcv(ref):
    d = pd.read_csv(FIX / "nonlinear_icp_data.csv")
    d = d[d["case"] == ref["case"]]
    X, y, env = d[["x1", "x2", "x3"]], d["y"].to_numpy(), d["env"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.AssumptionWarning)
        tester = ResidualTester(X, y, env, "gam", "ks", 6)
        resid = tester._residuals([list(X).index(ref["x"])])
        p, _ = tester.pvalue([ref["x"]])
        assert resid @ resid == pytest.approx(ref["rss"], rel=1e-6)
        assert p == pytest.approx(ref["p"], rel=1e-6, abs=1e-300)
        fit = sp.icp(
            X[[ref["x"]]], y, env, method="nonlinear", test="ks", gam_k=6
        ).accepted_subsets
    assert (frozenset([ref["x"]]) in fit) is (ref["p"] >= 0.05)


@pytest.mark.parametrize("name", ["hill_climb", "ges"])
def test_a_search_cut_short_warns(name):
    search = getattr(sp, name)
    with pytest.warns(sp.ConvergenceWarning, match="max_iter=2"):
        search(_part("g3"), max_iter=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", sp.ConvergenceWarning)
        search(_part("g3"))


# --------------------------------------------------- bootstrap of edges
@pytest.mark.parametrize("ref", REF["averaged"])
def test_threshold_selects_the_edges_of_averaged_network(ref):
    name = ref["key"].split("_")[0]
    seed, n_boot = {"gaussian": (11, 40), "discrete": (12, 40)}[name]
    out = sp.bootstrap_edges(
        pd.read_csv(FIX / f"bootstrap_edges_{name}.csv"),
        "hill_climb",
        n_boot=n_boot,
        seed=seed,
        threshold=ref["threshold"],
    )
    stable = out[out["stable"]]
    pairs = {"-".join(sorted(p)) for p in zip(stable["from"], stable["to"])}  # noqa
    assert pairs == set(ref["pairs"])


def test_bootstrap_of_ges_equals_pcalg_ges_on_the_same_resamples():
    out = sp.bootstrap_edges(
        pd.read_csv(FIX / "bootstrap_edges_gaussian.csv"), "ges", n_boot=40, seed=11
    )
    got = {(r["from"], r["to"]): r for _, r in out.iterrows()}
    assert set(got) == {(r["from"], r["to"]) for r in REF["ges_strength"]}
    for r in REF["ges_strength"]:
        row = got[(r["from"], r["to"])]
        assert row["strength"] == pytest.approx(r["strength"], abs=1e-12)
        assert row["direction"] == pytest.approx(r["direction"], abs=1e-12)


@pytest.mark.parametrize("name", ["lingam", "notears"])
def test_bootstrap_by_name_equals_the_function(name):
    d = pd.read_csv(FIX / "bootstrap_edges_gaussian.csv").iloc[:, :4]
    kw = dict(n_boot=8, seed=5)
    by_name = sp.bootstrap_edges(d, name, **kw)
    by_call = sp.bootstrap_edges(d, getattr(sp, name), **kw)
    pd.testing.assert_frame_equal(by_name, by_call)
    assert by_name["strength"].max() == 1.0


# ------------------------------------ penalties of the continuous learners
@pytest.mark.parametrize("noise", ["equal", "unequal"])
@pytest.mark.parametrize("lambda1, lambda2", [(0.2, 5.0), (0.02, 1.0), (0.5, 20.0)])
def test_golem_solves_its_first_order_conditions(noise, lambda1, lambda2):
    """The penalised likelihood of Ng et al. (2020), written out here: zero
    gradient where the weight is not zero, no larger than ``lambda1`` where
    it is. No R or Stata program fits it."""
    d = _part("g0")
    X = (d - d.mean()).to_numpy()
    p = X.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.golem(d, noise=noise, lambda1=lambda1, lambda2=lambda2)
    B = res["weights"].to_numpy()

    def smooth(W):
        rss = ((X - X @ W) ** 2).sum(axis=0)
        fit = p * np.log(rss.sum()) if noise == "equal" else np.log(rss).sum()
        h = np.trace(expm(W * W)) - p
        return fit / 2 - np.linalg.slogdet(np.eye(p) - W)[1] + lambda2 * h

    assert res["score"] == pytest.approx(
        smooth(B) + lambda1 * np.abs(B).sum(), rel=1e-10
    )
    for i, j in itertools.permutations(range(p), 2):
        step = np.zeros((p, p))
        step[i, j] = 1e-5
        slope = (smooth(B + step) - smooth(B - step)) / 2e-5
        if abs(B[i, j]) > 1e-8:
            # central difference: 1e-10 of truncation, 1e-9 of rounding
            assert slope == pytest.approx(-lambda1 * np.sign(B[i, j]), abs=1e-6)
        else:
            assert abs(slope) <= lambda1 + 1e-6


@pytest.mark.parametrize(
    "hidden, lambda1, lambda2", [(3, 0.05, 0.01), (7, 0.02, 0.05), (4, 0.0, 0.02)]
)
def test_notears_mlp_objective_at_other_penalties(hidden, lambda1, lambda2):
    """Loss, penalties and constraint of Zheng et al. (2020) written out."""
    from statspai.causal_discovery.notears_mlp import _MLPProblem

    d = _part("n0")
    X = ((d - d.mean()) / d.std(ddof=0)).to_numpy()
    n, p = X.shape
    prob = _MLPProblem(X, hidden, lambda1, lambda2)
    theta = np.abs(prob.start(3))
    P, bp, N, bn, V, c = prob.unpack(theta)
    A = (P - N).reshape(p, hidden, p)
    W2 = np.array([[(A[j, :, i] ** 2).sum() for j in range(p)] for i in range(p)])
    loss = 0.0
    for j in range(p):
        bias = (bp - bn)[j * hidden : (j + 1) * hidden]
        layer = 1 / (1 + np.exp(-(X @ A[j].T + bias)))
        loss += ((X[:, j] - layer @ V[j] - c[j]) ** 2).sum() / (2 * n)
    h = np.trace(expm(W2)) - p
    want = loss + 0.7 * h + 1.5 * h**2
    want += lambda1 * (P.sum() + N.sum())
    want += 0.5 * lambda2 * ((A**2).sum() + (V**2).sum())
    assert prob.objective(theta, 3.0, 0.7)[0] == pytest.approx(want, rel=1e-12)
    res = sp.notears_mlp(d, hidden=hidden, lambda1=lambda1, lambda2=lambda2)
    assert res["hidden"] == hidden and res["is_dag"]


def test_threshold_of_the_continuous_learners():
    """``w_threshold`` cuts the reported weights and changes nothing else."""
    d = _part("g3")
    full = sp.notears_mlp(_part("n0"), w_threshold=0.0)["weights"].to_numpy()
    cut = sp.notears_mlp(_part("n0"), w_threshold=0.8)["adjacency"].to_numpy()
    np.testing.assert_array_equal(cut, np.where(full < 0.8, 0.0, full))
    raw = sp.golem(d, w_threshold=0.0)["weights"].to_numpy()
    kept = sp.golem(d, w_threshold=0.6)
    assert kept["n_pruned"] == 0
    np.testing.assert_array_equal(
        kept["adjacency"], np.where(np.abs(raw) <= 0.6, 0.0, raw)
    )


# -------------------------------------------------------------- pcmci
def test_pcmci_levels_and_cap_on_the_conditions():
    """``max_conds_dim=0`` keeps every lag whose marginal correlation is
    significant at ``pc_alpha``; the second stage then conditions on them.
    ``mci_alpha`` is the level of the reported links."""
    X = _part("g3").to_numpy()[:400, :3]
    d = pd.DataFrame(np.cumsum(X, axis=0) - 0.6 * np.cumsum(X, axis=0).mean())
    d = d.diff().add(0.5 * d.diff().shift(1)).dropna().reset_index(drop=True)
    d.columns = ["a", "b", "c"]
    tau, level = 2, 0.2
    res = sp.pcmci(d, tau_max=tau, pc_alpha=level, mci_alpha=0.01, max_conds_dim=0)
    np.testing.assert_array_equal(res.adjacency[1:], res.p_matrix[1:] < 0.01)
    V = d.to_numpy()
    lag = {
        (i, s): V[2 * tau - s : len(V) - s, i]
        for i in range(3)
        for s in range(2 * tau + 1)
    }
    pvalue = sp.partial_corr_pvalue
    parents = {
        j: [
            (i, s)
            for i in range(3)
            for s in range(1, tau + 1)
            if pvalue(lag[(i, s)], lag[(j, 0)], None) <= level
        ]
        for j in range(3)
    }
    assert 0 < sum(map(len, parents.values())) < 18
    for i, j, s in itertools.product(range(3), range(3), range(1, tau + 1)):
        cond = [c for c in parents[j] if c != (i, s)]
        cond += [(k, t + s) for k, t in parents[i] if (k, t + s) not in cond]
        Z = np.column_stack([lag[c] for c in cond]) if cond else None
        want = pvalue(lag[(i, s)], lag[(j, 0)], Z)
        assert res.p_matrix[s, i, j] == pytest.approx(want, rel=1e-9)
