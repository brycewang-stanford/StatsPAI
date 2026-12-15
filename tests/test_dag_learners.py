"""sp.golem and sp.notears_mlp: known graphs, invariances, refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_discovery.golem import _prune_to_dag
from statspai.causal_discovery.notears_mlp import _MLPProblem
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def linear():
    rng = np.random.default_rng(5)
    e = rng.normal(size=(4, 3000))
    a = e[0]
    b = 1.2 * a + e[1]
    c = -0.8 * a + 0.9 * b + e[2]
    d = 1.1 * c + e[3]
    return pd.DataFrame({"d": d, "c": c, "b": b, "a": a})


def test_golem_recovers_graph_and_coefficients(linear):
    res = sp.golem(linear, lambda1=0.0)
    truth = {("a", "b"): 1.2, ("a", "c"): -0.8, ("b", "c"): 0.9, ("c", "d"): 1.1}
    got = {(i, j): w for i, j, w in res["edges"]}
    assert set(got) == set(truth)
    # without the L1 penalty this is close to maximum likelihood: standard
    # errors are below 0.03 at n = 3000
    for k, w in truth.items():
        assert got[k] == pytest.approx(w, abs=0.08)
    assert res["is_dag"] and res["n_pruned"] == 0 and res["converged"]


def test_golem_penalty_shrinks_the_fit(linear):
    weak, strong = (
        np.abs(sp.golem(linear, lambda1=v)["weights"].to_numpy()).sum()
        for v in (0.0, 0.2)
    )
    assert strong < weak


def test_golem_ignores_row_order_and_location(linear):
    one = sp.golem(linear)["weights"]
    two = sp.golem(linear.iloc[::-1] + 7.0)["weights"]
    np.testing.assert_allclose(one, two, atol=1e-5)  # optimiser tolerance


@pytest.mark.parametrize("seed", range(5))
def test_golem_unequal_variances_recovers_the_skeleton(seed):
    # a linear Gaussian graph is identified up to its Markov class
    rng = np.random.default_rng(seed)
    d = 5
    order = rng.permutation(d)
    B = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < 0.4:
                B[order[a], order[b]] = rng.choice([-1, 1]) * rng.uniform(0.6, 1.6)
    sd = rng.uniform(0.5, 2, d)
    X = rng.normal(size=(2000, d)) * sd @ np.linalg.inv(np.eye(d) - B)
    dag = sp.golem(pd.DataFrame(X, columns=list("abcde")), noise="unequal")["dag"]
    got = dag.to_numpy() != 0
    np.testing.assert_array_equal(got | got.T, (B != 0) | (B.T != 0))


def test_prune_to_dag_drops_the_weakest_edge_of_a_cycle():
    W = np.array([[0, 1.0, 0], [0, 0, 0.9], [0.4, 0, 0]])
    pruned, dropped = _prune_to_dag(W)
    assert dropped == 1
    np.testing.assert_array_equal(pruned, [[0, 1.0, 0], [0, 0, 0.9], [0, 0, 0]])


def test_golem_warns_when_stopped_early(linear):
    from statspai.exceptions import ConvergenceWarning

    with pytest.warns(ConvergenceWarning, match="max_iter=2"):
        res = sp.golem(linear, max_iter=2)
    assert not res["converged"]


def test_mlp_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    p = _MLPProblem(rng.normal(size=(30, 3)), 2, 0.03, 0.02)
    theta = np.abs(p.start(1))
    _, grad = p.objective(theta, 2.0, 0.5)
    step = 1e-6
    for k in rng.choice(p.size, 25, replace=False):
        e = np.zeros(p.size)
        e[k] = step
        slope = (
            p.objective(theta + e, 2.0, 0.5)[0] - p.objective(theta - e, 2.0, 0.5)[0]
        ) / (2 * step)
        assert grad[k] == pytest.approx(slope, abs=1e-7)


def test_mlp_finds_a_dependence_that_is_not_linear():
    rng = np.random.default_rng(2)
    a = rng.uniform(-2, 2, 300)
    b = a**2 + 0.2 * rng.normal(size=300)
    df = pd.DataFrame({"b": b, "a": a})
    # no correlation in the population: the linear model sees nothing, and
    # neither do the networks at the default penalties (documented)
    assert sp.notears(df)["edges"] == []
    assert sp.notears_mlp(df)["edges"] == []
    res = sp.notears_mlp(df, hidden=5, lambda1=0.001, lambda2=0.001)
    assert [e[:2] for e in res["edges"]] == [("a", "b")]
    assert res["h_value"] <= 1e-8
    # what is left of b is its noise: 0.04 / Var(b) = 0.03
    assert res["mse"]["b"] < 0.1
    assert res["mse"]["a"] == pytest.approx(1.0, abs=0.02)


def test_mlp_is_reproducible():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("xyz"))
    df["z"] += np.sin(df["x"])
    one, two = (sp.notears_mlp(df, hidden=3, seed=1)["weights"] for _ in "ab")
    pd.testing.assert_frame_equal(one, two)


@pytest.mark.parametrize("f", [sp.golem, sp.notears_mlp])
def test_refusals(f):
    df = pd.DataFrame({"a": np.arange(30.0), "s": ["u", "v"] * 15})
    with pytest.raises(MethodIncompatibility, match="numeric"):
        f(df, ["a", "s"])
    with pytest.raises(MethodIncompatibility, match="at least two"):
        f(df, ["a"])
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        f(df.assign(b=df["a"] ** 2), ["a", "b"], w_threshold=-1)
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(3, 5)))
    wide.columns = list("abcde")
    with pytest.raises(DataInsufficient, match="rows"):
        f(wide)


def test_golem_unknown_noise():
    with pytest.raises(MethodIncompatibility, match="equal"):
        sp.golem(pd.DataFrame({"a": [1.0], "b": [2.0]}), noise="ev")
