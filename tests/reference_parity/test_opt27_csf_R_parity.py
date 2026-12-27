"""Growing options of ``sp.causal_survival_forest`` against grf 2.6.1, tree by
tree.

A forest is random, so two forests are only compared statistically (the
seed study of ``test_causal_survival_forest_seed_mc_equivalence.py``). Given
the rows of one tree, though, its splits are not random when every variable
is a candidate at every node. ``_generate_opt27_csf_trees.R`` writes the rows
grf drew and the tree it grew on them, per option; the engine must grow the
same tree on the same rows. Whole grf forests, put into our forest object,
must then give grf's out-of-bag effects, little-bag variances, scores and
average effects.

The covariate and the times are rounded, so there are ties; the weights are
not integers.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.forest import _grf_engine as engine
from statspai.survival import causal_forest as module

FX = Path(__file__).parent / "_fixtures"
with gzip.open(FX / "opt27_csf_trees_R.json.gz", "rt", encoding="utf-8") as fh:
    R = json.load(fh)
D = pd.read_csv(FX / "opt27_csf_trees.csv")
X = np.ascontiguousarray(D[["x1", "x2"]].to_numpy(dtype=float))
N = len(D)
HORIZON = 4.0

# option of sp.causal_survival_forest per cell of the R script
CELLS = {
    "base": {},
    "survival_probability": {"target": "survival_probability"},
    "weights": {"weights": "wt"},
    "min_samples_leaf": {"min_samples_leaf": 15},
    "small_leaf": {"min_samples_leaf": 1},
    "split_alpha": {"split_alpha": 0.15},
    "alpha_zero": {"split_alpha": 0.0},
    "imbalance_penalty": {"imbalance_penalty": 0.003},
    "unstabilized": {"stabilize_splits": False},
    "unstabilized_penalty": {
        "stabilize_splits": False,
        "imbalance_penalty": 0.01,
        "split_alpha": 0.1,
    },
    "max_samples": {"max_samples": 0.8},
    "weights_all": {
        "weights": "wt",
        "stabilize_splits": False,
        "split_alpha": 0.02,
        "min_samples_leaf": 3,
    },
    "clusters": {"clusters": "cl"},
}
HONEST = {
    "honest": {"max_samples": 0.7, "honesty_fraction": 0.6},
    "honest_small": {
        "max_samples": 0.6,
        "honesty_fraction": 0.85,
        "min_samples_leaf": 2,
    },
    "honest_no_prune": {
        "max_samples": 0.6,
        "honesty_fraction": 0.85,
        "min_samples_leaf": 2,
        "honesty_prune_leaves": False,
    },
}


@pytest.fixture(scope="module")
def engine_call():
    """What the public function hands to the forest engine for the effects."""
    seen = {}
    real = module.engine.train_forest

    def spy(X, Y, *args, **kw):
        if kw.get("kind") == engine.KIND_CAUSAL_SURV:
            seen.update(kw)
        return real(X, Y, *args, **kw)

    def call(**options):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(module.engine, "train_forest", spy)
            sp.causal_survival_forest(
                D,
                time="time",
                event="event",
                treat="treat",
                covariates=["x1", "x2"],
                horizon=2.0,  # the moments below are grf's, not this call's
                W_hat=D["e"],
                mtry=50,
                n_estimators=60,
                **options,
            )
        return dict(seen)

    return call


def _moments(cell):
    """grf's A and B, the centred treatment, and the failures by the horizon."""
    y, e = D["time"].to_numpy(), D["event"].to_numpy()
    fail = ((e == 1) | (y >= HORIZON)).astype(float)
    return np.ascontiguousarray(
        np.column_stack([cell["A"], cell["B"], D["treat"] - D["e"], fail])
    )


def _grow(rows, M, kw):
    """One tree of the engine on ``rows`` with the options in ``kw``."""
    w = kw["sample_weight"]
    G = np.ones(N) if w is None else np.asarray(w)
    zero, one = np.zeros(N), np.zeros(1, dtype=np.int64)
    scratch = tuple(np.zeros(1) for _ in range(4))
    G = np.ascontiguousarray(G, dtype=float)
    out = engine._grow_tree(
        X, zero, zero, G, engine.KIND_CAUSAL_SURV,
        np.asarray(rows, dtype=np.int64), int(kw["min_node_size"]), float(kw["mtry"]),
        float(kw["alpha"]), float(kw["imbalance_penalty"]),
        bool(kw["stabilize_splits"]),
        0 if kw["max_depth"] is None else int(kw["max_depth"]), zero.copy(), one, one,
        scratch, zero.copy(), zero.copy(), 1, 1.0, False, M, np.zeros(1),
        np.zeros((N, 1)),
    )  # fmt: skip
    return out


def _leaves(tree, node=0):
    """The splits in depth-first order and the rows of the leaves."""
    at = {k: np.atleast_1d(v) for k, v in tree.items() if k != "samples"}
    if at["leaf"][node]:
        # the script's JSON writes a one-row leaf (and a one-node tree) unboxed
        rows = tree["samples"][node]
        return [], [sorted(np.atleast_1d(rows).astype(int).tolist())]
    here = [(int(at["var"][node]) - 1, float(at["val"][node]))]
    s1, l1 = _leaves(tree, int(at["left"][node]) - 1)
    s2, l2 = _leaves(tree, int(at["right"][node]) - 1)
    return here + s1 + s2, l1 + l2


def _ours(out, node=0):
    var, val, left, right, start, end, work = out
    if left[node] == -1:
        return [], [sorted(work[start[node] : end[node]].tolist())]
    here = [(int(var[node]), float(val[node]))]
    s1, l1 = _ours(out, left[node])
    s2, l2 = _ours(out, right[node])
    return here + s1 + s2, l1 + l2


@pytest.mark.parametrize("name", sorted(CELLS))
def test_trees_match_grf(name, engine_call):
    kw = engine_call(honest=False, ci_group_size=1, **CELLS[name])
    M = _moments(R[name])
    splits = 0
    for tree in R[name]["trees"]:
        got_s, got_l = _ours(_grow(tree["drawn"], M, kw))
        ref_s, ref_l = _leaves(tree)
        assert sorted(got_l) == sorted(ref_l)
        if name != "small_leaf" and "stabilize_splits" not in CELLS[name]:
            # these options allow leaves of one row, where two variables can
            # make the same split of the rows; grf then keeps the variable
            # its random candidate order puts first
            assert [v for v, _ in got_s] == [v for v, _ in ref_s]
            np.testing.assert_allclose(
                [c for _, c in got_s], [c for _, c in ref_s], rtol=1e-12
            )
        splits += len(ref_s)
    assert splits > 10  # the comparison is not about stumps


# --------------------------------------------------------------- honest trees


def _node_rows(tree):
    """Rows of every leaf of one grf tree, node by node (empty inside)."""
    return [np.atleast_1d(np.asarray(s, dtype=np.int64)) for s in tree["samples"]]


@pytest.mark.parametrize("name", sorted(HONEST))
def test_honest_trees_match_grf(name, engine_call):
    """grf fills the leaves with other rows than the ones that split them.

    The rows a tree drew but does not keep in a leaf are the ones it was
    grown on. Without pruning they are exactly the splitting half; with
    pruning too, as pruning only removes leaves that hold no row.
    """
    kw = engine_call(ci_group_size=1, **HONEST[name])
    M = _moments(R[name])
    share = kw["honesty_fraction"]
    empties = 0
    for tree in R[name]["trees"]:
        drawn = np.asarray(tree["drawn"], dtype=np.int64)
        filled = np.concatenate(_node_rows(tree))
        grow = np.setdiff1d(drawn, filled)
        assert drawn.size == int(N * kw["sample_fraction"])
        assert grow.size == int(np.ceil(drawn.size * share))
        var, val, left, right, _, _, _ = _grow(grow, M, kw)
        offsets, members = engine._assign_leaves(X, filled, var, val, left, right)
        empties += int(np.sum((np.diff(offsets) == 0) & (left == -1)))
        root = 0
        if kw["honesty_prune_leaves"]:
            root, left, right = engine._prune_empty_leaves(left, right, offsets)

        def walk(node):
            if left[node] == -1:
                return [], [sorted(members[offsets[node] : offsets[node + 1]].tolist())]
            s1, l1 = walk(left[node])
            s2, l2 = walk(right[node])
            return [(int(var[node]), float(val[node]))] + s1 + s2, l1 + l2

        got_s, got_l = walk(root)
        ref_s, ref_l = _leaves(tree)
        assert sorted(got_l) == sorted(ref_l)
        np.testing.assert_allclose(got_s, ref_s, rtol=1e-12)
    if name != "honest":
        assert empties > 0  # the pruning step had something to decide


# --------------------------------------------------------------- whole forests

BAGS = {
    "two": {},
    "four": {"ci_group_size": 4, "max_samples": 0.4, "weights": "wt"},
    "no_prune": {"honesty_prune_leaves": False, "honesty_fraction": 0.7},
    "cluster": {"clusters": "cl"},
    "cluster_equal": {"clusters": "cl", "equalize_cluster_weights": True},
    "cluster_weight": {"clusters": "cl", "weights": "wt"},
}


def _packed(tree, M, G):
    """A grf tree in the form the engine's own trees have."""
    leaf = np.atleast_1d(tree["leaf"]).astype(bool)
    at = {k: np.atleast_1d(tree[k]) for k in ("var", "val", "left", "right")}
    child = {
        k: np.where(leaf, 0, at[k]).astype(np.int64) - 1 for k in ("left", "right")
    }
    rows = _node_rows(tree)
    offsets = np.concatenate([[0], np.cumsum([r.size for r in rows])]).astype(np.int64)
    members = np.concatenate(rows).astype(np.int64)
    values, filled = engine.leaf_values_ext(
        engine.KIND_CAUSAL_SURV, offsets, members, M, G, np.zeros(1)
    )
    return (
        0, np.where(leaf, 0, at["var"]).astype(np.int64) - 1, at["val"].astype(float),
        child["left"], child["right"], offsets, members, values, filled,
        np.asarray(tree["drawn"], dtype=np.int64),
    )  # fmt: skip


@pytest.mark.parametrize("name", sorted(BAGS))
def test_forest_output_matches_grf(name, monkeypatch):
    """The public function, given grf's trees and censoring-adjusted moments,
    returns grf's effects, variances, scores and average effects."""
    ref = R["forests"][name]
    M = _moments(ref)
    real_scores, real_train = module.csf_scores, module.engine.train_forest

    def scores(*args, **kw):
        out = real_scores(*args, **kw)
        out.update(A=M[:, 0], B=M[:, 1])
        return out

    def train(X_, Y_, *args, **kw):
        if kw.get("kind") != engine.KIND_CAUSAL_SURV:
            return real_train(X_, Y_, *args, **kw)
        G = (
            np.ones(N)
            if kw["sample_weight"] is None
            else np.asarray(kw["sample_weight"])
        )
        codes = np.arange(N) if kw["clusters"] is None else kw["clusters"]
        forest = engine._assemble(
            [_packed(t, M, np.ascontiguousarray(G, dtype=float)) for t in ref["trees"]],
            engine.KIND_CAUSAL_SURV, N, 2, int(kw["ci_group_size"]), codes, dict(kw),
        )  # fmt: skip
        forest.params = np.zeros(1)
        return forest

    monkeypatch.setattr(module, "csf_scores", scores)
    monkeypatch.setattr(module.engine, "train_forest", train)
    r = sp.causal_survival_forest(
        D, time="time", event="event", treat="treat", covariates=["x1", "x2"],
        horizon=HORIZON, W_hat=D["e"], n_estimators=60, **BAGS[name],
    )  # fmt: skip
    assert ref["ci_group_size"] == BAGS[name].get("ci_group_size", 2)
    np.testing.assert_allclose(r.cate, ref["predictions"], rtol=1e-9)
    np.testing.assert_allclose(r.cate_variance, ref["variance"], rtol=1e-7)
    np.testing.assert_allclose(r.get_scores(), ref["scores"], rtol=1e-9)
    np.testing.assert_allclose([r.ate, r.se], ref["ate"], rtol=1e-9)
    b = r.best_linear_projection(X)
    np.testing.assert_allclose(b["coef"], ref["blp"], rtol=1e-8)
    np.testing.assert_allclose(b["se"], ref["blp_se"], rtol=1e-8)


# ----------------------------------------------- options grf does not have


@pytest.mark.parametrize("depth", [1, 2])
def test_max_depth_cuts_the_grf_tree(depth, engine_call):
    """grf has no depth limit: the engine's tree is grf's, cut at that depth."""
    kw = engine_call(honest=False, ci_group_size=1, max_depth=depth)
    M = _moments(R["base"])

    def cut(tree, node, level):
        at = {k: np.atleast_1d(v) for k, v in tree.items() if k != "samples"}
        if level == depth or at["leaf"][node]:
            return []
        here = [(int(at["var"][node]) - 1, float(at["val"][node]))]
        return (
            here
            + cut(tree, int(at["left"][node]) - 1, level + 1)
            + cut(tree, int(at["right"][node]) - 1, level + 1)
        )

    for tree in R["base"]["trees"]:
        got, _ = _ours(_grow(tree["drawn"], M, kw))
        want = cut(tree, 0, 0)
        assert len(want) >= depth
        np.testing.assert_allclose(got, want, rtol=1e-12)


def _fit(**options):
    return sp.causal_survival_forest(
        D, time="time", event="event", treat="treat", covariates=["x1", "x2"],
        horizon=HORIZON, W_hat=D["e"], n_estimators=60, **options,
    )  # fmt: skip


def test_propensity_bounds_only_enter_the_average_score():
    """The forest keeps the propensities it was given; the clipped ones
    divide the correction term of the doubly robust score."""
    a, b = _fit(), _fit(propensity_bounds=(0.4, 0.6))
    np.testing.assert_array_equal(a.cate, b.cate)
    e, c = D["e"].to_numpy(), D["e"].clip(0.4, 0.6).to_numpy()
    assert (e != c).sum() > 50
    lift = (a.get_scores() - a.cate) * (e * (1 - e)) / (c * (1 - c))
    np.testing.assert_allclose(b.get_scores(), b.cate + lift, rtol=1e-10)
    np.testing.assert_allclose(b.ate, np.mean(b.cate + lift), rtol=1e-12)


def test_failure_times_grid():
    """All observed event times are the default grid, and a coarser one
    rounds the event times of the nuisance curves down (grf's rule: with
    ``failure.times=g`` its survival forest returns, bit for bit, the
    predictions of the rounded times)."""
    times = np.unique(D.loc[D["event"] == 1, "time"])
    np.testing.assert_array_equal(_fit().cate, _fit(failure_times=times).cate)
    g = np.array([0.05, 0.5, 1.0, 1.75, 3.0, 4.5, 7.0])
    down = D.assign(time=g[np.searchsorted(g, D["time"], side="right") - 1])
    kw = dict(time="time", event="event", covariates=["x1", "x2"], n_estimators=60)
    a = sp.survival_forest(D, failure_times=g, **kw)
    b = sp.survival_forest(down, failure_times=g, **kw)
    np.testing.assert_array_equal(a.predictions, b.predictions)
