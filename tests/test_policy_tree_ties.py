"""Ties between optimal policy trees: the rule that breaks them, the count.

The reference is an enumeration that shares no code with the search. Scores
are integers (or integer-valued), so equal sums are exactly equal and the
enumeration needs no tolerance.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.policy_learning._exact_tree import exact_policy_tree, search_exact_tree
from statspai.policy_learning._multi_action import search_exact_multi_tree
from statspai.policy_learning._ties import tie_report


def _plans(X, idx, depth, m, n_act):
    """Every admissible tree, as nested tuples, on the rows ``idx``."""
    if idx.size >= m:
        for a in range(n_act):
            yield ("leaf", a)
    if depth == 0:
        return
    for k in range(X.shape[1]):
        for t in np.unique(X[:, k])[:-1]:
            low = X[idx, k] <= t
            if low.sum() < m or (~low).sum() < m:
                continue
            below = list(_plans(X, idx[low], depth - 1, m, n_act))
            above = list(_plans(X, idx[~low], depth - 1, m, n_act))
            for x, z in itertools.product(below, above):
                yield ("split", k, float(t), x, z)


def _act(plan, row):
    while plan[0] == "split":
        plan = plan[3] if row[plan[1]] <= plan[2] else plan[4]
    return plan[1]


def _depth(plan):
    return 0 if plan[0] == "leaf" else 1 + max(_depth(plan[3]), _depth(plan[4]))


def _as_plan(node):
    if node["type"] == "leaf":
        return ("leaf", node["action"])
    return (
        "split",
        node["feature"],
        node["threshold"],
        _as_plan(node["left"]),
        _as_plan(node["right"]),
    )


def _brute(X, R, depth, m):
    """Optimal plans and the number of distinct functions among them.

    Two plans are the same function when they agree on every combination of
    the covariates' values and one value beyond the largest.
    """
    n, p = X.shape
    best, winners = -np.inf, []
    for plan in _plans(X, np.arange(n), depth, m, R.shape[1]):
        value = sum(R[i, _act(plan, X[i])] for i in range(n))
        if value > best:
            best, winners = value, [plan]
        elif value == best:
            winners.append(plan)
    cells = list(
        itertools.product(*[np.r_[np.unique(X[:, k]), np.inf] for k in range(p)])
    )
    functions = {tuple(_act(w, c) for c in cells) for w in winners}
    return best, winners, functions, cells


@pytest.mark.parametrize("depth, m", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_count_and_choice_against_enumeration(depth, m):
    rng = np.random.default_rng(7 + depth + 10 * m)
    seen_ties = 0
    for _ in range(40 if depth == 1 else 12):
        n = int(rng.integers(5, 8))
        X = rng.integers(0, 4, size=(n, 2)).astype(float)
        s = rng.integers(-3, 4, size=n).astype(float)
        R = np.column_stack([np.zeros(n), s])
        best, winners, functions, cells = _brute(X, R, depth, m)

        found = search_exact_tree(X, s, max_depth=depth, min_leaf_size=m)
        plan = _as_plan(found.tree)
        assert sum(R[i, _act(plan, X[i])] for i in range(n)) == best
        # Fewest levels among the optimal trees.
        levels = min(_depth(w) for w in winners)
        assert _depth(plan) == levels
        if levels:
            # First covariate, then smallest threshold, at the root.
            roots = {(w[1], w[2]) for w in winners if _depth(w) == levels}
            assert (plan[1], plan[2]) == min(roots)

        report = tie_report(X, R, found, min_leaf_size=m, names=["a", "b"])
        assert report["count_is_complete"]
        assert report["n_optimal_rules"] == len(functions)
        assert report["unique"] == (len(functions) == 1)
        split = [i for i in range(n) if len({_act(w, X[i]) for w in winners}) > 1]
        assert report["share_rows_affected"] == pytest.approx(len(split) / n)
        seen_ties += len(functions) > 1
    assert seen_ties >= 3  # the draws do exercise ties


def test_count_with_three_actions_against_enumeration():
    rng = np.random.default_rng(5)
    for _ in range(6):
        X = rng.integers(0, 3, size=(5, 2)).astype(float)
        R = rng.integers(-2, 3, size=(5, 3)).astype(float)
        best, winners, functions, _ = _brute(X, R, 2, 1)
        found = search_exact_multi_tree(X, R, max_depth=2, min_leaf_size=1)
        plan = _as_plan(found.tree)
        assert sum(R[i, _act(plan, X[i])] for i in range(5)) == best
        assert _depth(plan) == min(_depth(w) for w in winners)
        report = tie_report(X, R, found, min_leaf_size=1, names=["a", "b"])
        assert report["n_optimal_rules"] == len(functions)


def test_tree_does_not_depend_on_the_order_of_the_rows():
    # Scores on a grid of 0.1: many sums are equal as numbers and differ in
    # the last bit as doubles, by an amount that depends on the order of
    # addition. Through 1.60.0 that decided between tied splits.
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = 60
        X = np.round(rng.normal(size=(n, 3)), 1)
        s = rng.integers(-4, 5, size=n) / 10.0
        base = exact_policy_tree(X, s, max_depth=2, min_leaf_size=5)
        for _ in range(6):
            o = rng.permutation(n)
            again = exact_policy_tree(X[o], s[o], max_depth=2, min_leaf_size=5)
            assert _as_plan(again) == _as_plan(base)


def test_policy_tree_reports_ties_to_the_user():
    # Four groups on a line, scores -, +, +, -. The rule "treat the middle"
    # needs two cuts and either of them can be the root, so two trees of
    # depth 2 describe one and the same rule: unique as a rule.
    x = np.repeat([0.0, 1.0, 2.0, 3.0], 10)
    s = np.repeat([-1.0, 1.0, 1.0, -1.0], 10)
    df = pd.DataFrame({"x": x, "d": np.tile([0, 1], 20), "y": 0.0})
    kw = dict(y="y", treat="d", covariates=["x"], min_leaf_size=5, n_folds=2)
    with pytest.warns(UserWarning, match="in_sample"):
        one = sp.policy_tree(df, scores=s, value_evaluation="in_sample", **kw)
    ties = one["diagnostics"]["ties"]
    assert ties["unique"] and ties["n_optimal_rules"] == 1
    assert "Not unique" not in one.summary()
    assert one["tree"]._tree["threshold"] == 0.0

    # Add a copy of x: each cut can be made on either column. The rules part
    # ways only where the copies differ, so no row of the sample is affected.
    with pytest.warns(UserWarning, match="in_sample"):
        two = sp.policy_tree(
            df.assign(z=x),
            scores=s,
            value_evaluation="in_sample",
            **{**kw, "covariates": ["x", "z"]},
        )
    ties = two["diagnostics"]["ties"]
    assert not ties["unique"]
    assert ties["share_rows_affected"] == 0.0
    cuts = [0.0, 1.0, 2.0]
    assert ties["root_thresholds"] == {"x": cuts, "z": cuts}
    grid = np.column_stack([np.arange(4.0), np.arange(4.0)])
    reward = np.column_stack([np.zeros(4), [-1.0, 1.0, 1.0, -1.0]])
    _, _, functions, _ = _brute(grid, reward, 2, 1)
    assert ties["n_optimal_rules"] == len(functions)
    assert "Not unique" in two.summary()
    # ties go to the first covariate and the smallest threshold
    assert two["tree"]._tree["feature"] == 0
    assert two["tree"]._tree["threshold"] == 0.0

    greedy = sp.policy_tree(df, scores=s, search="greedy", **kw)
    assert "ties" not in greedy["diagnostics"]
