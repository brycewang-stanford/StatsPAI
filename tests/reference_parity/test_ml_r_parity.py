"""sp.tree, sp.random_forest, sp.boosting, sp.svm, sp.knn, sp.neural_net
against rpart 4.1.24, randomForest 4.7.1.2, gbm 2.3.1, e1071 1.7.17,
class 7.3.23, FNN 1.1.4.1 and nnet 7.3.20 on the same CSV
(``_fixtures/_generate_ml_R.R``)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X3 = ["a", "b", "c"]
X4 = [*X3, "q"]
NEW = pd.DataFrame({"a": [0.2, 0.5, 0.8], "b": [-1.0, 0.0, 1.0], "c": [0.5, 1, 2]})


@lru_cache(maxsize=1)
def _ref():
    return json.loads((FIX / "ml_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "ml_R_data.csv")


def _check_tree(fit, ref):
    """Same nodes (the children of a split may be swapped), same table."""
    nodes = fit.nodes
    inner = np.array(ref["var"]) != "<leaf>"
    assert sorted(nodes["n"]) == sorted(ref["n"])
    assert sorted(nodes["variable"].dropna()) == sorted(np.array(ref["var"])[inner])
    np.testing.assert_allclose(sorted(nodes["risk"]), sorted(ref["risk"]), rtol=1e-10)
    for name, value in ref["importance"].items():
        assert fit.importance[name] == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize(
    "key,y,options",
    [
        ("tree_reg", "y", {"cp": 0.005}),  # a five-level category among x
        ("tree_weighted", "y", {"weights": "w"}),
        ("tree_class3", "g", {"cp": 0, "min_split": 10}),
    ],
)
def test_tree_matches_rpart(data, key, y, options):
    ref = _ref()[key]
    fit = sp.tree(data, y, X4, foldid="fold", **options)
    _check_tree(fit, ref)
    inner = np.array(ref["var"]) != "<leaf>"
    np.testing.assert_allclose(
        np.sort(fit.nodes.loc[~fit.nodes["leaf"], "complexity"]),
        np.sort(np.array(ref["complexity"])[inner]),
        rtol=1e-10,
    )
    # cp, splits, relative error, cross-validated error and its standard error
    table = np.array([[float(v) for v in row] for row in ref["cptable"]])
    np.testing.assert_allclose(fit.cp_table, table, rtol=1e-10, atol=1e-12)


def test_pruned_and_probability_predictions_match_rpart(data):
    ref = _ref()
    fit = sp.tree(data, "y", X4, cp=0.005, n_folds=0).prune(0.03)
    np.testing.assert_allclose(
        fit.predict(data)[:20], ref["tree_reg"]["pruned"], rtol=1e-10
    )
    fit = sp.tree(data, "g", X4, cp=0, min_split=10, n_folds=0)
    prob = fit.predict(data, type="prob")[:20]
    np.testing.assert_allclose(prob, ref["tree_class3"]["prob"], atol=1e-12)


def test_entropy_tree_matches_and_the_sequence_beats_rpart(data):
    """The grown tree is the same. In this sample rpart's table jumps from 1
    to 10 splits and leaves out a subtree with 6 whose penalised error is
    smaller than that of both neighbours."""
    ref = _ref()["tree_info"]
    fit = sp.tree(
        data,
        "k",
        X4,
        task="classification",
        criterion="information",
        cp=0.005,
        foldid="fold",
    )
    _check_tree(fit, ref)
    theirs = {int(row[1]): float(row[2]) for row in ref["cptable"]}
    ours = dict(zip(fit.cp_table["n_splits"], fit.cp_table["rel_error"]))
    assert set(theirs) == {0, 1, 10, 12} and set(ours) == {0, 1, 6, 10, 12}
    for splits, error in theirs.items():
        assert ours[splits] == pytest.approx(error, rel=1e-10)
    cp = 0.019
    assert ours[6] + cp * 6 < min(theirs[1] + cp * 1, theirs[10] + cp * 10) - 1e-4


def test_single_tree_of_a_forest_matches_randomforest(data):
    options = dict(n_trees=1, replace=False, sample_size=1.0, max_features=3)
    fit = sp.random_forest(data, "y", X3, importance=False, seed=0, **options)
    # the last digits differ in the averages of a leaf
    np.testing.assert_allclose(fit.predict(data), _ref()["rf_one_reg"], rtol=1e-9)
    # Two splits of one node separate the classes equally well even at 15
    # rows; randomForest draws one and so does scikit-learn's feature order.
    # Seeds 0, 1, 4, 5, 6 draw R's side and give its tree exactly; 2, 3, 7
    # give the other optimum (rows 101 and 138 swap classes)
    fit = sp.random_forest(
        data, "g", X3, min_node=15, importance=False, seed=0, **options
    )
    assert fit.predict(data).tolist() == _ref()["rf_one_class"]


def test_random_forest_matches_randomforest_on_average(data):
    """Out-of-bag errors and importances of a 1000-tree forest against the
    mean of eight in R, in units of the spread between R's own forests."""
    ref = _ref()["rf_random"]
    reg = sp.random_forest(data, "y", X3, n_trees=1000, max_features=2, seed=11)
    cls = sp.random_forest(data, "g", X3, n_trees=1000, max_features=2, seed=11)
    ours = np.concatenate(
        [
            [reg.oob_error],
            reg.importance.loc[X3, "permutation"],
            reg.importance.loc[X3, "impurity"],
            [cls.oob_error],
            cls.importance.loc[X3, "permutation"],
            cls.importance.loc[X3, "impurity"],
        ]
    )
    z = (ours - ref["mean"]) / (np.array(ref["sd"]) * np.sqrt(1 + 1 / 8) + 1e-12)
    # 14 comparisons with a standard deviation from 8 runs: t(7), 0.1% level
    assert np.abs(z).max() < 5.4, z


@pytest.mark.parametrize("depth", [1, 3])
def test_boosting_matches_gbm(data, depth):
    options = dict(n_trees=60, interaction_depth=depth, subsample=1.0)
    ref = _ref()[f"gbm_reg_{depth}"]
    fit = sp.boosting(data, "y", X3, **options)
    np.testing.assert_allclose(fit.predict(data)[:20], ref["pred"], rtol=1e-9)
    np.testing.assert_allclose(fit.train_error, ref["error"], rtol=1e-9)
    np.testing.assert_allclose(
        fit.importance.loc[X3, "gain"], ref["influence"], rtol=1e-8, atol=1e-9
    )
    ref = _ref()[f"gbm_class_{depth}"]
    fit = sp.boosting(data, "k", X3, task="classification", **options)
    prob = fit.predict(data, type="prob")[1]
    np.testing.assert_allclose(prob[:20], ref["pred"], rtol=1e-8)
    np.testing.assert_allclose(fit.train_error, ref["error"], rtol=1e-8)
    np.testing.assert_allclose(
        fit.importance.loc[X3, "gain"], ref["influence"], rtol=1e-8, atol=1e-9
    )


@pytest.mark.parametrize("kernel", ["radial", "linear", "polynomial", "sigmoid"])
def test_svm_matches_e1071(data, kernel):
    ref = _ref()[f"svm_{kernel}"]
    options = dict(kernel=kernel, cost=2, tol=1e-8)
    three = sp.svm(data, "g", X3, **options)
    two = sp.svm(data, "k", X3, task="classification", **options)
    reg = sp.svm(data, "y", X3, **options)
    # LIBSVM stops at a violation of 1e-8 of the optimality conditions
    tol = dict(rtol=1e-6, atol=1e-6)
    for fit, want in ((three, ref["three"]), (two, ref["two"])):
        ours = fit.decision_function(NEW)
        ours.columns = [c.replace("/", ".") for c in ours.columns]
        for pair, values in want.items():  # 'u/v' or turned around, 'v/u'
            a, b = pair.replace("/", ".").split(".")
            if f"{a}.{b}" in ours:
                got = ours[f"{a}.{b}"]
            elif kernel == "sigmoid":
                # not a positive definite kernel: the problem is not convex
                # and LIBSVM's end point depends on which class comes first
                continue
            else:
                got = -ours[f"{b}.{a}"]
            np.testing.assert_allclose(got, values, **tol)
    np.testing.assert_allclose(reg.predict(NEW), ref["reg"], **tol)
    ours = [three.n_support, two.n_support, reg.n_support]
    skip = 1 if kernel == "sigmoid" else 0
    assert ours[skip:] == ref["n_support"][skip:]


def test_knn_matches_class_and_fnn(data):
    ref = _ref()["knn"]
    fit = sp.knn(data, "g", X3, k=7, scale=False)
    assert fit.predict(NEW).tolist() == ref["class"]
    share = fit.predict(NEW, type="prob").max(axis=1)
    np.testing.assert_allclose(share, ref["prob"], rtol=1e-12)
    two = sp.knn(data, "k", X3, task="classification", k=7, scale=False, loo=True)
    assert two.cv["cv_error"].iloc[0] == pytest.approx(ref["loo"], abs=1e-12)
    reg = sp.knn(data, "y", X3, k=7, scale=False, loo=True)
    np.testing.assert_allclose(reg.predict(NEW), ref["reg"], rtol=1e-10)
    assert reg.cv["cv_error"].iloc[0] * 200 == pytest.approx(ref["press"], rel=1e-10)


@pytest.mark.parametrize(
    "key,y,hidden", [("reg", "y", 3), ("class3", "g", 2), ("class2", "k", 2)]
)
def test_neural_net_has_the_objective_and_minimum_of_nnet(data, key, y, hidden):
    """Started at nnet's solution the fit stays there: the same criterion in
    the same order of weights, with a zero gradient."""
    ref = _ref()[f"nnet_{key}"]
    options = dict(hidden=hidden, decay=0.1, scale=False)
    options["task"] = "regression" if key == "reg" else "classification"
    fit = sp.neural_net(data, y, X3, start=ref["wts"], **options)
    assert fit.objective == pytest.approx(ref["value"], rel=1e-9)
    # nnet stops at a relative change of 1e-14 of the criterion, its square
    # root in the weights
    np.testing.assert_allclose(fit.params, ref["wts"], atol=5e-6)
    out = fit.predict(NEW, type="response" if key == "reg" else "prob")
    out = out.iloc[:, 1] if key == "class2" else out
    np.testing.assert_allclose(np.ravel(out), np.ravel(ref["pred"]), atol=1e-6)
    # and the best of several random starts is at least as good
    free = sp.neural_net(data, y, X3, n_starts=6, seed=0, **options)
    assert free.objective <= ref["value"] + 1e-6
