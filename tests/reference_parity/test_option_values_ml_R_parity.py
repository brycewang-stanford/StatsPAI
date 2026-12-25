"""Option values of the learners against gbm 2.3.1, e1071 1.7.17, FNN 1.1.4.1,
rpart 4.1.24, laGP 1.5.10 and arules 1.7.15 on the same CSV files
(``_fixtures/_generate_option_values_ml_R.R``)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "option_values_ml_R.json").read_text(encoding="utf-8"))
X3 = ["a", "b", "c"]
NEW = pd.DataFrame({"a": [0.2, 0.5, 0.8], "b": [-1.0, 0.0, 1.0], "c": [0.5, 1, 2]})


@lru_cache(maxsize=None)
def _csv(name):
    return pd.read_csv(FIX / name)


@pytest.fixture(scope="module")
def data():
    return _csv("ml_R_data.csv")


@pytest.mark.parametrize(
    "key, y, options",
    [
        ("gbm_laplace", "y", {"loss": "absolute"}),
        ("gbm_q25", "y", {"loss": "quantile", "quantile": 0.25}),
        ("gbm_q90", "y", {"loss": "quantile", "quantile": 0.9}),
        ("gbm_ada", "k", {"loss": "exponential", "task": "classification"}),
        ("gbm_rate", "y", {"learning_rate": 0.37, "task": "regression"}),
    ],
)
def test_boosting_losses(data, key, y, options):
    # With equal weights any value between two order statistics can be the
    # quantile of a leaf (gbm takes the upper one, for 'laplace' the midpoint,
    # scikit-learn the lower one). The weights leave one minimiser of the loss.
    if options.get("loss") in ("absolute", "quantile"):
        data, options = data.assign(u=data["a"] + 0.5), {**options, "weights": "u"}
    fit = sp.boosting(
        data, y, X3, n_trees=40, interaction_depth=2, subsample=1.0, **options
    )
    if key == "gbm_ada":  # gbm predicts half the log odds
        p = fit.predict(data, type="prob")[1]
        got = np.log(p / (1 - p)) / 2
    else:
        got = fit.predict(data)
    np.testing.assert_allclose(fit.train_error, R[key]["error"], rtol=1e-9)
    np.testing.assert_allclose(got, R[key]["pred"], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("degree", [2, 4])
def test_svm_degree(data, degree):
    fit = sp.svm(
        data, "y", X3, kernel="polynomial", degree=degree, coef0=1, cost=2, tol=1e-9
    )
    np.testing.assert_allclose(fit.predict(NEW), R[f"svm_deg{degree}"], rtol=1e-6)


def test_svm_class_weights_epsilon_and_folds(data):
    ref = R["svm_weights"]["dv"]
    fit = sp.svm(
        data, "k", X3, task="classification", cost=2, class_weights={1: 4}, tol=1e-9
    )
    got = fit.decision_function(NEW)
    (ours,), ((pair, want),) = got.columns, ref.items()
    sign = 1 if ours == pair else -1
    np.testing.assert_allclose(sign * got[ours], want, rtol=1e-6)
    fit = sp.svm(data, "y", X3, cost=2, epsilon=0.5, tol=1e-9)
    np.testing.assert_allclose(fit.predict(NEW), R["svm_eps"], rtol=1e-6)
    fit = sp.svm(data, "y", X3, cost=2, tol=1e-9, foldid="fold")
    assert fit.cv["cv_error"].iloc[0] == pytest.approx(R["svm_cv"], rel=1e-6)


def test_knn_distance_weights_and_folds(data):
    options = dict(k=7, scale=False)
    fit = sp.knn(data, "y", X3, kernel="distance", task="regression", **options)
    np.testing.assert_allclose(fit.predict(NEW), R["knn_reg"], rtol=1e-12)
    fit = sp.knn(data, "g", X3, kernel="distance", **options)
    prob = fit.predict(NEW, type="prob")[R["knn_levels"]]
    np.testing.assert_allclose(prob, R["knn_prob"], rtol=1e-12, atol=1e-15)
    fit = sp.knn(data, "y", X3, foldid="fold", **options)
    assert fit.cv["cv_error"].iloc[0] == pytest.approx(R["knn_cv"], rel=1e-12)


def test_regression_tree_of_a_binary_outcome(data):
    ref = R["tree_reg01"]
    fit = sp.tree(data, "k", X3, task="regression", cp=0.01, n_folds=0)
    np.testing.assert_allclose(fit.predict(data), ref["pred"], rtol=1e-12)
    ours, table = np.asarray(fit.cp_table)[:, :3], np.array(ref["cptable"])
    np.testing.assert_allclose(ours[:, 1:], table[:, 1:], rtol=1e-10)
    others = np.arange(len(table)) != 2
    np.testing.assert_allclose(ours[others, 0], table[others, 0], rtol=1e-10)
    # Third row: the trees with 2 and with 6 splits cost the same at the cp
    # where 4 more splits pay for themselves. rpart prints 0.026512, although
    # by its own errors the larger tree is still the cheaper one at 0.0266.
    (_, few, high), (_, many, low) = table[2], table[3]
    assert ours[2, 0] == pytest.approx((high - low) / (many - few), rel=1e-10)
    assert table[2, 0] < 0.0266 < ours[2, 0]
    assert low + 0.0266 * many < high + 0.0266 * few


@pytest.mark.parametrize("start, close", [(6, 60), (12, 100)])
def test_local_gp_candidates(start, close):
    ref = R[f"lagp_{start}_{close}"]
    fit = sp.local_gp(
        _csv("local_gp_R_data.csv"),
        "y",
        ["a", "b"],
        start=start,
        end=40,
        close=close,
        lengthscale=0.3,
        nugget=1e-3,
        scale=False,
        demean=False,
    )
    new = pd.DataFrame({"a": [0.1, 0.5, 0.93, 0.3], "b": [0.2, 0.55, 0.9, 0.8]})
    design = np.sort(fit.local_design(new), axis=1) + 1
    np.testing.assert_array_equal(design, ref["design"])
    got = fit.predict_table(new)
    np.testing.assert_allclose(got["prediction"], ref["mean"], rtol=1e-8)
    np.testing.assert_allclose(got["sd"] ** 2, ref["var"], rtol=1e-8)


@pytest.mark.parametrize(
    "key, options",
    [
        ("rules_lhs", {"lhs": ["a", "b", "c", "d", "e"]}),
        ("rules_rhs", {"rhs": ["a", "h"]}),
        ("rules_both", {"lhs": ["b", "c", "d", "e"], "rhs": ["a", "h"]}),
        ("rules_items", {"items": list("abcdefg")}),
    ],
)
def test_association_rules_restricted_sides(key, options):
    long = _csv("rules_R_data.csv")
    if "items" in options:  # one indicator column per item, one row per basket
        frame, source = pd.crosstab(long["id"], long["item"]).clip(upper=1), {}
    else:
        frame, source = long, {"id": "id", "item": "item"}
    fit = sp.association_rules(
        frame, min_support=0.1, min_confidence=0.6, min_length=2, **source, **options
    )

    def keyed(lhs, rhs, t):
        keys = [" ".join(sorted(a)) + " > " + b for a, b in zip(lhs, rhs)]
        t = pd.DataFrame(t)[["support", "confidence", "coverage", "lift", "count"]]
        return t.set_axis(keys, axis=0).sort_index()

    ref = R[key]
    want = keyed([v.split() for v in ref["lhs"]], ref["rhs"], ref)
    got = keyed(fit.rules["lhs"], fit.rules["rhs"], fit.rules)
    assert got.index.tolist() == want.index.tolist()
    np.testing.assert_allclose(got, want, rtol=1e-12)
