"""Options of the learners that the earlier files leave out, against rpart
4.1.24, randomForest 4.7.1.2, gbm 2.3.1, e1071 1.7.17, FNN 1.1.4.1 and nnet
7.3.20 on ``_fixtures/opt27_learners.csv``
(``_fixtures/_generate_opt27_learners_R.R``).

The formula holds a transformed outcome, a product, a root, a text column with
five levels and missing values in three columns.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_learners_R.json").read_text(encoding="utf-8"))
F = "log(y + 5) ~ a + I(a * b) + sqrt(c) + q"
FK = "factor(k) ~ a + I(a * b) + sqrt(c) + q"
NEW = pd.DataFrame(
    {
        "a": [0.2, 0.5, 0.8, 0.35],
        "b": [-1, 0, 1, 0.4],
        "c": [0.5, 1, 2, 0.8],
        "q": ["n", "s", "e", "c"],
    }
)
pytestmark = pytest.mark.filterwarnings("ignore:.*rows dropped")


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "opt27_learners.csv")


@pytest.fixture(scope="module")
def complete(data):
    return data.dropna(subset=["y", "a", "b", "c", "q"])


def close(got, want, rtol=1e-10, atol=1e-12):
    np.testing.assert_allclose(np.ravel(got), np.ravel(want), rtol=rtol, atol=atol)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_tree_formula_and_max_depth(data, depth):
    ref = R[f"tree_{depth}"]
    options = dict(cp=0, min_split=6, min_leaf=2, n_folds=0, max_depth=depth)
    close(sp.tree(data, formula=F, weights="w", **options).predict(NEW), ref["pred"])
    k = sp.tree(data, formula="factor(k) ~ a + b + q", **options)
    close(k.predict(NEW, type="prob"), ref["prob"])


def _single(data, **options):
    return sp.random_forest(
        data,
        formula=F,
        n_trees=1,
        replace=False,
        sample_size=1.0,
        max_features=1.0,
        importance=False,
        **options,
    )


@pytest.mark.filterwarnings("ignore:.*never out of bag")
def test_random_forest_formula(data):
    fit = _single(data, min_node=8)
    close(fit.predict(NEW), R["forest"]["pred"])
    assert fit._trees[0].tree_.node_count == R["forest"]["size"]


@pytest.mark.filterwarnings("ignore:.*never out of bag")
@pytest.mark.parametrize("leaves", [4, 6, 12, 25])
def test_max_leaves_is_the_number_of_splits_of_gbm(data, complete, leaves):
    """The most useful node is opened first, as in gbm: its single tree with
    ``interaction.depth = leaves - 1``."""
    fit = _single(data, min_node=1, max_leaves=leaves)
    close(fit.predict(complete), R[f"forest_gbm_{leaves}"])


@pytest.mark.filterwarnings("ignore:.*never out of bag")
def test_max_leaves_against_maxnodes(data, complete):
    """randomForest opens the nodes level by level: the same trees while the
    two orders coincide. With six leaves the tree here fits the training rows
    better."""
    for leaves in (2, 3):
        ref, fit = R[f"forest_{leaves}"], _single(data, min_node=5, max_leaves=leaves)
        close(fit.predict(complete), ref["pred"])
    fit, y = _single(data, min_node=5, max_leaves=6), np.log(complete["y"] + 5)
    assert fit._trees[0].tree_.node_count == R["forest_6"]["size"] == 11
    ours = np.sum((fit.predict(complete) - y) ** 2)
    assert ours < np.sum((np.array(R["forest_6"]["pred"]) - y) ** 2)


def test_forest_weights_draw_the_rows(complete):
    """As in randomForest, and they enter nowhere else. On a constant predictor
    a tree is the mean of its rows, so the forest is the weighted mean of the
    outcome up to four errors of the draw, which the R forest is as well."""
    y, w = np.log(complete["y"] + 5), complete["w"]
    d = pd.DataFrame({"y": y, "one": 1.0, "w": w})
    options = dict(weights="w", importance=False, seed=3)
    fit = sp.random_forest(d, "y", ["one"], n_trees=4000, **options)
    centre = np.average(y, weights=w)
    noise = np.sqrt(np.average((y - centre) ** 2, weights=w) / len(y) / 4000)
    assert abs(centre - y.mean()) > 8 * noise  # the weights matter
    for got in (float(fit.predict(d.iloc[:1]).iloc[0]), R["forest_weights"]["mean"]):
        assert abs(got - centre) < 4 * noise
    assert R["forest_weights"]["mse_is_plain"]
    # nothing random left: one row with all the weight is every tree
    alone = d.assign(w=np.r_[1.0, np.full(len(d) - 1, 1e-15)])
    fit = sp.random_forest(alone, "y", ["one"], n_trees=5, **options)
    np.testing.assert_allclose(fit.predict(d), y.iloc[0], rtol=1e-12)
    with pytest.warns(UserWarning, match="weights= has no effect"):
        sp.random_forest(
            d, "y", ["one"], n_trees=1, replace=False, sample_size=1.0, weights="w"
        )


BOOST = dict(
    n_trees=30, interaction_depth=2, subsample=1, learning_rate=0.2, weights="w"
)


@pytest.mark.parametrize("leaf", [1, 3, 25])
def test_boosting_formula_min_leaf_and_the_two_default_losses(data, leaf):
    ref = R[f"gbm_gaussian_{leaf}"]
    fit = sp.boosting(data, formula=F, loss="squared", min_leaf=leaf, **BOOST)
    close(fit.predict(NEW), ref["pred"])
    close(fit.train_error, ref["error"])
    ref, rows = R[f"gbm_bernoulli_{leaf}"], data[data["y"].notna()]
    fit = sp.boosting(rows, formula=FK, loss="logistic", min_leaf=leaf, **BOOST)
    p = fit.predict(NEW, type="prob").iloc[:, 1]
    close(np.log(p / (1 - p)), ref["pred"])
    close(fit.train_error, ref["error"])


def test_boosting_folds(data):
    fit = sp.boosting(data, formula=F, min_leaf=5, foldid="fold", **BOOST)
    close(fit.cv_error, R["gbm_cv"]["gaussian"])
    rows = data[data["y"].notna()]
    fit = sp.boosting(rows, formula=FK, min_leaf=5, foldid="fold", **BOOST)
    close(fit.cv_error, R["gbm_cv"]["bernoulli"])


@pytest.mark.parametrize("share", [0.5, 0.9])
def test_boosting_huber_is_the_engine_s_loss(complete, share):
    """gbm has no Huber loss: scikit-learn's, on the scale of the data."""
    from inspect import signature

    from sklearn.ensemble import GradientBoostingRegressor

    X, y, w = complete[["a", "b", "c"]], 1000 * complete["y"], complete["w"]
    options = dict(loss="huber", learning_rate=0.2, subsample=1.0)
    rule = signature(GradientBoostingRegressor).parameters["criterion"].default
    old = {"criterion": "squared_error"} if rule == "friedman_mse" else {}
    ref = GradientBoostingRegressor(
        n_estimators=30, max_leaf_nodes=3, max_depth=None, min_samples_leaf=10,
        alpha=share, **options, **old,
    )  # fmt: skip
    ref.fit(X.to_numpy(dtype=np.float32), y, sample_weight=w)
    fit = sp.boosting(
        complete.assign(y=y), "y", ["a", "b", "c"], n_trees=30, interaction_depth=2,
        quantile=share, weights="w", **options,
    )  # fmt: skip
    close(fit.predict(complete), ref.predict(X.to_numpy(dtype=np.float32)), 1e-9)


def test_svm_formula_and_regression_on_a_binary_outcome(data):
    # 1e-7: LIBSVM stops both programs at a gradient of 1e-9
    fit = sp.svm(data, formula=F, cost=2, tol=1e-9)
    close(fit.predict(NEW), R["svm_formula"], 1e-7)
    fit = sp.svm(data, formula="factor(k) ~ log(c) + b + q", cost=2, tol=1e-9)
    got, pair = fit.decision_function(NEW), R["svm_class_pair"]
    sign = 1 if got.columns[0] == pair else -1
    close(sign * got.iloc[:, 0], R["svm_class"], 1e-7)
    fit = sp.svm(data, formula="k ~ a + b + c", task="regression", tol=1e-9)
    close(fit.predict(NEW), R["svm_regression01"], 1e-7)


def test_knn_formula_and_folds(data):
    close(sp.knn(data, formula=F, k=9).predict(NEW), R["knn_formula"])
    fit = sp.knn(data, formula=F, k=9, foldid="fold")
    close(fit.cv["cv_error"], R["knn_cv"])
    fit = sp.knn(data, formula=F, k=[3, 9], loo=True)  # scaled once, by all rows
    close(fit.cv["cv_error"], R["knn_loo"])


NET = dict(hidden=2, scale=False, tol=1e-10, max_iter=20000)


def test_neural_net_formula_and_case_weights(data):
    # the criterion is flat at its minimum: 1e-12 there is 1e-6 in the weights
    for formula, key in ((F, "nnet_weights"), (FK, "nnet_weights_class")):
        ref, rows = R[key], data[data["y"].notna()]
        fit = sp.neural_net(
            rows, formula=formula, weights="w", decay=0.02, start=ref["wts"], **NET
        )
        assert fit.objective == pytest.approx(ref["value"], rel=1e-10)
        close(fit.params, ref["wts"], 1e-6, 1e-8)
        kind = {"type": "prob"} if key.endswith("class") else {}
        got = np.asarray(fit.predict(NEW, **kind)).reshape(4, -1)[:, -1]
        close(got, ref["pred"], 1e-6)


def test_neural_net_folds(data):
    rows = data[data["y"].notna()]
    options = dict(weights="w", decay=0.5, foldid="fold", n_starts=4, seed=1, **NET)
    got = [
        sp.neural_net(rows, formula=f, **options).cv["cv_error"].iloc[0]
        for f in (F, FK)
    ]
    close(got, R["nnet_cv"], 1e-6)


def test_tanh_units(complete):
    """``tanh(s) = 2 / (1 + exp(-2 s)) - 1``: without decay the best network of
    tanh units is the best one of nnet's logistic units."""
    z = complete.assign(z=np.sin(3 * complete["a"]) + complete["b"] ** 2 / 4)
    options = dict(hidden=2, decay=0, scale=False, tol=1e-12, max_iter=50000)
    fit = sp.neural_net(
        z, "z", ["a", "b"], activation="tanh", n_starts=12, seed=1, **options
    )
    assert fit.objective == pytest.approx(R["tanh"]["value"], rel=1e-10)
    close(fit.predict(NEW), R["tanh"]["pred"], 1e-6)


def test_relu_unit_is_a_regression_with_a_kink(complete):
    """One rectified unit on one predictor is ``c + v max(s (a - k), 0)``:
    lm() at the best k, found by optimize() between the data points."""
    ref = R["relu"]
    fit = sp.neural_net(
        complete, "h", ["a"], activation="relu", hidden=1, decay=0, scale=False,
        n_starts=40, seed=1, tol=1e-12, weights="w",
    )  # fmt: skip
    assert fit.objective == pytest.approx(ref["value"], rel=1e-10)
    bias, slope = fit.weights[0][0]
    assert np.sign(slope) == ref["side"]
    # optimize() places the kink to about the root of the rounding error
    assert -bias / slope == pytest.approx(ref["kink"], rel=1e-6)
    close(fit.predict(NEW), ref["pred"], 1e-6)


@pytest.mark.parametrize("name", ["knn", "svm", "boosting", "neural_net"])
def test_as_many_folds_as_rows_leave_one_out(complete, name):
    """n_folds only draws the folds; with one row in each there is one draw."""
    rows = complete.iloc[:24]
    options = {
        "knn": dict(k=[3, 5]),
        "svm": dict(cost=[0.5, 2], tol=1e-9),
        "boosting": dict(n_trees=5, min_leaf=2, subsample=1),
        "neural_net": dict(hidden=1, decay=[2.0, 4.0], n_starts=6),
    }[name]
    fit = getattr(sp, name)
    a = fit(rows, "y", ["a", "b"], n_folds=24, seed=1, **options)
    b = fit(rows, "y", ["a", "b"], foldid=np.arange(24), seed=1, **options)
    if name == "boosting":
        close(a.cv_error, b.cv_error)
        return
    close(a.cv["cv_error"], b.cv["cv_error"], 1e-7)
    if name == "knn":
        raw = dict(scale=False, **options)
        a = fit(rows, "y", ["a", "b"], n_folds=24, seed=1, **raw)
        loo = fit(rows, "y", ["a", "b"], loo=True, **raw)
        close(a.cv["cv_error"], loo.cv["cv_error"])


def test_local_gp_formula(complete):
    d = complete.assign(r=np.sqrt(complete["c"]))
    options = dict(start=6, end=30)
    a = sp.local_gp(d, formula="y ~ a + sqrt(c)", **options).predict_table(NEW)
    new = NEW.assign(r=np.sqrt(NEW["c"]))
    close(a, sp.local_gp(d, "y", ["a", "r"], **options).predict_table(new))


def test_stopping_rules_leave_the_optimum(complete):
    options = dict(hidden=1, decay=0.5, n_starts=1, seed=2)
    a = sp.neural_net(complete, "y", ["a", "b"], tol=1e-7, max_iter=300, **options)
    b = sp.neural_net(complete, "y", ["a", "b"], tol=1e-11, max_iter=9000, **options)
    assert a.objective == pytest.approx(b.objective, rel=1e-9)
    close(a.params, b.params, 1e-4)


def test_max_itemsets_stops_the_search():
    baskets = pd.DataFrame(
        {"id": [1, 1, 1, 2, 2, 2, 3], "item": ["a", "b", "c", "a", "b", "c", "a"]}
    )
    options = dict(id="id", item="item", min_support=0.5, min_confidence=0.5)
    full = sp.association_rules(baskets, **options).rules
    same = sp.association_rules(baskets, max_itemsets=7, **options).rules
    pd.testing.assert_frame_equal(full, same)
    with pytest.raises(sp.exceptions.StatsPAIError, match="more than 3 item sets"):
        sp.association_rules(baskets, max_itemsets=3, **options)


def test_topic_model_iteration_limit():
    """Too few iterations are reported; enough of them give one mode, whatever
    the limit and the tolerance."""
    rng = np.random.default_rng(3)
    topics = rng.dirichlet(np.full(12, 0.3), size=2)
    share = rng.dirichlet([0.5, 0.5], size=60)
    counts = np.array([rng.multinomial(80, w @ topics) for w in share])
    with pytest.warns(ConvergenceWarning, match="no convergence in 5 iterations"):
        sp.topic_model(counts, 2, max_iter=5)
    a = sp.topic_model(counts, 2, tol=1e-10)
    b = sp.topic_model(counts, 2, tol=1e-10, max_iter=50000)
    loose = sp.topic_model(counts, 2, tol=1e-8)
    assert a.converged and b.converged and loose.converged
    pd.testing.assert_frame_equal(a.topics, b.topics)
    np.testing.assert_allclose(loose.topics, a.topics, rtol=1e-4, atol=1e-6)


def test_text_embedders_of_ones_own_and_sbert_take_the_same_road(monkeypatch):
    """``embedder='sbert'`` is the call with the vectors that model returns: a
    stand-in for the library shows that nothing else happens to them. The
    estimate with given vectors is compared with R in
    ``test_causal_text_parity.py``."""
    rng = np.random.default_rng(0)
    vectors = {f"text {i}": rng.normal(size=3) for i in range(80)}

    class Model:
        def __init__(self, name):
            assert name == "all-MiniLM-L6-v2"

        def encode(self, texts):
            return np.array([vectors[t] for t in texts])

    library = types.ModuleType("sentence_transformers")
    library.SentenceTransformer = Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    d = pd.DataFrame({"doc": list(vectors), "t": rng.integers(0, 2, 80)})
    d["y"] = (
        d["t"] + np.array(list(vectors.values())) @ [1, 0, -1] + rng.normal(size=80)
    )
    options = dict(text_col="doc", outcome="y", treatment="t")
    a = sp.text_treatment_effect(d, embedder="sbert", **options)
    b = sp.text_treatment_effect(
        d, embedder=Model("all-MiniLM-L6-v2").encode, **options
    )
    assert (a.estimate, a.se) == (b.estimate, b.se)
