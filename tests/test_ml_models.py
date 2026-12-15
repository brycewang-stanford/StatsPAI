"""sp.tree, sp.random_forest, sp.boosting, sp.svm, sp.knn, sp.neural_net:
properties that do not need another package."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FITS = {
    "tree": dict(n_folds=0),
    "random_forest": dict(n_trees=20, seed=0),
    "boosting": dict(n_trees=20, seed=0),
    "svm": {},
    "knn": dict(k=3),
    "neural_net": dict(hidden=2, n_starts=1, seed=0),
}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(7)
    n = 160
    d = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.normal(size=n)})
    d["q"] = rng.choice(["n", "s", "e"], n)
    d["flag"] = rng.random(n) < 0.5
    shift = d["q"].map({"n": 0.0, "s": 2.0, "e": -2.0})
    d["y"] = 3 * d["a"] + shift + 0.3 * rng.normal(size=n)
    d["g"] = np.where(d["y"] > 2, "high", np.where(d["y"] > 0, "mid", "low"))
    return d


@pytest.mark.parametrize("name", list(FITS))
def test_formula_names_and_missing_rows(frame, name):
    fit = getattr(sp, name)
    by_name = fit(frame, "y", ["a", "b", "q"], **FITS[name])
    by_formula = fit(frame, formula="y ~ . - flag - g", **FITS[name])
    assert by_formula.x == ["a", "b", "q"]
    np.testing.assert_allclose(by_formula.predict(frame), by_name.predict(frame))
    # the order of the columns of new data does not matter, and a missing
    # predictor gives a missing prediction
    new = frame[["q", "b", "a"]].head(6).copy()
    new.loc[2, "a"] = np.nan
    out = by_name.predict(new)
    assert out.isna().tolist() == [False, False, True, False, False, False]
    np.testing.assert_allclose(out.dropna(), by_name.predict(frame).head(6).drop(2))
    with pytest.raises(MethodIncompatibility, match="not in the training"):
        by_name.predict(new.assign(q="west"))
    holes = frame.assign(a=frame["a"].where(frame.index > 4))
    with pytest.warns(UserWarning, match="5 of 160 rows dropped"):
        assert fit(holes, "y", ["a", "b"], **FITS[name]).n_obs == 155


@pytest.mark.parametrize("name", list(FITS))
def test_classes_and_error(frame, name):
    fit = getattr(sp, name)(frame, "g", ["a", "b", "q"], **FITS[name])
    assert fit.task == "classification"
    assert fit.classes == ["high", "low", "mid"]
    guess = fit.predict(frame)
    assert set(guess) <= set(fit.classes)
    share = float((guess != frame["g"]).mean())
    assert share < 0.35  # the largest class alone is wrong in half the rows
    if name != "tree":
        assert fit.test_error(frame) == pytest.approx(share)
    if name != "svm":
        prob = fit.predict(frame, type="prob")
        assert list(prob.columns) == fit.classes
        np.testing.assert_allclose(prob.sum(axis=1), 1.0)
    assert fit.y in fit.summary()


@pytest.mark.parametrize("name", list(FITS))
def test_seed_decides_the_fit(frame, name):
    fit = getattr(sp, name)
    options = {**FITS[name], "n_folds": 3} if name != "random_forest" else FITS[name]
    if "seed" not in options:
        options = {**options, "seed": 0}
    one, two = (fit(frame, "y", ["a", "b"], **options) for _ in range(2))
    np.testing.assert_array_equal(one.predict(frame), two.predict(frame))
    tables = [t for t in ("cv", "cp_table", "cv_error") if hasattr(one, t)]
    for t in tables:
        a, b = getattr(one, t), getattr(two, t)
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_tree_pruning_is_cost_complexity_optimal():
    """Every subtree of a grown tree is enumerated: at each penalty the pruned
    tree has the smallest error plus penalty times leaves, and of those the
    fewest leaves."""
    rng = np.random.default_rng(3)
    d = pd.DataFrame(rng.normal(size=(70, 3)), columns=list("abc"))
    for outcome in ("y", "g"):
        d["y"] = d.a + (d.b > 0) * d.c + rng.normal(size=70)
        d["g"] = np.where(d.y + rng.normal(size=70) > 0, "u", "v")
        fit = sp.tree(d, outcome, list("abc"), cp=0, min_split=12, n_folds=0)
        nodes = fit.nodes

        def subtrees(k):
            out = [(nodes.risk[k], 1)]
            if not nodes.leaf[k]:
                for a, b in itertools.product(subtrees(2 * k), subtrees(2 * k + 1)):
                    out.append((a[0] + b[0], a[1] + b[1]))
            return out

        every = np.array(subtrees(1))
        root = nodes.risk[1]
        for cp in (0.004, 0.01, 0.03, 0.08, 0.3):
            small = fit.prune(cp)
            kept = small.nodes[small.nodes.leaf]
            total = kept.risk.sum() + cp * root * len(kept)
            cost = every[:, 0] + cp * root * every[:, 1]
            assert total == pytest.approx(cost.min(), rel=1e-10)
            best = every[cost <= cost.min() * (1 + 1e-9), 1]
            assert len(kept) == best.min()


def test_tree_category_split_is_the_best_division(frame):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"q": rng.choice(list("abcdef"), 300)})
    effect = dict(a=0.0, b=3.0, c=0.2, d=2.8, e=0.1, f=3.1)
    d["y"] = d.q.map(effect) + 0.1 * rng.normal(size=300)
    fit = sp.tree(d, "y", ["q"], cp=0.1, n_folds=0)
    assert fit.n_leaves == 2
    assert fit.nodes.loc[1, "rule"] == "q in {a, c, e}"
    ordered = d.assign(q=pd.Categorical(d.q, list("abcdef"), ordered=True))
    rule = sp.tree(ordered, "y", ["q"], cp=0, max_depth=1, n_folds=0)
    assert rule.nodes.loc[1, "rule"] in [
        f"q in {{{', '.join('abcdef'[:k])}}}" for k in range(1, 6)
    ]


def test_tree_rules_partition_the_rows(frame):
    fit = sp.tree(frame, "y", ["a", "b", "q"], n_folds=0)
    rules = fit.rules()
    node = fit.predict(frame, type="node")
    assert rules["n"].sum() == len(frame)
    for number, row in rules.iterrows():
        mean = frame.loc[node == number, "y"].mean()
        assert row["prediction"] == pytest.approx(mean)
    assert node.value_counts().to_dict() == rules["n"].to_dict()


def test_tree_one_se_rule(frame):
    fit = sp.tree(frame, "y", ["a", "b", "q"], cp=0.001, seed=3)
    t = fit.cp_table
    best = t["cv_error"].idxmin()
    limit = t["cv_error"][best] + t["cv_se"][best]
    want = t.index[t["cv_error"] <= limit][0]
    small = fit.prune(rule="1se")
    assert small.n_leaves == t["n_splits"][want] + 1
    assert fit.prune(rule="min").n_leaves == t["n_splits"][best] + 1


def test_forest_of_constant_trees_and_oob_identity(frame):
    fit = sp.random_forest(frame, "y", ["a", "b"], n_trees=60, seed=1)
    gap = fit.oob_prediction - frame["y"]
    assert fit.oob_error == pytest.approx(float((gap**2).mean()))
    assert fit.error_path[-1] == fit.oob_error
    stump = sp.random_forest(frame, "y", ["a"], n_trees=30, min_node=1000, seed=1)
    assert np.ptp(stump.predict(frame)) < 1e-12  # no split: the bootstrap mean
    two = sp.random_forest(frame, "y", ["a", "b"], n_trees=60, seed=1, n_jobs=2)
    np.testing.assert_array_equal(fit.predict(frame), two.predict(frame))


def test_forest_importance_is_by_variable(frame):
    fit = sp.random_forest(frame, "y", ["a", "b", "q"], n_trees=80, seed=0)
    assert sorted(fit.importance.index) == ["a", "b", "q"]
    assert fit.importance.index[0] == "q"
    assert abs(fit.importance.loc["b", "permutation"]) < 0.1
    sampled = sp.random_forest(
        frame.assign(w=(frame.q == "n") * 1.0),
        "y",
        ["a"],
        weights="w",
        n_trees=20,
        seed=0,
    )
    assert sampled.n_obs == (frame.q == "n").sum()


def test_boosting_picks_the_number_of_trees_by_folds(frame):
    folds = np.arange(len(frame)) % 4
    fit = sp.boosting(
        frame,
        "y",
        ["a", "b", "q"],
        n_trees=120,
        learning_rate=0.5,
        subsample=1.0,
        foldid=folds,
        interaction_depth=3,
    )
    assert fit.n_trees == int(np.argmin(fit.cv_error)) + 1 < 120
    by_hand = 0.0
    for f in range(4):
        part = sp.boosting(
            frame[folds != f],
            "y",
            ["a", "b", "q"],
            n_trees=fit.n_trees,
            learning_rate=0.5,
            subsample=1.0,
            interaction_depth=3,
        )
        by_hand += part.test_error(frame[folds == f]) * (folds == f).mean()
    assert fit.cv_error[fit.n_trees - 1] == pytest.approx(by_hand, rel=1e-10)


def test_boosting_quantile_loss_covers_its_share():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"a": rng.uniform(size=1500)})
    d["y"] = d.a * (1 + rng.normal(size=1500))
    fit = sp.boosting(d, "y", ["a"], loss="quantile", quantile=0.9, n_trees=150, seed=0)
    assert float((d.y <= fit.predict(d)).mean()) == pytest.approx(0.9, abs=0.02)


def test_linear_svm_coefficients_give_the_decision_value(frame):
    x = ["a", "b"]
    two = frame.assign(up=np.where(frame.y > 1, "yes", "no"))
    fit = sp.svm(two, "up", x, kernel="linear", tol=1e-8)
    index = fit.params["intercept"] + two[x].to_numpy() @ fit.params[x].to_numpy()
    np.testing.assert_allclose(index, -fit.decision_function(two)["no/yes"])
    assert ((index > 0) == (fit.predict(two) == "yes")).all()
    reg = sp.svm(frame, "y", x, kernel="linear", tol=1e-8)
    line = reg.params["intercept"] + frame[x].to_numpy() @ reg.params[x].to_numpy()
    np.testing.assert_allclose(line, reg.predict(frame))
    # outside the tube |residual| > epsilon sd(y) every row is a support vector
    gap = np.abs(frame.y - line) / frame.y.std()
    assert set(frame.index[gap > 0.1 + 1e-6]) <= set(reg.support)


def test_svm_class_weights_move_the_boundary(frame):
    two = frame.assign(up=np.where(frame.y > 2.5, "yes", "no"))
    plain = sp.svm(two, "up", ["a", "b"])
    heavy = sp.svm(two, "up", ["a", "b"], class_weights={"yes": 10})
    caught = [(f.predict(two)[two.up == "yes"] == "yes").mean() for f in (plain, heavy)]
    assert caught[1] > caught[0]


def test_knn_ties_and_distance_weights():
    d = pd.DataFrame({"a": [0.0, 1.0, 1.0, 5.0], "y": [0.0, 2.0, 4.0, 9.0]})
    new = pd.DataFrame({"a": [0.25]})
    # the second neighbour is tied: both count
    fit = sp.knn(d, "y", ["a"], k=2, scale=False)
    assert fit.predict(new)[0] == pytest.approx(2.0)
    near = sp.knn(d, "y", ["a"], k=2, scale=False, kernel="distance")
    w = np.array([1 / 0.25, 1 / 0.75, 1 / 0.75])
    assert near.predict(new)[0] == pytest.approx(w @ [0, 2, 4] / w.sum())
    assert near.predict(d)[3] == pytest.approx(9.0)  # distance zero
    many = pd.DataFrame({"a": np.repeat([0.0, 1.0], 30), "y": np.arange(60.0)})
    fit = sp.knn(many, "y", ["a"], k=3, scale=False)
    assert fit.predict(many.iloc[[0]])[0] == pytest.approx(many.y[:30].mean())


def test_knn_cross_validation_by_hand(frame):
    folds = np.arange(len(frame)) % 5
    fit = sp.knn(frame, "y", ["a", "b"], k=[1, 4, 12], foldid=folds)
    for k, error in fit.cv.itertuples(index=False):
        loss = 0.0
        for f in range(5):
            part = sp.knn(frame[folds != f], "y", ["a", "b"], k=int(k))
            loss += part.test_error(frame[folds == f]) * (folds == f).mean()
        assert error == pytest.approx(loss, rel=1e-10)


@pytest.mark.parametrize("activation", ["logistic", "tanh", "relu"])
def test_neural_net_gradient(activation):
    from statspai.ml.feedforward import Network

    rng = np.random.default_rng(0)
    Z, w = rng.normal(size=(20, 3)), rng.uniform(0.5, 1.5, 20)
    for output, K in (("identity", 1), ("logistic", 1), ("softmax", 3)):
        net = Network([3, 4, 2, K], activation, output)
        Y = np.eye(3)[rng.integers(0, 3, 20)][:, :K]
        at = rng.normal(size=net.n_weights)
        _, grad = net.objective(at, Z, Y, w, 0.3)
        step = 1e-6
        for j in range(0, net.n_weights, 5):
            e = np.eye(net.n_weights)[j] * step
            up, down = (net.objective(at + s * e, Z, Y, w, 0.3)[0] for s in (1, -1))
            assert grad[j] == pytest.approx((up - down) / (2 * step), abs=2e-6)


def test_neural_net_recovers_the_probabilities_of_a_logit():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(1500, 2)), columns=["a", "b"])
    p = 1 / (1 + np.exp(-(0.4 * d.a - 0.3 * d.b)))
    d["z"] = (rng.random(1500) < p).astype(int)
    fit = sp.neural_net(
        d, "z", ["a", "b"], task="classification", hidden=1, decay=0.001, seed=0
    )
    assert float((fit.predict(d, type="prob")[1] - p).abs().mean()) < 0.03


def test_partial_dependence_is_an_average_of_predictions(frame):
    fit = sp.random_forest(frame, "y", ["a", "b", "q"], n_trees=30, seed=0)
    table = fit.partial_dependence(frame, "q")
    assert table["q"].tolist() == ["e", "n", "s"]
    for level, value in table.itertuples(index=False):
        assert value == pytest.approx(fit.predict(frame.assign(q=level)).mean())
    assert len(fit.partial_dependence(frame, "a", 5)) == 5


def test_expressions_in_a_formula(frame):
    fit = sp.tree(frame, formula="y ~ np.exp(a) + C(flag)", n_folds=0)
    assert fit.x == ["np.exp(a)", "flag"]
    direct = sp.tree(frame.assign(e=np.exp(frame.a)), "y", ["e", "flag"], n_folds=0)
    np.testing.assert_allclose(
        fit.predict(frame), direct.predict(frame.assign(e=np.exp(frame.a)))
    )


@pytest.mark.parametrize(
    "call,message",
    [
        (dict(y="y", x=["a"], formula="y ~ a"), "not both"),
        (dict(formula="y ~ a:b"), "interaction"),
        (dict(y="g", x=["a"], task="regression"), "not numeric"),
        (dict(y="y", x=["a", "y"]), "also a predictor"),
        (dict(y="y", x=["a"], task="classification"), "distinct values"),
    ],
)
def test_input_errors(frame, call, message):
    for name in ("tree", "svm"):
        with pytest.raises(MethodIncompatibility, match=message):
            getattr(sp, name)(frame, **call)


def test_grids_need_folds(frame):
    for name, option in (("svm", "cost"), ("knn", "k"), ("neural_net", "decay")):
        with pytest.raises(MethodIncompatibility, match="cross-validation"):
            getattr(sp, name)(frame, "y", ["a"], **{option: [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = sp.svm(
            frame, "y", ["a"], cost=[0.1, 1], gamma=[0.5, 2], n_folds=3, seed=0
        )
    assert len(fit.cv) == 4
    assert (
        fit.cv["cv_error"].min()
        == fit.cv.loc[
            (fit.cv.cost == fit.cost) & (fit.cv.gamma == fit.gamma), "cv_error"
        ].iloc[0]
    )
