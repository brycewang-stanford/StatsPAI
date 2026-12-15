"""predictions / comparisons of machine-learning models.

A linear regression, a logit and a multinomial logit fitted by scikit-learn
must give the tables of ``sp.regress`` / ``sp.logit`` / ``sp.mlogit``; a tree
is checked against averages computed by hand.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

linear_model = pytest.importorskip("sklearn.linear_model")
tree = pytest.importorskip("sklearn.tree")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 300
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.uniform(size=n),
            "t": rng.integers(0, 2, n),
            "g": rng.choice(["a", "b"], n),
        }
    )
    d["y"] = 1 + d.x - d.z + 0.5 * d.t * d.x + rng.normal(size=n)
    d["w"] = (d.y > 1).astype(int)
    d["k"] = pd.cut(d.y + rng.normal(size=n), 3, labels=[0, 1, 2]).astype(int)
    return d


X = ["x", "z", "t"]


def test_linear_regression_is_ols(data):
    ml = linear_model.LinearRegression().fit(data[X], data["y"])
    ols = sp.regress("y ~ x + z + t", data=data)
    ours = sp.predictions(ml, newdata=data)
    assert "std_error" not in ours.columns
    np.testing.assert_allclose(ours["estimate"], sp.predictions(ols)["estimate"])
    a = sp.avg_comparisons(ml, X, newdata=data, by="g")
    b = sp.avg_comparisons(ols, X, by="g")
    assert list(a["term"]) == list(b["term"])
    assert list(a["contrast"]) == list(b["contrast"])
    np.testing.assert_allclose(a["estimate"], b["estimate"])
    # a formula hypothesis and a cross-contrast need no standard errors
    h = sp.avg_predictions(ml, newdata=data, by="g", hypothesis="ratio ~ reference")
    k = sp.avg_predictions(ols, by="g", hypothesis="ratio ~ reference")
    np.testing.assert_allclose(h["estimate"], k["estimate"])
    c = sp.avg_comparisons(ml, {"x": "sd", "t": None}, newdata=data, cross=True)
    s = ols.params["x"] * data["x"].std() + ols.params["t"]
    np.testing.assert_allclose(c["estimate"], [s])


def test_classifiers_give_probabilities(data):
    kw = dict(C=np.inf, tol=1e-10, max_iter=10000)
    binary = linear_model.LogisticRegression(**kw).fit(data[X], data["w"])
    logit = sp.logit("w ~ x + z + t", data=data)
    a = sp.avg_comparisons(binary, "t", newdata=data, comparison="lnor")
    b = sp.avg_comparisons(logit, "t", comparison="lnor")
    # the optimiser of scikit-learn stops on its own rule
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-5)
    probs = sp.avg_predictions(binary, newdata=data, type="probs")
    assert list(probs["group"]) == [0, 1]
    assert probs["estimate"].sum() == pytest.approx(1.0)
    several = linear_model.LogisticRegression(**kw).fit(data[X], data["k"])
    mlogit = sp.mlogit("k ~ x + z + t", data=data)
    a = sp.avg_comparisons(several, "t", newdata=data)
    b = sp.avg_comparisons(mlogit, "t")
    assert list(a["group"]) == [0, 1, 2]
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-4)


def test_tree_by_hand(data):
    fit = tree.DecisionTreeRegressor(max_depth=3, random_state=0).fit(
        data[X], data["y"]
    )
    out = sp.avg_comparisons(fit, {"t": (0, 1), "x": (-1, 1)}, newdata=data)
    by_hand = {
        v: np.mean(
            fit.predict(data[X].assign(**{v: hi}))
            - fit.predict(data[X].assign(**{v: lo}))
        )
        for v, lo, hi in (("t", 0, 1), ("x", -1, 1))
    }
    for term, estimate in zip(out["term"], out["estimate"]):
        assert estimate == pytest.approx(by_hand[term])
    with pytest.raises(sp.MethodIncompatibility, match="slope"):
        sp.avg_slopes(fit, "x", newdata=data)
    with pytest.raises(sp.MethodIncompatibility, match="newdata"):
        sp.predictions(fit)


def test_array_fit_and_pipeline(data):
    from sklearn.compose import make_column_transformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    on_array = linear_model.LinearRegression().fit(data[X].to_numpy(), data["y"])
    named = linear_model.LinearRegression().fit(data[X], data["y"])
    np.testing.assert_allclose(
        sp.predictions(on_array, newdata=data[X])["estimate"],
        sp.predictions(named, newdata=data)["estimate"],
    )
    with pytest.raises(sp.MethodIncompatibility, match="unnamed"):
        sp.predictions(on_array, newdata=data)
    # a string feature goes through the pipeline and is a factor here
    pipe = make_pipeline(
        make_column_transformer((OneHotEncoder(), ["g"]), remainder="passthrough"),
        linear_model.LinearRegression(),
    ).fit(data[["g", "x"]], data["y"])
    ols = sp.regress("y ~ C(g) + x", data=data)
    out = sp.avg_comparisons(pipe, "g", newdata=data)
    assert list(out["contrast"]) == ["b - a"]
    np.testing.assert_allclose(out["estimate"], [ols.params["C(g)[T.b]"]])


def test_bootstrap_refits_the_estimator(data):
    """The same resamples give the same draws as the OLS fit."""
    ml = linear_model.LinearRegression().fit(data[X], data["y"])
    ols = sp.regress("y ~ x + z + t", data=data)
    a = sp.inferences(
        sp.avg_comparisons(ml, "x", newdata=data),
        "bootstrap",
        R=20,
        seed=3,
        data_train=data,
        y="y",
    )
    b = sp.inferences(
        sp.avg_comparisons(ols, "x", newdata=data), "bootstrap", R=20, seed=3
    )
    np.testing.assert_allclose(a.attrs["draws"], b.attrs["draws"])
    np.testing.assert_allclose(a["std_error"], b["std_error"])
    with pytest.raises(sp.MethodIncompatibility, match="outcome"):
        sp.inferences(sp.avg_comparisons(ml, "x", newdata=data), "bootstrap", R=5)
    with pytest.raises(sp.MethodIncompatibility, match="coefficients"):
        sp.inferences(sp.avg_comparisons(ml, "x", newdata=data), "simulation")


def test_conformal_interval_of_a_tree(data):
    fit = tree.DecisionTreeRegressor(max_depth=3, random_state=0).fit(
        data[X][:150], data["y"][:150]
    )
    calib, new = data[150:249], data[249:]
    out = sp.inferences(
        sp.predictions(fit, newdata=new, conf_level=0.9),
        "conformal_split",
        data_calib=calib,
        y="y",
    )
    score = np.sort(np.abs(calib["y"] - fit.predict(calib[X])))
    half = score[90 - 1]  # ceil(0.9 * (99 + 1))
    np.testing.assert_allclose(out["pred_high"] - out["estimate"], half)
    np.testing.assert_allclose(out["estimate"] - out["pred_low"], half)
