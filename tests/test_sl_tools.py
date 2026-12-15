"""Super Learner screeners, pipelines with weights, variable importance."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import statspai as sp
from statspai.exceptions import MethodIncompatibility

B = np.array([2.0, 1.0, 0.0])


def _linear(n=20_000, rho=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X[:, 1] = rho * X[:, 0] + np.sqrt(1 - rho**2) * X[:, 1]
    return X, X @ B + rng.normal(size=n)


def test_importance_has_its_closed_form_in_a_linear_model():
    """2 b^2 Var(x) when permuted, b^2 Var(x | others) when removed."""
    rho = 0.6
    X, y = _linear(rho=rho)
    sl = sp.SuperLearner(library=[LinearRegression()], n_folds=3)
    perm = sp.sl_importance(sl, X, y).set_index("feature")["importance"]
    gone = sp.sl_importance(sl, X, y, by="remove").set_index("feature")["importance"]
    # Monte Carlo error of a mean of squares with n = 20,000: about 1.5 percent
    np.testing.assert_allclose(perm[[0, 1]], 2 * B[:2] ** 2, rtol=0.06)
    np.testing.assert_allclose(gone[[0, 1]], B[:2] ** 2 * (1 - rho**2), rtol=0.06)
    assert abs(perm[2]) < 0.01 and abs(gone[2]) < 0.01


def test_groups_move_together():
    X, y = _linear(rho=0.6)
    sl = sp.SuperLearner(library=[LinearRegression()], n_folds=3)
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    tab = sp.sl_importance(
        sl, frame, y, by="remove", groups={"ab": ["a", "b"], "c": ["c"]}
    ).set_index("feature")
    # Var(2a + b) with Cov(a, b) = .6
    assert tab.loc["ab", "importance"] == pytest.approx(4 + 1 + 4 * 0.6, rel=0.05)
    ratio = sp.sl_importance(sl, frame, y, by="remove", metric="ratio")
    ratio = ratio.set_index("feature")
    full = ratio.attrs["risk"]
    np.testing.assert_allclose(ratio["importance"], ratio["risk"] / full)
    assert full == pytest.approx(1.0, rel=0.05)


def test_log_loss_of_a_binary_outcome():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4000, 2))
    p = 1 / (1 + np.exp(-1.5 * X[:, 0]))
    y = (rng.uniform(size=4000) < p).astype(float)
    sl = sp.SuperLearner(library=[LogisticRegression()], task="classification")
    tab = sp.sl_importance(sl, X, y, by="remove", loss="log").set_index("feature")
    entropy = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    # without x0 the best prediction is the mean: log 2
    assert tab.loc[0, "risk"] == pytest.approx(np.log(2), abs=0.005)
    assert tab.attrs["risk"] == pytest.approx(entropy, abs=0.005)


def test_screening_happens_inside_the_training_folds():
    """Noise screened on all rows looks predictive; inside the folds it does not."""
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(80, 400)), rng.normal(size=80)
    screen = sp.sl_screener("correlation_rank", n_keep=10)
    inside = sp.super_learner(X, y, library=[make_pipeline(screen, LinearRegression())])
    picked = screen.fit(X, y).transform(X)
    outside = sp.super_learner(picked, y, library=[LinearRegression()])
    assert outside.cv_risks_[0] < np.var(y) < inside.cv_risks_[0]


def test_weights_pass_through_a_pipeline():
    """Frequency weights equal repeated rows, screener and scaler included."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 5))
    y = X[:, 0] + 0.5 * X[:, 3] + rng.normal(size=120)
    w = rng.integers(1, 4, 120)
    pipe = make_pipeline(
        sp.sl_screener("correlation_rank", n_keep=3),
        StandardScaler(),
        LinearRegression(),
    )
    folds = np.arange(120) % 3
    lib = [pipe, LinearRegression()]
    a = sp.SuperLearner(library=lib, fold_indices=folds).fit(X, y, sample_weight=w)
    rows = np.repeat(np.arange(120), w)
    b = sp.SuperLearner(library=lib, fold_indices=folds[rows]).fit(X[rows], y[rows])
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-6)
    np.testing.assert_allclose(a.cv_risks_, b.cv_risks_, rtol=1e-10)


def test_a_pipeline_that_cannot_be_weighted_is_refused():
    pipe = make_pipeline(StandardScaler(), KNeighborsRegressor())
    X, y = _linear(60)
    with pytest.raises(MethodIncompatibility, match="StandardScaler.KNeighbors"):
        sp.SuperLearner(library=[pipe]).fit(X, y, sample_weight=np.ones(60))


def test_coefficient_and_importance_screeners_find_the_signal():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 12))
    y = 2 * X[:, 4] - 2 * X[:, 9] + 0.5 * rng.normal(size=400)
    lasso = sp.sl_screener("coefs", threshold=0.5).fit(X, y)
    trees = sp.sl_screener("importance", n_keep=2).fit(X, y)
    assert lasso.selected_.tolist() == trees.selected_.tolist() == [4, 9]
    forced = sp.sl_screener("importance", n_keep=2, always=[0]).fit(X, y)
    assert forced.selected_.tolist() == [0, 4, 9]


def test_constant_columns_are_never_correlated():
    X = np.c_[np.full(50, 3.0), np.arange(50.0)]
    s = sp.sl_screener(min_keep=0).fit(X, np.arange(50.0))
    assert s.selected_.tolist() == [1]


@pytest.mark.parametrize(
    "call, words",
    [
        (lambda: sp.sl_screener("lasso"), "unknown method"),
        (lambda: sp.sl_screener(n_keep=1.5), "whole number"),
        (lambda: sp.sl_screener(learner=LinearRegression()), "not used"),
        (
            lambda: sp.sl_screener("importance", threshold=0.1),
            "threshold is not used",
        ),
        (
            lambda: sp.sl_importance(LinearRegression(), *_linear(50)),
            "must be a SuperLearner",
        ),
        (
            lambda: sp.sl_importance(
                sp.SuperLearner(library=[LinearRegression()]),
                *_linear(50),
                groups={"g": [7]},
            ),
            "unknown columns",
        ),
        (
            lambda: sp.sl_importance(
                sp.SuperLearner(library=[LinearRegression()]),
                *_linear(50),
                by="remove",
                groups={"all": [0, 1, 2]},
            ),
            "no covariate",
        ),
        (
            lambda: sp.super_learner(
                *_linear(50), fold_indices=sp.cv_folds(40, n_folds=2)
            ),
            "made for 40",
        ),
    ],
)
def test_refusals(call, words):
    with pytest.raises(MethodIncompatibility, match=words):
        call()
