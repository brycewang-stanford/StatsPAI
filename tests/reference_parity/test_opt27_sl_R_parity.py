"""Options of the Super Learner tools against R ``sl3`` and ``SuperLearner``.

``_fixtures/_generate_opt27_sl.R`` trains sl3's screeners, its ensembles on the
committed folds and ``sl3::importance(type = "remove")``. A permutation is
random, so R uses the three that ``sp.sl_importance`` draws with seed 5
(``opt27_sl_permutations.csv``). sl3 has no tree learner whose importance is
free of random numbers; ``rpart`` stands in for it. The bound of
``sp.longitudinal_analyze(trim=)`` is ``stats::glm`` + ``stats::lm`` +
``sandwich``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_sl_R.json").read_text(encoding="utf-8"))
TOOLS = pd.read_csv(FIX / "sl_tools.csv")
X, Y = TOOLS.filter(like="x"), TOOLS["y"]
D = pd.read_csv(FIX / "opt27_dml.csv")
WHO = ["x1", "x2", "x3", "z"]


def kept(*args, **kwargs):
    fitted = sp.sl_screener(*args, **kwargs).fit(X, Y)
    return (fitted.selected_ + 1).tolist(), fitted


def test_screener_on_coefficients():
    ols = LinearRegression()
    columns, fitted = kept("coefs", learner=ols, threshold=0.2)
    assert columns == R["coefs"]["threshold"]
    np.testing.assert_allclose(fitted.scores_, np.abs(R["beta"]), rtol=1e-10)
    columns, _ = kept("coefs", learner=ols, threshold=0.01, n_keep=2)
    assert columns == R["coefs"]["at_most"]
    # R screen.glmnet: the non-zero coefficients of the lasso
    lasso = Lasso(alpha=0.2, tol=1e-12)
    spread = X.std(ddof=0).to_numpy()  # glmnet penalises standardised columns
    fitted = sp.sl_screener("coefs", learner=lasso, threshold=0, min_keep=0)
    assert (fitted.fit(X / spread, Y).selected_ + 1).tolist() == R["lasso"]["selected"]


def test_screener_on_the_importance_of_a_tree():
    tree = DecisionTreeRegressor(max_depth=3, random_state=0)
    columns, fitted = kept("importance", learner=tree, n_keep=3)
    np.testing.assert_allclose(
        fitted.scores_, R["tree"]["importance"], rtol=1e-10, atol=1e-14
    )
    assert columns == R["tree"]["top3"]


def test_screener_keeps_what_it_must():
    assert kept(threshold=1e-12, min_keep=4)[0] == R["min_keep"]
    assert kept("correlation_rank", n_keep=2, always=[4, 5])[0] == R["always"]


def ensemble(binary=False, **kwargs):
    library = (
        # no penalty: the maximum-likelihood logit
        [
            LogisticRegression(C=np.inf, tol=1e-10, solver="newton-cholesky"),
            DummyClassifier(),
        ]
        if binary
        else [LinearRegression(), DummyRegressor()]
    )
    kwargs.setdefault("fold_indices", D["fold"].to_numpy())
    return sp.SuperLearner(
        library=library,
        meta="nnls",
        task="classification" if binary else "regression",
        **kwargs,
    )


def compare(table, want, rtol):
    got = table.set_index("feature")["importance"]
    assert set(got.index) == set(want)
    for name, value in want.items():
        np.testing.assert_allclose(got[name], value, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize(
    "case,options",
    [
        ("ratio", dict(metric="ratio")),
        ("groups", dict(groups={"both": ["x1", "x2"], "third": ["x3"], "last": ["z"]})),
        ("weighted", dict(sample_weight=D["wt"].to_numpy())),
    ],
)
def test_importance_by_removal(case, options):
    table = sp.sl_importance(ensemble(), D[WHO], D["y"], by="remove", **options)
    compare(table, R[case], 1e-9)


@pytest.mark.parametrize("case,metric", [("log", "difference"), ("log_ratio", "ratio")])
def test_importance_in_log_loss(case, metric):
    table = sp.sl_importance(
        ensemble(True), D[WHO], D["db"], by="remove", loss="log", metric=metric
    )
    compare(table, R[case], 1e-6)


def test_importance_by_the_same_permutations():
    learner = sp.SuperLearner(
        library=[LinearRegression()], meta="nnls", fold_indices=D["fold"].to_numpy()
    )
    table = sp.sl_importance(learner, D[WHO], D["y"], n_repeats=3, random_state=5)
    compare(table, R["permute"], 1e-9)


def test_number_of_folds_is_the_ensemble_on_those_folds():
    """``test_sl_tools_parity.py`` compares the ensemble on given folds with sl3;
    ``n_folds`` only draws them."""
    drawn = ensemble(n_folds=6, fold_indices=None).fit(D[WHO], D["y"])
    assert sorted(set(drawn.fold_ids_)) == list(range(6))
    given = ensemble(fold_indices=drawn.fold_ids_).fit(D[WHO], D["y"])
    np.testing.assert_array_equal(given.weights_, drawn.weights_)
    np.testing.assert_array_equal(given.cv_risks_, drawn.cv_risks_)


@pytest.mark.parametrize(
    "regime,key", [("always_treat", "always"), ("never_treat", "never")]
)
def test_bound_on_the_treatment_probability(regime, key):
    res = sp.longitudinal_analyze(
        pd.read_csv(FIX / "long_ipw.csv"),
        id="id",
        time="time",
        treatment="A",
        outcome="Y",
        baseline=["B"],
        regime=regime,
        trim=0.35,
    )
    want = R["trim"][key]
    np.testing.assert_allclose(
        [res.estimate, res.se], [want["est"], want["se"]], rtol=1e-9
    )
    assert res.diagnostics["weight_trimmed_frac"] == pytest.approx(want["share"])
