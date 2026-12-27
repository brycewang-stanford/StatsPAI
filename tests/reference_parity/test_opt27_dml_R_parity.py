"""Options of the double machine learning functions against R.

Fixtures ``opt27_dml_R.json`` from ``_generate_opt27_dml.R`` on the committed
``opt27_dml.csv`` / ``opt27_dml_panel.csv``. Folds are columns of the data and the
learners are deterministic (least squares, least squares with squares, logistic
and ridge regression), so the two sides differ in arithmetic only. Rules DoubleML
does not have (observation weights, averages over candidate learners) are written
there with ``lm`` and ``sandwich``, whose unweighted lines equal DoubleML's.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp
from statspai.dml._learners import _build_classifier, _build_regressor

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_dml_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FX / "opt27_dml.csv")
P = pd.read_csv(FX / "opt27_dml_panel.csv")
X = ["x1", "x2", "x3"]
OLS = LinearRegression()
FREE = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-13, max_iter=200)
MODELS = {
    "plr": dict(y="y", treat="d"),
    "pliv": dict(y="y", treat="d", instrument="z"),
    "irm": dict(y="yb", treat="db"),
    "iivm": dict(y="yb", treat="db", instrument="z"),
}


def close(got, want, rtol=1e-9):
    np.testing.assert_allclose(got, want, rtol=rtol)


def pair(r):
    return [r.estimate, r.se]


class Quadratic(LinearRegression):
    """Least squares on the columns, their squares and one product."""

    @staticmethod
    def _expand(X):
        return np.column_stack([X, X**2, X[:, 0] * X[:, 1]])

    def fit(self, X, y, sample_weight=None):
        return super().fit(self._expand(X), y, sample_weight)

    def predict(self, X):
        return super().predict(self._expand(X))


# ---------------------------------------------------------- sp.dml: learners
def _dml(model, g="linear", m="linear", **kw):
    """``g`` / ``m``: the outcome learner and the one of the treatment (and, for
    the two instrumental models, of the instrument)."""
    if model == "pliv":  # its instrument is regressed, also when it is 0/1
        kw["ml_r"], m = _build_classifier(m) if isinstance(m, str) else m, "linear"
    if model == "iivm":
        kw["ml_r"] = m
    if model == "plr" and not isinstance(m, str):
        m = "linear"
    kw = dict(covariates=X, fold_indices="fold", **MODELS[model], **kw)
    return sp.dml(D, model=model, model_y=g, model_d=m, **kw)


@pytest.mark.parametrize("model", MODELS)
def test_linear_learners(model):
    """``'linear'``: least squares, and for a 0/1 target the logit with C = 1."""
    close(pair(_dml(model)), R["linear"][model], 2e-8)  # the logit is iterated
    if model in R["doubleml"]:
        close(pair(_dml(model)), R["doubleml"][model], 2e-8)
    close(pair(_dml(model, OLS, FREE)), R["free"][model])


@pytest.mark.parametrize("model", MODELS)
def test_cluster(model):
    """``DoubleMLClusterData``, on the folds of whole clusters it drew."""
    ref = R["cluster"][model]
    learners = dict(ml_g=OLS, ml_m=FREE if model in ("irm", "iivm") else OLS)
    if "instrument" in MODELS[model]:
        learners["ml_r"] = learners["ml_m"]
    r = sp.dml(
        D,
        model=model,
        covariates=X,
        cluster="cl",
        fold_indices=np.array(ref["fold"]),
        **learners,
        **MODELS[model],
    )
    close(pair(r), ref["est"])


def test_names_of_the_same_learner():
    want = pair(_dml("plr"))
    assert pair(_dml("plr", "ols", "ols")) == want
    kw = dict(covariates=X, fold_indices="fold", **MODELS["plr"])
    assert pair(sp.dml(D, ml_g="linear", ml_m="linear", **kw)) == want
    want = pair(_dml("irm"))
    assert pair(_dml("irm", "ols", "logistic")) == want


def test_ridge_picks_the_penalty_by_leave_one_out_error():
    close(pair(_dml("plr", "ridge", "ridge")), R["ridge"]["plr"])


@pytest.mark.parametrize("name", ["lasso", "rf", "gbm", "lgbm", "xgb"])
@pytest.mark.parametrize("model", ["plr", "irm"])
def test_other_names_build_an_estimator(name, model):
    """The name and the object it stands for are one fit; R has no such learner
    or draws other random numbers (trees), or stops elsewhere (lasso)."""
    if name in ("lgbm", "xgb"):
        pytest.importorskip({"lgbm": "lightgbm", "xgb": "xgboost"}[name])
    build = _build_classifier if model == "irm" else _build_regressor
    kw = dict(covariates=X, fold_indices="fold", model=model, **MODELS[model])
    want = pair(sp.dml(D, ml_g=_build_regressor(name), ml_m=build(name), **kw))
    assert pair(sp.dml(D, model_y=name, model_d=name, **kw)) == want


@pytest.mark.parametrize("target", ["db", "rare"])
def test_lasso_classifier_leaves_the_intercept_free(target):
    """At the strongest penalty the probability is the share of ones (8% for
    ``rare``), not one half."""
    ref = R["l1logit"][target]
    fit = _build_classifier("lasso").fit(D[X].to_numpy(), D[target].to_numpy())
    close(np.ravel(fit.estimator_.C_)[0], ref["C"])
    # 1e-6: liblinear stops by its own rule
    close(fit.predict_proba(D[X].to_numpy())[:, 1], ref["p"], 1e-6)


@pytest.mark.parametrize("scale", [1, 5e4])
@pytest.mark.parametrize("model", MODELS)
def test_sample_weight(model, scale):
    """Weights reach the learners and the score, and only their ratios count."""
    w = D["wt"] * scale
    got = _dml(model, OLS, FREE, sample_weight=w)
    close(pair(got), R["weighted"][model])
    close(pair(_dml(model, sample_weight=w)), R["weighted_linear"][model], 2e-8)


# ------------------------------------------------------------------- sp.dml_did
def _did(**kw):
    kw = {"ml_g": "linear", "ml_m": FREE, "treated_share": "fold", "n_folds": 4, **kw}
    return sp.dml_did(D, "yb", "db", X, in_sample_normalization=False, **kw)


@pytest.mark.parametrize("limit", [".01", ".2", ".35"])
def test_did_trimming_threshold(limit):
    kw = dict(fold_indices="fold", trimming_threshold=float(limit))
    r, ref = _did(**kw), R["did"]["trim"][limit]
    close(pair(r), [ref["theta"], ref["se"]])
    assert r.model_info["n_propensity_clipped"] == ref["clipped"]


def test_did_repetitions():
    r, ref = _did(n_rep=3), R["did"]["reps"]
    close(r.model_info["theta_reps"], ref["theta"])
    close(r.model_info["se_reps"], ref["se"])
    close(pair(r), ref["med"])


def test_did_named_learners():
    ref = R["did"]["linear"]
    r = _did(ml_g="linear", ml_m="linear", fold_indices="fold")
    close(pair(r), [ref["theta"], ref["se"]], 2e-8)
    for name in ("rf", "lasso"):
        kw = dict(ml_m="logistic", fold_indices="fold")
        want = pair(_did(ml_g=_build_regressor(name), **kw))
        assert pair(_did(ml_g=name, **kw)) == want


# ------------------------------------------------------- sp.dml_model_averaging
CANDIDATES = [(OLS, OLS, "plain"), (Quadratic(), Quadratic(), "squares")]
CASES = {
    "plain": dict(),
    "weighted": dict(sample_weight="wt", fold_indices="fold"),
    "cluster": dict(cluster="cl", fold_indices="cfold"),
    "weighted_cluster": dict(sample_weight="wt", cluster="cl", fold_indices="cfold"),
}


def _average(rule, n_folds=4, **kw):
    return sp.dml_model_averaging(
        D, "y", "d", X, CANDIDATES, n_folds=n_folds, weight_rule=rule, **kw
    )


@pytest.mark.parametrize("rule", ["single_best", "inverse_risk", "equal"])
@pytest.mark.parametrize("case", CASES)
def test_averages_over_candidates(case, rule):
    r, ref = _average(rule, **CASES[case]), R["average"][case]
    info = r.model_info
    close(
        [list(info["theta_k"].values()), list(info["se_k"].values())],
        [ref["theta"], ref["se"]],
    )
    close(list(info["mse_k"].values()), ref["risk"])
    close(pair(r), ref[rule])
    assert sp.model_averaging_dml is sp.dml_model_averaging


@pytest.mark.parametrize("rule", ["single_best", "inverse_risk", "equal"])
def test_average_repetitions(rule):
    """One estimate a repetition, joined by the median rule of DoubleML."""
    r = _average(rule, n_rep=3, seed=0)
    t, s = np.array([rep[rule] for rep in R["average"]["reps"]]).T
    mid = np.median(t)
    close(pair(r), [mid, np.sqrt(np.median(s**2 + (t - mid) ** 2))])


# ---------------------------------------------------------------- sp.dml_panel
@pytest.mark.parametrize("weight", ["one", "wt"])
@pytest.mark.parametrize("effects", [1, 2])
@pytest.mark.parametrize("treat", ["d", "db"])
def test_panel_weights_and_binary_treatment(treat, effects, weight):
    kw = dict(id="id", time="t", ml_g="linear", ml_m="linear", fold_indices="fold")
    kw["include_time_fe"] = effects == 2
    w = None if weight == "one" else P["wt"] * 1000
    r = sp.dml_panel(P, "y", treat, ["x1", "x2"], sample_weight=w, **kw)
    ref = R["panel"][f"{treat}_{effects}_{weight}"]
    close(pair(r), ref)
    if treat == "db":  # the flag checks the coding and changes no number
        r = sp.dml_panel(
            P, "y", treat, ["x1", "x2"], sample_weight=w, binary_treatment=True, **kw
        )
        close(pair(r), ref)


# ---------------------------------------------------------- sp.dml_sensitivity
def _sensitivity(**kw):
    fit = sp.dml(
        D,
        y="y",
        treat="d",
        covariates=X,
        ml_g=OLS,
        ml_m=OLS,
        fold_indices=R["sens"]["fold"],
    )
    close(pair(fit), [R["sens"]["theta"], R["sens"]["se"]])
    return sp.dml_sensitivity(fit, **kw)


@pytest.mark.parametrize("i, q", enumerate([0.5, 1, 1.5]))
def test_sensitivity_share_to_explain_away(i, q):
    s = _sensitivity(q=q)
    # 1e-6: dml.sensemakr finds the value with uniroot
    close(s.rv_q, R["sens"]["rv"][i], 1e-6)
    if q <= 1:
        close(s.rv_qa, R["sens"]["rva"][i], 1e-6)


def test_sensitivity_multiples_of_a_covariate():
    ref = R["sens"]
    for key, k_y, k_d in (("k11", 1, 1), ("k2h", 2, 0.5)):
        s = _sensitivity(benchmark_covariates=["x1"], k_y=k_y, k_d=k_d)
        close(
            s.benchmarks.loc[0, ["adjusted_low", "adjusted_high"]].astype(float),
            ref[key],
        )
