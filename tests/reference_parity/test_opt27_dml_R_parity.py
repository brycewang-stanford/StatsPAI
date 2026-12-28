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
from statspai.exceptions import DataInsufficient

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


def test_lasso_is_solved_at_the_penalty_it_chose():
    """glmnet on the same penalties and blocks. scikit-learn alone stops at a
    duality gap of 1e-4, which was visible in the fifth digit."""
    close(pair(_dml("plr", "lasso", "lasso")), R["lasso"]["plr"])


@pytest.mark.parametrize("name", ["lasso", "rf", "gbm", "lgbm", "xgb"])
@pytest.mark.parametrize("model", ["plr", "irm"])
def test_other_names_build_an_estimator(name, model):
    """The name and the object it stands for are one fit; R has no such learner
    or draws other random numbers (trees)."""
    if name in ("lgbm", "xgb"):
        pytest.importorskip({"lgbm": "lightgbm", "xgb": "xgboost"}[name])
    build = _build_classifier if model == "irm" else _build_regressor
    kw = dict(covariates=X, fold_indices="fold", model=model, **MODELS[model])
    want = pair(sp.dml(D, ml_g=_build_regressor(name), ml_m=build(name), **kw))
    assert pair(sp.dml(D, model_y=name, model_d=name, **kw)) == want


WEIGHTS = {"": None, "weighted": D["wt"] / D["wt"].mean()}


@pytest.mark.parametrize("weight", WEIGHTS)
@pytest.mark.parametrize("target", ["db", "rare"])
@pytest.mark.parametrize("name, key", [("lasso", "l1logit"), ("ridge", "l2logit")])
def test_classifier_takes_the_penalty_of_cv_glmnet(name, key, target, weight):
    """``cv.glmnet(type.measure = "deviance")`` at ``lambda.min``, on the same
    penalties and folds: the curve, the penalty and the probabilities. The
    penalty per observation is the same in every fold, the intercept is free."""
    ref = (R[key][weight] if weight else R[key])[target]
    fit = _build_classifier(name)
    fit.fit(D[X].to_numpy(), D[target].to_numpy(), sample_weight=WEIGHTS[weight])
    # lbfgs stops by its own rule
    close(fit.estimator_.deviance_, ref["deviance"], 1e-7)
    close(fit.estimator_.C_, ref["C"])
    close(fit.predict_proba(D[X].to_numpy())[:, 1], ref["p"], 1e-7)


@pytest.mark.parametrize("weight", WEIGHTS)
@pytest.mark.parametrize("model", ["irm", "iivm", "rare"])
@pytest.mark.parametrize("name, key", [("lasso", "l1logit"), ("ridge", "l2logit")])
def test_estimates_with_the_cross_validated_logit(name, key, model, weight):
    """The search runs inside every cross-fitting fold; ``rare`` has 8% treated."""
    ref = R[key]["dml_weighted" if weight else "dml"][model]
    kw = dict(sample_weight=WEIGHTS[weight])
    if model == "rare":
        kw.update(covariates=X, fold_indices="fold", ml_g=OLS, ml_m=name)
        got = sp.dml(D, "y", "rare", model="irm", **kw)
    else:
        got = _dml(model, OLS, name, **kw)
    close(pair(got), ref, 1e-7)


def test_a_rare_treatment_keeps_its_propensity_model():
    """5% treated, by a strong confounder: no penalty classifies better than
    "nobody", so the share of correct labels chose the strongest one, every
    propensity was the treated share, and the estimate kept the confounding."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4000, 3))
    d = (rng.random(4000) < 1 / (1 + np.exp(4 - 1.5 * x[:, 0]))).astype(int)
    fit = _build_classifier("lasso").fit(x, d)
    p = fit.predict_proba(x)[:, 1]
    assert np.corrcoef(p, 1 / (1 + np.exp(4 - 1.5 * x[:, 0])))[0, 1] > 0.99


@pytest.mark.parametrize("name", ["lasso", "ridge"])
def test_one_treated_row_cannot_be_cross_validated(name):
    x, d = D[X].to_numpy(), np.eye(1, len(D), 5)[0]
    with pytest.raises(DataInsufficient, match="at least two rows of each class"):
        _build_classifier(name).fit(x, d)


@pytest.mark.parametrize("weight", [None, 1.7])
def test_lasso_classifier_on_a_balanced_treatment(weight):
    """One treated and one control for every x: the strongest penalty wins,
    no column stays, and every probability is the share of ones. The empty
    support used to stop the fit with an error."""
    rng = np.random.default_rng(0)
    x, d = np.repeat(rng.normal(size=(60, 3)), 2, axis=0), np.tile([0.0, 1.0], 60)
    w = None if weight is None else np.where(d == 1, weight, 1.0)
    fit = _build_classifier("lasso").fit(x, d, sample_weight=w)
    assert not fit.estimator_.coef_.any()
    share = np.average(d, weights=w)
    close(fit.predict_proba(x)[:, 1], share, 1e-12)
    data = pd.DataFrame(x, columns=X).assign(d=d, y=x[:, 0] + d)
    r = sp.dml(data, "y", "d", X, model="irm", ml_g="linear", ml_m="lasso")
    assert np.isfinite(pair(r)).all()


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


def test_a_confounder_cannot_explain_more_than_everything():
    """dml.sensemakr goes on with shares above one; they were cut to .999 here,
    without a word. One is the largest share, and it is said."""
    plain = _sensitivity(benchmark_covariates=["x1"]).benchmarks.loc[0]
    with pytest.warns(sp.exceptions.AssumptionWarning, match="above one"):
        s = _sensitivity(benchmark_covariates=["x1"], k_y=50)
    row = s.benchmarks.loc[0]
    assert row["cf_y_bench"] == 1.0
    close(row["bias_bound"], plain["bias_bound"] / np.sqrt(plain["cf_y_bench"]))
    with pytest.warns(sp.exceptions.AssumptionWarning, match="above one"):
        s = _sensitivity(benchmark_covariates=["x1"], k_d=1e3)
    assert np.isinf(s.benchmarks.loc[0, "bias_bound"])
    # a scenario that is asked for: cf_y = 1 is allowed, more is refused
    full, half = (_sensitivity(cf_y=v, cf_d=0.1).bias_bound for v in (1, 0.25))
    close(full, 2 * half)
    for bad in (
        dict(cf_y=1.2, cf_d=0.1),
        dict(cf_y=0.1, cf_d=1),
        dict(cf_y=-1, cf_d=0),
    ):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="must lie in"):
            _sensitivity(**bad)
