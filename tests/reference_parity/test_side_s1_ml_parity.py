"""Learning-based tools against Stata and R.

Generators: ``_generate_side_s1_ml.do`` and ``_generate_side_s1_ml_R.R``.
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

import statspai as sp

from ._side_s1_util import FIX, close, load

S = load("side_s1_ml_Stata.json")
R = load("side_s1_ml_R.json")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, FIX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- rigorous logistic lasso -------------------------------------------------


def _logit_fit(**kw):
    d = pd.read_csv(FIX / "rlassologit_data.csv")
    X = d.drop(columns="y").to_numpy()
    f = sp.rlassologit(X, d.y.to_numpy(), **kw)
    return f, np.append(f.beta, f.intercept)


@pytest.mark.parametrize("post", [True, False])
def test_rlassologit_matches_lassopack_rule(post):
    """Same level c/2 sqrt(n) q(.) on both sides, entering the objective
    halved; lassopack's gamma is the tail itself, hdm's is split over 2p."""
    d = pd.read_csv(FIX / "rlassologit_data.csv")
    n, p = len(d), d.shape[1] - 1
    gamma = 0.05 / max(p * np.log(n), n)
    f, b = _logit_fit(post=post, penalty={"c": 1.1, "gamma": 2 * p * gamma})
    close(f.lambda0, 2 * S["rll_own_lambda"])
    assert f.n_selected > 0
    close(b, S["rll_own_post" if post else "rll_own_pen"])


@pytest.mark.parametrize("post", [True, False])
def test_rlassologit_default_level_matches_lassologit(post):
    f, b = _logit_fit(post=post)
    close(b, S["rll_hdm_post" if post else "rll_hdm_pen"])


def test_rlassologit_effects_match_composed_stata():
    d = pd.read_csv(FIX / "hdm_rlassologit_effect_data.csv")
    X = d[[c for c in d if c.startswith("x")]]
    r = sp.rlassologit_effects(X, d.y, index=[0, 1])
    for t in ("x1", "x2"):
        close(r[t].alpha, S[f"eff_{t}_b"])
        close(r[t].se, S[f"eff_{t}_se"])
        assert r[t].n_selected == S[f"eff_{t}_nsel"]


# ---- panel ------------------------------------------------------------------


@pytest.mark.parametrize("which", ["unit", "twoway"])
def test_dml_panel_matches_ddml(which):
    d = pd.read_csv(FIX / "ml_causal_panel.csv")
    r = sp.dml_panel(
        d,
        y="y",
        treat="d",
        covariates=["x1", "x2", "x3"],
        unit="unit",
        time="time",
        include_time_fe=which == "twoway",
        ml_g="linear",
        ml_m="linear",
        fold_indices="fold",
        small=True,
    )
    close(r.estimate, S[f"ddml_{which}_b"])
    close(r.se, S[f"ddml_{which}_se"])


# ---- effects ------------------------------------------------------------------


@pytest.mark.parametrize(
    "by, n_groups, key", [("cate", 4, "q_cate"), ("x1", 5, "q_x1"), ("g", 4, "q_g")]
)
def test_cate_by_group_matches_tabstat(by, n_groups, key):
    d = pd.read_csv(FIX / "cate_tools_data.csv")
    r = sp.cate_by_group(d.tau.to_numpy(), d, by=by, n_groups=n_groups)
    ref = np.array(S[f"cbg_{key}"])
    close(r[["mean_cate", "se", "n"]], ref)


@pytest.mark.parametrize("learner", ["s", "t", "x"])
@pytest.mark.parametrize("ref", ["R", "Stata"])
def test_predict_cate_matches_composed_regressions(learner, ref):
    d = pd.read_csv(FIX / "metalearner_train.csv")
    new = pd.read_csv(FIX / "metalearner_new.csv")
    quad = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
    fit = sp.metalearner(
        d,
        y="y",
        treat="d",
        covariates=["x1", "x2", "x3"],
        learner=learner,
        outcome_model=LinearRegression() if learner == "s" else quad,
        cate_model=LinearRegression(),
        propensity_model=_module("_metalearner_learners").NewtonLogit(),
        fold_indices=d.fold.to_numpy(),
    )
    want = R[learner] if ref == "R" else S[f"cate_{learner}"]
    close(sp.predict_cate(fit, new), want)


# ---- causal order ----------------------------------------------------------------


def test_lingam_matches_rlingam():
    gen = _module("_generate_lingam_data")
    for s in range(40):
        X, _ = gen.make(s)
        r = sp.lingam(X)
        order = R["order"][str(s)]
        assert list(r.order) == order, s
        ols = [r.adjacency[v, u] for k, v in enumerate(order) for u in order[:k]]
        close(ols, R["ols"][str(s)])
