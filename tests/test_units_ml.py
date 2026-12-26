"""Estimates with machine-learned or logit nuisances do not depend on units.

A covariate in grams or in tonnes is the same covariate: the effect must not
move. An outcome in cents or in dollars scales the effect and its standard
error by the same factor. The factors are powers of two, which floating point
multiplies without rounding, so any difference is a real dependence on units
(an absolute tolerance, a penalty on raw coefficients) and not noise.

``RTOL`` leaves room for the few operations that do round differently (a
logarithmic penalty grid, a least squares solve): 1e-9 is far above those
and five orders of magnitude below the smallest of the defects fixed here.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._units import binary_scale
from statspai.iv import ivdml

RTOL = 1e-9
FACTORS = [2.0**10, 2.0**-10, 2.0**17, 2.0**-17]
N = 240


def _frame():
    rng = np.random.default_rng(11)
    x1 = rng.normal(5.0, 2.0, N)
    x2 = rng.normal(0.0, 1.0, N)
    x3 = rng.uniform(0.0, 1.0, N)
    d = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * (x1 - 5) - 0.5 * x2))))
    y = 1.0 + d * (1.0 + 0.5 * x2) + 0.3 * x1 - x2 + x3 + rng.normal(0, 0.7, N)
    z = 0.8 * x2 + rng.normal(size=N)
    dose = 2.0 + 0.5 * x2 + rng.normal(size=N)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "d": d,
            "y": y,
            "y2": y + x2 * d + rng.normal(size=N),
            "dose": dose,
            "dosed": 0.5 * dose + x2 + rng.normal(size=N),
            "z1": z,
            "z2": rng.normal(size=N),
            "w": rng.normal(size=N) + z,
            "cl": np.repeat(np.arange(N // 8), 8),
            "unit": np.repeat(np.arange(N // 4), 4),
            "t": np.tile(np.arange(4), N // 4),
            "arm": rng.integers(0, 3, N),
        }
    )


DF = _frame()
X = ["x1", "x2", "x3"]
GBM = dict(ml_g="gbm", ml_m="gbm")


def _ope(name):
    def fit(df):
        target = np.column_stack([np.full(N, 0.3), np.full(N, 0.7)])
        r = getattr(sp, name)(
            df[X].to_numpy(), df["d"].to_numpy(), df["y"].to_numpy(), target
        )
        return [r.value, r.se]

    return fit


def _metalearner(learner):
    def fit(df):
        r = sp.metalearner(df, y="y", treat="d", covariates=X, learner=learner)
        return [r.estimate, r.se]

    return fit


def _tmle(df):
    r = sp.tmle(df, y="y", treat="d", covariates=X, n_folds=2)
    return [r.estimate, r.se]


def _dml(**kw):
    def fit(df):
        r = sp.dml(df, y="y", treat="d", covariates=X, n_folds=2, **kw)
        return [r.estimate, r.se]

    return fit


def _super_learner(task):
    def fit(df):
        target = "y" if task == "regression" else "d"
        sl = sp.super_learner(
            df[X].to_numpy(), df[target].to_numpy(), task=task, n_folds=2
        )
        return sl.predict(df[X].to_numpy()[:20])

    return fit


# Every entry returns effects and standard errors, all in units of ``y``.
EFFECTS = {
    "focal_cate": lambda df: sp.focal_cate(
        df, y_columns=["y", "y2"], treat="d", covariates=X
    ).cate_grid.ravel()[:20],
    "bcf_factor_exposure": lambda df: sp.bcf_factor_exposure(
        df,
        y="y",
        exposures=["z1", "z2", "w"],
        covariates=X,
        n_factors=2,
        n_trees_mu=10,
        n_trees_tau=5,
        n_bootstrap=5,
        n_folds=2,
    ).per_factor_ate[["ate", "se"]],
    "cardinality_match": lambda df: [
        getattr(sp.cardinality_match(df, "d", "y", X, smd_tolerance=0.1), a)
        for a in ("ate", "se")
    ],
    "conformal_debiased_ml": lambda df: sp.conformal_debiased_ml(
        df, y="y", treat="d", covariates=X, seed=0
    ).intervals[:20],
    "conformal_density_ite": lambda df: sp.conformal_density_ite(
        df, y="y", treat="d", covariates=X, seed=0
    ).intervals[:20],
    "conformal_ite_interval": lambda df: sp.conformal_ite_interval(
        df, y="y", treat="d", covariates=X, alpha=0.4, random_state=0
    ).to_frame(),
    "conformal_continuous": lambda df: sp.conformal_continuous(
        df, y="y", treatment="dose", covariates=X, test_data=df.iloc[:20]
    ).predictions,
    "conformal_interference": lambda df: sp.conformal_interference(
        df, y="y", treatment="d", cluster="cl", covariates=X, test_clusters=[0, 1]
    ).predictions[["prediction", "lo", "hi"]],
    "dml plr lasso": _dml(ml_g="lasso", ml_m="lasso"),
    "dml plr ridge": _dml(ml_g="ridge", ml_m="ridge"),
    "dml plr rf": _dml(ml_g="rf", ml_m="rf"),
    "dml irm gbm": _dml(model="irm"),
    "dml irm logistic": _dml(model="irm", ml_g="ridge", ml_m="logistic"),
    "dml irm lasso": _dml(model="irm", ml_g="lasso", ml_m="lasso"),
    "dml irm ridge": _dml(model="irm", ml_g="ridge", ml_m="ridge"),
    "dml_model_averaging": lambda df: [
        getattr(
            sp.dml_model_averaging(df, y="y", treat="d", covariates=X, n_folds=2), a
        )
        for a in ("estimate", "se")
    ],
    "dml_did": lambda df: [
        getattr(sp.dml_did(df, y="y", treat="d", covariates=X, n_folds=2), a)
        for a in ("estimate", "se")
    ],
    "dml_panel": lambda df: [
        getattr(
            sp.dml_panel(
                df, y="y", treat="dosed", covariates=X, unit="unit", time="t", n_folds=2
            ),
            a,
        )
        for a in ("estimate", "se")
    ],
    "ivdml": lambda df: [
        getattr(
            ivdml(df, y="y", treat="dosed", instruments=["z1", "z2"], covariates=X),
            a,
        )
        for a in ("estimate", "se")
    ],
    "tmle": _tmle,
    "super_learner": _super_learner("regression"),
    "metalearner dr": _metalearner("dr"),
    "metalearner x": _metalearner("x"),
    "policy_tree": lambda df: [
        sp.policy_tree(df, y="y", treat="d", covariates=X, max_depth=1).value_policy
    ],
    "multi_treatment": lambda df: [
        getattr(
            sp.multi_treatment(df, y="y", treat="arm", covariates=X, n_bootstrap=5), a
        )
        for a in ("estimate", "se")
    ],
    "dose_response": lambda df: sp.dose_response(
        df, y="y", treat="dose", covariates=X, n_bootstrap=5, n_dose_points=5
    ).detail["response"],
    "vcnet": lambda df: np.column_stack(
        [
            getattr(sp.vcnet(df, "y", "dose", X, t_grid=[1.0, 2.0], n_bootstrap=20), a)
            for a in ("mu_hat", "se")
        ]
    ),
    "qte_hd_panel": lambda df: sp.qte_hd_panel(
        df,
        y="y",
        treat="dosed",
        unit="unit",
        time="t",
        covariates=X,
        quantiles=[0.3, 0.6],
        n_boot=5,
    )
    .to_frame()
    .drop(columns="quantile"),
    "residual_balance": lambda df: [
        getattr(sp.residual_balance(df, y="y", treat="d", covariates=X, cv=3), a)
        for a in ("estimate", "se")
    ],
    "ips": _ope("ips"),
    "snips": _ope("snips"),
    "direct_method": _ope("direct_method"),
    "doubly_robust": _ope("doubly_robust"),
    "proximal": lambda df: [
        getattr(
            sp.proximal(
                df,
                y="y",
                treat="d",
                proxy_z=["z1"],
                proxy_w=["w"],
                covariates=X,
            ),
            a,
        )
        for a in ("estimate", "se")
    ],
    "gnn_causal": lambda df: [
        getattr(
            sp.gnn_causal(
                df,
                y="y",
                treat="d",
                covariates=X,
                adjacency=(df["cl"].to_numpy()[:, None] == df["cl"].to_numpy()).astype(
                    float
                ),
            ),
            a,
        )
        for a in ("ate", "se")
    ],
}

SCORES = {
    "dl_propensity_score": lambda df: sp.dl_propensity_score(
        df, treatment="d", covariates=X, hidden_sizes=(8,), max_iter=50
    ),
    "super_learner": _super_learner("classification"),
}


def _run(fit, df):
    with warnings.catch_warnings():
        # overlap and stacking messages of a small sample, not under test
        warnings.simplefilter("ignore")
        return np.asarray(fit(df), dtype=float)


def _scaled(columns, c):
    out = DF.copy()
    for col in columns:
        out[col] = out[col] * c
    return out


@pytest.mark.parametrize("name", sorted(EFFECTS))
def test_units_of_outcome_and_covariates(name):
    fit = EFFECTS[name]
    base = _run(fit, DF)
    # a conformal interval may be infinite where overlap is thin
    assert not np.isnan(base).any() and np.isfinite(base).mean() > 0.5
    for c in FACTORS:
        # all covariates at once, then one only: a common factor alone would
        # let a rule that is relative to the largest column pass
        for cols in (X, ["x1"]):
            np.testing.assert_allclose(_run(fit, _scaled(cols, c)), base, rtol=RTOL)
        np.testing.assert_allclose(
            _run(fit, _scaled(["y", "y2"], c)), c * base, rtol=RTOL
        )


# Default outcome models with trees. With another factor than a power of two
# the outcome is rounded, and scikit-learn lets that rounding decide between
# two splits that fit the sample equally well but predict differently off it.
TREES_ON_Y = {
    "bcf_factor_exposure",
    "conformal_ite_interval",
    "conformal_interference",
    "dml plr rf",
    "dml irm gbm",
    "dml_did",
    "dml_panel",
    "tmle",
    "super_learner",
    "metalearner dr",
    "metalearner x",
    "policy_tree",
    "multi_treatment",
    "dose_response",
    "direct_method",
    "doubly_robust",
    "gnn_causal",
}


# Nuisances fitted by an iterative solver that stops at its own tolerance.
# Columns times 100 are rounded, the solver then stops at another point
# within that tolerance, and the result moves by it: the propensity logit
# (L-BFGS, tol 1e-10) of conformal_debiased_ml moved every interval by
# 4.4e-8 relative on Linux with scikit-learn 1.7.2. The power-of-two check
# (exact arithmetic) keeps RTOL.
SOLVER_STOP = {"conformal_debiased_ml": 1e-6}


# Several sets of controls attain the maximum size, and the integer program
# returns one of them. The last-digit rounding of a factor of 100 can lead the
# solver to another one: on Windows with SciPy 1.18.1 the effect went from
# 0.741 to 0.761, and on macOS a new row order does the same. The set is not
# a function of the data, so the test below checks what is.
TIED_OPTIMA = {"cardinality_match"}


@pytest.mark.parametrize("name", sorted(set(EFFECTS) - TIED_OPTIMA))
def test_decimal_unit_changes(name):
    """Metres to centimetres: a factor of 100 rounds, a power of two does not."""
    fit = EFFECTS[name]
    base = _run(fit, DF)
    rtol = SOLVER_STOP.get(name, RTOL)
    np.testing.assert_allclose(_run(fit, _scaled(X, 100.0)), base, rtol=rtol)
    if name not in TREES_ON_Y:
        np.testing.assert_allclose(
            _run(fit, _scaled(["y", "y2"], 100.0)), 100.0 * base, rtol=RTOL
        )


def test_decimal_unit_changes_cardinality_match():
    """Number of pairs, balance and the scale of the outcome survive x100."""

    def fit(df):
        return sp.cardinality_match(df, "d", "y", X, smd_tolerance=0.1)

    base = fit(DF)
    controls, treated = DF[DF["d"] == 0][X], DF[DF["d"] == 1][X]
    sd = DF[X].std(ddof=0)
    for df in (_scaled(X, 100.0), DF.sample(frac=1.0, random_state=1)):
        res = fit(df)
        assert res.n_matched_pairs == base.n_matched_pairs
        kept = DF.loc[df.index[np.asarray(res.control_matched)], X]
        assert kept.index.isin(controls.index).all()
        assert kept.index.is_unique
        gap = (kept.mean() - treated.mean()).abs() / sd
        assert (gap <= 0.1 * (1 + 1e-6)).all()

    # The outcome does not enter the program: same set, effect times 100.
    cents = fit(_scaled(["y"], 100.0))
    assert set(cents.control_matched) == set(base.control_matched)
    np.testing.assert_allclose(
        [cents.ate, cents.se], [100.0 * base.ate, 100.0 * base.se], rtol=RTOL
    )


@pytest.mark.parametrize("name", sorted(SCORES))
def test_scores_do_not_depend_on_the_units_of_the_covariates(name):
    base = _run(SCORES[name], DF)
    for c in FACTORS:
        np.testing.assert_allclose(
            _run(SCORES[name], _scaled(X, c)), base, rtol=RTOL, err_msg=str(c)
        )


def test_lasso_iv_selects_the_same_instruments():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(300, 8))
    u = rng.normal(size=300)
    df = pd.DataFrame(Z, columns=[f"z{i}" for i in range(8)])
    df["d"] = Z[:, 0] + 0.6 * Z[:, 1] + u + rng.normal(size=300)
    df["y"] = 0.7 * df["d"] + u + rng.normal(size=300)
    names = [f"z{i}" for i in range(8)]

    def fit(frame):
        return sp.lasso_iv(frame, y="y", x_endog=["d"], z=names).params["d"]

    base = fit(df)
    for c in FACTORS[:2]:
        np.testing.assert_allclose(
            fit(df.assign(z0=df["z0"] * c)), base, rtol=1e-8
        )  # 2SLS solves on the raw instruments
        np.testing.assert_allclose(fit(df.assign(d=df["d"] * c)), base / c, rtol=1e-8)


def _glm_scores(X_, d):
    import statsmodels.api as sm

    Z = (X_ - X_.mean(0)) / X_.std(0)
    design = sm.add_constant(Z)
    return sm.GLM(d, design, family=sm.families.Binomial()).fit(tol=1e-14).mu


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize(
    "module, name, call",
    [
        ("iv.mte", "_fit_propensity", "dX1"),
        ("iv.ivmte_lp", "_fit_logit", "dX1"),
        ("censoring.ipcw", "_fit_logit", "coef"),
        ("msm.msm", "_logit_proba", "Xd"),
        ("matching.optimal", "_logit_propensity", "Xd"),
    ],
)
def test_own_logits_reach_the_maximum_at_any_units(module, name, call, c):
    """The same maximum likelihood fit as a GLM on standardised columns."""
    from importlib import import_module

    f = getattr(import_module(f"statspai.{module}"), name)
    raw = DF[X].to_numpy()
    d = DF["d"].to_numpy(dtype=float)
    Z = raw * np.array([c, 1.0, 1.0])
    with_const = np.column_stack([np.ones(N), Z])
    p = f(Z, d) if call == "Xd" else f(d, with_const)
    if call == "coef":
        p = 1 / (1 + np.exp(-(with_const @ p)))
    # 1e-7: mte and ivmte keep a ridge of 1e-8 on columns of order one
    np.testing.assert_allclose(p, _glm_scores(raw, d), rtol=1e-7)


def test_logit_learner_is_maximum_likelihood():
    from statspai.core._unit_learners import logit_learner

    raw, d = DF[X].to_numpy(), DF["d"].to_numpy()
    p = logit_learner().fit(raw, d).predict_proba(raw)[:, 1]
    np.testing.assert_allclose(p, _glm_scores(raw, d), rtol=1e-6)


def test_tree_units_leaves_data_of_order_one_alone():
    from sklearn.ensemble import GradientBoostingRegressor

    from statspai.core._unit_learners import tree_units

    rng = np.random.default_rng(5)
    Z = rng.normal(size=(200, 3))
    y = Z[:, 0] ** 2 + rng.normal(scale=0.2, size=200)
    y = y / y.std()
    tree = GradientBoostingRegressor(n_estimators=30, random_state=0)
    raw = tree.fit(Z, y).predict(Z)
    ours = tree_units(tree).fit(Z, y).predict(Z)
    np.testing.assert_array_equal(ours, raw)


def test_a_tiny_covariate_is_not_ignored_by_the_trees():
    """scikit-learn reads values closer than 1e-7 as equal."""
    from statspai.dml._learners import resolve_learner

    rng = np.random.default_rng(5)
    x = rng.uniform(size=(300, 1)) * 1e-8
    y = np.where(x[:, 0] > 5e-9, 1.0, 0.0)
    fitted = resolve_learner("rf", kind="regressor", role="ml_g").fit(x, y)
    assert np.mean((fitted.predict(x) - y) ** 2) < 0.01


def test_coefficients_come_back_in_the_units_of_the_data():
    from sklearn.linear_model import LassoCV

    from statspai.core._unit_learners import standardized

    Z = DF[X].to_numpy() * np.array([1e4, 1.0, 1e-3])
    fit = standardized(LassoCV(cv=3)).fit(Z, DF["y"].to_numpy())
    np.testing.assert_allclose(
        Z @ fit.coef_ + fit.intercept_, fit.predict(Z), rtol=1e-10
    )


def test_user_learners_are_fitted_as_they_are():
    from sklearn.linear_model import LogisticRegression

    from statspai.dml._learners import resolve_learner

    own = LogisticRegression()
    assert resolve_learner(own, kind="classifier", role="ml_m") is own
    sl = sp.super_learner(
        DF[X].to_numpy(), DF["d"].to_numpy(), library=[own], task="classification"
    )
    assert type(sl._fitted_learners[0]) is LogisticRegression


def test_qte_hd_panel_penalty_of_the_treatment_equation():
    """A control that predicts the treatment stays when y is in large units."""
    for c in (1.0, 2.0**10):
        r = sp.qte_hd_panel(
            _scaled(["y"], c),
            y="y",
            treat="dosed",
            unit="unit",
            time="t",
            covariates=X,
            se="none",
        )
        assert "x2" in r.selected_controls


def test_units():
    assert binary_scale([0.0, np.inf, np.nan, 1.0, 0.75, 1.4]).tolist() == [1.0] * 6
    s = np.array([3.3e-9, 0.02, 7.0, 4.1e11])
    for c in FACTORS:
        np.testing.assert_array_equal(binary_scale(c * s), c * binary_scale(s))
    ratio = s / binary_scale(s)
    assert np.all((ratio >= 2**-0.5) & (ratio <= 2**0.5))
