"""Tests for HAL-TMLE (Qian-van der Laan 2025)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

warnings.filterwarnings("ignore")


def _tmle_data(n=300, p=4, tau=1.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    ps = 1 / (1 + np.exp(-(X[:, 0] + 0.5 * X[:, 1])))
    A = (rng.uniform(size=n) < ps).astype(int)
    Y = 2.0 + tau * A + 0.5 * X[:, 0] + X[:, 1] ** 2 + rng.normal(0, 1.0, n)
    return pd.DataFrame({"y": Y, "a": A, **{f"x{j}": X[:, j] for j in range(p)}})


def test_hal_tmle_ate_recovery():
    df = _tmle_data(n=400, seed=0)
    r = sp.hal_tmle(
        df,
        y="y",
        treat="a",
        covariates=[f"x{j}" for j in range(4)],
        variant="delta",
        max_anchors_per_col=15,
        n_folds=3,
    )
    assert abs(r.estimate - 1.5) < 0.5
    assert r.se > 0
    assert r.ci[0] < r.estimate < r.ci[1]


def test_hal_tmle_delta_variant_produces_result():
    df = _tmle_data(n=200, seed=1)
    cov = [f"x{j}" for j in range(4)]
    r = sp.hal_tmle(
        df,
        y="y",
        treat="a",
        covariates=cov,
        variant="delta",
        max_anchors_per_col=10,
        n_folds=3,
    )
    assert r.model_info.get("variant") == "delta"
    assert np.isfinite(r.estimate)


def test_hal_tmle_projection_variant_raises_notimplemented():
    # The projection variant shipped a no-op shrinkage in v1.11.x and
    # earlier (the formula post-multiplied ``model_info["eps"]`` after
    # ``result.estimate`` was already computed → variant flag did
    # nothing to the point estimate). v1.11.5 surfaces this honestly
    # by raising NotImplementedError until the proper Riesz-projection
    # step (Li-Qiu-Wang-vdL 2025 §3.2) is ported.
    df = _tmle_data(n=200, seed=1)
    cov = [f"x{j}" for j in range(4)]
    with pytest.raises(NotImplementedError, match="projection"):
        sp.hal_tmle(
            df,
            y="y",
            treat="a",
            covariates=cov,
            variant="projection",
            max_anchors_per_col=10,
            n_folds=3,
        )


def test_hal_tmle_rejects_invalid_variant():
    df = _tmle_data(n=100, seed=2)
    with pytest.raises(ValueError):
        sp.hal_tmle(
            df,
            y="y",
            treat="a",
            covariates=[f"x{j}" for j in range(4)],
            variant="bogus",
        )


def test_hal_tmle_registry():
    fns = sp.list_functions()
    assert "hal_tmle" in fns
    assert "HALRegressor" in fns or "HALClassifier" in fns


def test_hal_regressor_standalone():
    rng = np.random.default_rng(7)
    n = 200
    X = rng.normal(size=(n, 2))
    y = X[:, 0] ** 2 + rng.normal(0, 0.3, n)
    reg = sp.HALRegressor(max_anchors_per_col=10)
    reg.fit(X, y)
    y_pred = reg.predict(X)
    assert y_pred.shape == y.shape
    # Should outperform a constant predictor
    mse_hal = np.mean((y - y_pred) ** 2)
    mse_const = np.mean((y - y.mean()) ** 2)
    assert mse_hal < mse_const


def test_hal_regressor_contract_errors_and_single_row_predict():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(40, 2))
    y = X[:, 0] + rng.normal(scale=0.1, size=40)

    with pytest.raises(MethodIncompatibility, match="fitted"):
        sp.HALRegressor(max_anchors_per_col=5, cv=2).predict(X[:2])

    with pytest.raises(MethodIncompatibility, match="max_anchors_per_col"):
        sp.HALRegressor(max_anchors_per_col=0, cv=2).fit(X, y)

    with pytest.raises(MethodIncompatibility, match="lambda_"):
        sp.HALRegressor(lambda_=np.nan, max_anchors_per_col=5, cv=2).fit(X, y)

    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(MethodIncompatibility, match="NaN or infinite"):
        sp.HALRegressor(max_anchors_per_col=5, cv=2).fit(bad, y)

    with pytest.raises(MethodIncompatibility, match="same row count"):
        sp.HALRegressor(max_anchors_per_col=5, cv=2).fit(X, y[:-1])

    reg = sp.HALRegressor(max_anchors_per_col=5, cv=2).fit(X, y)
    pred = reg.predict(np.array([0.0, 0.0]))
    assert pred.shape == (1,)

    with pytest.raises(MethodIncompatibility) as wrong_shape:
        reg.predict(np.ones((2, 3)))
    assert wrong_shape.value.diagnostics["expected_features"] == 2


def test_hal_classifier_contract_errors_and_predict_proba():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(float)

    with pytest.raises(MethodIncompatibility, match="fitted"):
        sp.HALClassifier(max_anchors_per_col=5).predict_proba(X[:2])

    with pytest.raises(MethodIncompatibility, match="C"):
        sp.HALClassifier(C=0.0, max_anchors_per_col=5).fit(X, y)

    with pytest.raises(DataInsufficient, match="both outcome classes"):
        sp.HALClassifier(max_anchors_per_col=5).fit(X, np.zeros(len(y)))

    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.HALClassifier(max_anchors_per_col=5).fit(X, y + 1.0)

    clf = sp.HALClassifier(max_anchors_per_col=5).fit(X, y)
    proba = clf.predict_proba(np.array([0.0, 0.0]))
    assert proba.shape == (1, 2)

    with pytest.raises(MethodIncompatibility) as wrong_shape:
        clf.predict(np.ones((2, 3)))
    assert wrong_shape.value.diagnostics["expected_features"] == 2


def _all_steps(X, d, C=1.0):
    model = sp.HALClassifier(C=C, max_anchors_per_col=len(X)).fit(X, d)
    return model.predict_proba(X)[:, 1]


def test_hal_propensity_does_not_depend_on_how_a_step_is_written():
    """``x <= a`` and ``x > a`` span the same functions. A penalised constant
    told them apart: turning the covariates over moved the propensities."""
    df = _tmle_data(n=150, seed=3)
    X, d = df[["x0", "x1", "x2"]].to_numpy(), df["a"].to_numpy()
    p = _all_steps(X, d)
    np.testing.assert_allclose(_all_steps(-X, d), p, rtol=1e-9)
    np.testing.assert_allclose(1 - _all_steps(X, 1 - d), p, rtol=1e-9)
    # the score of the free constant
    assert p.mean() == pytest.approx(d.mean(), rel=1e-12)


@pytest.mark.parametrize("C", [0.1, 1.0, 20.0])
def test_hal_propensity_solves_its_problem_with_dependent_columns(C):
    """Ties, a repeated covariate and a constant one leave the coefficients
    not unique; the propensities are, and meet the optimality conditions."""
    rng = np.random.default_rng(4)
    x = np.round(rng.normal(size=(300, 2)))
    X = np.column_stack([x, x[:, 0], np.ones(300), x.sum(axis=1)])
    d = (rng.uniform(size=300) < 1 / (1 + np.exp(1 - x[:, 0]))).astype(int)
    p = _all_steps(X, d, C)
    steps = np.column_stack([X[:, [j]] <= np.unique(X[:, j]) for j in range(5)])
    score = np.abs(steps.T @ (d - p)) * C
    assert score.max() == pytest.approx(1.0, rel=1e-8)  # and none above it
    order = rng.permutation(300)
    np.testing.assert_allclose(_all_steps(X[order], d[order], C), p[order], rtol=1e-8)
    np.testing.assert_allclose(_all_steps(x, d, C).mean(), d.mean(), rtol=1e-12)


def test_searched_penalty_with_text_covariates_and_missing_rows():
    """The search runs once, on the rows and columns that sp.tmle uses."""
    df = _tmle_data(n=160, seed=5)
    df["g"] = np.where(df["x0"] > 0.5, "high", "low")
    df.loc[df.index[:6], "x1"] = np.nan
    df["dummy"] = (df["g"] == "low").astype(float)
    kw = dict(C_propensity=None, max_anchors_per_col=8, lambda_outcome=0.02)
    a = sp.hal_tmle(df, "y", "a", ["g", "x1"], **kw)
    b = sp.hal_tmle(df, "y", "a", ["dummy", "x1"], **kw)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-9)
    used = df.dropna()
    model = sp.HALClassifier(C=None, max_anchors_per_col=8, random_state=42)
    model.fit(used[["dummy", "x1"]].to_numpy(), used["a"])
    assert b.model_info["C_propensity"] == pytest.approx(model.C_, rel=1e-12)
    fixed = sp.hal_tmle(
        df, "y", "a", ["dummy", "x1"], **{**kw, "C_propensity": model.C_}
    )
    assert fixed.estimate == b.estimate
    assert "propensity_cv" not in fixed.model_info


def test_fold_labels_survive_a_clone():
    from sklearn.base import clone

    rng = np.random.default_rng(6)
    X, fold = rng.normal(size=(60, 2)), np.arange(60) % 3
    d = (X[:, 0] + rng.normal(size=60) > 0).astype(int)
    model = sp.HALClassifier(C=None, max_anchors_per_col=6, cv=fold)
    again = clone(model).fit(X, d)
    np.testing.assert_array_equal(
        again.predict_proba(X), model.fit(X, d).predict_proba(X)
    )
    # no covariate varies: nothing to search, the treated share for everyone
    flat = clone(model).fit(np.ones((60, 1)), d)
    np.testing.assert_allclose(flat.predict_proba(X[:, :1])[:, 1], d.mean())


@pytest.mark.parametrize("seed, held_out", [(1000, 0), (1001, None), (1002, 3)])
def test_the_search_ends_when_columns_depend_on_each_other(monkeypatch, seed, held_out):
    """Steps on part of the rows are nearly or exactly dependent. Two of them
    could take turns in the model, or a gradient could stay at its rounding
    error, until the round limit: 135 seconds for 300 rows."""
    from scipy.special import expit

    from statspai.tmle import _l1_fits
    from statspai.tmle.hal_tmle import _hal_basis

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(300, 3))
    d = rng.random(300) < expit(-1.5 + 0.8 * x[:, 0] + 0.5 * (x[:, 1] > 0))
    d = d.astype(float)
    fold = sp.HALClassifier(C=None, random_state=42)._folds(d)
    rows = np.ones(300, bool) if held_out is None else fold != held_out
    B, d = _hal_basis(x)[0][rows], d[rows]
    steps, descent = [0], _l1_fits._descent
    monkeypatch.setattr(
        _l1_fits,
        "_descent",
        lambda *a: (steps.__setitem__(0, steps[0] + 1), descent(*a))[1],
    )
    path = _l1_fits.L1LogitPath(B, d)
    top = path.strongest()
    for lam in np.geomspace(top, 1e-4 * top, 100):
        theta = path.solve(lam)
        score = np.abs(B.T @ (d - expit(B @ theta[:-1] + theta[-1]))) / len(d)
        assert score.max() <= lam * (1 + 1e-6)
    assert steps[0] < 100 * 20


@pytest.mark.parametrize("C", [1e6, 1e8, 1e9, 1e12])
@pytest.mark.parametrize("seed, flipped", [(1, 0), (77, 3)])
def test_classes_that_separate_under_almost_no_penalty(monkeypatch, C, seed, flipped):
    """The penalty is then smaller than the rounding error of the score, which
    the search took for a violation: up to 70 seconds and a warning."""
    from statspai.exceptions import ConvergenceWarning
    from statspai.tmle import _l1_fits
    from statspai.tmle.hal_tmle import _hal_basis

    x = np.random.default_rng(seed).normal(size=(400, 3))
    d = (x[:, 0] > 0).astype(int)
    d[:flipped] = 1 - d[:flipped]
    steps, descent = [0], _l1_fits._descent
    monkeypatch.setattr(
        _l1_fits,
        "_descent",
        lambda *a: (steps.__setitem__(0, steps[0] + 1), descent(*a))[1],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        p = sp.HALClassifier(C=C).fit(x, d).predict_proba(x)[:, 1]
    assert steps[0] < 2000
    # the optimality conditions, to 1e-12 a row
    assert np.max(np.abs(_hal_basis(x)[0].T @ (d - p))) <= 1 / C + 4e-10
    assert abs(np.sum(d - p)) <= 4e-10
    np.testing.assert_allclose(p, d, rtol=0, atol=100 / C)


def test_the_default_penalty_is_searched_and_stable_under_rounding():
    """The search could land on a neighbouring penalty after a change in the
    last bit of the data; on these samples it does not."""
    rng = np.random.default_rng(3)
    n = 250
    x = rng.normal(size=(n, 2))
    a = (rng.random(n) < 1 / (1 + np.exp(-0.7 * x[:, 0]))).astype(int)
    y = 0.8 * a + x[:, 0] + rng.normal(size=n)
    kw = dict(y="y", treat="a", covariates=["x1", "x2"], max_anchors_per_col=20)
    fits = []
    for scale in (0.0, 3e-16):
        z = x * (1 + scale * rng.normal(size=x.shape))
        df = pd.DataFrame({"y": y, "a": a, "x1": z[:, 0], "x2": z[:, 1]})
        fits.append(sp.hal_tmle(df, **kw))
    explicit = sp.hal_tmle(df, C_propensity=None, **kw)
    first, jittered = fits
    assert first.model_info["propensity_cv"]
    assert first.model_info["C_propensity"] != 1.0
    assert jittered.estimate == explicit.estimate
    for got, want in (
        (jittered.model_info["C_propensity"], first.model_info["C_propensity"]),
        (jittered.estimate, first.estimate),
        (jittered.se, first.se),
    ):
        assert got == pytest.approx(want, rel=1e-9)


def test_hal_tmle_bootstrap_is_the_spread_of_refits():
    """The reported numbers are those of refits on the same resamples, with
    the propensity penalty of the original fit."""
    df = _tmle_data(n=150, p=2, seed=3)
    cov = ["x0", "x1"]
    kw = dict(y="y", treat="a", covariates=cov, max_anchors_per_col=6, n_folds=3)
    plain = sp.hal_tmle(df, **kw)
    r = sp.hal_tmle(df, se_method="bootstrap", n_boot=20, **kw)
    rng = np.random.default_rng(42)  # random_state
    C = plain.model_info["C_propensity"]
    draws = []
    for _ in range(20):
        rows = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        draws.append(sp.hal_tmle(rows, C_propensity=C, **kw).estimate)
    assert r.estimate == plain.estimate
    assert r.model_info["se_influence"] == plain.se
    np.testing.assert_allclose(r.model_info["bootstrap_estimates"], draws, rtol=1e-10)
    assert r.se == pytest.approx(np.std(draws, ddof=1), rel=1e-10)
    np.testing.assert_allclose(r.ci, np.quantile(draws, [0.025, 0.975]), rtol=1e-10)
    assert r.model_info["se_method"] == "bootstrap"


def test_hal_tmle_bootstrap_refuses_an_unknown_method_and_too_few_draws():
    df = _tmle_data(n=120, p=2, seed=3)
    kw = dict(y="y", treat="a", covariates=["x0", "x1"], max_anchors_per_col=5)
    with pytest.raises(MethodIncompatibility, match="se_method"):
        sp.hal_tmle(df, se_method="jackknife", **kw)
    with pytest.raises(MethodIncompatibility, match="n_boot"):
        sp.hal_tmle(df, se_method="bootstrap", n_boot=5, **kw)
