"""``sp.lasso_linear``: first-order conditions, identities, edge cases."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(160, 12)) @ np.diag(np.linspace(0.5, 3, 12))
    d = pd.DataFrame(X, columns=[f"x{j}" for j in range(12)])
    d["w"] = rng.normal(size=160) + 0.4 * d.x0
    d["y"] = 2 + d.w + d.x0 - 0.3 * d.x5 + rng.normal(size=160)
    return d


X = [f"x{j}" for j in range(12)]


def kkt(d, fit):
    """|x_j'u| / n over lambda * loading, with x_j standardised."""
    u = d.y - fit.predict(d)
    Z = np.column_stack([np.ones(len(d)), d[fit.unpenalized]])
    S = (d[fit.x] - d[fit.x].mean()) / d[fit.x].std(ddof=0)
    P = S.to_numpy() - Z @ np.linalg.lstsq(Z, S.to_numpy(), rcond=None)[0]
    g = pd.Series(P.T @ u.to_numpy() / len(d), index=fit.x)
    return g / (fit.penalty * fit.loadings)


@pytest.mark.parametrize("kw", [{}, {"vce": "iid"}, {"selection": "bic"}])
def test_first_order_conditions(frame, kw):
    """The coefficients solve the stated problem: the scaled gradient is the
    sign of a selected coefficient and at most one in size otherwise."""
    fit = sp.lasso_linear(frame, "y", X, unpenalized=["w"], **kw)
    g = kkt(frame, fit)
    assert 0 < len(fit.selected) < 12
    np.testing.assert_allclose(
        g[fit.selected], np.sign(fit.params[fit.selected]), atol=1e-6
    )
    assert (g.abs() <= 1 + 1e-6).all()
    # the unpenalised block is at its least-squares first-order condition
    u = frame.y - fit.predict(frame)
    assert abs(float(u.mean())) < 1e-10 and abs(float(u @ frame.w)) < 1e-8


def test_plugin_loadings_come_from_their_own_residuals(frame):
    """At the fixed point the loadings are those of the post-selection
    residuals, with the degrees of freedom of that fit."""
    fit = sp.lasso_linear(frame, "y", X, unpenalized=["w"])
    n, s = len(frame), len(fit.selected) + 1
    e = (frame.y - fit.predict(frame, post=True)).to_numpy()
    S = ((frame[X] - frame[X].mean()) / frame[X].std(ddof=0)).to_numpy()
    psi = np.sqrt(np.mean(S**2 * e[:, None] ** 2, axis=0) * n / (n - s))
    np.testing.assert_allclose(fit.loadings, psi, rtol=1e-10)
    ols = sp.regress("y ~ w + " + " + ".join(fit.selected), data=frame)
    np.testing.assert_allclose(
        fit.params_post.sort_index(), ols.params.sort_index(), rtol=1e-9
    )


def test_single_penalty_is_glmnet_without_standardised_outcome(frame):
    """With no unpenalised regressor the fixed-penalty fit is the glmnet
    lasso at the same lambda."""
    fit = sp.lasso_linear(frame, "y", X, selection="none", lambda_=0.15)
    g = sp.glmnet(frame, "y", X, lambda_=[0.15], cv=False)
    assert fit.penalty == 0.15
    np.testing.assert_allclose(
        fit.params.reindex(X).fillna(0.0), g.params, atol=1e-8, rtol=0
    )


def test_units_and_rows_do_not_matter(frame):
    base = sp.lasso_linear(frame, "y", X)
    d = frame.copy()
    d["x0"] *= 100.0
    d.index = np.arange(len(d))[::-1] * 3 + 7
    d.loc[len(d) * 9 + 1] = np.nan  # an incomplete row is dropped
    fit = sp.lasso_linear(d, "y", X)
    assert fit.n_obs == 160 and fit.selected == base.selected
    assert fit.params["x0"] * 100 == pytest.approx(base.params["x0"], rel=1e-7)


def test_duplicates_and_constants_are_left_out(frame):
    d = frame.assign(dup=3 * frame.x0 + 1, c=5.0)
    with pytest.warns(UserWarning, match="left out"):
        fit = sp.lasso_linear(d, "y", [*X, "dup", "c"])
    assert fit.omitted == ["dup", "c"]
    np.testing.assert_allclose(fit.params, sp.lasso_linear(d, "y", X).params)


def test_select_reports_grid_points(frame):
    path = sp.lasso_linear(frame, "y", X, selection="none", n_lambda=30)
    first = path.select(id=1)
    assert first.selected == [] and first.penalty == path.path["lambda"].iloc[0]
    assert first.params["Intercept"] == pytest.approx(frame.y.mean())
    assert "lambda" in path.path and "Lambda" in first.summary()
    with pytest.raises(MethodIncompatibility, match="outside the fitted grid"):
        path.select(lambda_=1e6)
    with pytest.raises(MethodIncompatibility, match="not both"):
        path.select()


def test_errors(frame):
    with pytest.raises(MethodIncompatibility, match="selection must be"):
        sp.lasso_linear(frame, "y", X, selection="cv")
    with pytest.raises(MethodIncompatibility, match="vce must be"):
        sp.lasso_linear(frame, "y", X, vce="cluster")
    with pytest.raises(MethodIncompatibility, match="lambda_ is not used"):
        sp.lasso_linear(frame, "y", X, lambda_=0.1)
    with pytest.raises(DataInsufficient, match="does not vary"):
        sp.lasso_linear(frame.assign(y=1.0), "y", X)
    with pytest.raises(DataInsufficient, match="fewer than five"):
        sp.lasso_linear(frame.head(4), "y", X)
