"""Fits do not depend on the origin or the unit of a regressor.

Each test measures a covariate from another origin (``x + c``) or in another
unit (``k x``). The slope then stays or is divided by ``k``, and so is its
standard error; everything else is an identity as well. The numbers compared
are the function's own on the same data, so the tolerance only has to cover
rounding at the shifted values.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")

FAR = 1.0e5


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(3)
    n = 400
    x1, x2, z, u = rng.normal(size=(4, n))
    d = 0.8 * z + 0.5 * u + rng.normal(size=n)
    y = 1 + 0.5 * d + 0.4 * x1 - 0.3 * x2 + u
    out = pd.DataFrame({"y": y, "d": d, "z": z, "x1": x1, "x2": x2})
    out["cat"] = np.digitize(y, [0.0, 1.5])
    out["count"] = rng.poisson(np.exp(0.3 + 0.3 * x1))
    out["sel"] = (z + u + rng.normal(size=n) > 0).astype(int)
    out["ysel"] = out["y"].where(out["sel"] == 1)
    return out


def _slopes(res, names):
    b, se = pd.Series(res.params), pd.Series(res.std_errors)
    return np.concatenate([b[names].to_numpy(float), se[names].to_numpy(float)])


SHIFTED = {
    "glarma": lambda d: _slopes(
        sp.glarma("count", ["x1", "x2"], data=d, ar=1), ["x1", "x2"]
    ),
    "slogit": lambda d: _slopes(sp.slogit("cat ~ x1 + x2", data=d), ["x1", "x2"]),
    "eoprobit": lambda d: _slopes(
        sp.eoprobit("cat ~ x1 + d", data=d, endogenous="d ~ z + x1"),
        ["cat:x1", "cat:d", "d:x1", "d:z"],
    ),
    "rolling": lambda d: sp.rolling("y ~ x1", d, 60, step=60)[
        ["x1", "se_x1"]
    ].to_numpy(),
    "conformal_regression": lambda d: sp.conformal_regression(
        "y ~ x1 + x2", d, newdata=d.iloc[:5], method="jackknife+"
    ).to_numpy(float),
}


@pytest.mark.parametrize("name", SHIFTED)
def test_the_origin_of_a_regressor_does_not_matter(df, name):
    far = df.assign(x1=df["x1"] + FAR, d=df["d"] + FAR)
    np.testing.assert_allclose(SHIFTED[name](far), SHIFTED[name](df), rtol=1e-7)


def test_two_step_heckman_does_not_depend_on_the_origin(df):
    def fit(frame):
        r = sp.heckman(frame, "ysel", ["x1"], "sel", ["x1", "z"], method="twostep")
        return r.detail.iloc[1:][["coefficient", "se"]].to_numpy(float)

    far = df.assign(x1=df["x1"] + 1e6)
    np.testing.assert_allclose(fit(far), fit(df), rtol=1e-7)


def test_poisson_does_not_report_separation_for_a_distant_regressor(df):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        far = sp.poisson("count ~ x1", df.assign(x1=df["x1"] + 1e4))
    assert not [w for w in caught if "separation" in str(w.message)]
    near = sp.poisson("count ~ x1", df)
    assert far.params["x1"] == pytest.approx(near.params["x1"], rel=1e-9)


def test_slogit_constant_is_the_one_of_the_given_regressors(df):
    """Same probabilities, so theta moves by phi * b * shift exactly."""
    near = sp.slogit("cat ~ x1 + x2", data=df)
    far = sp.slogit("cat ~ x1 + x2", data=df.assign(x1=df["x1"] + 50.0))
    np.testing.assert_allclose(far.predicted_probs, near.predicted_probs, atol=1e-9)
    b = near.params["x1"]
    assert far.params["/theta1"] - near.params["/theta1"] == pytest.approx(
        50.0 * b, rel=1e-8
    )


@pytest.mark.parametrize("k", [2.0**-23, 2.0**23])
def test_rlasso_selects_the_same_variables_in_any_unit(df, k):
    X, y = df[["x1", "x2", "z", "d"]].to_numpy(), df["y"].to_numpy()
    base = np.asarray(sp.rlasso(X, y).beta)
    assert np.count_nonzero(base) >= 2
    np.testing.assert_allclose(np.asarray(sp.rlasso(X, y * k).beta), base * k)
    np.testing.assert_allclose(
        np.asarray(sp.rlasso(X * k, y).beta), base / k, rtol=1e-7
    )


@pytest.mark.parametrize("k", [1e-7, 1e9])
def test_geographically_weighted_regression_in_other_units(k):
    rng = np.random.default_rng(0)
    coords, x = rng.uniform(0, 10, (80, 2)), rng.normal(size=80)
    y = 1 + 0.5 * x + 0.1 * coords[:, 0] * x + rng.normal(0, 0.3, 80)
    for fit in (sp.mgwr, lambda c, y, X: sp.gwr(c, y, X, 40)):
        a, b = fit(coords, y, x[:, None]), fit(coords, y, k * x[:, None])
        np.testing.assert_allclose(b.params * [1.0, k], a.params, rtol=1e-9)


def test_its_p_value_with_a_tiny_outcome(df):
    base = sp.its(df.iloc[:80], "y", intervention=40)
    tiny = sp.its(df.iloc[:80].assign(y=df["y"] * 1e-13), "y", intervention=40)
    assert tiny.pvalue_level == pytest.approx(base.pvalue_level, rel=1e-9)
    assert tiny.pvalue_slope == pytest.approx(base.pvalue_slope, rel=1e-9)


def test_internal_least_squares_learner_keeps_a_small_covariate(df):
    """scikit-learn >= 1.9 drops a column a million times smaller."""
    from statspai.core._unit_learners import ols_learner

    X, y = df[["x1", "x2"]].to_numpy(), df["y"].to_numpy()
    want = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
    got = ols_learner().fit(X * [1e7, 1.0], y).coef_ * [1e7, 1.0]
    np.testing.assert_allclose(got, want[1:], rtol=1e-9)


def test_dml_with_linear_learners_in_other_units(df):
    kw = dict(y="y", treat="d", covariates=["x1", "x2"], ml_g="ols", ml_m="ols")
    base = sp.dml(df, **kw)
    big = sp.dml(df.assign(x1=df["x1"] * 2.0**30), **kw)
    assert big.estimate == pytest.approx(base.estimate, rel=1e-9)
    assert big.se == pytest.approx(base.se, rel=1e-9)


def test_nearly_singular_information_is_announced():
    from statspai.regression._optim_helpers import inverse_information

    x = np.random.default_rng(0).normal(size=500)
    good = np.column_stack([np.ones(500), 1e3 * x])
    bad = np.column_stack([np.ones(500), x + 1e6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inverse_information(-good.T @ good)
    with pytest.warns(RuntimeWarning, match="few correct digits"):
        inverse_information(-bad.T @ bad)


@pytest.mark.parametrize("random", [[], ["const"]])
def test_blp_with_a_characteristic_far_from_zero(random):
    """The slopes were 7% off, without a warning, at a mean of 1e6."""
    rng = np.random.default_rng(1)
    m, j = 40, 4
    x, cost = rng.uniform(0, 2, (m, j)), rng.uniform(0.5, 2, (m, j))
    z2, xi = rng.uniform(0, 1, (m, j)), rng.normal(0, 0.2, (m, j))
    price = 0.8 * cost + 0.5 * z2 + 0.4 * xi + rng.uniform(0, 0.5, (m, j))
    ev = np.exp(x - 1.5 * price + xi)
    share = ev / (1 + ev.sum(axis=1, keepdims=True))
    data = pd.DataFrame(
        {
            "market_id": np.repeat(np.arange(m), j),
            "product_id": np.tile(np.arange(j), m),
            "share": share.ravel(),
            "price": price.ravel(),
            "x1": x.ravel(),
            "cost": cost.ravel(),
            "z2": z2.ravel(),
            "x1sq": x.ravel() ** 2,
        }
    )

    def fit(d):
        return sp.blp(
            d,
            shares="share",
            prices="price",
            x_linear=["x1"],
            x_random=random,
            instruments=["cost", "z2", "x1sq"],
            n_draws=30,
            seed=0,
        )

    a, b = fit(data), fit(data.assign(x1=data["x1"] + 1e6))
    slopes = ["x1", "price"]
    np.testing.assert_allclose(b.linear_params[slopes], a.linear_params[slopes], 1e-7)
    np.testing.assert_allclose(b.se_linear[slopes], a.se_linear[slopes], 1e-7)
    constant = b.linear_params["const"] + 1e6 * b.linear_params["x1"]
    assert constant == pytest.approx(a.linear_params["const"], rel=1e-6)
    assert b.hansen_j == pytest.approx(a.hansen_j, rel=1e-6)
