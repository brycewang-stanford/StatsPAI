"""Outputs that line up with the data or with each other.

``predict(as_series=True)``, the callable ``sp.rlasso`` residuals,
``tidy=True`` in the table functions and ``CointegrationResult.tidy``.
"""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore:.*dropped for missing values")


@pytest.fixture()
def frame():
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {"x": rng.normal(size=60), "g": rng.integers(0, 2, 60)},
        index=[f"r{i}" for i in range(60)],
    )
    df["y"] = 1 + 0.5 * df["x"] + rng.normal(size=60)
    df.loc[["r3", "r40"], "x"] = np.nan
    return df


def test_residuals_and_predictions_can_be_assigned_after_listwise_deletion(frame):
    fit = sp.regress("y ~ x", frame)
    frame["u"] = fit.residuals(as_series=True)
    frame["yhat"] = fit.predict(as_series=True)
    frame["link"] = fit.predict(what="link", as_series=True)
    used = frame["x"].notna()
    by_hand = fit.params["Intercept"] + fit.params["x"] * frame["x"]
    np.testing.assert_allclose(frame["yhat"][used], by_hand[used], rtol=1e-12)
    np.testing.assert_allclose(frame["link"][used], by_hand[used], rtol=1e-12)
    np.testing.assert_allclose(
        (frame["yhat"] + frame["u"])[used], frame["y"][used], rtol=1e-12
    )
    assert frame.loc[~used, ["u", "yhat", "link"]].isna().all(axis=None)


def test_predict_as_series_on_new_data(frame):
    fit = sp.poisson("g ~ x", frame)
    new = pd.DataFrame({"x": [0.0, 2.0]}, index=["a", "b"])
    out = fit.predict(new, as_series=True)
    assert list(out.index) == ["a", "b"]
    np.testing.assert_array_equal(out, fit.predict(new))
    # the interval table carries the labels already
    table = fit.predict(new, what="confidence", as_series=True)
    assert list(table.index) == ["a", "b"]


def test_predict_as_series_needs_a_recorded_sample():
    X = np.column_stack([np.ones(20), np.arange(20.0)])
    y = X @ [1.0, 2.0] + np.tile([0.1, -0.1], 10)
    fit = sp.regression.ols.OLSRegression(y=y, X=X, var_names=["c", "t"]).fit()
    assert fit.predict().shape == (20,)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="which data rows"):
        fit.predict(as_series=True)


def test_rlasso_residuals_read_as_array_and_as_method():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(80, 5)), index=range(10, 90))
    y = X[0] + pd.Series(rng.normal(size=80), index=X.index)
    fit = sp.rlasso(X, y)
    e = fit.residuals
    np.testing.assert_array_equal(e(), np.asarray(e))
    np.testing.assert_allclose(e, y - fit.predict(X), atol=1e-12)
    assert type(e + 1) is np.ndarray and isinstance(e.std(), float)
    series = fit.residuals(as_series=True)
    assert series.index.equals(y.index)
    for twin in (copy.deepcopy(fit), pickle.loads(pickle.dumps(fit))):
        pd.testing.assert_series_equal(twin.residuals(as_series=True), series)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="which data rows"):
        e[5:](as_series=True)
    plain = sp.rlasso(X.to_numpy(), y.to_numpy())
    assert plain.residuals(as_series=True).index.equals(pd.RangeIndex(80))


MAP = {
    "variable": "term",
    "dy/dx": "estimate",
    "ey/ex": "estimate",
    "margin": "estimate",
    "contrast": "estimate",
    "se": "std_error",
    "z": "statistic",
    "pvalue": "p_value",
    "ci_lower": "conf_low",
    "ci_upper": "conf_high",
}


@pytest.mark.parametrize(
    "call",
    [
        lambda r, d, **k: sp.margins(r, d, **k),
        lambda r, d, **k: sp.margins(r, d, slope="eyex", variables=["x"], **k),
        lambda r, d, **k: sp.margins(r, d, at={"g": [0, 1]}, variables=["x"], **k),
        lambda r, d, **k: sp.margins_at(r, d, at={"x": [0, 1]}, **k),
        lambda r, d, **k: sp.margins_at(r, d, at={"x": [0, 1]}, contrast="first", **k),
    ],
)
def test_tidy_margins_rename_and_keep_the_numbers(frame, call):
    fit = sp.regress("y ~ x + g", frame)
    plain, tidy = call(fit, frame), call(fit, frame, tidy=True)
    assert list(tidy.columns) == [MAP.get(c, c) for c in plain.columns]
    assert {"estimate", "std_error", "conf_low", "conf_high"} <= set(tidy.columns)
    np.testing.assert_array_equal(tidy.to_numpy(), plain.to_numpy())
    assert tidy.attrs.keys() == plain.attrs.keys()


def test_tidy_margins_of_a_regressor_named_like_a_column(frame):
    df = frame.rename(columns={"x": "estimate"})
    fit = sp.regress("y ~ estimate + g", df)
    out = sp.margins_at(fit, df, at={"estimate": [0.0, 1.0]}, tidy=True)
    assert list(out.columns[:2]) == ["at_estimate", "estimate"]
    assert out["at_estimate"].tolist() == [0.0, 1.0]


def test_tidy_corrgram():
    x = pd.Series(np.random.default_rng(0).normal(size=80)).rolling(3).sum().dropna()
    plain = sp.corrgram(x, lags=4, se=True, boxpierce=True)
    tidy = sp.corrgram(x, lags=4, se=True, boxpierce=True, tidy=True)
    assert list(tidy.columns) == [
        "lag",
        "ac",
        "pac",
        "statistic",
        "p_value",
        "statistic_bp",
        "p_value_bp",
        "std_error_ac",
        "std_error_pac",
    ]
    assert tidy["lag"].tolist() == [1, 2, 3, 4]
    np.testing.assert_array_equal(tidy.iloc[:, 1:].to_numpy(), plain.to_numpy())
    assert tidy.attrs == plain.attrs


def test_cointegration_tests_as_tables():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200).cumsum()
    df = pd.DataFrame({"x": x, "y": x + rng.normal(size=200)})
    eg = sp.engle_granger(df, ["y", "x"])
    row = eg.tidy().iloc[0]
    assert (row["statistic"], row["p_value"]) == (eg.statistic, eg.pvalue)
    assert row["critical_value"] == eg.critical_values[1]
    assert bool(row["reject"]) == bool(eg.rank)
    for test, first in (("trace", "rank <= 0"), ("maxeig", "rank = 0")):
        joh = sp.johansen(df, ["x", "y"], test=test)
        table = joh.tidy()
        assert table["term"].iloc[0] == first
        np.testing.assert_array_equal(table["statistic"], joh.statistic)
        # the rank is the number of leading rejections
        assert int(table["reject"].cumprod().sum()) == joh.rank
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="interval"):
        eg.tidy(conf_level=0.9)
