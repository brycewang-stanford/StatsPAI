"""``sp.dml_diagnostics``: does a linear regression beat the learner?

Gradient boosting with scikit-learn's default 100 trees covers 0.88 on the
Track B PLR design because the trees overfit the treatment equation
(``tests/coverage_monte_carlo/mechanisms/dml_plr_boosting.py``). The user
cannot see the bias, but can see that a straight line predicts better out of
fold. These tests pin the table to its definition and to learners for which
the answer is known.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

import statspai as sp

KW = dict(y="y", treat="d", covariates=["x1", "x2"], model="plr", random_state=3)


def _data(n=500, seed=300, noise=1.0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    d = 0.5 * x1 + 0.3 * np.sin(2 * x2) + rng.normal(size=n) * noise
    y = d + x1 + 0.5 * x2**2 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})


def test_table_equals_its_definition():
    df = _data()
    fit = sp.dml(df, ml_g="gbm", ml_m="gbm", n_folds=4, **KW)
    table = sp.dml_diagnostics(fit).nuisance_table.set_index("nuisance")
    X = df[["x1", "x2"]].to_numpy()
    for name, col in [("outcome", "y"), ("treatment", "d")]:
        target = df[col].to_numpy()
        boosted, line = np.empty(len(df)), np.empty(len(df))
        for train, test in KFold(4, shuffle=True, random_state=3).split(X):
            m = GradientBoostingRegressor(random_state=42).fit(X[train], target[train])
            boosted[test] = m.predict(X[test])
            m = LinearRegression().fit(X[train], target[train])
            line[test] = m.predict(X[test])
        a, b = (target - boosted) ** 2, (target - line) ** 2
        row = table.loc[name]
        assert row["r2"] == pytest.approx(1 - a.mean() / target.var(), rel=1e-6)
        assert row["r2_linear"] == pytest.approx(1 - b.mean() / target.var(), rel=1e-9)
        z = (a - b).mean() / ((a - b).std(ddof=1) / np.sqrt(len(df)))
        assert row["z_linear_better"] == pytest.approx(z, rel=1e-5)


def test_a_linear_learner_ties_with_the_linear_regression():
    fit = sp.dml(_data(), ml_g=LinearRegression(), ml_m=LinearRegression(), **KW)
    diag = sp.dml_diagnostics(fit)
    np.testing.assert_allclose(
        diag.nuisance_table["r2"], diag.nuisance_table["r2_linear"], rtol=1e-10
    )
    assert not diag.nuisance_table["linear_better"].any()
    assert diag.nuisance_warning is None


def test_overfitted_trees_are_named_and_a_tuned_learner_is_not():
    """Every draw below has a treatment equation that is mostly linear with
    R2 of about a quarter, so deep trees must lose to the line."""
    df = _data()
    deep = GradientBoostingRegressor(n_estimators=300, max_depth=6, random_state=0)
    diag = sp.dml_diagnostics(sp.dml(df, ml_g="gbm", ml_m=deep, **KW))
    table = diag.nuisance_table.set_index("nuisance")
    assert table.loc["treatment", "linear_better"]
    assert "ml_m=GradientBoostingRegressor" in diag.nuisance_warning
    assert "Nuisance fit" in diag.summary() and "number of trees" in diag.summary()

    stacked = sp.dml_diagnostics(sp.dml(df, **KW))
    assert not stacked.nuisance_table["linear_better"].any()
    assert stacked.nuisance_warning is None


def test_units_and_row_labels_do_not_matter():
    df = _data()
    base = sp.dml_diagnostics(sp.dml(df, ml_g="gbm", ml_m="gbm", **KW)).nuisance_table
    moved = df.assign(y=1e6 * df["y"], x1=1e-6 * df["x1"] + 5)
    moved.index = [f"r{i}" for i in range(len(df))]
    other = sp.dml_diagnostics(sp.dml(moved, ml_g="gbm", ml_m="gbm", **KW))
    np.testing.assert_allclose(
        other.nuisance_table["r2_linear"], base["r2_linear"], rtol=1e-8
    )


def test_missing_rows_and_collinear_covariates():
    df = _data()
    df["x3"] = 2 * df["x1"] - 1
    kw = {**KW, "covariates": ["x1", "x2", "x3"]}
    gap = pd.concat([df, df.head(20).assign(y=np.nan)], ignore_index=True)
    a = sp.dml_diagnostics(sp.dml(df, ml_g="ridge", ml_m="ridge", **kw))
    b = sp.dml_diagnostics(sp.dml(gap, ml_g="ridge", ml_m="ridge", **kw))
    c = sp.dml_diagnostics(sp.dml(df, ml_g="ridge", ml_m="ridge", **KW))
    pd.testing.assert_frame_equal(a.nuisance_table, b.nuisance_table)
    # a copy of a column adds nothing to a least-squares fit
    np.testing.assert_allclose(
        a.nuisance_table["r2_linear"], c.nuisance_table["r2_linear"], rtol=1e-9
    )


@pytest.mark.parametrize("case", ["weights", "cluster", "irm", "wide"])
def test_no_table_where_the_comparison_does_not_apply(case):
    df = _data(n=200)
    kw = {**KW, "ml_g": "ridge", "ml_m": "ridge"}
    if case == "weights":
        kw["sample_weight"] = np.linspace(0.5, 1.5, len(df))
    elif case == "cluster":
        df["c"] = np.arange(len(df)) % 20
        kw["cluster"] = "c"
    elif case == "irm":
        df["d"] = (df["d"] > 0).astype(int)
        kw.update(model="irm", ml_m="logistic")
    else:
        rng = np.random.default_rng(0)
        wide = pd.DataFrame(
            rng.normal(size=(len(df), 90)), columns=[f"w{i}" for i in range(90)]
        )
        df = pd.concat([df, wide], axis=1)
        kw["covariates"] = ["x1", "x2", *wide.columns]
    diag = sp.dml_diagnostics(sp.dml(df, **kw))
    assert diag.nuisance_table.empty and diag.nuisance_warning is None
    assert "Nuisance fit" not in diag.summary()


def test_the_former_default_says_what_it_covers():
    """``ml_g='gbm', ml_m='gbm'`` is one fixed configuration with a measured
    coverage; the note changes no number, and any other learner has none."""
    df = _data()
    fit = sp.dml(df, ml_g="gbm", ml_m="gbm", **KW)
    note = fit.model_info["learner_note"]
    # The note's three figures are those of the stored simulation.
    path = Path(__file__).parent / "coverage_monte_carlo" / "mechanisms"
    path /= "results_dml_plr_boosting.json"
    row = json.loads(path.read_text(encoding="utf-8"))["reference"]["statspai"]
    assert f"{row['coverage']:.2f}" == "0.88" and "covered 0.88" in note
    assert round(-row["bias_over_sd"], 1) == 0.5 and "half its standard dev" in note
    short = round(100 * (1 - row["se_sd_ratio"]))
    assert f"standard error was {short}% too small" in note
    assert "Learner Note" in fit.summary()
    same = GradientBoostingRegressor(random_state=42)
    plain = sp.dml(df, ml_g=same, ml_m=same, **KW)
    assert "learner_note" not in plain.model_info
    assert (fit.estimate, fit.se) == (plain.estimate, plain.se)
