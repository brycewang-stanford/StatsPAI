"""Stored numbers keep full precision; only printed tables are rounded."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 2))
    d = (rng.random(400) < 1 / (1 + np.exp(-0.6 * x[:, 0]))).astype(int)
    y = 1 + d + x @ [1.0, -0.5] + rng.normal(size=400)
    return pd.DataFrame({"y": y, "d": d, "x1": x[:, 0], "x2": x[:, 1]})


def _raw_smd(df, name):
    t, c = df.loc[df["d"] == 1, name], df.loc[df["d"] == 0, name]
    return (t.mean() - c.mean()) / np.sqrt((t.var() + c.var()) / 2)


def test_balance_tables(data):
    kw = dict(y="y", treat="d", covariates=["x1", "x2"])
    raw = [_raw_smd(data, v) for v in ("x1", "x2")]
    table = sp.match(data, **kw).model_info["balance"].set_index("variable")
    np.testing.assert_allclose(table.loc[["x1", "x2"], "smd"], raw, rtol=1e-11)
    mean = data.loc[data["d"] == 1, "x1"].mean()
    assert table.loc["x1", "mean_treated"] == pytest.approx(mean, rel=1e-12)
    after = sp.ebalance(data, **kw).model_info["balance"]
    np.testing.assert_allclose(after["smd_before"], raw, rtol=1e-11)


def test_diagnose_result(data, capsys):
    fit = sp.regress("y ~ d + x1 + x2", data=data)
    checks = sp.diagnose_result(fit)["checks"]
    r2 = [c["R-squared"] for c in checks if "R-squared" in c][0]
    resid = data["y"] - np.asarray(fit.fitted_values())
    truth = 1 - (resid**2).sum() / ((data["y"] - data["y"].mean()) ** 2).sum()
    assert r2 == pytest.approx(truth, rel=1e-10)
    assert f"R-squared: {round(r2, 4)}" in capsys.readouterr().out
