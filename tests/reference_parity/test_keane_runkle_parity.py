"""sp.keane_runkle against SSC ``xtkr`` (Stata 18).

``_fixtures/_generate_xtkr_stata.do`` runs the command as a black box on
``panel_ec_data.csv``. Coefficients agree to 1e-9. The standard errors are
``(X*' P_Z X*)^{-1}`` here, the filtered errors having unit variance by
construction. ``xtkr`` multiplies that matrix by one scalar near one, the mean
square of the filtered second-step residuals over their sample variance about
the mean: ``(e'e / n) / (sum (e - mean(e))^2 / (n - 1))``. With it every
standard error agrees to 1e-9.
"""

import pathlib
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATIC = dict(y="y1", x=["x1", "x2"], endog="y2", instruments=["x3", "x4", "w"])
SPECS = {
    "static": STATIC,
    "nocons": dict(STATIC, constant=False),
    "tdum": dict(STATIC, time_demean=True),
    "levels": dict(
        y="y", x=["x1", "x2"], endog="L.y", instruments=["L.D.y", "L(0/1).D.x1"]
    ),
    "differences": dict(
        y="D.y", x="D.x1", endog="L.D.y", instruments=["L2.y", "L(1/2).x1"]
    ),
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "panel_ec_data.csv")


@pytest.fixture(scope="module")
def stata():
    out = defaultdict(dict)
    text = (FIX / "xtkr_stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        spec, name, b, se = line.split()
        out[spec]["Intercept" if name == "constant" else name] = (float(b), float(se))
    return out


@pytest.mark.parametrize("name", list(SPECS))
def test_against_xtkr(data, stata, name):
    fit = sp.keane_runkle(data, id="id", time="t", **SPECS[name])
    ref = pd.DataFrame(stata[name], index=["b", "se"]).T
    assert set(fit.params.index) == set(ref.index)
    ref = ref.loc[fit.params.index]
    if name == "tdum":
        # demeaned data: the constant is zero up to rounding
        assert abs(fit.params["Intercept"]) < 1e-12
    np.testing.assert_allclose(fit.params, ref["b"], rtol=1e-9, atol=1e-12)
    e = _filtered_residuals(data, fit, **SPECS[name])
    scalar = np.mean(e**2) / np.var(e, ddof=1)
    np.testing.assert_allclose(fit.std_errors * np.sqrt(scalar), ref["se"], rtol=1e-9)


def _filtered_residuals(data, fit, y, x, endog, time_demean=False, **_):
    """Second-step residuals of the forward-filtered equation."""
    d = data.sort_values(["id", "t"])
    lag = d.groupby("id")
    cols = {v: d[v] for v in ("y", "y1", "x1", "x2", "y2")}
    cols["L.y"] = lag["y"].shift()
    cols["D.y"] = d["y"] - cols["L.y"]
    cols["LD.y"] = cols["L.y"] - lag["y"].shift(2)
    cols["D.x1"] = d["x1"] - lag["x1"].shift()
    omega = fit.model_info["omega"]
    v = pd.DataFrame(cols)[d["t"].isin(omega.index).to_numpy()]
    if time_demean:
        v = v - v.groupby(d["t"]).transform("mean")
    e = v[y] - sum(
        b * (1.0 if name == "Intercept" else v[name]) for name, b in fit.params.items()
    )
    P = np.linalg.cholesky(np.linalg.inv(omega.to_numpy())).T
    return (e.to_numpy().reshape(-1, len(omega)) @ P.T).ravel()


def test_filter_and_second_step_by_hand(data):
    """The three steps written out with plain linear algebra."""
    fit = sp.keane_runkle(data, id="id", time="t", **STATIC)
    d = data.sort_values(["id", "t"])
    n, m = d["id"].nunique(), d["t"].nunique()
    W = np.column_stack([d[["x1", "x2", "y2"]], np.ones(len(d))])
    Z = np.column_stack([d[["x1", "x2", "x3", "x4", "w"]], np.ones(len(d))])
    y = d["y1"].to_numpy()

    def tsls(y, W):
        hat = Z @ np.linalg.lstsq(Z, W, rcond=None)[0]
        return np.linalg.solve(hat.T @ W, hat.T @ y), np.linalg.inv(hat.T @ hat)

    b1, _ = tsls(y, W)
    e = (y - W @ b1).reshape(n, m)
    S = e.T @ e / n
    P = np.linalg.cholesky(np.linalg.inv(S)).T
    np.testing.assert_allclose(P, np.triu(P))
    np.testing.assert_allclose(P @ S @ P.T, np.eye(m), atol=1e-10)
    big = np.kron(np.eye(n), P)
    b, V = tsls(big @ y, big @ W)
    np.testing.assert_allclose(fit.params, b, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors, np.sqrt(np.diag(V)), rtol=1e-9)
    np.testing.assert_allclose(fit.model_info["omega"], S, rtol=1e-10)
