"""sp.keane_runkle against SSC ``xtkr`` (Stata 18).

``_fixtures/_generate_xtkr_stata.do`` runs the command as a black box on
``panel_ec_data.csv``. Coefficients agree to 1e-9. The standard errors are
``(X*' P_Z X*)^{-1}`` here; ``xtkr`` multiplies that matrix by one scalar
near one, so its standard errors are checked up to that common factor.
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
    ratio = ref["se"] / fit.std_errors
    assert np.ptp(ratio) < 1e-9
    assert 0.99 < ratio.iloc[0] < 1.01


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
