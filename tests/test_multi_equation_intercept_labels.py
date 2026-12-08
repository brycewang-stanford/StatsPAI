"""The constant of heckman / heckprobit / betareg / the frontier family is
``Intercept`` (``select:Intercept`` for the selection equation, ``c1:Intercept``
for the classes of sp.lcsf) since 1.49. The labels before (``const``,
``select:const``, ``_cons``, ``c1:_cons``) still return the same number with a
DeprecationWarning naming 1.49; Stata's spellings in hypotheses do not warn.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def selection_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 800
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["s"] = (d.z + d.x + rng.normal(size=n) > 0).astype(int)
    d["yc"] = np.where(d.s == 1, 1 + d.x + rng.normal(size=n), np.nan)
    d["yb"] = np.where(d.s == 1, (d.x + rng.normal(size=n) > 0).astype(float), np.nan)
    return d


@pytest.fixture(scope="module")
def frontier_data() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({"lk": rng.normal(size=n), "ll": rng.normal(size=n)})
    d["ly"] = (
        1 + 0.4 * d.lk + 0.5 * d.ll + rng.normal(0, 0.2, n) - rng.exponential(0.3, n)
    )
    return d


def _retired(series: pd.Series, old: str, new: str) -> None:
    with pytest.warns(DeprecationWarning, match=f"'{new}' since StatsPAI 1.49"):
        value = series[old]
    assert value == series[new]


@pytest.mark.parametrize("method", ["twostep", "ml"])
def test_heckman_constants(selection_data, method):
    kw = {} if method == "twostep" else {"method": "ml"}
    r = sp.heckman(selection_data, y="yc", x=["x"], select="s", z=["x", "z"], **kw)
    assert list(r.params.index[:2]) == ["Intercept", "x"]
    _retired(r.params, "const", "Intercept")
    _retired(r.std_errors, "const", "Intercept")
    if method == "ml":
        assert "select:Intercept" in r.params.index
        _retired(r.params, "select:const", "select:Intercept")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            stata = sp.test(r, "[select]_cons = 0")["statistic"]
        assert stata == sp.test(r, "select:Intercept = 0")["statistic"]
    else:
        sel = r.model_info["selection_equation"]
        assert sel["variable"].iloc[0] == "Intercept"


def test_heckprobit_constants(selection_data):
    r = sp.heckprobit(selection_data, y="yb", x=["x"], select="s", z=["x", "z"])
    assert list(r.params.index[:3]) == ["Intercept", "x", "select:Intercept"]
    _retired(r.params, "const", "Intercept")
    _retired(r.params, "select:const", "select:Intercept")


def test_betareg_mean_constant_and_precision_label():
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"x": rng.normal(size=300)})
    d["f"] = np.clip(1 / (1 + np.exp(-(d.x + rng.normal(size=300)))), 0.01, 0.99)
    r = sp.betareg(d, y="f", x=["x"])
    # the precision equation keeps its own label
    assert list(r.params.index) == ["Intercept", "x", "_cons_phi"]
    _retired(r.params, "_cons", "Intercept")


def test_frontier_constant(frontier_data):
    r = sp.frontier(frontier_data, y="ly", x=["lk", "ll"])
    assert list(r.params.index) == [
        "Intercept",
        "lk",
        "ll",
        "ln_sigma_u",
        "ln_sigma_v",
    ]
    _retired(r.params, "_cons", "Intercept")
    # predict uses the renamed constant: the frontier is x'b
    xb = (
        r.params["Intercept"]
        + r.params["lk"] * frontier_data.lk
        + r.params["ll"] * frontier_data.ll
    )
    np.testing.assert_allclose(
        np.asarray(r.predict(frontier_data)), xb.to_numpy(), rtol=1e-12
    )


def test_labels_renamed_in_1_48_still_say_1_48():
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"x": rng.normal(size=200)})
    d["y"] = rng.poisson(np.exp(0.2 + 0.3 * d.x))
    r = sp.poisson("y ~ x", data=d)
    with pytest.warns(DeprecationWarning, match="since StatsPAI 1.48"):
        assert r.params["_cons"] == r.params["Intercept"]
