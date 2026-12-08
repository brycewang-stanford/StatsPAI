"""Coefficient labels of the multi-equation models since 1.49.

The constant of heckman / heckprobit / betareg / the frontier family is
``Intercept`` (``select:Intercept`` for the selection equation, ``c1:Intercept``
for the classes of sp.lcsf). zip / zinb / hurdle / biprobit / etregress label
their equations ``eq:var`` (``inflate:z``, ``hurdle:Intercept``, ``count:x``,
``eq1:x``, ``t:Intercept``). The labels before (``const``, ``select:const``,
``_cons``, ``c1:_cons``, ``inflate_z``, ``count_x``, ``eq1.x``) still return the
same number with a DeprecationWarning naming 1.49; Stata's spellings in
hypotheses do not warn.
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
        # Stata's heckman, twostep calls the Mills-ratio coefficient mills:lambda
        assert r.params.index[-1] == "mills:lambda"
        _retired(r.params, "lambda (IMR)", "mills:lambda")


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


@pytest.fixture(scope="module")
def count_data() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    n = 800
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    structural = rng.uniform(size=n) < 1 / (1 + np.exp(0.5 - d.z))
    d["y"] = np.where(structural, 0, rng.poisson(np.exp(0.4 + 0.3 * d.x)))
    return d


def _no_deprecation(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return fn()


def test_zip_labels_vcov_and_stata_spellings(count_data):
    r = sp.zip_model("y ~ x", data=count_data, inflate=["z"])
    new = ["Intercept", "x", "inflate:Intercept", "inflate:z"]
    assert list(r.params.index) == new
    assert list(r.vcov().index) == new
    _retired(r.params, "const", "Intercept")
    _retired(r.params, "inflate_const", "inflate:Intercept")
    _retired(r.std_errors, "inflate_z", "inflate:z")
    stata = _no_deprecation(lambda: sp.test(r, "[inflate]_cons = 0")["statistic"])
    assert stata == sp.test(r, "inflate:Intercept = 0")["statistic"]
    stata_z = _no_deprecation(lambda: sp.test(r, "[inflate]z = 0")["statistic"])
    assert stata_z == pytest.approx(
        (r.params["inflate:z"] / r.std_errors["inflate:z"]) ** 2, rel=1e-10
    )


def test_zip_collinear_inflate_term_is_omitted_under_its_new_label(count_data):
    d = count_data.assign(z2=2 * count_data.z)
    with pytest.warns(UserWarning, match="z2 omitted"):
        r = sp.zip_model("y ~ x", data=d, inflate=["z", "z2"])
    assert list(r.params.index) == ["Intercept", "x", "inflate:Intercept", "inflate:z"]
    assert {"variable": "inflate:z2", "reason": "collinear with 'z'"} in r.model_info[
        "omitted"
    ]


def test_zinb_keeps_ln_alpha(count_data):
    r = sp.zinb("y ~ x", data=count_data, inflate=["z"])
    assert list(r.params.index) == [
        "Intercept",
        "x",
        "inflate:Intercept",
        "inflate:z",
        "ln_alpha",
    ]
    _retired(r.params, "inflate_z", "inflate:z")


@pytest.mark.parametrize("count_model", ["poisson", "negbin"])
def test_hurdle_labels(count_data, count_model):
    r = sp.hurdle("y ~ x", data=count_data, zero=["z"], count_model=count_model)
    new = ["hurdle:Intercept", "hurdle:z", "count:Intercept", "count:x"]
    if count_model == "negbin":
        new.append("ln_alpha")
    assert list(r.params.index) == new
    _retired(r.params, "hurdle_const", "hurdle:Intercept")
    _retired(r.params, "count_x", "count:x")
    stata = _no_deprecation(lambda: sp.test(r, "[count]x = 0")["statistic"])
    # NaN for negbin on Poisson data: alpha sits at its boundary
    np.testing.assert_equal(stata, sp.test(r, "count:x = 0")["statistic"])
    # predictions read the renamed equations: Pr(y > 0) is the hurdle logit
    xb = r.params["hurdle:Intercept"] + r.params["hurdle:z"] * count_data.z
    np.testing.assert_allclose(
        1 - np.asarray(r.predict(count_data, what="pr0")),
        1 / (1 + np.exp(-xb.to_numpy())),
        rtol=1e-10,
    )


def test_biprobit_labels():
    rng = np.random.default_rng(5)
    n = 800
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    e = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], size=n)
    d["y1"] = (0.2 + d.x + e[:, 0] > 0).astype(int)
    d["y2"] = (-0.1 + d.z + e[:, 1] > 0).astype(int)
    r = sp.biprobit(d, y1="y1", y2="y2", x1=["x"], x2=["z"])
    assert list(r.params.index) == [
        "eq1:Intercept",
        "eq1:x",
        "eq2:Intercept",
        "eq2:z",
        "rho",
    ]
    _retired(r.params, "eq1._cons", "eq1:Intercept")
    _retired(r.std_errors, "eq2.z", "eq2:z")
    stata = _no_deprecation(lambda: sp.test(r, "[eq1]x = 0")["statistic"])
    assert stata == sp.test(r, "eq1:x = 0")["statistic"]


@pytest.mark.parametrize("method", ["mle", "twostep"])
def test_etregress_labels(selection_data, method):
    d = selection_data.assign(
        t=selection_data.s, yo=1 + selection_data.x + selection_data.s
    )
    d["yo"] = d.yo + np.random.default_rng(6).normal(size=len(d))
    r = sp.etregress(d, y="yo", x=["x"], treatment="t", z=["x", "z"], method=method)
    assert list(r.params.index[:3]) == ["Intercept", "x", "t"]
    _retired(r.params, "_cons", "Intercept")
    if method == "mle":
        assert "t:Intercept" in r.params.index
        _retired(r.params, "t:_cons", "t:Intercept")


@pytest.fixture(scope="module")
def iv_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 800
    d = pd.DataFrame({"z": rng.normal(size=n), "w": rng.normal(size=n)})
    u = rng.normal(size=n)
    d["x"] = d.z + 0.5 * u + rng.normal(size=n)
    d["yb"] = (0.3 * d.x + d.w + u > 0).astype(int)
    d["yt"] = np.maximum(0.0, 0.3 * d.x + d.w + u)
    return d


@pytest.mark.parametrize("fn,y", [("ivprobit", "yb"), ("ivtobit", "yt")])
def test_iv_limited_constants(iv_data, fn, y):
    kw = dict(y=y, x=["w"], endog="x", instruments="z")
    mle = getattr(sp, fn)(iv_data, **kw)
    assert list(mle.params.index[:6]) == [
        f"{y}:x",
        f"{y}:w",
        f"{y}:Intercept",
        "x:w",
        "x:z",
        "x:Intercept",
    ]
    _retired(mle.params, f"{y}:_cons", f"{y}:Intercept")
    _retired(mle.std_errors, "x:_cons", "x:Intercept")
    stata = _no_deprecation(lambda: sp.test(mle, "[x]_cons = 0")["statistic"])
    assert stata == sp.test(mle, "x:Intercept = 0")["statistic"]
    two = getattr(sp, fn)(iv_data, method="twostep", **kw)
    assert list(two.params.index) == ["x", "w", "Intercept"]
    _retired(two.params, "_cons", "Intercept")
