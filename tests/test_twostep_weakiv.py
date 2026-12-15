"""``sp.twostep_weakiv``: size of the LC test, exact sets, input checks."""

import json

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from statspai.iv.twostep_weakiv import _MinimumDistance, lc_critical, lc_weight


def _draw(rng, n, pi):
    z = rng.normal(size=(n, 4))
    e = rng.normal(size=n)
    scale = np.exp(0.4 * z[:, 0] - 0.08)
    x = pi * z.sum(axis=1) + (0.9 * e + 0.436 * rng.normal(size=n)) * scale
    return x + e * scale, x, z


@pytest.fixture(scope="module")
def df():
    y, x, z = _draw(np.random.default_rng(5), 600, 1.0)
    out = pd.DataFrame(z, columns=["a", "b", "c", "d"])
    out["y"], out["x"] = y, x
    out["g"] = np.arange(600) // 20
    return out


def test_lc_test_has_its_size_without_identification_where_wald_fails():
    """Instruments irrelevant: LC rejects the truth at 5%, Wald most of the time."""
    a = lc_weight(0.05, 0.05, 1, 3)
    crit = lc_critical(0.05, a, 1, 3)
    rng = np.random.default_rng(11)
    lc, wald = [], []
    for _ in range(1000):
        y, x, z = _draw(rng, 400, 0.0)
        md = _MinimumDistance(
            y - y.mean(),
            (x - x.mean())[:, None],
            z - z.mean(axis=0),
            1,
            "robust",
            None,
            False,
            "2sls",
        )
        ar, k = md.at([[1.0]])
        lc.append(k[0] + a * ar[0] > crit)
        b, v = md.wald()
        wald.append(abs(b[0] - 1.0) > 1.96 * np.sqrt(v[0, 0]))
    # 3 Monte Carlo standard errors around .05, plus .01 for n = 400
    assert 0.029 < np.mean(lc) < 0.081
    assert np.mean(wald) > 0.5


def test_strong_instruments_recommend_wald_and_sets_agree(df):
    res = sp.twostep_weakiv(df, "y", "x", ["a", "b", "c", "d"])
    row = res.table.loc["x"]
    assert row["recommended"] == "Wald"
    assert (row["ci_lower"], row["ci_upper"]) == (row["wald_lower"], row["wald_upper"])
    ends = [row["lc_lower"], row["lc_upper"]]
    np.testing.assert_allclose(
        ends, [row["wald_lower"], row["wald_upper"]], atol=0.6 * row["se"]
    )


def test_ends_of_the_set_solve_the_test(df):
    res = sp.twostep_weakiv(df, "y", "x", ["a", "b", "c", "d"], cluster="g")
    for end in res.lc_sets["x"][0]:
        at = sp.twostep_weakiv(
            df, "y", "x", ["a", "b", "c", "d"], cluster="g", h0=end, grid=[end]
        )
        assert at.joint["lc"] == pytest.approx(res.critical_value, rel=1e-6)
        assert at.joint["lc_pvalue"] == pytest.approx(0.05, abs=1e-6)


def test_irrelevant_instruments_give_an_unbounded_set():
    y, x, z = _draw(np.random.default_rng(2), 300, 0.0)
    d = pd.DataFrame(z, columns=["a", "b", "c", "d"]).assign(y=y, x=x)
    res = sp.twostep_weakiv(d, "y", "x", ["a", "b", "c", "d"])
    sets = res.lc_sets["x"]
    assert sets[0][0] == -np.inf and sets[-1][1] == np.inf
    assert res.gamma_hat["x"] > 0.10 and res.table.loc["x", "recommended"] == "LC"
    assert json.loads(json.dumps(res.to_dict()))["rows"][0]["lc_lower"] is None


def test_units_of_the_instruments_do_not_matter(df):
    base = sp.twostep_weakiv(df, "y", "x", ["a", "b"], estimator="md2s", vce="iid")
    scaled = df.assign(a=df["a"] * 1e4 + df["b"], b=df["b"] * 1e-3)
    other = sp.twostep_weakiv(scaled, "y", "x", ["a", "b"], estimator="md2s", vce="iid")
    np.testing.assert_allclose(
        base.table.drop(columns="recommended").astype(float),
        other.table.drop(columns="recommended").astype(float),
        rtol=1e-6,
    )


def test_homoskedastic_small_sample_factor(df):
    """The small-sample variance is ``n / (n - K)`` times the large-sample one."""
    kw = dict(instruments=["a", "b"], h0=0.8, grid=[0.8], vce="iid")
    big = sp.twostep_weakiv(df, "y", "x", **kw)
    small = sp.twostep_weakiv(df, "y", "x", small=True, **kw)
    assert small.joint["ar"] / big.joint["ar"] == pytest.approx(597 / 600, rel=1e-10)


def test_output_protocol(df):
    res = sp.twostep_weakiv(df, "y", "x", ["a", "b"], h0=1.0)
    text = res.summary()
    assert "gamma_hat" in text and "Joint test" in text and repr(res) == text
    tidy, row = res.tidy().iloc[0], res.table.loc["x"]
    assert tidy["term"] == "x" and tidy["lc_lower"] == row["lc_lower"]
    assert tidy["conf_low"] == pytest.approx(row["wald_lower"], rel=1e-12)
    assert res.tidy(conf_level=0.99).conf_low[0] < tidy["conf_low"]


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"estimator": "liml"}, MethodIncompatibility, "estimator"),
        ({"vce": "cluster"}, MethodIncompatibility, "cluster="),
        ({"vce": "iid", "cluster": "g"}, MethodIncompatibility, "vce"),
        ({"gamma_min": 0.96}, MethodIncompatibility, "gamma_min"),
        ({"distortion": 0.01}, MethodIncompatibility, "distortion"),
        ({"h0": [1.0, 2.0]}, MethodIncompatibility, "h0"),
        ({"endog": ["x", "c", "d"]}, IdentificationFailure, "2 instruments for 3"),
        ({"instruments": ["a", "a2"]}, IdentificationFailure, "collinear"),
        ({"instruments": ["a", "one"]}, IdentificationFailure, "collinear"),
        ({"cluster": "two"}, DataInsufficient, "2 clusters"),
    ],
)
def test_refusals(df, kwargs, error, match):
    d = df.assign(a2=2 * df["a"], one=1.0, two=df["g"] % 2)
    args = {"y": "y", "endog": "x", "instruments": ["a", "b"], **kwargs}
    with pytest.raises(error, match=match):
        sp.twostep_weakiv(d, **args)


def test_too_few_rows(df):
    with pytest.raises(DataInsufficient, match="complete rows"):
        sp.twostep_weakiv(df.head(4), "y", "x", ["a", "b", "c"])
