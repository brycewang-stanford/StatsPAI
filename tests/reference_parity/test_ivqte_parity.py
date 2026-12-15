"""``sp.qte(parity='stata')`` and ``sp.dist_iv(method='aai')`` against Stata
``ivqte`` 2.1.15, same CSV bytes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.qte._core import logit_propensity
from statspai.qte._firpo import firpo_weights

FIX = Path(__file__).parent / "_fixtures"
pytestmark = pytest.mark.filterwarnings("ignore:sp.qte")


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "ivqte_weights.csv")


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(FIX / "ivqte_weights_Stata.csv")


@pytest.mark.parametrize("trim", [0.0, 0.001, 0.05, 0.1])
def test_firpo_quantiles_with_the_weight_shift(data, stata, trim):
    spec = stata[stata["spec"] == "firpo" + f"{trim:g}".replace("0.", ".")]
    want = spec[spec["term"] == "dd"]
    res = sp.qte(
        data,
        "y",
        "dd",
        want["tau"].tolist(),
        controls=["x", "b"],
        trim=trim,
        parity="stata",
        se="analytic",
    )
    # data are rounded to 1e-4, so equal order statistics agree to rounding
    np.testing.assert_allclose(res.effects, want["value"], atol=1e-9)
    # ivqte saves its weights as float
    p = logit_propensity(data[["x", "b"]].to_numpy(), data["dd"].to_numpy())
    keep = (p >= trim) & (p <= 1 - trim)
    w1, w0 = firpo_weights(data["dd"].to_numpy()[keep], p[keep], "qte", equalize=True)
    total = spec.set_index("term")["value"]
    assert w1.sum() == pytest.approx(total["sum1"], rel=1e-6)
    assert w0.sum() == pytest.approx(total["sum0"], rel=1e-6)
    assert w1.sum() == pytest.approx(w0.sum(), rel=1e-12)


def test_the_shift_matters_here(data, stata):
    """Unshifted weights miss three of the five order statistics at trim .001."""
    want = stata[(stata["spec"] == "firpo.001") & (stata["term"] == "dd")]["value"]
    kw = dict(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9], controls=["x", "b"])
    plain = sp.qte(data, "y", "dd", trim_method="drop", se="analytic", **kw)
    assert (np.abs(plain.effects - want.to_numpy()) > 1e-3).sum() >= 3


@pytest.mark.parametrize("trim", [0.001, 0.25])
def test_aai_coefficients(data, stata, trim):
    spec = stata[stata["spec"] == "aai" + f"{trim:g}".replace("0.", ".")]
    res = sp.dist_iv(
        data, "y", "d", "z", ["x", "b"], [0.25, 0.5, 0.75], method="aai", trim=trim
    )
    got = res.coefficients.set_index(["quantile", "term"])["estimate"]
    n = 0
    for _, row in spec.iterrows():
        if row["term"] == "compliers":
            # ivqte rounds the share to three decimals
            assert res.complier_share == pytest.approx(row["value"], abs=5.1e-4)
            continue
        # 1e-5: quantile regression at a vertex, with Stata's float weights
        assert got[(row["tau"], row["term"])] == pytest.approx(row["value"], abs=1e-5)
        n += 1
    assert n == 12
    assert (res.model_info["n_trimmed"] > 0) == (trim == 0.25)


def test_aai_standard_errors_are_not_those_of_ivqte(data, stata):
    """ivqte uses the variance of a weight step without functional form, while
    both programs compute a linear one. Ours agrees with the bootstrap."""
    spec = stata[(stata["spec"] == "aai.001") & (stata["tau"] == 0.5)]
    theirs = spec.set_index("term")["se"]
    kw = dict(covariates=["x", "b"], quantiles=[0.5], method="aai")
    ours = sp.dist_iv(data, "y", "d", "z", **kw)
    boot = sp.dist_iv(data, "y", "d", "z", se="bootstrap", n_boot=200, seed=3, **kw)
    ours = ours.coefficients.set_index("term")["se"]
    boot = boot.coefficients.set_index("term")["se"]
    for term in ("d", "x", "b", "_cons"):
        # 200 draws: standard error of a bootstrap SE is 5 percent
        assert ours[term] == pytest.approx(boot[term], rel=0.2)
    assert theirs["x"] > 1.7 * ours["x"]
