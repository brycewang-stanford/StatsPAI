"""``sp.fmm`` with several responses that share the latent classes."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(17)
    n = 900
    x = rng.normal(size=n)
    c = rng.random(n) < 0.4
    return pd.DataFrame(
        {
            "x": x,
            "c": c.astype(int),
            "k": rng.poisson(np.exp(np.where(c, 1.5, 0.1) + 0.2 * x)),
            "y": np.where(c, 2.0, 0.0) + 0.5 * x + rng.normal(size=n),
            "b": (rng.random(n) < np.where(c, 0.8, 0.2)).astype(int),
        }
    )


def test_one_class_is_the_separate_models(df):
    fam = {"k": "poisson", "y": "gaussian", "b": "logit"}
    fit = sp.fmm("k + y + b ~ x", df, k=1, family=fam)
    parts = [sp.fmm(f"{r} ~ x", df, k=1, family=f) for r, f in fam.items()]
    assert fit.loglik == pytest.approx(sum(p.loglik for p in parts), rel=1e-10)
    assert fit.params["k:1.Class#x"] == pytest.approx(
        sp.poisson("k ~ x", df).params["x"], abs=1e-6
    )


def test_more_responses_classify_better(df):
    fam = {"k": "poisson", "y": "gaussian", "b": "logit"}
    three = sp.fmm("k + y + b ~ x", df, k=2, family=fam)
    one = sp.fmm("k ~ x", df, k=2, family="poisson")

    def hit(fit):
        top = np.asarray(fit.posterior).argmax(axis=1)
        rate = np.mean(top == df["c"].to_numpy())
        return max(rate, 1 - rate)

    assert hit(three) > 0.85
    assert hit(three) > hit(one)


def test_response_order_is_irrelevant(df):
    fam = {"k": "poisson", "y": "gaussian"}
    a = sp.fmm("k + y ~ x", df, k=2, family=fam)
    b = sp.fmm("y + k ~ x", df, k=2, family=fam)
    assert a.loglik == pytest.approx(b.loglik, rel=1e-10)


def test_unknown_response(df):
    with pytest.raises(ColumnNotFound, match="nope"):
        sp.fmm("k + nope ~ x", df, k=2)


@pytest.mark.parametrize(
    "formula, family, text",
    [
        ("k + y ~ x", {"z": "poisson"}, "not responses"),
        ("k + y ~ x", "weibull", "not available with several"),
        ("k + k ~ x", "poisson", "listed twice"),
        ("k + y ~ x", {"y": "tobit"}, "censoring limit"),
    ],
)
def test_refused_calls(df, formula, family, text):
    with pytest.raises(MethodIncompatibility, match=text):
        sp.fmm(formula, df, k=2, family=family)
