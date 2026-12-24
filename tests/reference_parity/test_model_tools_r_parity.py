"""sp.anova(m1, m2, ...) against R's anova and sp.mle(lower=, upper=)
against bbmle::mle2(method = "L-BFGS-B")."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

import statspai as sp

J = json.loads(
    (Path(__file__).parent / "_fixtures" / "model_tools_R.json").read_text(
        encoding="utf-8"
    )
)
D = pd.DataFrame(J["data"])
OLS = ["y ~ 1", "y ~ a", "y ~ a + b + c"]


def _same(ours, ref, columns):
    """``columns``: our name -> R's name with the punctuation removed."""
    for mine, theirs in columns.items():
        want = np.array([row.get(theirs, np.nan) for row in ref], float)
        np.testing.assert_allclose(
            ours[mine].to_numpy(float), want, rtol=1e-7, atol=1e-9, err_msg=mine
        )


def test_linear_models():
    fits = [sp.regress(f, data=D) for f in OLS]
    ref = J["anova"]
    f = {"df_resid": "ResDf", "rss": "RSS", "df": "Df", "sum_sq": "SumofSq"}
    _same(sp.anova(*fits), ref["lm"], {**f, "F": "F", "pvalue": "PrF"})
    _same(sp.anova(*fits[1:], test="chi2"), ref["lm_chisq"], {**f, "pvalue": "PrChi"})
    fits = [sp.regress(f, D, weights="w") for f in OLS[1:]]
    # sp.regress scales the weights to mean one (Stata's aweight), R does not
    tab = sp.anova(*fits)
    tab[["rss", "sum_sq"]] *= D["w"].mean()
    _same(tab, ref["lm_weights"], {**f, "F": "F", "pvalue": "PrF"})


@pytest.mark.parametrize(
    "family, y, link, p",
    [
        ("binomial", "b01", None, "PrChi"),
        ("poisson", "k", None, "PrChi"),
        ("gamma", "pos", "log", "PrF"),
        ("gaussian", "y", None, "PrF"),
    ],
)
def test_generalized_linear_models(family, y, link, p):
    kw = {"link": link} if link else {}
    fits = [
        sp.glm(f"{y} ~ {r}", D, family=family, **kw)
        for r in ("a", "a + b", "a + b + c")
    ]
    cols = {
        "df_resid": "ResidDf",
        "deviance_resid": "ResidDev",
        "df": "Df",
        "deviance": "Deviance",
        "pvalue": p,
    }
    _same(sp.anova(*fits), J["anova"][family], cols)


X = np.array(J["mle"]["x"])


def _gamma(t):
    a, b = t
    return a * np.log(b) - gammaln(a) + (a - 1) * np.log(X) - b * X


def test_bounds_not_binding():
    ref = J["mle"]["interior"]
    m = sp.mle(_gamma, start={"a": 1.5, "b": 1.0}, lower=0.1, upper={"a": 10, "b": 5})
    # bbmle's estimates carry optim's tolerance: the maximum of the same
    # likelihood is ours to 1e-7 (test_w5_causes_parity.py)
    np.testing.assert_allclose(m.params, list(ref["coef"].values()), rtol=2e-6)
    np.testing.assert_allclose(m.std_errors, list(ref["se"].values()), rtol=1e-4)
    assert m.diagnostics["log_likelihood"] == pytest.approx(ref["loglik"], rel=1e-11)


def test_bound_binding():
    ref = J["mle"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = sp.mle(_gamma, start={"a": 1.5, "b": 1.0}, upper={"a": 2.0})
    assert any("bound" in str(w.message) for w in caught)
    assert m.params["a"] == 2.0 and np.isnan(m.std_errors["a"])
    assert list(m.model_info["at_bound"]) == ["a"]
    assert m.params["b"] == pytest.approx(ref["b_given_a2"]["coef"]["b"], rel=1e-6)
    assert m.std_errors["b"] == pytest.approx(ref["b_given_a2"]["se"]["b"], rel=1e-6)
    # closed form with a = 2: b = 2 / mean(x), se = b / sqrt(2 n)
    assert m.params["b"] == pytest.approx(2 / X.mean(), rel=1e-7)
    assert m.std_errors["b"] == pytest.approx(
        2 / X.mean() / np.sqrt(2 * len(X)), rel=1e-6
    )
