"""One spelling of a statistic, or of the constant, reads every model."""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._diag_keys import DiagnosticsDict


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["b"] = (d.x + rng.logistic(size=n) > 0).astype(int)
    d["n"] = rng.poisson(np.exp(0.3 * d.x))
    d["k"] = rng.integers(1, 4, n)
    return d


SPELLINGS = [
    ("Pseudo R-squared", "Pseudo R2"),
    ("Log-Lik. (null)", "Log-Lik (null)"),
]


@pytest.mark.parametrize("a, b", SPELLINGS)
def test_logit_and_count_spellings_read_both_models(data, a, b):
    logit, poisson = sp.logit("b ~ x", data), sp.poisson("n ~ x", data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fit in (logit, poisson):
            assert fit.diagnostics[a] == fit.diagnostics[b]
            assert fit.diagnostics.get(a) == fit.diagnostics.get(b)
    # each model keeps its own name, once
    assert (a in logit.diagnostics) and (b not in logit.diagnostics)
    assert (b in poisson.diagnostics) and (a not in poisson.diagnostics)


def test_the_dictionary_is_otherwise_a_dictionary():
    d = DiagnosticsDict({"Pseudo R2": 0.25, "n": 3})
    assert d == {"Pseudo R2": 0.25, "n": 3} and list(d) == ["Pseudo R2", "n"]
    assert json.loads(json.dumps(d)) == dict(d)
    assert pickle.loads(pickle.dumps(d))["pseudo_r2"] == 0.25
    assert d.copy()["Pseudo R-squared"] == 0.25
    assert d.get("AIC") is None and d.get("AIC", 1.0) == 1.0
    with pytest.raises(KeyError, match="AIC"):
        d["AIC"]
    with pytest.raises(KeyError):
        d["R-squared"]  # never confused with a pseudo R-squared


def test_constants_of_an_mlogit_answer_both_names(data):
    fit = sp.mlogit("k ~ x", data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit.params["[2]Intercept"] == fit.params["[2]_cons"]
        assert fit.std_errors.loc["[3](Intercept)"] == fit.std_errors["[3]_cons"]
        V = fit.vcov()
        assert V.loc["[2]Intercept", "[3]Intercept"] == V.loc["[2]_cons", "[3]_cons"]
    assert list(fit.params.index)[0] == "[2]_cons"  # printed names unchanged
    with pytest.raises(KeyError):
        fit.params["[4]Intercept"]


def test_constants_of_a_glmm_answer_both_names(data):
    d = data.assign(g=np.arange(len(data)) % 15)
    fit = sp.multilevel.mepoisson(d, "n", ["x"], "g")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit.params["Intercept"] == fit.params["_cons"]
