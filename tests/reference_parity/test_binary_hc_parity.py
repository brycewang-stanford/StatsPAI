"""HC2 / HC3 after logit, probit and cloglog against R sandwich::vcovHC.

``_fixtures/_generate_glm_hc_R.R`` fits the first 120 rows of
``marginaleffects_data.csv`` with ``glm`` and takes ``vcovHC``. Both sides
are closed forms at the maximum, so the tolerance is 1e-8.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "glm_hc_R.json").read_text(encoding="utf-8"))
NAMES = {"(Intercept)": "_cons", "g1": "C(g)[T.1]", "g2": "C(g)[T.2]"}
FORMULA = "y ~ x * b + z + C(g)"
FITS = {"logit": sp.logit, "probit": sp.probit, "cloglog": sp.cloglog}


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIX / "marginaleffects_data.csv").head(120)
    return d.assign(k=[1, 2, 3] * 40)


def check(fit, ref, kind):
    names = [NAMES.get(n, n) for n in ref["names"]]
    params = fit.params.rename({"Intercept": "_cons"})
    se = fit.std_errors.rename({"Intercept": "_cons"})
    np.testing.assert_allclose(params[names], ref["coef"], rtol=1e-8)
    np.testing.assert_allclose(se[names], ref[kind], rtol=1e-8)


@pytest.mark.parametrize("link", sorted(FITS))
@pytest.mark.parametrize("kind", ["HC2", "HC3"])
def test_leverage_adjusted_covariance(data, link, kind):
    fit = FITS[link](FORMULA, data=data, vce=kind.lower(), tol=1e-12)
    check(fit, REF[link]["plain"], kind)
    if kind == "HC3":
        i, j = [list(fit.params.index).index(v) for v in ("x", "x:b")]
        V = np.asarray(fit.data_info["var_cov"])
        np.testing.assert_allclose(V[i, j], REF[link]["plain"]["HC3_x_xb"], rtol=1e-8)
    assert fit.model_info["se_type"].startswith(kind)


@pytest.mark.parametrize("link", sorted(FITS))
@pytest.mark.parametrize("kind", ["HC2", "HC3"])
def test_weights(data, link, kind):
    # sampling weights scale the score, as the prior weights of a glm
    fit = FITS[link](
        FORMULA,
        data=data,
        weights="w",
        weights_as="sampling",
        vce=kind.lower(),
        tol=1e-12,
    )
    check(fit, REF[link]["prior"], kind)
    # frequency weights: R on the expanded rows
    fit = FITS[link](
        FORMULA,
        data=data,
        weights="k",
        weights_as="frequency",
        vce=kind.lower(),
        tol=1e-12,
    )
    check(fit, REF[link]["frequency"], kind)


def test_logit_hc0_shares_the_bread(data):
    """Observed and expected information coincide for the logit only."""
    fit = sp.logit(FORMULA, data=data, vce="hc0", tol=1e-12)
    check(fit, REF["logit"]["plain"], "HC0")


def test_glm_gives_the_same_hc3(data):
    fit = sp.glm(FORMULA, data=data, family="binomial", vce="hc3")
    ref = REF["logit"]["plain"]
    names = [NAMES.get(n, n) for n in ref["names"]]
    se = fit.std_errors.rename({"Intercept": "_cons"})
    # the IRLS stopping rule of sp.glm, not of the covariance
    np.testing.assert_allclose(se[names], ref["HC3"], rtol=1e-6)


def test_not_combined_with_clusters(data):
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.logit("y ~ x", data=data, vce="hc3", cluster="g")


def test_leverage_one_is_refused():
    """Row 3 alone identifies the second coefficient: 1 - h = 0."""
    from statspai.regression._binary_hc import leverage_vcov
    from statspai.regression.logit_probit import _logit_cdf, _logit_pdf

    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([0.0, 1.0, 1.0])
    with pytest.raises(sp.exceptions.NumericalInstability, match="leverage"):
        leverage_vcov(np.zeros(2), y, X, _logit_cdf, _logit_pdf, None, "hc3")
