"""Copulas against R ``copula`` and ``QRM``
(``_fixtures/_generate_copula_parity.R``)."""

import json
from pathlib import Path

import numpy as np
import pytest

from statspai.copulas import copula, copula_fit

FIX = Path(__file__).parent / "_fixtures" / "copula_parity.json"
P = np.array([[1, 0.5, 0.3], [0.5, 1, -0.2], [0.3, -0.2, 1]])
LAWS = {
    "gaussian": {},
    "t": {"dof": 4},
    "clayton": {"theta": 1.8},
    "gumbel": {"theta": 1.7},
    "frank": {"theta": 4.5},
    "joe": {"theta": 2.2},
}


@pytest.fixture(scope="module")
def ref():
    return json.loads(FIX.read_text(encoding="utf-8"))


@pytest.mark.parametrize("family", list(LAWS))
def test_laws(ref, family):
    kw = dict(LAWS[family])
    elliptical = "theta" not in kw
    two = copula(family, **kw, **({"corr": 0.5} if elliptical else {}))
    want = ref["law2"][family]
    # SciPy < 1.16 has a t quantile one or two ulps off (stdtrit), which
    # the t-copula density turns into ~2e-12; 1.16+ gives ~1e-15
    np.testing.assert_allclose(two.pdf(ref["pts2"]), want["pdf"], rtol=1e-11)
    np.testing.assert_allclose(two.cdf(ref["pts2"]), want["cdf"], atol=1e-12)
    assert two.tau() == pytest.approx(want["tau"], abs=1e-12)
    # R gives lambda of the Clayton copula to 1e-10
    np.testing.assert_allclose(two.tail_dependence(), want["tail"], atol=1e-9)
    three = copula(family, **kw, **({"corr": P} if elliptical else {"dim": 3}))
    want = ref["law3"][family]
    np.testing.assert_allclose(three.pdf(ref["pts3"]), want["pdf"], rtol=1e-12)
    if "cdf" in want:
        np.testing.assert_allclose(three.cdf(ref["pts3"]), want["cdf"], atol=1e-12)


@pytest.mark.parametrize("family", list(LAWS))
def test_pseudo_likelihood(ref, family):
    case = ref["fits"][family]
    fit = copula_fit(np.array(case["x"]), family)
    want = case["mpl"]
    assert fit.loglik == pytest.approx(want["loglik"], abs=1e-6)
    # optim stops where the likelihood is flat to 1e-15: sqrt of that in the
    # correlation, more in the degrees of freedom
    tol = [1e-5, 2e-3] if family == "t" else 1e-5
    assert np.all(np.abs(fit.params - np.atleast_1d(want["est"])) < tol)
    # vce='model' has R's variance: test_model_variance_is_that_of_fitcopula


@pytest.mark.parametrize("family", list(LAWS))
def test_inversion_of_tau(ref, family):
    case = ref["fits"][family]
    fit = copula_fit(np.array(case["x"]), family, "itau")
    want = case["itau"]
    assert fit.params.iloc[0] == pytest.approx(np.atleast_1d(want["est"])[0], rel=1e-8)
    if family in ("gaussian", "clayton", "gumbel"):
        # influence function with the empirical copula, R's with ranks / (n + 1)
        assert fit.se.iloc[0] == pytest.approx(want["se"], rel=0.02)
    # R 1.1.7 reports .138 for Frank, where simulation gives ours (.48)


def test_known_margins(ref):
    case = ref["ml"]
    fit = copula_fit(np.array(case["u"]), "gumbel", "ml")
    assert fit.loglik == pytest.approx(case["loglik"], abs=1e-10)
    assert fit.params.iloc[0] == pytest.approx(case["est"], rel=1e-6)
    assert fit.se.iloc[0] == pytest.approx(case["se"], rel=1e-5)


def test_three_variables(ref):
    case = ref["tri"]
    x = np.array(case["x"])
    fit = copula_fit(x, "gaussian")
    assert fit.loglik == pytest.approx(case["loglik"], abs=1e-7)
    np.testing.assert_allclose(fit.params, case["gaussian"], atol=1e-5)
    fit = copula_fit(x, "t", "itau")
    np.testing.assert_allclose(fit.params.iloc[:3], case["qrm_P"], rtol=1e-10)
    assert fit.params["df"] == pytest.approx(case["qrm_nu"], rel=1e-5)


def test_mixture(ref):
    case = ref["mix"]
    fit = copula_fit(np.array(case["u"]), ["clayton", "gumbel"], "ml")
    assert fit.loglik == pytest.approx(case["loglik"], abs=1e-7)
    np.testing.assert_allclose(fit.params, case["est"][:3], atol=1e-5)


# --------------------------------------------------- the variances of fitCopula
VAR = FIX.parent / "copula_variance_R.json"


@pytest.fixture(scope="module")
def var():
    return json.loads(VAR.read_text(encoding="utf-8"))


def _cases():
    for dim, families in (
        ("two", ("gaussian", "t", "clayton", "gumbel", "frank", "joe")),
        ("three", ("gaussian", "clayton", "gumbel", "frank")),
    ):
        for family in families:
            for method in ("mpl", "itau", "irho"):
                yield dim, family, method


@pytest.mark.parametrize("dim, family, method", list(_cases()))
def test_model_variance_is_that_of_fitcopula(ref, var, dim, family, method):
    want = var[dim][family].get(method)
    if want is None:
        # fitCopula has no such variance, or no such method
        assert family in ("t", "joe") or (dim, method) == ("three", "irho")
        return
    if dim == "two":
        x = ref["fits"][family]["x"]
    else:
        x = ref["tri"]["x"] if family == "gaussian" else var[dim][family]["x"]
    fit = copula_fit(np.array(x), family, method, vce="model")
    est, vcov = np.atleast_1d(want["est"]), np.atleast_2d(want["vcov"])
    if family == "t":
        assert np.isnan(fit.se["df"]) and vcov[1, 1] == "NA"
        got, vcov = fit.vcov.to_numpy()[:1, :1], vcov[:1, :1].astype(float)
    else:
        got = fit.vcov.to_numpy()
    scale = 1.0
    if method == "itau" and family == "frank":
        slope = var["frank_tau_slope"][dim]
        assert slope["used"] / slope["derivative"] > 3  # R's own tau()
        scale = (slope["used"] / slope["derivative"]) ** 2
    if method == "irho" and family in ("clayton", "gumbel"):
        # rho() of the package is an approximation; 12 times the integral of
        # its own distribution function, less 3, is our Spearman's rho
        rho = var["rho"][family]
        assert abs(rho["rho"] / rho["integral"] - 1) > 5e-4
        from statspai.copulas.fit import _rho_of

        assert _rho_of(family, float(est[0])) == pytest.approx(
            rho["integral"], rel=1e-8
        )
        x = np.array(x)
        U = np.argsort(np.argsort(x, axis=0), axis=0)
        assert _rho_of(family, float(fit.params.iloc[0])) == pytest.approx(
            np.corrcoef(U, rowvar=False)[0, 1], rel=1e-9
        )
        # the same influence values: the variance of the coefficient itself
        ours = got * _slope_rho(family, float(fit.params.iloc[0])) ** 2
        np.testing.assert_allclose(ours, vcov * rho["slope"] ** 2, rtol=1e-6)
        return
    np.testing.assert_allclose(fit.params, est, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(got, vcov * scale, rtol=1e-6, atol=1e-10)


def _slope_rho(family, theta):
    from statspai.copulas.fit import _slope

    return _slope(family, "irho", theta)
