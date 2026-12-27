"""Mixed models on untidy data: every family with an offset, every covariance.

Reference: glmmTMB 1.1.14 (Laplace approximation, finished with Newton steps on
its own gradient), nlme 3.1 and lme4 for ``sp.mixed``, ordinal::clmm
(``_fixtures/_generate_opt27_me.R``). Groups of 2 to 11 rows with scattered ids,
rows in random order, a crossed factor, missing values in a regressor and in the
offset.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_me_R.json").read_text(encoding="utf-8"))
FAMILY = {
    "poisson": ("ypo", sp.mepoisson, "log"),
    "nbinomial": ("ynb", sp.menbreg, "log"),
    "gamma": ("yga", sp.megamma, "log"),
    "binomial": ("ybi", sp.melogit, "logit"),
    "gaussian": ("yli", None, "identity"),
}
COVARIANCE = {
    "intercept": {},
    "diagonal": dict(x_random=["x"], cov_type="diagonal"),
    "unstructured": dict(x_random=["x"]),
    "identity": dict(x_random=["x"], cov_type="identity"),
    "slope": dict(x_random=["x"], noconstant=True),
    "crossed": dict(crossed=True),
}
X = ["x", "z"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_me.csv")


def _check(fit, ref, rtol=2e-7):
    names = ["_cons", "x", "z"]
    b, se = np.array(ref["b"]), np.array(ref["se"])
    assert fit.log_likelihood == pytest.approx(ref["ll"], rel=1e-10)
    np.testing.assert_allclose((fit.params[names] - b) / se, 0, atol=1e-7)
    # glmmTMB differentiates its exact gradient numerically for the Hessian
    np.testing.assert_allclose(fit.std_errors[names], se, rtol=5e-7)
    comp, comp_se = fit.variance_components, fit.variance_components_se
    var = [k for k in comp if k.startswith("var(") and "Residual" not in k]
    theta = np.atleast_1d(ref["theta"])[: len(var)]
    want = np.broadcast_to(np.exp(2 * theta), len(var))
    np.testing.assert_allclose([comp[k] for k in var], want, rtol=rtol)
    want_se = want * 2 * np.atleast_1d(ref["se_theta"])[: len(theta)]
    np.testing.assert_allclose([comp_se[k] for k in var], want_se, rtol=1e-6)


@pytest.mark.parametrize("key", list(R["fits"]))
def test_laplace_with_an_offset(d, key):
    family, structure = key.split(".")
    y, _, link = FAMILY[family]
    group = ["rater", "id"] if structure == "crossed" else "id"
    fit = sp.meglm(
        d,
        y,
        X,
        group,
        family=family,
        link=link,
        offset="lexp",
        tol=1e-12,
        **COVARIANCE[structure],
    )
    assert fit.n_obs == R["fits"][key]["n"]
    _check(fit, R["fits"][key])


@pytest.mark.parametrize("family", ["nbinomial", "gamma", "poisson", "binomial"])
@pytest.mark.parametrize("structure", ["intercept", "crossed"])
def test_the_named_commands(d, family, structure):
    y, command, _ = FAMILY[family]
    group = ["rater", "id"] if structure == "crossed" else "id"
    how = COVARIANCE[structure]
    key = f"{family}.{structure}"
    _check(command(d, y, X, group, offset="lexp", tol=1e-12, **how), R["fits"][key])


@pytest.mark.parametrize("key", ["poisson.intercept", "nbinomial.unstructured"])
@pytest.mark.parametrize("limits", [dict(maxiter=3), dict(tol=1e-3)])
def test_the_search_limits_do_not_move_the_optimum(d, key, limits):
    """``maxiter`` and ``tol`` end the first stage; Newton steps finish it."""
    family, structure = key.split(".")
    fit = sp.meglm(
        d,
        FAMILY[family][0],
        X,
        "id",
        family=family,
        offset="lexp",
        **COVARIANCE[structure],
        **limits,
    )
    _check(fit, R["fits"][key], rtol=1e-6)


@pytest.mark.parametrize("key", ["offset", "crossed", "probit"])
def test_ordered_outcomes(d, key):
    """clmm stops at a gradient of 1e-4 to 1e-3 (recorded in the fixture): our
    likelihood is at least its own. Stata's numbers are in the Stata file."""
    ref = R["clmm"][key]
    how = dict(group="id") if key == "offset" else {}
    how = how or dict(group=["rater", "id"], crossed=True)
    how["link"] = "probit" if key == "probit" else "logit"
    fit = sp.meologit(d, "yor", X, offset="lexp", tol=1e-12, **how)
    assert 0 <= fit.log_likelihood - ref["ll"] < 1e-7
    np.testing.assert_allclose(
        [*fit.thresholds, *fit.params[X]], ref["b"], atol=ref["grad"] / 10
    )
    assert fit.n_obs == ref["n"]


@pytest.mark.parametrize("method", ["ML", "REML"])
def test_a_residual_variance_for_each_arm(d, method):
    """``residuals_by=`` with independent residuals: nlme ``varIdent``."""
    ref = R["varident"][method]
    fit = sp.mixed(
        d,
        "yli",
        X,
        "id",
        method=method.lower(),
        residuals="independent",
        residuals_by="arm",
    )
    assert fit.log_likelihood == pytest.approx(ref["ll"], rel=1e-12)
    # lme stops 1e-8 short in the likelihood, 1e-6 in the parameters
    names = ["_cons", "x", "z"]
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=1e-6)


def _collinear_calls(d):
    return {
        "mixed": lambda x: sp.mixed(d, "yli", x, "id"),
        "nested": lambda x: sp.mixed(d, "yli", x, ["state", "id"]),
        "crossed": lambda x: sp.mixed(d, "yli", x, ["rater", "id"], crossed=True),
        "mepoisson": lambda x: sp.mepoisson(d, "ypo", x, "id"),
        "mepoisson2": lambda x: sp.mepoisson(d, "ypo", x, ["state", "id"]),
        "meologit": lambda x: sp.meologit(d, "yor", x, "id"),
        "meologit2": lambda x: sp.meologit(d, "yor", x, ["rater", "id"], crossed=True),
    }


@pytest.mark.parametrize(
    "call",
    ["mixed", "nested", "crossed", "mepoisson", "mepoisson2", "meologit", "meologit2"],
)
def test_a_collinear_regressor_is_left_out(d, call):
    """``x2 = 2 x - 3``: the standard errors used to be missing or 1e5."""
    fit = _collinear_calls(d)[call]
    assert R["lmer_kept"] == ["(Intercept)", "x", "z"]
    with pytest.warns(UserWarning, match="x2 omitted because of collinearity"):
        a = fit(["x", "z", "x2"])
    b = fit(["x", "z"])
    assert "x2" not in a.params.index
    np.testing.assert_allclose(a.params, b.params, rtol=1e-14)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-14)
