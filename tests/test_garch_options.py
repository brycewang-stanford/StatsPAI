"""Variance-equation options of ``sp.garch``: regressors, linear constraints,
the conditional likelihood, the unscaled Student t and the EGARCH information
matrix with the kink of ``|z|`` removed. Known truths: likelihoods recomputed
here in NumPy / SciPy, and pairs of specifications that are the same model.
(Comparisons with Stata and rugarch: ``reference_parity/
test_garch_options_parity.py``.)"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries import _smooth_derivs as sd


def simulate(seed, T=600, nu=None, het=0.0, omega=0.1, alpha=0.1, beta=0.8):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(T + 200) if nu is None else rng.standard_t(nu, T + 200)
    x = rng.standard_normal(T + 200)
    h, e = np.ones(T + 200), np.zeros(T + 200)
    for t in range(1, T + 200):
        h[t] = omega * np.exp(het * x[t]) + alpha * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
    return pd.DataFrame({"y": e[200:] + 0.05, "x": x[200:]})


def egarch_series(seed, T=1000):
    g = np.random.default_rng(seed)
    z = g.standard_normal(T + 300)
    ls = np.zeros(T + 300)
    for t in range(1, T + 300):
        size = abs(z[t - 1]) - np.sqrt(2 / np.pi)
        ls[t] = -0.05 * z[t - 1] + 0.2 * size + 0.95 * ls[t - 1]
    return (0.05 + np.exp(ls / 2) * z)[300:]


def variance_path(e, omega, alpha, beta):
    """GARCH(1,1) recursion started at mean(e^2); ``omega`` one per date."""
    m = np.mean(e**2)
    h = np.empty(e.size)
    for t in range(e.size):
        a, b = (e[t - 1] ** 2, h[t - 1]) if t else (m, m)
        h[t] = omega[t] + alpha * a + beta * b
    return h


@pytest.fixture(scope="module")
def data():
    return simulate(1, het=0.6)


# -- regressors of the variance ------------------------------------------
def test_multiplicative_regressor_recomputed(data):
    res = sp.garch("y", data=data, variance_exog="x")
    p = res.params
    e = data["y"].to_numpy() - p["mu"]
    om = np.exp(p["ln_omega"] + p["het:x"] * data["x"].to_numpy())
    h = variance_path(e, om, p["alpha[1]"], p["beta[1]"])
    np.testing.assert_allclose(res.sigma2, h, rtol=1e-12)
    ll = stats.norm.logpdf(e, scale=np.sqrt(h)).sum()
    assert res.log_likelihood == pytest.approx(ll, rel=1e-13)
    assert res.omega == pytest.approx(np.exp(p["ln_omega"]), rel=1e-14)
    # the effect that generated the data, within its 99.9% interval
    assert abs(p["het:x"] - 0.6) < 3.3 * res.std_errors["het:x"]
    # it improves on the nested model
    assert res.log_likelihood > sp.garch("y", data=data).log_likelihood


def test_a_dummy_is_the_same_model_in_both_forms(data):
    """With one 0/1 regressor exp(a + b d) and omega + c d are the same two
    constants, so the maxima coincide."""
    d = data.assign(d=(data["x"] > 0.3).astype(float))
    mul = sp.garch("y", data=d, variance_exog="d")
    add = sp.garch("y", data=d, variance_exog="d", variance_form="additive")
    assert add.log_likelihood == pytest.approx(mul.log_likelihood, abs=1e-8)
    lo, hi = np.exp(mul.params["ln_omega"]), np.exp(
        mul.params["ln_omega"] + mul.params["het:d"]
    )
    assert add.params["omega"] == pytest.approx(lo, rel=1e-4)
    assert add.params["omega"] + add.params["het:d"] == pytest.approx(hi, rel=1e-4)
    # and so do the standard errors: d omega = omega d ln_omega
    assert add.std_errors["omega"] == pytest.approx(
        lo * mul.std_errors["ln_omega"], rel=1e-3
    )


def test_forecast_with_future_regressors(data):
    res = sp.garch("y", data=data, variance_exog="x")
    p, z = res.params, np.array([0.5, -1.0, 2.0])
    e_T, h_T = res.residuals[-1], res.sigma2[-1]
    by_hand = [
        np.exp(p["ln_omega"] + p["het:x"] * z[0])
        + p["alpha[1]"] * e_T**2
        + p["beta[1]"] * h_T
    ]
    for k in (1, 2):
        by_hand.append(
            np.exp(p["ln_omega"] + p["het:x"] * z[k])
            + (p["alpha[1]"] + p["beta[1]"]) * by_hand[-1]
        )
    np.testing.assert_allclose(res.forecast(3, variance_exog=z), by_hand, rtol=1e-12)
    frame = pd.DataFrame({"other": 0.0, "x": z})
    np.testing.assert_allclose(res.forecast(3, variance_exog=frame), by_hand)
    q = res.value_at_risk(0.05, variance_exog=[0.5])
    assert q == pytest.approx(
        p["mu"] + np.sqrt(by_hand[0]) * stats.norm.ppf(0.05), rel=1e-12
    )
    with pytest.raises(MethodIncompatibility, match="future"):
        res.forecast(2)
    with pytest.raises(MethodIncompatibility, match="shape"):
        res.forecast(2, variance_exog=[1.0, 2.0, 3.0])
    with pytest.raises(MethodIncompatibility, match="no variance regressors"):
        sp.garch("y", data=data).forecast(1, variance_exog=[1.0])


def test_bad_variance_regressors(data):
    with pytest.raises(MethodIncompatibility, match="collinear or constant"):
        sp.garch("y", data=data.assign(c=2.0), variance_exog="c")
    with pytest.raises(MethodIncompatibility, match="variance_form"):
        sp.garch("y", data=data, variance_exog="x", variance_form="log")
    gap = data.copy()
    gap.loc[100, "x"] = np.nan
    with pytest.raises(MethodIncompatibility):
        sp.garch("y", data=gap, variance_exog="x")


# -- linear constraints --------------------------------------------------
def test_constraint_equal_to_the_integrated_model():
    y = simulate(4, T=1500, omega=0.02, alpha=0.1, beta=0.89)["y"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # persistence is one by design
        res = sp.garch(
            y,
            linear_constraints="alpha[1] + beta[1] = 1",
            constraints="positive_variance",
        )
    ig = sp.garch(y, model="igarch")
    assert res.log_likelihood == pytest.approx(ig.log_likelihood, abs=1e-8)
    np.testing.assert_allclose(res.std_errors, ig.std_errors, rtol=1e-4)


def test_constraint_equal_to_a_fixed_value():
    y = simulate(5)["y"]
    a = sp.garch(y, linear_constraints="2 * beta[1] - 1 = 0.6")
    b = sp.garch(y, fixed={"beta[1]": 0.8})
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    assert a.params["beta[1]"] == pytest.approx(0.8, abs=1e-14)
    assert a.std_errors["beta[1]"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        a.std_errors[["mu", "omega", "alpha[1]"]],
        b.std_errors[["mu", "omega", "alpha[1]"]],
        rtol=1e-5,
    )
    # one parameter fewer in the information criteria
    assert a.aic == pytest.approx(-2 * a.log_likelihood + 2 * 3)


def test_constraints_that_cannot_be_used():
    y = simulate(5)["y"]
    for text, match in [
        ("alpha[7] = 0.1", "not a parameter"),
        ("alpha[1] * beta[1] = 0.1", "cannot read"),
        ("alpha[1] + 0.1", "exactly one"),
        ("alpha[1] = alpha[1]", "restricts no"),
        (["alpha[1] = 0.1", "alpha[1] = 0.2"], "contradict"),
    ]:
        with pytest.raises(MethodIncompatibility, match=match):
            sp.garch(y, linear_constraints=text)


# -- likelihood conditional on the first observations --------------------
def test_conditional_arch_likelihood():
    y = simulate(6, beta=0.4, alpha=0.4, omega=0.5)["y"].to_numpy()
    res = sp.garch(y, p=0, q=2, presample="conditional")
    p = res.params
    e = y - p["mu"]
    h = p["omega"] + p["alpha[1]"] * e[1:-1] ** 2 + p["alpha[2]"] * e[:-2] ** 2
    ll = stats.norm.logpdf(e[2:], scale=np.sqrt(h)).sum()
    assert res.log_likelihood == pytest.approx(ll, rel=1e-13)
    assert res.n == y.size - 2
    assert res.bic == pytest.approx(-2 * ll + 4 * np.log(y.size - 2))
    with pytest.raises(MethodIncompatibility, match="in_mean"):
        sp.garch(y, in_mean=True, presample="conditional")


# -- unscaled Student t --------------------------------------------------
def test_t_scale_with_infinite_variance():
    y = simulate(7, T=2500, nu=1.7, alpha=0.1, beta=0.6)["y"].to_numpy()
    res = sp.garch(y, dist="t_scale")
    p = res.params
    h = variance_path(
        y - p["mu"], np.full(y.size, p["omega"]), p["alpha[1]"], p["beta[1]"]
    )
    ll = stats.t.logpdf((y - p["mu"]) / np.sqrt(h), p["nu"]) - 0.5 * np.log(h)
    assert res.log_likelihood == pytest.approx(ll.sum(), rel=1e-12)
    truth = {"mu": 0.05, "alpha[1]": 0.1, "beta[1]": 0.6, "nu": 1.7}
    for name, value in truth.items():  # 99.9% intervals
        assert abs(p[name] - value) < 3.3 * res.std_errors[name]
    assert p["nu"] < 2.0
    assert res.persistence == np.inf
    assert res.value_at_risk(0.01) == pytest.approx(
        p["mu"] + np.sqrt(res.forecast(1)[0]) * stats.t.ppf(0.01, p["nu"])
    )
    with pytest.raises(MethodIncompatibility, match="nu"):
        res.forecast(2)


def test_t_scale_is_the_standardised_t_when_the_variance_exists():
    """h = k sigma2 with k = (nu - 2) / nu, so for nu > 2 the two are one
    model. Only the start differs: the mean square starts the scale in one and
    the variance in the other, and that dies out geometrically."""
    y = simulate(8, T=3000, nu=8)["y"]
    a, b = sp.garch(y, dist="t"), sp.garch(y, dist="t_scale")
    k = (a.nu - 2) / a.nu
    # the standardised fit, written as the unscaled model and recomputed
    ll = stats.t.logpdf(a.residuals / np.sqrt(k * a.sigma2), a.nu)
    ll = ll - 0.5 * np.log(k * a.sigma2)
    assert a.log_likelihood == pytest.approx(ll.sum(), rel=1e-12)
    # the unscaled fit is the same point to a tenth of a standard error
    mapped = b.params.copy()
    shrink = (b.nu - 2) / b.nu
    mapped[["omega", "alpha[1]"]] /= shrink
    assert ((mapped - a.params).abs() / a.std_errors).max() < 0.1
    np.testing.assert_allclose(b.sigma2[300:] / shrink, a.sigma2[300:], rtol=0.01)
    assert b.persistence == pytest.approx(a.persistence, abs=3e-3)
    np.testing.assert_allclose(b.forecast(4) / shrink, a.forecast(4), rtol=0.01)


def test_t_scale_is_refused_for_log_and_power_models():
    with pytest.raises(MethodIncompatibility, match="t_scale"):
        sp.garch(simulate(1)["y"], dist="t_scale", model="egarch")


# -- EGARCH / TGARCH information matrix ----------------------------------
@pytest.mark.parametrize("seed, model", [(60, "egarch"), (60, "tgarch")])
def test_numeric_information_warns_at_the_kink_and_exact_does_not_move(
    seed, model, monkeypatch
):
    """In these samples one shock lies within a difference step of zero."""
    y = egarch_series(seed, T=300)
    with pytest.warns(RuntimeWarning, match="kink"):
        num = sp.garch(y, model=model, hessian="numeric")
    assert num.diagnostics["shocks_at_kink"] == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exact = sp.garch(y, model=model, hessian="exact")
        auto = sp.garch(y, model=model)
    # the default takes the exact matrix here and says why
    assert auto.diagnostics["shocks_at_kink"] == 1
    np.testing.assert_allclose(auto.std_errors, exact.std_errors, rtol=1e-6)
    assert exact.log_likelihood == pytest.approx(num.log_likelihood, abs=1e-7)
    # the numerical standard error of mu is far off; the exact one is close to
    # sd / sqrt(T), and for EGARCH to the outer product of the scores
    # (information equality; the model is true here)
    assert abs(num.std_errors["mu"] / exact.std_errors["mu"] - 1) > 0.5
    assert 0.6 < exact.std_errors["mu"] / (y.std() / np.sqrt(y.size)) < 1.1
    if model == "tgarch":
        return
    opg = sp.garch(y, model=model, vce="opg")
    assert abs(opg.std_errors["mu"] / exact.std_errors["mu"] - 1) < 0.1
    monkeypatch.setattr(sd, "_STEP", 2 * sd._STEP)
    wide = sp.garch(y, model=model, hessian="exact")
    np.testing.assert_allclose(wide.std_errors, exact.std_errors, rtol=1e-6)


def test_exact_equals_numeric_away_from_the_kink():
    y = egarch_series(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        num = sp.garch(y, model="egarch", hessian="numeric")
        auto = sp.garch(y, model="egarch")
    np.testing.assert_allclose(auto.std_errors, num.std_errors, rtol=1e-5)
    assert "shocks_at_kink" not in (auto.diagnostics or {})
    exact = sp.garch(y, model="egarch", hessian="exact")
    # what is left is the truncation error of the small-step differences
    np.testing.assert_allclose(auto.std_errors, exact.std_errors, rtol=1e-6)
    with pytest.raises(MethodIncompatibility, match="kink"):
        sp.garch(y, model="garch", hessian="exact")
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.garch(y, model="egarch", hessian="analytic")
