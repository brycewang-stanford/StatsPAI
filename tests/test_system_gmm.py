"""sp.gmm_system, constrained 3SLS and declared weights of sp.gmm: algebraic
identities and refusals (Stata comparison in reference_parity)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import IdentificationFailure, MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 300
    d = pd.DataFrame(rng.normal(size=(n, 5)), columns=["x1", "x2", "z1", "z2", "z3"])
    e = rng.normal(size=(n, 2)) @ np.array([[1.0, 0.6], [0.0, 0.8]])
    d["p"] = 0.6 * d.z1 + 0.5 * d.z2 + 0.4 * d.z3 + 0.5 * e[:, 0] + rng.normal(size=n)
    d["y1"] = 1 + 0.5 * d.p + 0.4 * d.x1 + e[:, 0]
    d["y2"] = -0.5 + 0.5 * d.p + 0.5 * d.x2 - 0.2 * d.x1 + 2 * e[:, 1]
    d["g"] = np.repeat(np.arange(50), 6)
    return d


Z = ["x1", "x2", "z1", "z2", "z3"]
EQ = {"a": ("y1", ["x1"], ["p"]), "b": ("y2", ["x2", "x1"], ["p"])}


@pytest.mark.parametrize("constraints", [None, ["[a]p = [b]p", "[b]x2 = 0.5"]])
def test_common_instruments_and_homoskedastic_weight_are_3sls(data, constraints):
    a = sp.gmm_system(EQ, data, Z, wmatrix="unadjusted", constraints=constraints)
    b = sp.three_sls(EQ, data, instruments=Z, constraints=constraints)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-9)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-9, atol=1e-14)


def test_just_identified_system_is_2sls_by_equation(data):
    """With as many instruments as coefficients no weight matters."""
    eq = {"a": ("y1", ["x1"], ["p"], ["z1"]), "b": ("y2", ["x2"], ["p"], ["z2"])}
    m = sp.gmm_system(eq, data)
    for name, y, x, z in (("a", "y1", "x1", "z1"), ("b", "y2", "x2", "z2")):
        one = np.ones(len(data))
        W = np.column_stack([data[x], data["p"], one])
        V = np.column_stack([data[x], data[z], one])
        beta = np.linalg.solve(V.T @ W, V.T @ data[y])
        got = m.params[[f"{name}:{x}", f"{name}:p", f"{name}:Intercept"]]
        np.testing.assert_allclose(got, beta, rtol=1e-9)
    assert m.j_df == 0


def test_constraint_holds_and_costs_one_degree(data):
    eq = {
        "a": ("y1", ["x1"], ["p"], ["z1", "z2"]),
        "b": ("y2", ["x2", "x1"], ["p"], ["z2", "z3"]),
    }
    free = sp.gmm_system(eq, data)
    tied = sp.gmm_system(eq, data, constraints="[a]p = [b]p")
    assert tied.params["a:p"] == pytest.approx(tied.params["b:p"], rel=1e-12)
    assert tied.j_df == free.j_df + 1 == 3


def test_gmm_system_refusals(data):
    with pytest.raises(IdentificationFailure, match="gmm_system"):
        sp.gmm_system({"a": ("y1", ["x1"], ["p"], [])}, data)
    with pytest.raises(MethodIncompatibility, match="cluster"):
        sp.gmm_system(EQ, data, Z, wmatrix="cluster")
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.gmm_system(EQ, data, Z, method="three")


def test_constrained_3sls_unrestricted_limit(data):
    """A constraint the free estimate already satisfies changes nothing."""
    free = sp.three_sls(EQ, data, instruments=Z)
    value = repr(float(free.params["a:x1"]))
    tied = sp.three_sls(EQ, data, instruments=Z, constraints=f"[a]x1 = {value}")
    np.testing.assert_allclose(tied.params, free.params, rtol=1e-9)
    assert tied.std_errors["a:x1"] == pytest.approx(0.0, abs=1e-8)


def _sur_moments(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    Y = data[["y1", "y2"]].to_numpy()

    def g(t, _):
        e = Y - X @ t.reshape(2, 3).T
        return np.hstack([X * e[:, [0]], X * e[:, [1]]])

    e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    W = np.linalg.inv(np.kron(e.T @ e / len(X), X.T @ X / len(X)))
    return g, W, np.ones(6) * 0.1


def test_declared_efficient_weight_is_the_sur_covariance(data):
    g, W, start = _sur_moments(data)
    kw = dict(theta0=start, data=data, W=W, method="onestep", se="unadjusted")
    with pytest.warns(UserWarning, match="weight_is_efficient"):
        sp.gmm(g, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.gmm(g, weight_is_efficient=True, **kw)
    ref = sp.sureg({"a": ("y1", ["x1", "x2"]), "b": ("y2", ["x1", "x2"])}, data=data)
    order = [f"{e}:{v}" for e in "ab" for v in ("Intercept", "x1", "x2")]
    np.testing.assert_allclose(m.params, ref.params[order], rtol=1e-5)
    np.testing.assert_allclose(m.std_errors, ref.std_errors[order], rtol=1e-5)


def test_weight_is_efficient_needs_a_weight(data):
    g, W, start = _sur_moments(data)
    with pytest.raises(MethodIncompatibility, match="weight_is_efficient"):
        sp.gmm(g, theta0=start, data=data, weight_is_efficient=True)


def test_tidy_and_summary(data):
    m = sp.gmm_system(EQ, data, Z)
    tab = m.tidy(conf_level=0.9)
    assert list(tab["equation"].unique()) == ["a", "b"]
    half = (tab["conf_high"] - tab["conf_low"]) / 2
    np.testing.assert_allclose(half, 1.6448536269514722 * tab["std_error"], rtol=1e-9)
    assert "J" in m.summary()
