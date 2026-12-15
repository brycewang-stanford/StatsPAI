"""``sp.panel_system`` and the error-components options of ``sp.xtivreg``:
identities, brute-force GLS, recovery of known parameters, refusals.

The comparison with R ``plm`` is in
``tests/reference_parity/test_panel_system_parity.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, NumericalInstability

CSV = Path(__file__).parent / "reference_parity" / "_fixtures" / "panel_ec_data.csv"
DATA = pd.read_csv(CSV)
UNBALANCED = DATA[DATA["keep"] == 1]
SUR = {"a": ("y1", ["x1", "x2", "w"]), "b": ("y2", ["x3", "x4"])}
SIM = {"a": ("y1", ["x1", "x2", "w"], ["y2"]), "b": ("y2", ["x3", "x4"], ["y1"])}


def _design(g):
    one = np.ones(len(g))
    a = np.column_stack([one, g[["x1", "x2", "w"]]])
    b = np.column_stack([one, g[["x3", "x4"]]])
    Z = np.zeros((2 * len(g), 7))
    Z[: len(g), :4], Z[len(g) :, 4:] = a, b
    return Z, np.r_[g["y1"], g["y2"]]


def test_unbalanced_system_is_gls_with_the_full_covariance():
    fit = sp.panel_system(SUR, UNBALANCED, id="id")
    Se, Su = fit.sigma_e.to_numpy(), fit.sigma_u.to_numpy()
    A, c = np.zeros((7, 7)), np.zeros(7)
    for _, g in UNBALANCED.groupby("id"):
        Z, y = _design(g)
        T = len(g)
        W = np.linalg.inv(np.kron(Se, np.eye(T)) + np.kron(Su, np.ones((T, T))))
        A, c = A + Z.T @ W @ Z, c + Z.T @ W @ y
    np.testing.assert_allclose(fit.params, np.linalg.solve(A, c), rtol=1e-10)
    np.testing.assert_allclose(fit.vcov, np.linalg.inv(A), rtol=1e-9, atol=1e-14)


def test_one_equation_is_ec2sls():
    fit = sp.panel_system({"a": SIM["a"]}, DATA, id="id", instruments=["x3", "x4"])
    one = sp.xtivreg(
        DATA, "y1", ["x1", "x2", "w"], "y2", ["x3", "x4"], id="id", ec2sls=True
    )
    names = list(fit.equations["a"]["params"].index)
    np.testing.assert_allclose(fit.params, one.params[names], rtol=1e-10)
    got = [fit.sigma_e.iloc[0, 0], fit.sigma_u.iloc[0, 0]]
    want = [one.model_info["sigma_e"] ** 2, one.model_info["sigma_u"] ** 2]
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_unrelated_equations_are_fitted_one_by_one():
    """With both covariance matrices diagonal the system separates."""
    known = {"sigma_e": np.diag([2.0, 3.0]), "sigma_u": np.diag([1.0, 4.0])}
    both = sp.panel_system(SUR, UNBALANCED, id="id", **known)
    a = sp.panel_system({"a": SUR["a"]}, UNBALANCED, id="id", sigma_e=2, sigma_u=1)
    b = sp.panel_system({"b": SUR["b"]}, UNBALANCED, id="id", sigma_e=3, sigma_u=4)
    np.testing.assert_allclose(both.params, np.r_[a.params, b.params], rtol=1e-10)


def test_iterated_sur_solves_the_likelihood_equations():
    """On a balanced panel the fixed point is Gaussian ML: the covariance
    matrices are the moments of the residuals and the score is zero."""
    fit = sp.panel_system(SUR, DATA, id="id", iterate=True, tol=1e-12)
    assert fit.converged
    Z, y = _design(DATA)
    E = (y - Z @ fit.params.to_numpy()).reshape(2, -1).T
    means = pd.DataFrame(E).groupby(DATA["id"].to_numpy()).mean().to_numpy()
    dev = E - means[DATA["id"].to_numpy() - 1]
    Se = dev.T @ dev / (40 * 6)
    S1 = 7 * means.T @ means / 40
    np.testing.assert_allclose(fit.sigma_e, Se, rtol=1e-8)
    np.testing.assert_allclose(fit.sigma_e + 7 * fit.sigma_u, S1, rtol=1e-8)
    again = sp.panel_system(
        SUR, DATA, id="id", sigma_e=fit.sigma_e, sigma_u=fit.sigma_u
    )
    np.testing.assert_allclose(again.params, fit.params, rtol=1e-9)


def test_all_instrument_sets_are_gls_without_endogenous_regressors():
    base = sp.panel_system(SUR, DATA, id="id")
    for method in ("bvk", "am"):
        other = sp.panel_system(SUR, DATA, id="id", time="t", inst_method=method)
        np.testing.assert_allclose(other.params, base.params, rtol=1e-9)
        np.testing.assert_allclose(other.std_errors, base.std_errors, rtol=1e-9)


def test_fixed_effects_system_ignores_anything_constant_within_units():
    shifted = DATA.assign(y1=DATA["y1"] + 3.0 * DATA["id"], y2=DATA["y2"] - DATA["id"])
    a = sp.panel_system(SUR, DATA, id="id", model="fe")
    b = sp.panel_system(SUR, shifted, id="id", model="fe")
    assert a.omitted == {"a": ["w"], "b": []}
    assert a.sigma_u is None
    np.testing.assert_allclose(a.params, b.params, rtol=1e-9)


def test_constraints_hold_and_period_dummies_are_allowed():
    fit = sp.panel_system(SUR, DATA, id="id", constraints=["[a]x1 = [b]x3"])
    assert fit.params["a:x1"] == pytest.approx(fit.params["b:x3"], abs=1e-12)
    data = DATA.copy()
    dummies = []
    for k in range(2, 8):
        data[f"t{k}"] = (data["t"] == k).astype(float)
        dummies.append(f"t{k}")
    eqs = {k: (y, x + dummies) for k, (y, x) in SUR.items()}
    with_time = sp.panel_system(eqs, data, id="id")
    assert np.isfinite(with_time.std_errors).all()


def _simulated(seed, n_units, n_periods):
    """``x3`` is correlated with the unit effect, not with the error."""
    rng = np.random.default_rng(seed)
    i = np.repeat(np.arange(n_units), n_periods)
    n = len(i)
    mu = rng.multivariate_normal([0, 0], [[1.5, 0.8], [0.8, 1]], n_units)[i]
    nu = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    x = rng.normal(size=(n, 4)) + 0.5 * rng.normal(size=(n_units, 4))[i]
    x[:, 2] += mu[:, 0]
    e1 = 1 + x[:, 0] - 0.5 * x[:, 1] + mu[:, 0] + nu[:, 0]
    e2 = -0.5 + 0.8 * x[:, 2] + 0.5 * x[:, 3] + mu[:, 1] + nu[:, 1]
    y1 = (e1 + 0.6 * e2) / (1 - 0.18)
    df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"])
    df["id"], df["t"] = i, np.tile(np.arange(n_periods), n_units)
    df["y1"], df["y2"] = y1, e2 + 0.3 * y1
    return df


def test_within_instruments_remove_the_bias_of_a_correlated_instrument():
    df = _simulated(3, 1500, 5)
    eqs = {"a": ("y1", ["x1", "x2"], ["y2"]), "b": ("y2", ["x3", "x4"], ["y1"])}
    truth = np.array([0.6, 1.0, -0.5, 0.3, 0.8, 0.5])
    slopes = ["a:y2", "a:x1", "a:x2", "b:y1", "b:x3", "b:x4"]
    naive = sp.panel_system(eqs, df, id="id")
    z = (naive.params[slopes] - truth) / naive.std_errors[slopes]
    assert np.abs(z).max() > 5  # x3 is not a valid between instrument
    fit = sp.panel_system(
        eqs, df, id="id", within_instruments="x3", random_method="amemiya"
    )
    z = (fit.params[slopes] - truth) / fit.std_errors[slopes]
    assert np.abs(z).max() < 4
    np.testing.assert_allclose(fit.params[slopes], truth, atol=0.05)
    np.testing.assert_allclose(fit.sigma_e, [[1, 0.5], [0.5, 1]], atol=0.08)

    one = dict(y="y1", x=["x1", "x2"], endog="y2", instruments=["x3", "x4"], id="id")
    bad = sp.xtivreg(df, inst_method="baltagi", **one)
    good = sp.xtivreg(df, inst_method="baltagi", within_instruments="x3", **one)
    assert abs(bad.params["y2"] - 0.6) > 5 * bad.std_errors["y2"]
    assert abs(good.params["y2"] - 0.6) < 3 * good.std_errors["y2"]


def test_equation_specific_instruments():
    df = _simulated(8, 1500, 5)
    df["x3"] = np.random.default_rng(0).normal(size=len(df))  # irrelevant, valid
    eqs = {
        "a": ("y1", ["x1", "x2"], ["y2"], ["x4"]),
        "b": ("y2", ["x4"], ["y1"], ["x1", "x2"]),
    }
    fit = sp.panel_system(eqs, df, id="id", model="fe")
    assert fit.method == "FE-3SLS"
    assert fit.params["a:y2"] == pytest.approx(0.6, abs=4 * fit.std_errors["a:y2"])
    assert fit.overid["df"] == 1


def test_robust_variance_is_the_cluster_sandwich():
    fit = sp.panel_system(SUR, UNBALANCED, id="id", vce="robust")
    plain = sp.panel_system(SUR, UNBALANCED, id="id")
    Se, Su = plain.sigma_e.to_numpy(), plain.sigma_u.to_numpy()
    b, meat = plain.params.to_numpy(), np.zeros((7, 7))
    for _, g in UNBALANCED.groupby("id"):
        Z, y = _design(g)
        T = len(g)
        W = np.linalg.inv(np.kron(Se, np.eye(T)) + np.kron(Su, np.ones((T, T))))
        s = Z.T @ W @ (y - Z @ b)
        meat += np.outer(s, s)
    V = plain.vcov.to_numpy()
    want = V @ meat @ V * 40 / 39
    np.testing.assert_allclose(fit.vcov, want, rtol=1e-8, atol=1e-13)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"model": "pooling"}, "model must be"),
        ({"inst_method": "am"}, "needs time"),
        ({"sigma_e": np.eye(2)}, "needs sigma_u"),
        ({"within_instruments": "nope"}, "nope"),
        ({"within_instruments": {"c": ["x1"]}}, "unknown equations"),
        ({"within_instruments": "x1", "inst_method": "bvk"}, "mixes them"),
    ],
)
def test_refusals(options, message):
    with pytest.raises(MethodIncompatibility, match=message):
        sp.panel_system(SUR, DATA, id="id", **options)


def test_shares_that_add_up_are_refused():
    data = DATA.assign(s1=DATA["y1"], s2=1 - DATA["y1"])
    eqs = {"one": ("s1", ["x1"]), "two": ("s2", ["x1"])}
    with pytest.raises(NumericalInstability, match="singular"):
        sp.panel_system(eqs, data, id="id")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"method": "fe", "inst_method": "baltagi"}, "method='re' only"),
        ({"ec2sls": True, "inst_method": "am", "time": "t"}, "ec2sls=True is"),
        ({"nosa": True, "random_method": "nerlove"}, "nosa=True"),
        ({"within_instruments": "x4"}, "G2SLS"),
        ({"inst_method": "bms"}, "needs time"),
        ({"inst_method": "baltagi", "within_instruments": "zz"}, "zz"),
    ],
)
def test_xtivreg_refusals(options, message):
    with pytest.raises((MethodIncompatibility, KeyError), match=message):
        sp.xtivreg(DATA, "y1", ["x1", "x2"], "y2", ["x3", "x4"], id="id", **options)


def test_amemiya_macurdy_needs_a_balanced_panel():
    with pytest.raises(MethodIncompatibility, match="balanced"):
        sp.xtivreg(
            UNBALANCED,
            "y1",
            ["x1", "x2"],
            "y2",
            ["x3", "x4"],
            id="id",
            time="t",
            inst_method="am",
        )


def test_summary_names_the_estimator():
    text = sp.panel_system(SIM, DATA, id="id").summary()
    assert "EC3SLS" in text and "Covariance of the unit effects" in text
