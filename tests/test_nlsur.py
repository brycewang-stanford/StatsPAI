"""``sp.nlsur``: linear special cases, invariances and refused calls."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(8)
    n = 300
    x, z, e, v = rng.normal(size=(4, n))
    s = 0.3 + 0.1 * np.tanh(x) + 0.02 * e
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "y1": 1 + 0.5 * x + e,
            "y2": 2 - 0.3 * x + 0.8 * z + 0.6 * e + v,
            "m": np.exp(0.2 + 0.4 * x) + e,
            "s1": s,
            "s2": 1 - s,
            "g": np.arange(n) % 30,
        }
    )


def test_one_equation_is_nonlinear_least_squares(df):
    fit = sp.nlsur(["m ~ exp({a} + {b}*x)"], df, method="nls")
    ref = sp.nls("m ~ exp({a} + {b}*x)", df)
    np.testing.assert_allclose(fit.params, ref.params[fit.params.index], rtol=1e-7)


def test_same_regressors_give_least_squares_by_equation(df):
    """Zellner: with identical regressors GLS is OLS."""
    fit = sp.nlsur(["y1 ~ {a0} + {a1}*x", "y2 ~ {b0} + {b1}*x"], df)
    for y, names in (("y1", ["a0", "a1"]), ("y2", ["b0", "b1"])):
        ols = sp.regress(f"{y} ~ x", df).params
        np.testing.assert_allclose(fit.params[names], ols, rtol=1e-8)


def test_linear_system_is_sureg(df):
    fit = sp.nlsur(["y1 ~ {a: x _cons}", "y2 ~ {b: x z _cons}"], df)
    ref = sp.sureg({"y1": ("y1", ["x"]), "y2": ("y2", ["x", "z"])}, df)
    ours = fit.params[["a_cons", "a_x", "b_cons", "b_x", "b_z"]]
    np.testing.assert_allclose(np.sort(ours), np.sort(ref.params), rtol=1e-7)


def test_iterated_fit_is_the_gaussian_maximum(df):
    eqs = ["m ~ exp({a} + {b}*x)", "y2 ~ {c} + {b}*x + {d}*z"]
    two, many = (sp.nlsur(eqs, df, method=k) for k in ("fgnls", "ifgnls"))
    assert many.loglik >= two.loglik
    np.testing.assert_allclose(many.sigma, many.residual_cov, rtol=1e-6)


def test_units_of_an_outcome_do_not_matter(df):
    a = sp.nlsur(["m ~ exp({a} + {b}*x)", "y2 ~ {c} + {d}*z"], df)
    b = sp.nlsur(
        ["m ~ exp({a} + {b}*x)", "y2 ~ {c} + {d}*z"], df.assign(y2=df["y2"] * 1e4)
    )
    np.testing.assert_allclose(b.params["b"], a.params["b"], rtol=1e-7)
    np.testing.assert_allclose(b.params["d"], a.params["d"] * 1e4, rtol=1e-7)
    np.testing.assert_allclose(b.std_errors["d"], a.std_errors["d"] * 1e4, rtol=1e-6)


def test_reported_tables(df):
    fit = sp.nlsur(["y1 ~ {a0} + {a1}*x", "y2 ~ {b0} + {b1}*z"], df, cluster="g")
    assert fit.vce == "cluster"
    resid = fit.residuals.to_numpy()
    np.testing.assert_allclose(fit.residual_cov, resid.T @ resid / len(df), rtol=1e-10)
    assert "y2" in fit.summary()
    assert list(fit.tidy()["term"]) == ["a0", "a1", "b0", "b1"]


def test_shares_that_add_up_are_refused(df):
    with pytest.raises(NumericalInstability, match="singular"):
        sp.nlsur(["s1 ~ {a} + {b}*x", "s2 ~ {c} + {d}*x"], df)


@pytest.mark.parametrize(
    "eqs, kw, error, text",
    [
        (["y1 ~ {a}", "y2 ~ {b}"], {"method": "gls"}, MethodIncompatibility, "method"),
        (["y1 ~ {a}", "y1 ~ {b}"], {}, MethodIncompatibility, "two equations"),
        (["y1 ~ {a}", "y2 ~ {b}"], {"cluster": "q"}, ColumnNotFound, "q"),
        (["y1 ~ {a}", "y2 ~ {b}"], {"start": {"k": 1}}, MethodIncompatibility, "k"),
        (
            ["y1 ~ {a}", "y2 ~ {b}"],
            {"start": [1.0, 2.0, 3.0]},
            MethodIncompatibility,
            "starting",
        ),
        (
            ["y1 ~ {a}*{b}", "y2 ~ {c}"],
            {"start": 1.0},
            NumericalInstability,
            "identified",
        ),
    ],
)
def test_refused_calls(df, eqs, kw, error, text):
    with pytest.raises(error, match=text):
        sp.nlsur(eqs, df, **kw)


def test_too_few_rows(df):
    with pytest.raises(DataInsufficient):
        sp.nlsur(["y1 ~ {a} + {b}*x", "y2 ~ {c} + {d}*z"], df.head(2))
