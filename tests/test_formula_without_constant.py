"""``y ~ x - 1`` is refused where the estimator always has a constant.

Until 1.67.0 these functions read the names of the regressors only and
returned the fit *with* the constant. R fits the model without it
(``quantreg::rq(y ~ x - 1)``, ``survreg(... ~ x - 1)``), and so does Stata
with ``noconstant``, so the result was that of another model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.utils import _drops_intercept


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=n) + 1
    y = 1 + x + rng.normal(size=n)
    count = rng.poisson(np.exp(0.3 + 0.4 * x))
    return pd.DataFrame(
        {
            "x": x,
            "z": rng.normal(size=n),
            "y": y,
            "id": np.repeat(np.arange(40), 10),
            "case": np.repeat(np.arange(200), 2),
            "alt": np.tile([0, 1], 200),
            "chosen": np.tile([0, 1], 200),
            "group": rng.integers(0, 3, n),
            "order": np.digitize(y, [1, 2.5]),
            "floor": np.floor(y),
            "ceil": np.ceil(y),
            "count": count,
            "t": rng.exponential(np.exp(0.3 * x)),
            "event": 1,
        }
    )


CALLS = {
    "tobit": ("y ~ x", {"ll": 0.0}),
    "truncreg": ("y ~ x", {"ll": -50.0}),
    "gologit": ("order ~ x", {}),
    "mlogit": ("group ~ x", {}),
    "qreg": ("y ~ x", {}),
    "intreg": ("floor + ceil ~ x", {}),
    "tpoisson": ("count ~ x", {}),
    "tnbreg": ("count ~ x", {}),
    "xtnbreg": ("count ~ x", {"entity": "id"}),
    "survreg": ("t + event ~ x", {}),
    "zip_model": ("count ~ x", {}),
    "zinb": ("count ~ x", {}),
    "hurdle": ("count ~ x", {}),
    "rreg": ("y ~ x", {}),
    "bayes_recurrent": ("t + event ~ x", {"id": "id"}),
    "hevlogit": ("chosen ~ x", {"group": "case", "alt": "alt"}),
}


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("ending", [" - 1", " + 0"])
def test_formula_without_a_constant_is_refused(df, name, ending):
    formula, options = CALLS[name]
    with pytest.raises(sp.MethodIncompatibility, match="removes the constant") as err:
        getattr(sp, name)(formula=formula + ending, data=df, **options)
    assert err.value.diagnostics == {"formula": formula + ending}


def test_the_zero_part_of_a_hurdle_formula_is_read_too(df):
    with pytest.raises(sp.MethodIncompatibility, match="removes the constant"):
        sp.hurdle("count ~ x | z - 1", data=df)


@pytest.mark.parametrize(
    "terms, dropped",
    [
        ("x - 1", True),
        ("0 + x", True),
        ("-1 + x", True),
        ("x+0", True),
        ("x - 1 + 1", False),
        ("x - 0", False),
        ("1 + x", False),
        ("I(x - 1)", False),
        ("np.log(x + 1) + C(g, Treatment(0))", False),
        ("I(x - 1) - 1", True),
        ("x1 + x0", False),
    ],
)
def test_which_terms_drop_the_constant(terms, dropped):
    # R: attr(terms(y ~ <terms>), "intercept") == 0
    assert _drops_intercept(terms) is dropped


def test_a_shifted_regressor_is_still_a_formula(df):
    plain = sp.qreg("y ~ x", data=df)
    shifted = sp.qreg("y ~ I(x - 1)", data=df)
    # y = a + b x = (a + b) + b (x - 1)
    assert shifted.params.iloc[1] == pytest.approx(plain.params.iloc[1], abs=1e-8)
    assert shifted.params.iloc[0] == pytest.approx(plain.params.sum(), abs=1e-8)


def test_rreg_names_the_column_with_infinite_values(df):
    bad = df.copy()
    bad.loc[3, "x"] = np.inf
    with pytest.raises(sp.DataInsufficient, match=r"'x' \(1\)"):
        sp.rreg(bad, y="y", x=["z", "x"])
