"""predict(new data) after sp.feols with absorbed effects and formula terms.

``y ~ x + I(x**2) | g`` could not be predicted on new data: the design
rebuild handed the whole formula, ``| g`` included, to the formula parser
("unsupported operand type(s) for |"). The absorbed part carries no
coefficient, so the rebuild now uses the slope part only; the estimated
effects enter as an offset, as before. Truth: the same model with the
effects as dummies, ``sp.regress("y ~ ... + C(g)")``, is algebraically
the same fit, so its predictions are the reference (1e-10).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.postestimation._design import _structural_formula


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "w": rng.normal(size=n),
            "g": rng.integers(0, 8, n),
        }
    )
    d["y"] = 1 + d.x + 0.5 * d.x**2 + 0.3 * d.g + rng.normal(size=n)
    return d


NEW = pd.DataFrame({"x": [-1.0, 0.0, 1.5], "w": [0.0, 1.0, 2.0], "g": [0, 3, 7]})


@pytest.mark.parametrize("rhs", ["x + I(x**2)", "x*w", "np.exp(x / 3) + w"])
def test_feols_predict_new_data_equals_the_dummy_regression(panel, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        absorbed = sp.feols(f"y ~ {rhs} | g", data=panel)
        dummies = sp.regress(f"y ~ {rhs} + C(g)", data=panel)
    got = np.asarray(absorbed.predict(NEW), dtype=float)
    want = np.asarray(dummies.predict(NEW), dtype=float)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "formula, want",
    [
        ("y ~ x + I(x**2) | g", "y ~ x + I(x**2)"),
        ("y ~ x | g + h", "y ~ x"),
        ("y ~ I(a | b) + x", "y ~ I(a | b) + x"),  # an operator, not a part
        ("y ~ x | g | d ~ z", "y ~ x + d"),
        ("y ~ 1 | g | d ~ z", "y ~ d"),
        ("y ~ w + (d ~ z)", "y ~ w + d"),
    ],
)
def test_structural_formula_drops_the_absorbed_part(formula, want):
    assert _structural_formula(formula).replace(" ", "") == want.replace(" ", "")
