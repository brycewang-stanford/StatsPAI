"""predict(data=new) after sp.feols with a stateful transform and ``| fe``.

pyfixest fits these formulas; the transforms (``poly``, ``center``,
``scale``, ``bs``) memorise the estimation sample. New rows have to be
evaluated with that state. Truth here is an OLS with explicit dummies on a
hand-built design (same column space, so the same fitted function).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(20261209)
    n = 400
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "w": rng.normal(size=n),
            "g": rng.integers(0, 8, n),
        }
    )
    d["y"] = 1 + d.x + 0.5 * d.x**2 - 0.4 * d.w + 0.3 * d.g + rng.normal(size=n)
    new = d.sample(40, random_state=3).copy()
    # rows the fit never saw: a transform memorised on them would differ
    new["x"] = 0.6 * new["x"] + 0.2
    new["w"] = new["w"] + 1.0
    return d, new


def _dummy_ols_prediction(d, new, columns):
    """OLS of y on ``columns(frame)`` plus a dummy per level of g."""

    def design(frame):
        dummies = (frame["g"].to_numpy()[:, None] == np.arange(8)[None, :]).astype(
            float
        )
        return np.column_stack([columns(frame), dummies])

    beta, *_ = np.linalg.lstsq(design(d), d["y"].to_numpy(), rcond=None)
    return design(new) @ beta


def _fit(formula, d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.feols(formula, data=d)


def test_poly_with_absorbed_effects_predicts_new_rows(panel):
    d, new = panel
    got = np.asarray(_fit("y ~ poly(x, 2) | g", d).predict(data=new)).ravel()
    # an orthogonal quadratic basis spans {x, x^2}
    want = _dummy_ols_prediction(
        d, new, lambda f: np.column_stack([f["x"], f["x"] ** 2])
    )
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)


def test_center_and_scale_use_the_fit_sample_moments(panel):
    d, new = panel
    mean, sd = d["x"].mean(), d["x"].std(ddof=1)
    for call, column in (
        ("center(x)", lambda f: f["x"] - mean),
        ("scale(x)", lambda f: (f["x"] - mean) / sd),
    ):
        result = _fit(f"y ~ {call} + w | g", d)
        got = np.asarray(result.predict(data=new)).ravel()
        want = _dummy_ols_prediction(
            d, new, lambda f, column=column: np.column_stack([column(f), f["w"]])
        )
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)
        # the slope is on the fit-sample scale: centring on the new rows
        # would move every prediction by slope * (mean(new x) - mean)
        shift = abs(float(result.params.iloc[0])) * abs(new["x"].mean() - mean)
        assert shift > 1e-3


def test_new_rows_reproduce_the_fitted_values_on_the_fit_rows(panel):
    d, _ = panel
    result = _fit("y ~ bs(x, df=4) + w | g", d)
    rows = d.iloc[10:60]
    got = np.asarray(result.predict(data=rows.copy())).ravel()
    fitted = np.asarray(result.predict()).ravel()[10:60]
    # pyfixest solves the effects iteratively (its fixef tolerance)
    np.testing.assert_allclose(got, fitted, rtol=0, atol=1e-5)


def test_spline_outside_its_boundary_knots_is_refused(panel):
    d, new = panel
    result = _fit("y ~ bs(x, df=4) | g", d)
    far = new.copy()
    far["x"] = far["x"] + 50.0
    with pytest.raises(MethodIncompatibility):
        result.predict(data=far)
