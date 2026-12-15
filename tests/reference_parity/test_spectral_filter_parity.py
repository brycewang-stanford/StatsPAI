"""``sp.lagged_regression`` and ``sp.extract_signal`` against astsa 2.5
(``LagReg``, ``SigExtract``).

Fixture: ``_fixtures/_generate_spectral_filter.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "spectral_filter_astsa.json").read_text(
        "utf-8"
    )
)
X, Y = np.array(REF["data"]["x"]), np.array(REF["data"]["y"])


@pytest.mark.parametrize(
    "key, options",
    [
        ("all", {"spans": (3, 3), "n_terms": 20}),
        ("cut", {"spans": 9, "n_terms": 24, "threshold": 0.2}),
    ],
)
def test_lag_coefficients_and_fit_equal_lagreg(key, options):
    ref = REF["lag"][key]
    res = sp.lagged_regression(Y, X, ends="astsa", **options)
    assert list(res.coefficients.index) == ref["lag"]
    np.testing.assert_allclose(res.coefficients, ref["beta"], atol=1e-12)
    # LagReg returns the fitted part of the sample only. For ts objects it pairs
    # the output of period t with the prediction for t - 1 (astsa 2.5), and so
    # overstates the mean squared error
    size = ref["n_fit"]
    assert res.fitted.notna().sum() == size + 1
    first = int(np.flatnonzero(np.isclose(Y, ref["output"][0], atol=1e-12))[0])
    assert first == max(res.used) + 1
    np.testing.assert_allclose(Y[first : first + size], ref["output"], atol=1e-12)
    np.testing.assert_allclose(
        res.fitted.iloc[first - 1 : first + size - 1], ref["fit"], atol=1e-11
    )
    theirs = np.mean((np.array(ref["output"]) - np.array(ref["fit"])) ** 2)
    mine = np.nanmean((Y - res.fitted.to_numpy()) ** 2)
    assert res.mse == pytest.approx(mine, rel=1e-12)
    assert mine < 0.7 * theirs


@pytest.mark.parametrize(
    "key, m, top",
    [("low", 20, 0.11), ("wide", 50, 0.25)],
)
def test_filter_and_filtered_series_equal_sigextract(key, m, top):
    ref = REF["signal"][key]
    res = sp.extract_signal(Y, (0, top), n_terms=m, keep_zero=False)
    weights = res.weights.loc[ref["s"]]
    np.testing.assert_allclose(weights, ref["a"], atol=1e-13)
    theirs = np.array(
        [np.nan if v in (None, "NA") else v for v in ref["filtered"]], dtype=float
    )
    np.testing.assert_allclose(res.signal, theirs, atol=1e-12)
