"""``sp.arima(boundary="adopt")``: the maximum with a moving-average root on
the unit circle, where Stata's ``arima`` stops (Pfaff, npext unemployment)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_DATA = json.loads(
    (Path(__file__).parent / "fixtures" / "book_dec08_arima" / "series.json").read_text(
        encoding="utf-8"
    )
)
Y = np.asarray(_DATA["npext"], dtype=float)


def _fit(y, order, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the unit-root warning is asserted elsewhere
        return sp.arima(y, order=order, **kw)


def test_boundary_maximum_is_statas_answer():
    # Stata 18 MP: arima y, arima(3,0,2) vce(oim)
    #   e(ll) = -44.0325788047; e(b) and the standard errors below
    res = _fit(Y, (3, 0, 2), boundary="adopt", vce="oim")
    assert res.log_likelihood == pytest.approx(-44.0325788047, abs=1e-8)
    b = [1.72294174, 1.20744058, 0.0275116394, -0.311687571, -0.227684447, -0.772315447]
    # the likelihood is flat to 1e-9 over 1e-6 in the coefficients
    np.testing.assert_allclose(res.params.to_numpy()[:6], b, atol=3e-6)
    assert np.sqrt(res.params["sigma2"]) == pytest.approx(0.370721759, abs=1e-6)
    se = [
        0.026049658,
        0.1610530108,
        0.2837082383,
        0.1490350594,
        0.1163254018,
        0.1151329233,
    ]
    # two numerical Hessians (the 1e-3 convention of the arima parity tests)
    np.testing.assert_allclose(res.se.to_numpy()[:6], se, rtol=1e-3)
    inner = res.model_info["interior_maximum"]
    # R: arima(y, order = c(3,0,2), method = "ML")$loglik = -47.16349
    assert inner["log_likelihood"] == pytest.approx(-47.16349, abs=1e-5)
    assert "boundary_maximum" not in res.model_info
    default = _fit(Y, (3, 0, 2))
    assert default.log_likelihood == pytest.approx(inner["log_likelihood"], abs=1e-9)


def test_adopt_changes_nothing_without_a_higher_boundary_maximum():
    rng = np.random.default_rng(3)
    e = rng.normal(size=301)
    y = np.zeros(301)
    for t in range(1, 301):
        y[t] = 0.7 * y[t - 1] + e[t] + 0.4 * e[t - 1]
    a, b = _fit(y, (1, 0, 1)), _fit(y, (1, 0, 1), boundary="adopt")
    assert "boundary_maximum" not in a.model_info
    assert "interior_maximum" not in b.model_info
    np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())


def test_boundary_option_is_checked():
    for kw in (
        dict(order=(1, 0, 1), boundary="stata"),
        dict(auto=True, boundary="adopt"),
        dict(order=(1, 0, 1), method="css", boundary="adopt"),
    ):
        with pytest.raises(MethodIncompatibility):
            sp.arima(Y, **kw)
