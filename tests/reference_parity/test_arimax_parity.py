"""``sp.arimax`` and ``sp.arima_outliers`` against the R package TSA 1.3.1.

Fixture: ``_fixtures/_generate_arimax.R`` (simulated series and R's
``AirPassengers``). TSA is restarted until its likelihood stops rising.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "arimax_tsa.json").read_text("utf-8"))
N = 160
D = pd.DataFrame({k: REF["data"][k] for k in ("y", "x", "cy")})
D["pulse"] = (np.arange(N) == 89).astype(float)
D["y0"] = D["y"] - 10
# TSA drops the first q observations of a model with a numerator of order q
D["y_from_2"] = D["y"].where(D.index > 0)
W = pd.DataFrame(
    {"w": REF["data"]["w"]}, index=pd.period_range("1949-01", periods=144, freq="M")
)

# name: (call, TSA names -> ours)
MODELS = {
    "two_inputs": (
        lambda: sp.arimax(
            "y_from_2", (1, 0, 1), data=D, transfer={"x": (1, 1), "pulse": (1, 0)}
        ),
        "ar.L1 ma.L1 const x:delta1 x:omega0 x:omega1 pulse:delta1 pulse:omega0",
    ),
    "denominator": (
        lambda: sp.arimax("y", (1, 0, 0), data=D, transfer={"x": (1, 0)}),
        "ar.L1 const x:delta1 x:omega0",
    ),
    "denominator2": (
        lambda: sp.arimax("y", (1, 0, 0), data=D, transfer={"x": (2, 0)}),
        "ar.L1 const x:delta1 x:delta2 x:omega0",
    ),
    "pulse": (
        lambda: sp.arimax("y", (1, 0, 0), data=D, transfer={"pulse": (1, 0)}),
        "ar.L1 const pulse:delta1 pulse:omega0",
    ),
    "io": (
        lambda: sp.arimax("y0", (1, 0, 1), data=D, innovation_outliers=[39], trend="n"),
        "ar.L1 ma.L1 IO.39",
    ),
    "io_differenced": (
        lambda: sp.arimax("cy", (0, 1, 1), data=D, innovation_outliers=[39]),
        "ma.L1 IO.39",
    ),
    "seasonal": (
        lambda: sp.arimax(
            "w",
            (0, 1, 1),
            (0, 1, 1, 12),
            data=W,
            interventions={"P": ("pulse", "1957-04")},
            transfer={"P": [(0, 0), (1, 0)]},
        ),
        "ma.L1 ma.S.L12 P:omega0 P#2:delta1 P#2:omega0",
    ),
}
DIFFERENCED = {"io_differenced", "seasonal"}


@pytest.mark.parametrize("key", sorted(MODELS))
def test_arimax_matches_tsa(key):
    call, names = MODELS[key]
    res, ref = call(), REF["fits"][key]
    b = pd.Series(ref["coef"], index=names.split())
    se = pd.Series(ref["se"], index=b.index)
    # the same likelihood function: evaluated at TSA's own estimates. R gives
    # the level of a differenced series a N(0, 1e6 sigma2) prior, not a
    # diffuse one, which moves its log likelihood by up to 3e-5 here.
    tol = 5e-5 if key in DIFFERENCED else 1e-10
    assert res._loglik_at(b) == pytest.approx(ref["loglik"], abs=tol)
    assert res.log_likelihood >= res._loglik_at(b) - 1e-12
    assert res.sigma2 == pytest.approx(ref["sigma2"], rel=2e-5)
    # what TSA reports: its search stops within 1e-4 of a standard error of
    # the maximum and its standard errors come from one coarse difference
    # (wrong for the moving-average terms of the seasonal model)
    gap = ((res.params[b.index] - b) / se).abs()
    assert gap.max() < 1e-4
    se_tol = 0.02 if key == "seasonal" else 1e-4
    np.testing.assert_allclose(res.std_errors[b.index], se, rtol=se_tol)


@pytest.mark.parametrize("key", sorted(MODELS))
def test_arimax_equals_the_maximum_of_tsas_likelihood(key):
    """TSA's own likelihood function taken to its maximum by Newton steps on
    extrapolated differences, and its Hessian there (``polish`` in the
    generator); the differenced models on the differenced series."""
    call, names = MODELS[key]
    res, ref = call(), REF["polished"][key]
    b = pd.Series(ref["coef"], index=names.split())
    se = pd.Series(ref["se"], index=b.index)
    assert res.log_likelihood == pytest.approx(ref["loglik"], abs=1e-10)
    assert ((res.params[b.index] - b) / se).abs().max() < 1e-6
    np.testing.assert_allclose(res.std_errors[b.index], se, rtol=1e-6)


def test_seasonal_standard_errors_with_the_denominator_fixed():
    # with delta held at its estimate, stats::arima and TSA::arimax (R 4.5)
    # agree on these standard errors, taken with one coarse difference; with
    # extrapolated ones (fixture) R's are ours. TSA's joint fit reports 0.0902
    # and 0.0728 for ma1 and sma1, below the values with delta known, which no
    # positive definite information matrix can give
    r_fixed = {
        "ma.L1": 0.09161919,
        "ma.S.L12": 0.07297317,
        "P:omega0": 0.04607729,
        "P#2:omega0": 0.05061506,
    }
    res = MODELS["seasonal"][0]()
    info = pd.DataFrame(
        np.linalg.inv(res.vcov), index=res.vcov.index, columns=res.vcov.index
    )
    sub = info.loc[list(r_fixed), list(r_fixed)]
    se = np.sqrt(np.diag(np.linalg.inv(sub)))
    np.testing.assert_allclose(se, list(r_fixed.values()), rtol=2e-5)
    tight = json.loads((FIX / "ts_spatial_tight_R.json").read_text(encoding="utf-8"))
    tight = tight["arima"]["transfer_delta_fixed"]
    np.testing.assert_allclose(se, tight["se"], rtol=1e-6)
    joint = REF["fits"]["seasonal"]["se"]
    assert joint[0] < r_fixed["ma.L1"] and joint[1] < r_fixed["ma.S.L12"]
    assert (res.std_errors[list(r_fixed)] >= se * (1 - 1e-6)).all()


def _fit(y, order, trend):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(y, order=order, trend=trend)


def _compare(out, ref):
    """TSA lists periods (from 1) and statistics of each kind separately."""
    for kind, stat in (("ao", "lambda2"), ("io", "lambda1")):
        found = ref[kind] or {"ind": [], stat: []}
        mine = out.statistics[f"{kind}_stat"]
        hit = np.flatnonzero(mine.abs() > out.critical)
        np.testing.assert_array_equal(hit + 1, np.atleast_1d(found["ind"]))
        np.testing.assert_allclose(
            mine.iloc[hit], np.atleast_1d(found[stat]), rtol=1e-6
        )


@pytest.mark.parametrize("scale", ["robust", "ml"])
def test_outlier_statistics_match_tsa(scale):
    for model, order in (("ar1", (1, 0, 0)), ("arma11", (1, 0, 1))):
        out = sp.arima_outliers(_fit(D["y"], order, "c"), scale=scale)
        _compare(out, REF["outliers"][model][scale])


def test_tsa_leaves_the_differencing_out():
    # TSA on cy ~ ARIMA(0,1,1) reports lambda2 = 3.83334 at period 40: the
    # additive statistic of the differenced series (which starts at period 2)
    ref = REF["outliers"]["ima"]["ml"]["ao"]
    diff = np.diff(D["cy"].to_numpy())
    out = sp.arima_outliers(_fit(diff, (0, 0, 1), "n"), scale="ml")
    assert ref["ind"] == 40
    assert out.outliers.index.tolist() == [38]
    assert out.outliers["statistic"].iloc[0] == pytest.approx(ref["lambda2"], rel=1e-6)
