"""Book problem reports of 2026-12-05 on ``sp.regress`` and its result.

* causalml-book A1 / Baum A1: a continuous dependence among three or more
  columns (a B-spline basis summing to the intercept) is omitted, and the
  fit is the least-squares fit of the identified columns.
* causalml-book A2 / Clarke A0: a non-finite standard error on a fit with
  omitted columns no longer raises ``TypeError: unhashable type 'dict'``.
* Dogan 8, Clarke B2, Brooks 4, Imai B7: ``residuals`` / ``fitted_values``
  / ``vcov`` stay methods; using one uncalled as data says so.
* Dogan 12: ``sp.rolling`` counts complete observations.

The R ``sandwich`` parity of the kernel HAC and CR0 options is in
``tests/reference_parity/test_regress_kernel_hac_R_parity.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline

import statspai as sp
from statspai.core.results import EconometricResults
from statspai.exceptions import MethodIncompatibility, NumericalInstability


def _bspline_frame() -> pd.DataFrame:
    # the Baum A1 design: a cubic B-spline basis with 3 interior knots
    # (7 columns that sum to one) plus the intercept
    rng = np.random.default_rng(0)
    n = 200
    x = rng.uniform(0, 10, n)
    y = np.sin(x) + rng.normal(size=n)
    t = np.r_[[x.min()] * 4, [2.5, 5, 7.5], [x.max()] * 4]
    B = BSpline.design_matrix(x, t, 3).toarray()
    d = pd.DataFrame(B, columns=[f"b{j}" for j in range(1, 8)])
    d["y"] = y
    return d


BSPLINE = "y ~ b1 + b2 + b3 + b4 + b5 + b6 + b7"


def test_bspline_basis_with_intercept_omits_the_last_column():
    d = _bspline_frame()
    with pytest.warns(UserWarning, match="b7 omitted because of collinearity"):
        r = sp.regress(BSPLINE, data=d)
    assert [o["variable"] for o in r.model_info["omitted"]] == ["b7"]
    # Stata 18 on the same data (import delimited ..., asdouble):
    #   regress y b1-b7  -> rank 7, e(r2) = 0.359224034592276
    #   regress y b1-b6  -> _b[_cons] -0.981154809094, _b[b1] 0.754417768872,
    #                       _se[_cons] 0.374747766671, _se[b6] 0.740728737229
    # (Stata itself omits b3 there; which member goes is a convention, the
    # fit is the same.) Tolerance: Stata printed 12 decimals.
    assert r.r2 == pytest.approx(0.359224034592276, rel=1e-12)
    assert r.params["Intercept"] == pytest.approx(-0.981154809094, abs=1e-11)
    assert r.params["b1"] == pytest.approx(0.754417768872, abs=1e-11)
    assert r.std_errors["Intercept"] == pytest.approx(0.374747766671, abs=1e-11)
    assert r.std_errors["b6"] == pytest.approx(0.740728737229, abs=1e-11)


def test_bspline_collinear_raise_names_the_column():
    with pytest.raises(NumericalInstability, match="'b7'"):
        sp.regress(BSPLINE, data=_bspline_frame(), collinear="raise")


def _three_way(order: str) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 120
    d = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x1", "x2", "x3"])
    # depends on all three: the pairwise / two-column checks miss it
    d["x4"] = d.x1 - 2.0 * d.x2 + 0.5 * d.x3
    d["y"] = 1 + d.x1 + d.x2 + rng.normal(size=n)
    return d


def test_three_way_dependence_fits_the_identified_columns():
    d = _three_way("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.regress("y ~ x1 + x2 + x3 + x4", data=d)
    ref = sp.regress("y ~ x1 + x2 + x3", data=d)
    assert [o["variable"] for o in r.model_info["omitted"]] == ["x4"]
    # identity: omitting x4 is the regression on x1..x3 (same LAPACK path
    # up to the reduced design, so to rounding)
    np.testing.assert_allclose(r.params.to_numpy(), ref.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(
        r.std_errors.to_numpy(), ref.std_errors.to_numpy(), rtol=1e-10
    )
    # and the least-squares R-squared of the full design (numpy lstsq)
    X = np.column_stack([np.ones(len(d)), d[["x1", "x2", "x3", "x4"]].to_numpy()])
    b, *_ = np.linalg.lstsq(X, d.y.to_numpy(), rcond=None)
    e = d.y.to_numpy() - X @ b
    tss = float(((d.y - d.y.mean()) ** 2).sum())
    assert r.r2 == pytest.approx(1 - e @ e / tss, rel=1e-12)


def test_dependence_scan_follows_the_written_order():
    d = _three_way("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.regress("y ~ x4 + x1 + x2 + x3", data=d)
    # the later member of the dependent set, as written, is omitted
    assert [o["variable"] for o in r.model_info["omitted"]] == ["x3"]


def test_nonfinite_se_with_dict_omissions_does_not_raise():
    # model_info['omitted'] holds {'variable', 'reason'} records; the
    # non-finite check used to build set() over them (unhashable dict)
    params = pd.Series([1.0, 2.0], index=["Intercept", "x"])
    se = pd.Series([0.1, np.nan], index=["Intercept", "x"])
    info = {"model_type": "OLS", "omitted": [{"variable": "z", "reason": "r"}]}
    with pytest.warns(Warning, match=r"not finite for \['x'\]"):
        res = EconometricResults(params, se, info, {"nobs": 10, "df_resid": 8})
    assert res.model_info["nonfinite_se_terms"] == ["x"]


def test_nonfinite_se_on_an_omitted_term_is_not_flagged():
    params = pd.Series([1.0, np.nan], index=["Intercept", "z"])
    se = pd.Series([0.1, np.nan], index=["Intercept", "z"])
    info = {"omitted": [{"variable": "z", "reason": "collinear"}]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = EconometricResults(params, se, info, {"nobs": 10, "df_resid": 8})
    assert "nonfinite_se_terms" not in res.model_info


@pytest.fixture
def fit():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=40)})
    d["y"] = d.x + rng.normal(size=40)
    return d, sp.regress("y ~ x", data=d)


def test_methods_called_are_unchanged(fit):
    d, r = fit
    np.testing.assert_array_equal(r.residuals(), r.data_info["residuals"])
    np.testing.assert_array_equal(r.fitted_values(), r.data_info["fitted_values"])
    assert list(r.residuals(as_series=True).index) == list(d.index)
    # identity: the diagonal of vcov() is the squared standard errors
    np.testing.assert_allclose(np.diag(r.vcov()), r.std_errors**2, rtol=1e-12)
    assert callable(r.residuals) and callable(type(r).residuals)


@pytest.mark.parametrize(
    "misuse",
    [
        lambda d, r: np.asarray(r.vcov),
        lambda d, r: d.__setitem__("e", r.residuals),
        lambda d, r: r.residuals**2,
        lambda d, r: pd.Series(r.fitted_values),
        lambda d, r: len(r.residuals),
    ],
)
def test_uncalled_method_used_as_data_names_the_call(fit, misuse):
    d, r = fit
    with pytest.raises(TypeError, match=r"is a method, not data: call it"):
        misuse(d.copy(), r)


def test_rolling_windows_count_complete_rows():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=12)})
    d["y"] = d.x + rng.normal(size=12)
    d.loc[2, "y"] = np.nan
    path = sp.rolling("y ~ x", d, window=4)
    # 11 complete rows -> 11 - 4 + 1 windows, each with 4 observations
    # (Stata `rolling, window(4)` counts periods: its first windows have 3)
    assert len(path) == 8
    assert (path["nobs"] == 4).all()
    assert path["start"].iloc[0] == 0 and path["end"].iloc[0] == 4


def test_lrvar_bw_weights_validation():
    x = np.random.default_rng(0).normal(size=(50, 2))
    with pytest.raises(MethodIncompatibility, match="bw_weights"):
        sp.lrvar(x, bw_weights=[1.0])
    with pytest.raises(MethodIncompatibility, match="every bw_weights"):
        sp.lrvar(x, bw_weights=[0.0, 0.0])
    # equal weights are the default rule (identity)
    a = sp.lrvar(x, kernel="qs", bandwidth="andrews")
    b = sp.lrvar(x, kernel="qs", bandwidth="andrews", bw_weights=[2.0, 2.0])
    assert a.bandwidth == pytest.approx(b.bandwidth, rel=1e-14)
