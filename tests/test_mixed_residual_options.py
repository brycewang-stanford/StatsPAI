"""Options and refusals of ``sp.mixed`` residual structures."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.multilevel._lmm_resid import (
    _acf_from_pacf,
    _ar_acf,
    _ar_from_pacf,
    _ma_acf,
    _pacf_from_acf,
    _pacf_from_ar,
    residual_spec,
)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n, T = 40, 5
    g = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    x = rng.normal(size=n * T)
    e = np.zeros((n, T))
    e[:, 0] = rng.normal(size=n)
    for k in range(1, T):
        e[:, k] = 0.6 * e[:, k - 1] + 0.8 * rng.normal(size=n)
    y = 1 + 0.5 * x + e.ravel()
    return pd.DataFrame(
        {"y": y, "x": x, "id": g, "t": t, "arm": g % 2, "a": rng.integers(0, 6, n * T)}
    )


def _fit(d: pd.DataFrame, **kw: Any) -> sp.MixedResult:
    return sp.mixed(d, "y", ["x"], "id", method="ml", noconstant=True, **kw)


def test_ar_order_one_is_ar1(panel: pd.DataFrame) -> None:
    a = _fit(panel, residuals="ar1", residuals_time="t")
    b = _fit(panel, residuals="ar", residuals_time="t")
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    assert a.variance_components["rho(Residual)"] == pytest.approx(
        b.variance_components["phi1(Residual)"], abs=1e-7
    )


def test_full_banded_is_unstructured_and_full_toeplitz_nests_ar(
    panel: pd.DataFrame,
) -> None:
    un = _fit(panel, residuals="unstructured", residuals_time="t")
    bd = _fit(panel, residuals="banded", residuals_time="t")
    assert bd.log_likelihood == pytest.approx(un.log_likelihood, abs=1e-9)
    tp = _fit(panel, residuals="toeplitz", residuals_time="t")
    # an AR(4) on five periods has as many free autocorrelations
    ar = _fit(panel, residuals="ar", residuals_order=4, residuals_time="t")
    assert ar.log_likelihood == pytest.approx(tp.log_likelihood, abs=1e-7)


def test_by_group_fit_is_the_sum_of_separate_structures(panel: pd.DataFrame) -> None:
    """With every mean parameter interacted, by() splits the likelihood."""
    d = panel.assign(one=panel["arm"], xa=panel["x"] * panel["arm"])
    r = sp.mixed(
        d,
        "y",
        ["x", "one", "xa"],
        "id",
        method="ml",
        noconstant=True,
        residuals="ma",
        residuals_time="t",
        residuals_by="arm",
    )
    parts = [
        _fit(d[d["arm"] == a], residuals="ma", residuals_time="t").log_likelihood
        for a in (0, 1)
    ]
    assert r.log_likelihood == pytest.approx(sum(parts), abs=1e-7)


def test_partial_autocorrelation_maps_are_inverse() -> None:
    r = np.array([0.5, -0.3, 0.2])
    phi = _ar_from_pacf(r)
    np.testing.assert_allclose(_pacf_from_ar(phi), r, atol=1e-14)
    acf = _ar_acf(phi, 6)
    np.testing.assert_allclose(acf[1:4], _acf_from_pacf(r), atol=1e-14)
    np.testing.assert_allclose(_pacf_from_acf(acf[1:4]), r, atol=1e-14)
    # the recursion holds beyond the order
    assert acf[5] == pytest.approx(phi @ acf[[4, 3, 2]], abs=1e-14)
    np.testing.assert_allclose(_ma_acf(np.array([0.5]), 3), [1, 0.4, 0, 0], atol=1e-15)


@pytest.mark.parametrize(
    "kind,order",
    [("exchangeable", None), ("ar", 2), ("ma", 2), ("toeplitz", None), ("toeplitz", 2)],
)
def test_natural_and_raw_correlations_round_trip(
    panel: pd.DataFrame, kind: str, order: Any
) -> None:
    codes = panel["id"].to_numpy()
    rs = residual_spec(panel, codes, kind, "t", None, order=order)
    raw = np.linspace(-0.4, 0.5, rs.n_corr(0))
    np.testing.assert_allclose(rs.corr_raw(0, rs.corr_natural(0, raw)), raw, atol=1e-12)


@pytest.mark.parametrize(
    "opts,match",
    [
        (dict(residuals="arma"), "residuals must be one of"),
        (dict(residuals="ar", residuals_order=2), "needs residuals_time"),
        (dict(residuals="ar", residuals_time="t", residuals_order=9), "periods apart"),
        (dict(residuals="ar", residuals_time="t", residuals_order=0), ">= 1"),
        (dict(residuals="ar", residuals_time="t", residuals_order=1.5), "integer"),
        (dict(residuals="ar", residuals_time="x"), "integer time values"),
        (dict(residuals="banded", residuals_time="t", residuals_order=5), "takes"),
        (dict(residuals="exchangeable", residuals_order=2), "applies to"),
        (
            dict(
                residuals="unstructured", residuals_time="t", residual_covariates=["x"]
            ),
            "one variance per time",
        ),
        (dict(residual_covariates=["x"], residuals_by="arm"), "residuals_by"),
        (dict(residual_covariates=["x", "x2"]), "collinear"),
    ],
)
def test_refusals(panel: pd.DataFrame, opts: Any, match: str) -> None:
    d = panel.assign(x2=2 * panel["x"])
    with pytest.raises(MethodIncompatibility, match=match):
        _fit(d, **opts)


def test_exponential_accepts_real_times(panel: pd.DataFrame) -> None:
    """On integer times with rho > 0 it is the AR(1)."""
    a = _fit(panel, residuals="exponential", residuals_time="t")
    b = _fit(panel, residuals="ar1", residuals_time="t")
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    half = _fit(
        panel.assign(h=panel["t"] / 2), residuals="exponential", residuals_time="h"
    )
    assert half.variance_components["rho(Residual)"] == pytest.approx(
        b.variance_components["rho(Residual)"] ** 2, rel=1e-6
    )


def test_residual_covariates_need_no_kroger(panel: pd.DataFrame) -> None:
    with pytest.raises(MethodIncompatibility, match="not available"):
        sp.mixed(panel, "y", ["x"], "id", residual_covariates=["x"], dfmethod="kroger")


def test_group_dummy_in_residual_covariates_is_residuals_by(
    panel: pd.DataFrame,
) -> None:
    a = sp.mixed(panel, "y", ["x"], "id", method="ml", residuals_by="arm")
    b = sp.mixed(panel, "y", ["x"], "id", method="ml", residual_covariates=["arm"])
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    ratio = (
        a.variance_components["var(Residual: arm=1)"]
        / a.variance_components["var(Residual: arm=0)"]
    )
    assert b.variance_components["lnsigma(arm)"] == pytest.approx(
        0.5 * np.log(ratio), abs=1e-7
    )
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-7)


def test_robust_crossed_needs_cluster(panel: pd.DataFrame) -> None:
    kw: Any = dict(method="ml", crossed=True)
    with pytest.raises(MethodIncompatibility, match="crossed factors have none"):
        sp.mixed(panel, "y", ["x"], ["id", "a"], vce="robust", **kw)
    with pytest.raises(MethodIncompatibility, match="nested within"):
        sp.mixed(panel, "y", ["x"], ["id", "a"], cluster="arm", **kw)


def test_general_engine_sandwich_equals_two_level_path(panel: pd.DataFrame) -> None:
    """The same model through both engines, up to their own derivatives."""
    fast = sp.mixed(panel, "y", ["x"], "id", method="ml", vce="robust")
    gen = sp.mixed(
        panel, "y", ["x"], "id", method="ml", vce="robust", x_random={"id": []}
    )
    np.testing.assert_allclose(gen.std_errors, fast.std_errors, rtol=1e-6)
    for a, b in (("var(_cons|id)", "var(_cons)"), ("var(Residual)", "var(Residual)")):
        assert gen.variance_components_se[a] == pytest.approx(
            fast.variance_components_se[b], rel=1e-5
        )
