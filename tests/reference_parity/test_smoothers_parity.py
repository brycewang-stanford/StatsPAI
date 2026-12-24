"""sp.smooth_spline, sp.loess, sp.lpoly(deriv=, bandwidth="dpi"),
sp.kdensity(bw_method="dpi") and LowessResult.predict against R 4.x (stats,
KernSmooth, nprobust) and statsmodels on the same bytes.

Fixture: ``_generate_smoothers.R`` on ``smooth_basis_data.csv``, which has
tied x values and three gross outliers.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.nonparametric._plugin_bw import dpi_regression_bandwidth

FIX = Path(__file__).parent / "_fixtures"
AT = [0.5, 3, 7.5, 12, 20, 36]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "smooth_basis_data.csv")


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "smoothers_R.json").read_text(encoding="utf-8"))


# ---- smooth.spline ---------------------------------------------------------
@pytest.mark.parametrize(
    "case, options, tol",
    [
        ("spar", {"spar": 0.6}, 1e-9),
        ("spar_weights", {"spar": 0.6, "weights": "w"}, 1e-9),
        ("lambda", {"lam": 1e-4}, 1e-9),
        # R solves the normal equations, whose condition number is that of the
        # 100-knot basis squared
        ("all_knots", {"lam": 1e-4, "nknots": "all"}, 1e-6),
        ("knots20", {"lam": 1e-4, "nknots": 20}, 1e-9),
        # leave-one-out divides by 1 - leverage, so rounding in R's normal
        # equations is amplified at the isolated last point (observed 1.5e-9)
        ("loo", {"spar": 0.6}, 1e-8),
    ],
)
def test_equals_smooth_spline_at_given_smoothing(data, ref, case, options, tol):
    fit, want = (
        sp.smooth_spline(data, "y", "x", convention="r", **options),
        ref["spline"][case],
    )
    assert fit.lam == pytest.approx(want["lambda"], rel=1e-10)
    assert fit.df == pytest.approx(want["df"], rel=tol)
    score = fit.cv if case == "loo" else fit.gcv
    assert score == pytest.approx(want["cv"], rel=tol)
    for order, key, grid in ((0, "pred", AT + [-2, 50]), (1, "d1", AT + [-2, 50])):
        got = fit.predict(grid, deriv=order)
        np.testing.assert_allclose(got, want[key], rtol=tol, atol=tol)
    np.testing.assert_allclose(fit.predict(AT, deriv=2), want["d2"], rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "case, options",
    [("gcv", {}), ("gcv_weights", {"weights": "w"}), ("df8", {"df": 8})],
)
def test_selected_smoothing_equals_smooth_spline(data, ref, case, options):
    """R minimises over ``spar`` with control.spar(tol = 1e-13); a flat
    optimum is located to the square root of the criterion's precision."""
    fit = sp.smooth_spline(data, "y", "x", convention="r", **options)
    want = ref["spline"][case]
    assert fit.lam == pytest.approx(want["lambda"], rel=1e-5)
    assert fit.gcv == pytest.approx(want["cv"], rel=1e-7)
    pred = np.array(want["pred"])
    np.testing.assert_allclose(fit.predict(AT), pred[:6], rtol=1e-6)
    # beyond the data the line multiplies the difference in lambda
    np.testing.assert_allclose(fit.predict([-2, 50]), pred[6:], atol=2e-5)


def test_default_number_of_knots_equals_r(ref):
    from statspai.nonparametric._spline_fit import default_knot_count

    got = [default_knot_count(n) for n in ref["nknots"]["n"]]
    assert got == ref["nknots"]["k"]


def test_exact_penalty_differs_from_r_by_its_constant(data):
    """R integrates the penalty with 0.333 in place of 1/3, so the default
    (exact) convention gives nearly, but not exactly, the same curve."""
    exact = sp.smooth_spline(data, "y", "x", lam=1e-4).predict(AT)
    as_r = sp.smooth_spline(data, "y", "x", lam=1e-4, convention="r").predict(AT)
    gap = np.abs(exact - as_r).max()
    assert 1e-8 < gap < 1e-3


# ---- loess -----------------------------------------------------------------
LOESS = {
    "base": {},
    "span3": {"span": 0.3},
    "degree1": {"span": 0.5, "degree": 1},
    "degree0": {"span": 0.4, "degree": 0},
    "wide": {"span": 1.5},
    "weights": {"weights": "w"},
    "direct": {"span": 0.4, "surface": "direct"},
    "robust": {"span": 0.5, "family": "symmetric"},
    "robust_weights": {"span": 0.5, "family": "symmetric", "weights": "w"},
    "two": {"span": 0.6},
    "two_raw": {"span": 0.6, "degree": 1, "normalize": False},
    "two_wide": {"span": 1.4},
    "three_wide": {"span": 1.8, "degree": 1},
}


@pytest.mark.parametrize("case", list(LOESS))
def test_equals_loess(data, ref, case):
    want = ref["loess"][case]
    x = {"two": ["x", "z"], "thr": ["x", "z", "w"]}.get(case[:3], "x")
    new = pd.DataFrame(
        {"x": AT, "z": [-0.8, -0.4, 0, 0.3, 0.6, 0.9], "w": [1, 2, 3, 4, 2, 1]}
    )
    fit = sp.loess(data, "y", x, **LOESS[case])
    # 1e-7: loess drops singular values below 1e-7 of the largest
    np.testing.assert_allclose(fit.fitted[:12], want["fitted"], rtol=1e-7)
    np.testing.assert_allclose(fit.predict(new), want["pred"], rtol=1e-7)
    if "se" in want:
        p = fit.predict(new, se=True)
        np.testing.assert_allclose(p["se"], want["se"], rtol=1e-7)
        got = [fit.sigma, fit.enp, fit.df_residual]
        np.testing.assert_allclose(
            got, [want["sigma"], want["enp"], want["df"]], rtol=1e-7
        )


def test_loess_vertices_equal_r(data, ref):
    fit = sp.loess(data, "y", "x", span=0.3)
    np.testing.assert_allclose(fit.model_info["vertices"], ref["vertices"], rtol=1e-12)


# ---- plug-in bandwidths ----------------------------------------------------
def test_density_dpi_equals_dpik(data, ref):
    """KernSmooth bins the data; on 20,001 grid points its answer is within
    2e-7 of the unbinned one computed here."""
    want = ref["dpik"]
    for name in ("x", "y"):
        got = sp.kdensity(data, name, bw_method="dpi").bandwidth
        assert got == pytest.approx(want[name], rel=1e-6)
    got = sp.kdensity(data, "z", bw_method="dpi", kernel="epanechnikov").bandwidth
    assert got == pytest.approx(want["z_epan"], rel=1e-6)
    # dpik's default truncate = TRUE drops the largest observation, which is
    # an outlier in y and moves the bandwidth by far more than binning
    assert abs(want["y_truncated"] / want["y"] - 1) > 1e-3


def test_regression_dpi_equals_dpill(ref):
    """dpill cuts its Gaussian pilot kernels at four bandwidths; the default
    here does not, which moves the bandwidth by about 1%."""
    data, want = pd.read_csv(FIX / "np_kernel_data.csv"), ref["dpill"]
    y = data["y"].to_numpy()
    for name in ("a", "b"):
        x = data[name].to_numpy()
        as_r = dpi_regression_bandwidth(x, y, "gaussian", reach=4.0)
        assert as_r == pytest.approx(want[name], rel=1e-6)
        as_r = sp.lpoly(data, "y", name, bandwidth="dpill", kernel="gaussian")
        assert as_r.bandwidth == pytest.approx(want[name], rel=1e-6)
        ours = sp.lpoly(data, "y", name, bandwidth="dpi", kernel="gaussian")
        assert ours.bandwidth == pytest.approx(want[name], rel=0.02)


# ---- derivatives -----------------------------------------------------------
@pytest.mark.parametrize(
    "case, degree, deriv, h",
    [("p1v1", 1, 1, 3), ("p2v1", 2, 1, 4), ("p3v2", 3, 2, 6), ("p2v0", 2, 0, 4)],
)
def test_lpoly_derivative_equals_nprobust(data, ref, case, degree, deriv, h):
    fit = sp.lpoly(
        data, "y", "x", bandwidth=h, degree=degree, deriv=deriv, grid=[2, 5, 9, 14]
    )
    want = ref["deriv"][case]
    np.testing.assert_allclose(fit.fitted, want["est"], rtol=1e-11)
    # sp.lpoly scales the local residual variance by m / (m - p - 1);
    # nprobust's hc0 does not
    m = np.array(want["m"])
    se = fit.se / np.sqrt(m / (m - degree - 1))
    np.testing.assert_allclose(se, want["se"], rtol=1e-11)


# ---- lowess on a grid ------------------------------------------------------
@pytest.mark.parametrize("iterate", [0, 3])
def test_lowess_predict_equals_statsmodels_xvals(data, iterate):
    smoothers = pytest.importorskip("statsmodels.nonparametric.smoothers_lowess")
    x, y = data["x"].to_numpy(float), data["y"].to_numpy(float)
    grid = np.array([0.5, 3.1, 7.3, 12.2, 20.5, 35.0])
    fit = sp.lowess(data, "y", "x", bwidth=0.4, iter=iterate, delta=0.0, convention="r")
    want = smoothers.lowess(y, x, frac=0.4, it=iterate, delta=0.0, xvals=grid)
    # statsmodels widens the tricube's support by 1e-9 of the bandwidth
    np.testing.assert_allclose(fit.predict(grid), want, rtol=1e-7)
