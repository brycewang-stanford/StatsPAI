"""sp.smooth_spline, sp.loess and LowessResult.predict: known truths and edge
cases. Equality with R and statsmodels is in
``tests/reference_parity/test_smoothers_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline, make_smoothing_spline

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 4, n))
    return pd.DataFrame(
        {
            "x": x,
            "z": rng.normal(size=n),
            "w": rng.integers(1, 4, n),
            "y": np.sin(2 * x) + 0.2 * x**2 + rng.normal(0, 0.3, n),
        }
    )


# ---- smoothing spline ------------------------------------------------------
@pytest.mark.parametrize("lam", [1e-7, 1e-4, 1.0])
def test_smoothing_spline_is_the_minimiser(lam):
    """With a knot at every point the fit minimises sum w e^2 + penalty
    int f''^2 over all functions: scipy's make_smoothing_spline."""
    d = frame()
    fit = sp.smooth_spline(d, "y", "x", lam=lam, nknots="all")
    penalty = fit.model_info["penalty"]
    want = make_smoothing_spline(d.x.to_numpy(), d.y.to_numpy(), lam=penalty)
    grid = np.linspace(d.x.min(), d.x.max(), 50)
    # scipy solves the normal equations
    np.testing.assert_allclose(fit.predict(grid), want(grid), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        fit.predict(grid, deriv=1), want(grid, 1), rtol=1e-5, atol=1e-5
    )


def test_limits_are_interpolation_and_the_least_squares_line():
    d = frame(25)
    rough = sp.smooth_spline(d, "y", "x", lam=0.0, nknots="all")
    grid = np.linspace(d.x.min(), d.x.max(), 40)
    natural = CubicSpline(d.x, d.y, bc_type="natural")
    np.testing.assert_allclose(rough.predict(grid), natural(grid), rtol=1e-7)
    assert rough.df == pytest.approx(25, abs=1e-8)
    line = sp.smooth_spline(d, "y", "x", lam=1e12, weights="w")
    b, a = np.polyfit(d.x, d.y, 1, w=np.sqrt(d.w))
    np.testing.assert_allclose(line.fitted, a + b * d.x, atol=1e-7)
    np.testing.assert_allclose(line.predict([-3, 9], deriv=1), b, atol=1e-7)
    assert line.df == pytest.approx(2, abs=1e-7)


def test_frequency_weights_and_ties_are_repeated_rows():
    d = frame(40)
    big = d.loc[d.index.repeat(d.w)].reset_index(drop=True)
    # weights are rescaled to add up to n, so lam scales with it
    ratio = len(big) / len(d)
    a = sp.smooth_spline(d, "y", "x", lam=1e-4, weights="w")
    b = sp.smooth_spline(big, "y", "x", lam=1e-4 * ratio)
    grid = np.linspace(0, 4, 9)
    np.testing.assert_allclose(a.predict(grid), b.predict(grid), rtol=1e-9)
    assert a.df == pytest.approx(b.df, rel=1e-9)


def test_leave_one_out_score_is_refitting():
    d = frame(30)
    fit = sp.smooth_spline(d, "y", "x", lam=1e-4, nknots="all")
    x, y = d.x.to_numpy(), d.y.to_numpy()
    errors = []
    for i in range(30):
        keep = np.arange(30) != i
        s = make_smoothing_spline(x[keep], y[keep], lam=fit.model_info["penalty"])
        # make_smoothing_spline extrapolates with its end cubics, the natural
        # spline with a line: only interior points are comparable
        errors.append(y[i] - s(x[i]) if 0 < i < 29 else np.nan)
    f, lev = fit._spline.fit(fit.lam)
    loo = (y - f) / (1 - lev)
    np.testing.assert_allclose(loo[1:-1], errors[1:-1], rtol=1e-5)
    assert fit.cv == pytest.approx(np.mean(loo**2), rel=1e-9)


def test_selection_minimises_its_criterion_and_df_is_attained():
    d = frame()
    for name in ("gcv", "cv"):
        fit = sp.smooth_spline(d, "y", "x", criterion=name)
        best = getattr(fit, name)
        for factor in (0.3, 0.9, 1.1, 3.0, 100.0):
            other = sp.smooth_spline(d, "y", "x", lam=fit.lam * factor)
            assert getattr(other, name) >= best
    fit = sp.smooth_spline(d, "y", "x", df=6.5)
    assert fit.df == pytest.approx(6.5, abs=1e-9)


def test_bayesian_intervals_cover_on_average_over_x():
    """100 samples of 120 with the GCV smoothing parameter: the share of
    points of the true function inside the 95% intervals. Its simulation
    error is 0.7 points; Wahba's result is about the average over x only."""
    rng = np.random.default_rng(5)
    share = []
    for _ in range(100):
        x = np.sort(rng.uniform(size=120))
        truth = np.sin(2 * np.pi * x) + 2 * x**2
        d = pd.DataFrame({"x": x, "y": truth + rng.normal(0, 0.4, 120)})
        p = sp.smooth_spline(d, "y", "x").predict(se=True)
        share.append(((p["ci_lower"] < truth) & (truth < p["ci_upper"])).mean())
    assert 0.92 < np.mean(share) < 0.98


# ---- loess -----------------------------------------------------------------
def test_loess_reproduces_polynomials():
    d = frame()
    d["q"] = 1 - d.x + 0.5 * d.x**2
    for surface in ("direct", "interpolate"):
        fit = sp.loess(d, "q", "x", span=0.4, surface=surface)
        # the blended surface is cubic Hermite, exact for a quadratic
        np.testing.assert_allclose(fit.fitted, d.q, atol=1e-10)
    d["p"] = 1 + 2 * d.x - d.z
    fit = sp.loess(d, "p", ["x", "z"], span=0.5, degree=1)
    np.testing.assert_allclose(fit.fitted, d.p, atol=1e-10)


def test_loess_direct_surface_is_its_definition():
    d, x0, span = frame(), 1.7, 0.5
    fit = sp.loess(d, "y", "x", span=span, surface="direct", weights="w")
    dist = np.abs(d.x - x0)
    h = np.sort(dist)[int(len(d) * span) - 1]
    k = np.where(dist < h, (1 - (dist / h) ** 3) ** 3, 0.0) * d.w
    u = d.x - x0
    X = np.column_stack([np.ones(len(d)), u, u**2])
    beta = np.linalg.solve(X.T @ (X * k.to_numpy()[:, None]), X.T @ (k * d.y))
    assert fit.predict([x0]).iloc[0] == pytest.approx(beta[0], rel=1e-10)


def test_robust_loess_resists_an_outlier():
    d = frame()
    d["y"] = 1 + d.x
    d.loc[30, "y"] = 100.0
    plain = sp.loess(d, "y", "x", span=0.5, degree=1)
    robust = sp.loess(d, "y", "x", span=0.5, degree=1, family="symmetric")
    keep = d.index != 30
    assert np.abs(plain.fitted - 1 - d.x)[keep].max() > 2
    np.testing.assert_allclose(robust.fitted[keep], 1 + d.x[keep], atol=1e-6)


def test_loess_standard_errors_equal_simulated_spread():
    """With fixed x the estimate is linear in y: 200 redraws of the noise
    (relative error of the simulated spread 5%)."""
    d, rng = frame(50), np.random.default_rng(3)
    at, est, se = [0.5, 1.5, 3.0], [], []
    for _ in range(200):
        d["y"] = np.sin(2 * d.x) + rng.normal(0, 0.3, 50)
        p = sp.loess(d, "y", "x", span=0.5).predict(at, se=True)
        est.append(p["fit"])
        se.append(p["se"])
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert ratio.min() > 0.85 and ratio.max() < 1.15


# ---- lowess on new points --------------------------------------------------
def test_lowess_predict():
    d = frame(40)
    d.index = d.index + 5
    fit = sp.lowess(d, "y", "x", bwidth=0.5, convention="r", delta=0.0)
    np.testing.assert_allclose(fit.predict(d), fit.fitted, rtol=1e-12)
    new = pd.DataFrame({"x": [1.0, np.nan, 99.0]}, index=list("abc"))
    p = fit.predict(new)
    assert p.index.tolist() == list("abc") and p.isna().tolist() == [False, True, True]
    stata = sp.lowess(d, "y", "x", bwidth=0.5)
    mid = float(d.x.iloc[10:12].mean())
    want = np.interp(mid, d.x, stata.fitted)
    assert stata.predict([mid]).iloc[0] == pytest.approx(want, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="not available"):
        stata.predict([mid], method="fit")
    with pytest.raises(MethodIncompatibility, match="no column"):
        fit.predict(d[["y"]])


# ---- input handling --------------------------------------------------------
@pytest.mark.parametrize("fn", [sp.smooth_spline, sp.loess])
def test_missing_values_and_index(fn):
    d = frame(50)
    d.index = [f"r{i}" for i in range(50)]
    holes = d.copy()
    holes.loc["r4", "x"] = np.nan
    holes.loc["r9", "y"] = np.nan
    fit, ref = fn(holes, "y", "x"), fn(d.drop(index=["r4", "r9"]), "y", "x")
    pd.testing.assert_series_equal(fit.fitted, ref.fitted)
    assert fit.nobs == 48 and "r4" not in fit.fitted.index
    p = fit.predict(holes.iloc[3:6], se=True)
    assert p["fit"].isna().tolist() == [False, True, False]
    assert len(fit.tidy()) == 1 and "x" in fit.summary()


@pytest.mark.parametrize("fn", [sp.smooth_spline, sp.loess])
def test_plot_draws_the_fit(fn):
    import matplotlib

    matplotlib.use("Agg")
    fit = fn(frame(), "y", "x")
    line = fit.plot().lines[0]
    np.testing.assert_allclose(line.get_ydata(), fit.predict(line.get_xdata()))


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda d: sp.smooth_spline(d, "y", "x", df=5, lam=1), "all fix"),
        (lambda d: sp.smooth_spline(d, "y", "x", df=1.5), "df"),
        (lambda d: sp.smooth_spline(d, "y", "x", df="auto"), "df"),
        (lambda d: sp.smooth_spline(d, "y", "x", lam=-1), "lam"),
        (lambda d: sp.smooth_spline(d, "y", "x", criterion="reml"), "criterion"),
        (lambda d: sp.smooth_spline(d, "y", "x", nknots=1), "knots"),
        (lambda d: sp.smooth_spline(d, "y", "x", convention="R4"), "convention"),
        (lambda d: sp.smooth_spline(d, "y", "x").predict([1], deriv=4), "deriv"),
        (lambda d: sp.smooth_spline(d.assign(w=-1), "y", "x", weights="w"), "negative"),
        (lambda d: sp.loess(d, "y", "x", span=0), "span"),
        (lambda d: sp.loess(d, "y", "x", span="wide"), "span"),
        (lambda d: sp.loess(d, "y", "x", degree=3), "degree"),
        (lambda d: sp.loess(d, "y", "x", family="binomial"), "family"),
        (
            lambda d: sp.loess(d, "y", ["x", "z"], surface="interpolate"),
            "one regressor",
        ),
        (lambda d: sp.loess(d, "y", "x", family="symmetric").sigma, "gaussian"),
        (lambda d: sp.loess(d, "y", ["x", "z"]).predict([1.0]), "DataFrame"),
    ],
)
def test_bad_options_are_typed_errors(call, match):
    with pytest.raises(MethodIncompatibility, match=match) as err:
        call(frame(30))
    assert err.value.recovery_hint


def test_data_errors():
    d = frame(30).assign(c=1.0, few=np.arange(30) % 3)
    with pytest.raises(DataInsufficient, match="distinct"):
        sp.smooth_spline(d, "y", "few")
    with pytest.raises(DataInsufficient, match="constant"):
        sp.loess(d, "y", "c")
    with pytest.raises(DataInsufficient, match="local fits"):
        sp.loess(d, "y", "x", span=0.05)
