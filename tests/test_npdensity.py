"""sp.npdensity and sp.npcdensity: known truths, identities, inference by
simulation, edge cases. Equality with R np is in
``tests/reference_parity/test_np_kernel_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import trapezoid

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 0.7 * x + rng.normal(size=n) * (0.6 + 0.2 * np.abs(x)),
            "g": np.where(rng.uniform(size=n) < 0.4, "q", "p"),
            "o": rng.integers(1, 5, n),
        }
    )


# ---- joint densities -------------------------------------------------------
def test_one_variable_equals_kdensity_and_definition():
    d = frame()
    fit = sp.npdensity(d, "x", bandwidth=0.4)
    at = pd.DataFrame({"x": [-1.0, 0.0, 2.0]})
    want = [stats.norm.pdf(v, d.x, 0.4).mean() for v in at.x]
    np.testing.assert_allclose(fit.predict(at), want, rtol=1e-13)
    want = [stats.norm.cdf((v - d.x) / 0.4).mean() for v in at.x]
    np.testing.assert_allclose(fit.cdf(at), want, rtol=1e-12)
    k = sp.kdensity(d, "x", bandwidth=0.4, kernel="gaussian", grid=at.x)
    np.testing.assert_allclose(fit.predict(at), k.density, rtol=1e-10)


@pytest.mark.parametrize(
    "ordered_kernel", ["racine-li-yan", "li-racine", "wang-van-ryzin"]
)
def test_total_probability(ordered_kernel):
    """Racine-Li-Yan is normalised over the four categories; the other two
    (as in R np) over all the integers, so part of their mass lies outside."""
    d, lam = frame(60), 0.3
    fit = sp.npdensity(
        d,
        ["x", "g", "o"],
        ordered="o",
        ordered_kernel=ordered_kernel,
        bandwidth=[0.5, 0.2, lam],
    )
    grid = np.linspace(-8, 8, 801)
    total = 0.0
    for g in "pq":
        for o in range(1, 5):
            new = pd.DataFrame({"x": grid, "g": g, "o": o})
            total += trapezoid(fit.predict(new), grid)
    gap = np.abs(d.o.to_numpy()[:, None] - np.arange(1, 5))
    inside = {
        "racine-li-yan": 1.0,
        "li-racine": ((1 - lam) / (1 + lam) * lam**gap).sum(axis=1).mean(),
        "wang-van-ryzin": np.where(gap == 0, 1 - lam, (1 - lam) * lam**gap / 2)
        .sum(axis=1)
        .mean(),
    }
    assert total == pytest.approx(inside[ordered_kernel], rel=1e-10)


def test_zero_smoothing_gives_cell_frequencies():
    d = frame()
    fit = sp.npdensity(d, ["g", "o"], ordered="o", bandwidth=[0.0, 0.0])
    p = fit.probabilities()
    want = d.groupby(["g", "o"]).size() / len(d)
    np.testing.assert_allclose(p.sort_index(), want.sort_index(), rtol=1e-12)
    smooth = sp.npdensity(d, ["g", "o"], ordered="o", bandwidth="cv_ml")
    assert smooth.probabilities().sum() == pytest.approx(1.0, abs=1e-12)
    assert (smooth.bandwidths > 0).any()


def test_likelihood_cv_is_the_mean_leave_one_out_log_density():
    d = frame(50, seed=3)
    fit = sp.npdensity(d, ["x", "g"], bandwidth="cv_ml")
    bw = fit.bandwidths.tolist()
    loo = [
        sp.npdensity(d.drop(i), ["x", "g"], bandwidth=bw).predict(d.loc[[i]]).iloc[0]
        for i in d.index
    ]
    assert -fit.criterion == pytest.approx(np.mean(np.log(loo)), rel=1e-9)


def test_least_squares_cv_is_its_definition():
    """int f^2 - 2 mean f_{-i}(x_i), the integral by quadrature."""
    d = frame(60, seed=3)
    fit = sp.npdensity(d, "x", bandwidth="cv_ls")
    h = float(fit.bandwidths["x"])
    grid = np.linspace(-9, 9, 4001)
    f = fit.predict(pd.DataFrame({"x": grid}))
    n = len(d)
    loo = (fit.density * n - stats.norm.pdf(0) / h) / (n - 1)
    want = trapezoid(f**2, grid) - 2 * loo.mean()
    assert fit.criterion == pytest.approx(want, rel=1e-9)


def test_density_standard_errors_equal_simulated_spread():
    """200 samples of 250 at fixed bandwidths (relative error of the
    simulated spread 5%)."""
    at = pd.DataFrame({"x": [0.0, 1.0, -1.5], "g": ["p", "q", "p"]})
    est, se = [], []
    for s in range(200):
        fit = sp.npdensity(frame(250, seed=s), ["x", "g"], bandwidth=[0.4, 0.1])
        p = fit.predict(at, se=True)
        est.append(p["density"])
        se.append(p["se"])
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert ratio.min() > 0.85 and ratio.max() < 1.15


# ---- conditional densities -------------------------------------------------
def test_conditional_density_is_the_ratio_of_joint_and_marginal():
    d = frame()
    fit = sp.npcdensity(d, "y", ["x", "g"], bandwidth=[0.4, 0.5, 0.2])
    joint = sp.npdensity(d, ["y", "x", "g"], bandwidth=[0.4, 0.5, 0.2])
    margin = sp.npdensity(d, ["x", "g"], bandwidth=[0.5, 0.2])
    np.testing.assert_allclose(fit.density, joint.density / margin.density, rtol=1e-12)


def test_conditional_distribution_and_quantiles_are_inverses():
    d = frame()
    fit = sp.npcdensity(d, "y", "x", bandwidth=[0.3, 0.4])
    new = pd.DataFrame({"x": [-1.0, 0.0, 1.2]}, index=list("abc"))
    q = fit.quantile(new, q=[0.1, 0.5, 0.9])
    assert q.index.tolist() == list("abc")
    assert (q.diff(axis=1).iloc[:, 1:] > 0).all(axis=None)
    for level in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(fit.cdf(new.assign(y=q[level])), level, atol=1e-12)
    # the derivative of the distribution function is the density
    e = 1e-5
    up = fit.cdf(new.assign(y=0.2 + e))
    down = fit.cdf(new.assign(y=0.2 - e))
    np.testing.assert_allclose((up - down) / (2 * e), fit.predict(new.assign(y=0.2)))


def test_conditional_quantiles_recover_a_location_scale_model():
    """y | x ~ N(0.7 x, (0.6 + 0.2 |x|)^2) with 2,000 observations."""
    d = frame(2000, seed=9)
    fit = sp.npcdensity(d, "y", "x", bandwidth=[0.15, 0.25])
    at = pd.DataFrame({"x": [-1.0, 0.5, 1.0]})
    got = fit.quantile(at, q=[0.25, 0.5, 0.75])
    for level in got:
        sd = 0.6 + 0.2 * at.x.abs()
        want = 0.7 * at.x + stats.norm.ppf(level) * sd
        # 4 standard errors of a local median (about 0.04) and the bias
        np.testing.assert_allclose(got[level], want, atol=0.2)


def test_conditional_standard_errors_equal_simulated_spread():
    """150 samples of 250 (relative error of the simulated spread 6%):
    density, distribution function and quantile."""
    at = pd.DataFrame({"y": [0.2, 1.0, -1.0], "x": [0.0, 1.0, -0.8]})
    est, se = [], []
    for s in range(150):
        fit = sp.npcdensity(frame(250, seed=s), "y", "x", bandwidth=[0.4, 0.4])
        parts = [
            fit.predict(at, se=True).rename(columns={"density": "v"}),
            fit.cdf(at, se=True).rename(columns={"probability": "v"}),
            fit.quantile(at[["x"]], q=0.3, se=True).rename(columns={"quantile": "v"}),
        ]
        est.append(np.concatenate([p["v"] for p in parts]))
        se.append(np.concatenate([p["se"] for p in parts]))
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert ratio.min() > 0.85 and ratio.max() < 1.18


def test_categorical_response():
    """With no smoothing over x and y the estimate is the table of shares."""
    d = frame()
    fit = sp.npcdensity(d, "g", "o", ordered="o", bandwidth=[0.0, 0.0])
    got = fit.probabilities(pd.DataFrame({"o": [1, 2, 3, 4]}))
    want = pd.crosstab(d.o, d.g, normalize="index")
    np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="one continuous response"):
        fit.quantile()


# ---- input handling --------------------------------------------------------
def test_missing_values_index_and_columns():
    d = frame(80)
    d.index = np.arange(80) * 3
    holes = d.copy()
    holes.loc[[0, 6], "x"] = np.nan
    fit = sp.npdensity(holes, ["x", "g"], bandwidth=[0.4, 0.1])
    ref = sp.npdensity(d.drop(index=[0, 6]), ["x", "g"], bandwidth=[0.4, 0.1])
    pd.testing.assert_series_equal(fit.density, ref.density)
    p = fit.predict(holes.iloc[:3])
    assert p.isna().tolist() == [True, False, True] and p.index.tolist() == [0, 3, 6]
    cond = sp.npcdensity(holes, "y", "x", bandwidth=[0.4, 0.4])
    assert cond.nobs == 78 and cond.density.index.equals(ref.density.index)


def test_tables_and_plots():
    import matplotlib

    matplotlib.use("Agg")
    d = frame(80)
    fit = sp.npdensity(d, "x", bandwidth=0.4)
    line = fit.plot().lines[0]
    at = pd.DataFrame({"x": line.get_xdata()})
    np.testing.assert_allclose(line.get_ydata(), fit.predict(at))
    assert "0.4" in fit.summary() and fit.tidy()["estimate"].tolist() == [0.4]
    cond = sp.npcdensity(d, "y", ["x", "g"], bandwidth=[0.4, 0.4, 0.1])
    line = cond.plot(at={"x": 1.0, "g": "q"}).lines[0]
    at = pd.DataFrame({"y": line.get_xdata(), "x": 1.0, "g": "q"})
    np.testing.assert_allclose(line.get_ydata(), cond.predict(at))
    with pytest.raises(MethodIncompatibility, match="not regressors"):
        cond.plot(at={"y": 1.0})


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda d: sp.npdensity(d, []), "empty"),
        (lambda d: sp.npdensity(d, "x", bandwidth="silverman"), "bandwidth"),
        (lambda d: sp.npdensity(d, "x", bandwidth=0.0), "bandwidth"),
        (lambda d: sp.npdensity(d, "x", kernel="gaussian", order=3), "order"),
        (lambda d: sp.npdensity(d, "x", order=4, bandwidth="cv_ml"), "positive"),
        (lambda d: sp.npdensity(d, "x", alpha=0), "alpha"),
        (lambda d: sp.npdensity(d, "x", bandwidth=0.3).probabilities(), "categorical"),
        (lambda d: sp.npcdensity(d, "y", "y"), "y"),
        (lambda d: sp.npcdensity(d, "y", []), "empty"),
        (lambda d: sp.npcdensity(d, "y", "x", bandwidth="aic"), "bandwidth"),
        (
            lambda d: sp.npcdensity(d, "y", "x", bandwidth=[0.4, 0.4]).quantile(q=1.0),
            "strictly between",
        ),
        (
            lambda d: sp.npcdensity(
                d, "y", "x", bandwidth=[0.4, 0.4], order=4
            ).quantile(q=0.5),
            "not monotone",
        ),
    ],
)
def test_bad_options_are_typed_errors(call, match):
    with pytest.raises(MethodIncompatibility, match=match) as err:
        call(frame(40))
    assert err.value.recovery_hint


def test_data_errors():
    d = frame(40).assign(c=1.0)
    with pytest.raises(DataInsufficient, match="c"):
        sp.npdensity(d, ["x", "c"])
    fit = sp.npdensity(d, ["x", "g"], bandwidth=[0.4, 0.1])
    with pytest.raises(MethodIncompatibility, match="zz"):
        fit.predict(pd.DataFrame({"x": [0.0], "g": ["zz"]}))
