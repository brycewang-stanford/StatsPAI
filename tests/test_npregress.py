"""sp.npregress: known truths, limits, inference by simulation, edge cases.

Equality with R np and Stata 18 is in
``tests/reference_parity/test_np_kernel_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def mixed_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.uniform(0, 3, n),
            "g": rng.choice(["p", "q", "r"], n),
            "o": rng.integers(1, 5, n),
        }
    )
    d["y"] = np.sin(d.a) + 0.4 * d.b + (d.g == "q") + rng.normal(0, 0.3, n)
    return d


# ---- exact reproduction ----------------------------------------------------
def test_local_linear_reproduces_a_plane():
    d = mixed_frame()
    d["y"] = 1 + 2 * d.a - d.b
    fit = sp.npregress(d, "y", ["a", "b"], bandwidth=[0.3, 0.4])
    np.testing.assert_allclose(fit.fitted, d.y, atol=1e-10)
    np.testing.assert_allclose(fit.params[["a", "b"]], [2, -1], atol=1e-10)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)
    # the residual variance is zero, and so is every standard error
    assert fit.std_errors[["a", "b"]].max() < 1e-9


def test_local_quadratic_reproduces_a_quadratic_with_interaction():
    d = mixed_frame()
    d["y"] = 1 + d.a**2 - d.a * d.b + 0.5 * d.b**2
    fit = sp.npregress(d, "y", ["a", "b"], degree=2, bandwidth=[0.6, 0.6])
    np.testing.assert_allclose(fit.fitted, d.y, atol=1e-9)
    np.testing.assert_allclose(fit.gradients["a"], 2 * d.a - d.b, atol=1e-8)
    np.testing.assert_allclose(fit.gradients["b"], d.b - d.a, atol=1e-8)


def test_zero_smoothing_of_categories_gives_cell_means():
    d = mixed_frame()
    fit = sp.npregress(d, "y", "g", degree=0, bandwidth=0.0)
    cells = d.groupby("g")["y"].mean()
    np.testing.assert_allclose(fit.fitted, d["g"].map(cells), rtol=1e-12)
    assert fit.params["g[q vs p]"] == pytest.approx(cells["q"] - cells["p"])
    # with lam = 1 the variable is smoothed out
    flat = sp.npregress(d, "y", "g", degree=0, bandwidth=1.0)
    np.testing.assert_allclose(flat.fitted, d.y.mean(), rtol=1e-12)


def test_infinite_bandwidth_is_least_squares():
    d = mixed_frame()
    fit = sp.npregress(d, "y", ["a", "b"], bandwidth=[1e7, 1e7])
    hc0 = sp.regress("y ~ a + b", d, robust="hc0")
    hc3 = sp.regress("y ~ a + b", d, robust="hc3")
    x = ["a", "b"]
    np.testing.assert_allclose(fit.params[x], hc0.params[x], rtol=1e-9)
    np.testing.assert_allclose(fit.fitted, hc0.fitted_values(), rtol=1e-8)
    # averages have the HC0 form, the fit at a point the jackknife (HC3) form
    np.testing.assert_allclose(fit.std_errors[x], hc0.std_errors[x], rtol=1e-8)
    p = fit.gradient(d.iloc[:1], se=True)
    np.testing.assert_allclose(p["a_se"], hc3.std_errors["a"], rtol=1e-8)


def test_criterion_is_the_mean_squared_leave_one_out_error():
    d = mixed_frame(60, seed=2)
    bw = [0.5, 0.8, 0.3]
    x = ["a", "b", "g"]
    fit = sp.npregress(d, "y", x, bandwidth=bw, vce="none")
    loo = [
        sp.npregress(d.drop(i), "y", x, bandwidth=bw, vce="none")
        .predict(d.loc[[i]])
        .iloc[0]
        for i in d.index
    ]
    value = fit._lp.criterion(np.array(bw), "cv", False)[0]
    assert value == pytest.approx(np.mean((d.y - loo) ** 2), rel=1e-10)


def test_cross_validation_smooths_out_an_irrelevant_regressor():
    rng = np.random.default_rng(4)
    d = mixed_frame(200, seed=4)
    d["y"] = np.sin(2 * d.a) + rng.normal(0, 0.3, 200)
    fit = sp.npregress(d, "y", ["a", "b"], degree=0, vce="none")
    assert fit.bandwidths["a"] < 1.0
    assert fit.bandwidths["b"] > 3.0  # the range of b
    assert fit.gradients["b"].abs().max() < 0.1


# ---- inference -------------------------------------------------------------
def test_standard_errors_equal_simulated_spread():
    """90 samples of 150: averages, points and derivatives at fixed
    bandwidths. The simulated spread has a relative error of 7.5%."""
    rng = np.random.default_rng(7)
    at = pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 2.0], "u": [0, 1]})
    est, se = [], []
    for _ in range(90):
        n = 150
        a, b, u = rng.normal(size=n), rng.uniform(0, 3, n), rng.integers(0, 2, n)
        noise = rng.normal(size=n) * (0.3 + 0.2 * np.abs(a))
        d = pd.DataFrame(
            {"a": a, "b": b, "u": u, "y": np.sin(1.2 * a) + 0.4 * b + u / 2 + noise}
        )
        fit = sp.npregress(
            d, "y", list("abu"), unordered="u", bandwidth=[0.4, 0.8, 0.15]
        )
        p, g = fit.predict(at, se=True), fit.gradient(at, se=True)
        m = fit.margins({"a": 0.5})
        est.append(np.r_[fit.params, p["fit"], g["a"], m["margin"]])
        se.append(np.r_[fit.std_errors, p["se"], g["a_se"], m["se"]])
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert ratio.min() > 0.80 and ratio.max() < 1.20


def test_bootstrap_and_analytic_standard_errors_agree():
    d = mixed_frame(150, seed=3)
    opts = {"bandwidth": [0.5, 1.0], "degree": 1}
    a = sp.npregress(d, "y", ["a", "b"], **opts)
    b = sp.npregress(d, "y", ["a", "b"], vce="bootstrap", reps=200, seed=1, **opts)
    np.testing.assert_allclose(b.params, a.params, rtol=1e-12)
    np.testing.assert_allclose(b.std_errors, a.std_errors, rtol=0.2)
    again = sp.npregress(d, "y", ["a", "b"], vce="bootstrap", reps=200, seed=1, **opts)
    pd.testing.assert_frame_equal(b.conf_int(), again.conf_int())


def test_clustering_undoes_duplication():
    """Every row three times: clustered on the original row, standard errors
    are those of the original sample up to G/(G-1)."""
    d = mixed_frame(80).assign(id=np.arange(80))
    big = pd.concat([d] * 3, ignore_index=True)
    opts = {"bandwidth": [0.6, 1.0]}
    one = sp.npregress(d, "y", ["a", "b"], **opts)
    three = sp.npregress(big, "y", ["a", "b"], cluster="id", **opts)
    want = one.std_errors * np.sqrt(80 / 79)
    np.testing.assert_allclose(three.std_errors, want, rtol=1e-9)


# ---- input handling --------------------------------------------------------
def test_missing_values_index_and_dtypes():
    d = mixed_frame(100)
    d.index = [f"r{i}" for i in range(100)]
    holes = d.copy()
    holes.iloc[[3, 7], 0] = np.nan
    holes.iloc[11, 2] = None
    x = ["a", "b", "g"]
    fit = sp.npregress(holes, "y", x, bandwidth=[0.5, 1, 0.2])
    clean = d.drop(index=["r3", "r7", "r11"])
    ref = sp.npregress(clean, "y", x, bandwidth=[0.5, 1, 0.2])
    assert fit.nobs == 97 and fit.fitted.index.equals(clean.index)
    np.testing.assert_array_equal(fit.fitted, ref.fitted)
    # text, categorical and a bandwidth by name are the same model
    cat = clean.assign(g=clean.g.astype("category"))
    by_name = sp.npregress(cat, "y", x, bandwidth={"g": 0.2, "a": 0.5, "b": 1})
    np.testing.assert_array_equal(by_name.fitted, ref.fitted)
    # a row with a missing regressor predicts a missing value
    p = fit.predict(holes.iloc[:5], se=True)
    assert p["fit"].isna().tolist() == [False, False, False, True, False]
    assert p.index.tolist() == ["r0", "r1", "r2", "r3", "r4"]


def test_ordered_values_set_the_distance():
    """Values 1, 2, 4 of a numeric ordered variable are 1 and 2 apart;
    labels of an ordered categorical are one step apart."""
    d = mixed_frame(120)
    d["o"] = d["o"].replace({3: 4})
    gap = sp.npregress(d, "y", "o", ordered="o", degree=0, bandwidth=0.5)
    s, n = d.groupby("o")["y"].sum(), d.groupby("o")["y"].size()
    w = np.array([0.5**3, 0.5**2, 1.0])
    want = (w * s).sum() / (w * n).sum()
    assert gap.predict(pd.DataFrame({"o": [4]})).iloc[0] == pytest.approx(want)
    lab = d.assign(
        o=pd.Categorical(d.o.map({1: "lo", 2: "mid", 4: "hi"}), ["lo", "mid", "hi"])
    )
    lab["o"] = lab["o"].cat.as_ordered()
    step = sp.npregress(lab, "y", "o", degree=0, bandwidth=0.5)
    w = np.array([0.25, 0.5, 1.0])
    want = (w * s).sum() / (w * n).sum()
    got = step.predict(pd.DataFrame({"o": ["hi"]})).iloc[0]
    assert got == pytest.approx(want)


def test_tables_and_plot():
    import matplotlib

    matplotlib.use("Agg")
    d = mixed_frame(100)
    fit = sp.npregress(d, "y", ["a", "g"], bandwidth=[0.5, 0.2])
    t = fit.tidy()
    assert t["term"].tolist() == ["mean", "a", "g[q vs p]", "g[r vs p]"]
    np.testing.assert_allclose(t["statistic"], t["estimate"] / t["std_error"])
    wide, narrow = fit.conf_int(0.01), fit.conf_int(0.10)
    assert (wide["lower"] < narrow["lower"]).all()
    assert "a" in fit.summary() and "unordered" in fit.summary()
    line = fit.plot("a").lines[0]
    at = pd.DataFrame({"a": line.get_xdata(), "g": d.g.mode().iloc[0]})
    np.testing.assert_allclose(line.get_ydata(), fit.predict(at))


def test_unidentified_points_are_reported():
    d = mixed_frame(60)
    d.loc[0, "a"] = 50.0
    with pytest.warns(RuntimeWarning, match="1 of 60 observations"):
        fit = sp.npregress(d, "y", "a", kernel="epanechnikov", bandwidth=1.5)
    assert np.isnan(fit.fitted[0]) and np.isfinite(fit.params).all()


@pytest.mark.parametrize(
    "x, options, match",
    [
        ("a", {"degree": 4}, "degree"),
        ("a", {"kernel": "box"}, "kernel"),
        ("a", {"order": 3}, "order"),
        ("a", {"bandwidth": "silverman"}, "bandwidth"),
        ("a", {"bandwidth": -1.0}, "bandwidth"),
        ("a", {"bandwidth": [1.0, 2.0]}, "bandwidth"),
        (["a", "g"], {"bandwidth": [0.5, 1.5]}, "g"),
        ("a", {"vce": "hc9"}, "vce"),
        ("a", {"alpha": 2}, "alpha"),
        ("a", {"reps": "many"}, "reps"),
        ("a", {"discrete_terms": "dummies"}, "discrete_terms"),
        ("g", {"unordered_kernel": "gaussian"}, "unordered"),
        ([], {}, "empty"),
        (["a", "y"], {}, "also a regressor"),
        ("a", {"unordered": "g"}, "g"),
    ],
)
def test_bad_options_are_typed_errors(x, options, match):
    with pytest.raises(MethodIncompatibility, match=match) as err:
        sp.npregress(mixed_frame(50), "y", x, **options)
    assert err.value.recovery_hint


def test_data_errors():
    d = mixed_frame(50).assign(c=1.0, k=1)
    with pytest.raises(DataInsufficient, match="do not vary"):
        sp.npregress(d, "y", ["a", "c"])
    with pytest.raises(DataInsufficient, match="single cluster"):
        sp.npregress(d, "y", "a", bandwidth=0.5, cluster="k")
    with pytest.raises(DataInsufficient):
        sp.npregress(d.iloc[:3], "y", "a", bandwidth=0.5)
    fit = sp.npregress(d, "y", ["a", "g"], bandwidth=[0.5, 0.2])
    with pytest.raises(MethodIncompatibility, match="zz"):
        fit.predict(pd.DataFrame({"a": [0.0], "g": ["zz"]}))
    with pytest.raises(MethodIncompatibility, match="not regressors"):
        fit.margins({"b": 1})
