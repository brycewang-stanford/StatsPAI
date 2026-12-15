"""``sp.inferences`` against R boot, R marginaleffects and known truths.

* intervals from given resamples: ``boot::boot.ci`` (``_generate_boot_ci_R.R``);
* conformal intervals and sets: ``marginaleffects::inferences``
  (``_generate_me_toolkit_R.R``), where nothing is random (a split given by
  the user);
* CV+ intervals and class sets: MAPIE 1.6.0 (``_generate_cv_plus_mapie.py``)
  with the folds of the same seed;
* simulation: the exact distribution of ``exp(b)`` when ``b`` is normal;
* bootstrap: the standard error of a mean, known in closed form, and the
  coverage of conformal sets on simulated data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.postestimation._resampling import (
    acceleration_from_counts,
    acceleration_from_jackknife,
    interval,
)

FIX = Path(__file__).parent / "_fixtures"
BOOT = json.loads((FIX / "boot_ci_R.json").read_text(encoding="utf-8"))
MAPIE = json.loads((FIX / "cv_plus_mapie.json").read_text(encoding="utf-8"))
CONFORMAL = json.loads((FIX / "me_toolkit_R.json").read_text(encoding="utf-8"))[
    "conformal"
]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "marginaleffects_data.csv")


# -- intervals from the same resamples --------------------------------------


def test_boot_ci_intervals(data):
    d = data.head(30)
    rows = np.array(BOOT["indices"]) - 1
    x, z = np.exp(d["x"].to_numpy()), np.exp(d["z"].to_numpy())
    t0 = x.mean() / z.mean()
    t = x[rows].mean(axis=1) / z[rows].mean(axis=1)
    np.testing.assert_allclose(t, BOOT["t"], rtol=1e-12)
    counts = np.array([np.bincount(r, minlength=30) for r in rows])
    a = acceleration_from_counts(t[:, None], counts)[0]
    np.testing.assert_allclose(a, BOOT["accel_regression"], rtol=1e-9)
    for level in (0.8, 0.95):
        ref = BOOT[f"ci{int(100 * level)}"]
        for kind in ("norm", "basic", "perc", "bca"):
            ours = interval(t0, t, level, kind, a)
            np.testing.assert_allclose(ours, ref[kind], rtol=1e-9, err_msg=kind)


def test_jackknife_acceleration(data):
    d = data.head(30)
    x, z = np.exp(d["x"].to_numpy()), np.exp(d["z"].to_numpy())
    left = np.array(
        [np.delete(x, i).mean() / np.delete(z, i).mean() for i in range(30)]
    )
    # boot centres the jackknife values on the estimate, the BCa formula of
    # Efron and Tibshirani (eq. 14.15) on their own mean
    L = np.array(BOOT["influence_jackknife"])
    np.testing.assert_allclose(29 * (x.mean() / z.mean() - left), L, rtol=1e-9)
    L = L - L.mean()
    expected = np.sum(L**3) / (6 * np.sum(L**2) ** 1.5)
    ours = acceleration_from_jackknife(left[:, None])[0]
    np.testing.assert_allclose(ours, expected, rtol=1e-9)


# -- conformal --------------------------------------------------------------


def test_conformal_split(data):
    train, calib, new = data[:200], data[200:340], data[340:]
    ref = CONFORMAL["split"]
    table = sp.predictions(sp.regress("yc ~ x + b", train), newdata=new, conf_level=0.9)
    out = sp.inferences(table, "conformal_split", data_calib=calib)
    np.testing.assert_allclose(out["pred_low"], ref["pred.low"], rtol=1e-9)
    np.testing.assert_allclose(out["pred_high"], ref["pred.high"], rtol=1e-9)
    assert out.attrs["n_calibration"] == 140


@pytest.mark.parametrize("case,folds", [("folds6", 6), ("loo", 60)])
def test_conformal_cv_plus(data, case, folds):
    ref, train, new = MAPIE[case], data[:60], data[340:]
    table = sp.predictions(sp.regress("yc ~ x + b", train), newdata=new, conf_level=0.8)
    out = sp.inferences(table, "conformal_cv+", folds=folds, seed=7)
    cv = sp.conformal_regression("yc ~ x + b", train, new, "cv+", 0.2, 0.5, 7, folds)
    ends = [(out["pred_low"], out["pred_high"]), (cv["lower"], cv["upper"])]
    if case == "loo":  # one row per fold is the jackknife+
        plus = sp.conformal_regression("yc ~ x + b", train, new, "jackknife+", 0.2)
        ends.append((plus["lower"], plus["upper"]))
    for low, high in ends:
        np.testing.assert_allclose(low, ref["low"], rtol=1e-9)
        np.testing.assert_allclose(high, ref["high"], rtol=1e-9)


def test_conformal_cv_plus_sets(data):
    from sklearn.linear_model import LogisticRegression

    train, new = data[:60], data[340:]
    X = ["x", "z", "cnt"]
    fit = LogisticRegression(tol=1e-12, max_iter=10000).fit(train[X], train["g"])
    out = sp.inferences(
        sp.predictions(fit, newdata=new[X], conf_level=0.8),
        "conformal_cv+",
        data_train=train[X + ["g"]],
        y="g",
        folds=6,
        seed=7,
    )
    ours = [" ".join(str(int(c)) for c in s) for s in out["pred_set"]]
    assert ours == MAPIE["sets"]


def test_cv_plus_of_r_is_not_cv_plus(data):
    """R marginaleffects' "conformal_cv+" returns the prediction of the full
    fit -/+ one quantile of the cross-validated residuals, the plain CV
    interval, for which Barber et al. (2021) show there is no guarantee.
    The mechanism, so that the difference is not taken for an error here."""
    ref, tiny = CONFORMAL["cv_plus"], data[:20]
    X = np.column_stack([np.ones(20), tiny["x"], tiny["b"]])
    y = tiny["yc"].to_numpy()
    H = X @ np.linalg.solve(X.T @ X, X.T)
    left_out = np.sort(np.abs((y - H @ y) / (1 - np.diag(H))))
    half = left_out[int(np.ceil(0.8 * 21)) - 1]
    fit = np.array(ref["estimate"])
    np.testing.assert_allclose(ref["pred.low"], fit - half, rtol=1e-8)
    np.testing.assert_allclose(ref["pred.high"], fit + half, rtol=1e-8)


def test_conformal_softmax_sets(data):
    train, calib, new = data[:200], data[200:340], data[340:]
    fit = sp.mlogit("g ~ x + z + cnt", data=train)
    out = sp.inferences(
        sp.predictions(fit, newdata=new),
        "conformal_split",
        data_calib=calib,
        conf_level=0.8,
    )
    assert len(out) == len(new)
    ours = [" ".join(str(int(c)) for c in s) for s in out["pred_set"]]
    assert ours == CONFORMAL["softmax"]


def test_split_coverage_on_new_rows():
    """Skewed, heteroskedastic errors and a wrong mean: given the calibration
    rows the coverage is Beta(k, n + 1 - k), sd 0.0134 here."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-2, 2, 21000)
    y = x**2 + (0.5 + np.abs(x)) * rng.exponential(size=21000)
    d = pd.DataFrame({"x": x, "y": y})
    fit = sp.regress("y ~ x", d[:500])
    out = sp.inferences(
        sp.predictions(fit, newdata=d[1000:]),
        "conformal_split",
        data_calib=d[500:1000],
        conf_level=0.9,
    )
    inside = (out["pred_low"] <= out["y"]) & (out["y"] <= out["pred_high"])
    k = int(np.ceil(0.9 * 501))
    assert abs(inside.mean() - 0.9) < 4 * stats.beta(k, 501 - k).std()


# -- simulation -------------------------------------------------------------


def test_simulation_of_a_rate_ratio_is_lognormal(data):
    """After a Poisson fit the ratio of a 0/1 regressor is exp(b), so its
    draws are lognormal: quantiles exp(b -/+ z s), sd in closed form."""
    fit = sp.poisson("cnt ~ b", data=data)
    R = 20000
    table = sp.avg_comparisons(fit, "b", comparison="ratio")
    out = sp.inferences(table, "simulation", R=R, seed=4).iloc[0]
    b, s = fit.params["b"], fit.std_errors["b"]
    sd = np.exp(b + s**2 / 2) * np.sqrt(np.expm1(s**2))
    assert out["std_error"] == pytest.approx(sd, rel=4 / np.sqrt(2 * R))
    # standard error of an estimated 2.5% quantile of a normal, in units of s
    mc = np.sqrt(0.025 * 0.975 / R) / stats.norm.pdf(1.959964)
    z = (np.log([out["conf_low"], out["conf_high"]]) - b) / s
    np.testing.assert_allclose(z, [-1.959964, 1.959964], atol=4 * mc)


def test_simulation_of_a_linear_quantity_is_the_delta_method(data):
    fit = sp.regress("yc ~ x * b + z", data=data)
    table = sp.avg_slopes(fit, "x", by="b")
    out = sp.inferences(table, "simulation", R=20000, seed=5, conf_type="norm")
    np.testing.assert_allclose(out["std_error"], table["std_error"], rtol=0.02)
    half = stats.norm.ppf(0.975) * out["std_error"]
    np.testing.assert_allclose(out["conf_high"] - out["estimate"], half, rtol=1e-12)


# -- bootstrap --------------------------------------------------------------


def test_bootstrap_draws_are_the_refits(data):
    """The draws, recomputed by least squares on the same resamples."""
    d = data.head(80)
    fit = sp.regress("yc ~ x * b", data=d)
    table = sp.avg_slopes(fit, "x")
    out = sp.inferences(table, "bootstrap", R=40, seed=9)
    X = np.column_stack([np.ones(80), d["x"], d["b"], d["x"] * d["b"]])
    y, b = d["yc"].to_numpy(), d["b"].to_numpy()
    rng = np.random.default_rng(9)
    expected = []
    for _ in range(40):
        i = rng.integers(0, 80, 80)
        coef = np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        # averaged over the resample's own rows
        expected.append(coef[1] + coef[3] * b[i].mean())
    draws = np.asarray(out.attrs["draws"])[:, 0]
    np.testing.assert_allclose(draws, expected, rtol=1e-9)
    assert out["std_error"].iloc[0] == pytest.approx(np.std(expected, ddof=1))


def test_cluster_bootstrap_draws_whole_clusters(data):
    d = data.head(90).assign(firm=np.repeat(np.arange(18), 5)[::-1])
    fit = sp.regress("yc ~ x", data=d, cluster="firm")
    out = sp.inferences(sp.hypotheses(fit, "x = 0"), "bootstrap", R=25, seed=2)
    assert out.attrs["cluster"] == "firm" and out.attrs["n_resampled"] == 18
    X = np.column_stack([np.ones(90), d["x"]])
    y, firm = d["yc"].to_numpy(), d["firm"].to_numpy()
    codes = pd.factorize(firm)[0]
    rng = np.random.default_rng(2)
    expected = []
    for _ in range(25):
        i = np.concatenate(
            [np.flatnonzero(codes == g) for g in rng.integers(0, 18, 18)]
        )
        expected.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][1])
    np.testing.assert_allclose(
        np.asarray(out.attrs["draws"])[:, 0], expected, rtol=1e-9
    )


def test_bootstrap_of_a_mixed_model_relabels_the_groups():
    """A group drawn twice enters as two groups with their own effects, not
    as one group of twice the size (Stata's ``bootstrap, idcluster()``)."""
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"g": np.repeat(np.arange(12), 4)})
    d["x"] = rng.normal(size=48)
    d["y"] = rng.normal(size=12)[d["g"]] + 0.3 * d["x"] + rng.normal(size=48)
    fit = sp.mixed(d, "y", ["x"], "g")
    table = sp.avg_predictions(fit, newdata=d.head(1).assign(x=0.0))
    out = sp.inferences(table, "bootstrap", R=6, seed=1)
    draws = np.asarray(out.attrs["draws"])[:, 0]
    codes = d["g"].to_numpy()
    rng = np.random.default_rng(1)
    for r in range(6):
        drawn = rng.integers(0, 12, 12)
        rows = np.concatenate([np.flatnonzero(codes == g) for g in drawn])
        boot = d.iloc[rows].assign(g=np.repeat(np.arange(12), 4))
        expected = sp.mixed(boot, "y", ["x"], "g").params.iloc[0]
        assert draws[r] == pytest.approx(expected, rel=1e-6)
