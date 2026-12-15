"""``sp.qcount``: the jittered count quantile regression (Machado and Santos
Silva 2005). The comparison with SSC ``qcount`` is in
``reference_parity/test_count_models_b7_parity``."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _data(n=400, seed=5):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "d": (rng.random(n) < 0.5).astype(float),
            "expo": 1 + rng.random(n),
        }
    )
    mu = np.exp(1.0 + 0.4 * d.x - 0.3 * d.d)
    d["y"] = rng.poisson(mu * rng.gamma(3.0, 1 / 3.0, n))
    return d


@pytest.mark.parametrize("tau", [0.4, 0.8])
def test_constant_only_is_the_quantile_of_the_jittered_sample(tau):
    # Y + U has density p_k on (k, k + 1): its quantile is
    # k + (tau - Pr(Y < k)) / p_k, whatever the draws of U
    y = _data().y
    p = y.value_counts(normalize=True).sort_index()
    below = p.cumsum().shift(fill_value=0.0)
    k = int(below[below < tau].index[-1])
    q = k + (tau - below[k]) / p[k]
    fit = sp.qcount(data=pd.DataFrame({"y": y}), y="y", x=[], quantile=tau, reps=60)
    noise = fit.model_info["jitter_se"]["Intercept"] * np.exp(fit.params["Intercept"])
    # a sample quantile is an order statistic: it may sit up to one spacing,
    # 1 / (n p_k) on average, from the quantile
    spacing = 1 / (len(y) * p[k])
    assert abs(tau + np.exp(fit.params["Intercept"]) - q) <= 4 * noise + spacing
    assert set(fit.predict()) == {float(k)}
    # averaged over the noise the score is tau - min(max(q - y, 0), 1); its
    # variance over p_k^2 is the sampling variance of the quantile. 5% is the
    # error of estimating the density p_k with a bandwidth
    score = tau - np.clip(q - y, 0, 1)
    want = np.sqrt(np.mean(score**2) / len(y)) / p[k] / (q - tau)
    assert fit.std_errors["Intercept"] == pytest.approx(want, rel=0.05)


def test_more_draws_shrink_the_simulation_error_only():
    d = _data()
    few = sp.qcount("y ~ x", data=d, reps=25, seed=1)
    many = sp.qcount("y ~ x", data=d, reps=225, seed=2)
    ratio = many.model_info["jitter_se"] / few.model_info["jitter_se"]
    # 1 / sqrt(9), each standard deviation known to 1 / sqrt(2 * 24) = 14%
    assert np.all(np.abs(np.log(ratio * 3)) < 0.6)
    gap = (few.params - many.params).abs()
    assert np.all(gap <= 4.5 * few.model_info["jitter_se"])


def test_same_seed_same_numbers():
    d = _data()
    a = sp.qcount("y ~ x", data=d, reps=10, seed=3)
    b = sp.qcount("y ~ x", data=d, reps=10, seed=3)
    np.testing.assert_array_equal(a.params, b.params)
    np.testing.assert_array_equal(a.std_errors, b.std_errors)


def test_predictions_and_marginal_effects():
    d = _data()
    fit = sp.qcount("y ~ x + d", data=d, quantile=0.75, reps=20)
    b = fit.params
    xb = b["Intercept"] + b["x"] * d.x + b["d"] * d.d
    np.testing.assert_allclose(fit.predict(what="xb"), xb, rtol=1e-12)
    np.testing.assert_allclose(fit.predict(what="qz"), 0.75 + np.exp(xb), rtol=1e-12)
    np.testing.assert_array_equal(fit.predict(), np.ceil(0.75 + np.exp(xb) - 1.0))
    np.testing.assert_array_equal(fit.predict(d.iloc[5:9]), fit.predict()[5:9])
    t = fit.mfx()
    mean = b["Intercept"] + b["x"] * d.x.mean() + b["d"] * d.d.mean()
    assert t.loc["x", "dqz"] == pytest.approx(b["x"] * np.exp(mean), rel=1e-10)
    off = b["Intercept"] + b["x"] * d.x.mean()
    jump = np.exp(off + b["d"]) - np.exp(off)
    assert t.loc["d", "dqz"] == pytest.approx(jump, rel=1e-10)
    # delta method, with the gradient by central differences
    V = np.asarray(fit.data_info["var_cov"])
    names = list(b.index)
    m = np.array([1.0, d.x.mean(), d.d.mean()])[
        [["Intercept", "x", "d"].index(n) for n in names]
    ]

    def effect(c):
        return c[names.index("x")] * np.exp(m @ c)

    eye = np.eye(3) * 1e-6
    g = [(effect(b.values + e) - effect(b.values - e)) / 2e-6 for e in eye]
    assert t.loc["x", "std_error"] == pytest.approx(np.sqrt(g @ V @ g), rel=1e-6)


def test_exposure_is_an_offset_with_coefficient_one():
    d = _data()
    d["lne"] = np.log(d.expo)
    a = sp.qcount("y ~ x", data=d, reps=10, exposure="expo")
    b = sp.qcount("y ~ x", data=d, reps=10, offset="lne")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-10)


def test_missing_rows_and_index():
    d = _data()
    holes = d.copy()
    holes.loc[[2, 9], "x"] = np.nan
    holes.index = [f"r{i}" for i in range(len(d))]
    a = sp.qcount("y ~ x", data=holes, reps=10)
    b = sp.qcount("y ~ x", data=d.drop([2, 9]), reps=10)
    np.testing.assert_allclose(a.params, b.params)
    assert a.data_info["nobs"] == len(d) - 2


@pytest.mark.parametrize(
    "opts", [dict(quantile=0.0), dict(quantile=1.2), dict(reps=0), dict(reps=2.5)]
)
def test_refusals(opts):
    with pytest.raises(MethodIncompatibility):
        sp.qcount("y ~ x", data=_data(60), **opts)


def test_refuses_fractional_outcomes():
    d = _data(60)
    d["y"] = d.y + 0.5
    with pytest.raises(MethodIncompatibility, match="count"):
        sp.qcount("y ~ x", data=d, reps=5)
