"""``sp.arimax`` and ``sp.arima_outliers``: known truth and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


def _series(n=240, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.5 * noise[t - 1] + e[t]
    return noise


def test_plain_regressors_equal_sp_arima():
    rng = np.random.default_rng(1)
    y = _series()
    x = rng.normal(size=240)
    df = pd.DataFrame({"y": 3 + 2 * x + y, "x": x})
    df["w"] = df["y"].cumsum()
    for col, order, seas in (
        ("y", (1, 0, 1), None),
        ("w", (0, 1, 2), None),
        ("y", (1, 0, 0), (1, 0, 0, 4)),
    ):
        a = sp.arimax(col, order, seas, data=df, exog=["x"])
        b = sp.arima(
            col, order=order, seasonal_order=seas, exog=["x"], data=df, vce="oim"
        )
        # the same exact likelihood by two programs and two optimisers
        assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-8)
        assert a.aic == pytest.approx(b.aic, abs=1e-7)
        assert a.bic == pytest.approx(b.bic, abs=1e-7)
        names = list(a.params.index)
        np.testing.assert_allclose(a.params, b.params[names], atol=2e-5)
        np.testing.assert_allclose(a.std_errors, b.se[names], rtol=2e-3)
        fa = a.forecast(5, exog=pd.DataFrame({"x": np.ones(5)}))
        fb = b.forecast(5, exog=np.ones((5, 1)))
        np.testing.assert_allclose(fa.to_numpy(), fb.to_numpy(), rtol=1e-5)


def test_units_of_the_series_do_not_matter():
    y = _series()
    y[120:] += 4 * 0.8 ** np.arange(120)
    kw = dict(
        order=(1, 0, 0),
        interventions={"s": ("pulse", 120)},
        transfer={"s": (1, 0)},
    )
    a, b = sp.arimax(y, **kw), sp.arimax(1e5 * y, **kw)
    up = np.array([1e5, 1e5, 1, 1])
    np.testing.assert_allclose(b.params, a.params * up, rtol=1e-6)
    np.testing.assert_allclose(b.std_errors, a.std_errors * up, rtol=1e-6)
    assert b.log_likelihood == pytest.approx(a.log_likelihood - 240 * np.log(1e5))


def test_transfer_function_recovers_the_truth_with_calibrated_intervals():
    # y_t = 2 + (1 + 0.5 B) / (1 - 0.6 B) x_{t-2} + AR(1) noise
    from scipy.signal import lfilter

    truth = np.array([2, 1.0, 0.5, 0.6, 0.5])
    z, gains = [], []
    for r in range(20):
        rng = np.random.default_rng(r)
        x = rng.normal(size=202)
        lagged = np.r_[0, 0, x[:-2]]
        noise = lfilter([1.0], [1, -0.5], rng.normal(size=302))[100:]
        df = pd.DataFrame({"x": x})
        df["y"] = 2 + lfilter([1, 0.5], [1, -0.6], lagged) + noise
        res = sp.arimax("y", (1, 0, 0), data=df, transfer={"x": (1, 1, 2)})
        z.append((res.params.to_numpy() - truth) / res.std_errors.to_numpy())
        gains.append((res.gain["gain"].iloc[0] - 3.75) / res.gain["std_error"].iloc[0])
    z = np.array(z)
    # 20 replications: the mean of z has s.d. 0.22, its s.d. 0.16
    assert np.abs(z.mean(axis=0)).max() < 4 * 0.22
    assert z.std(axis=0).min() > 0.5 and z.std(axis=0).max() < 1.6
    assert 0.5 < np.std(gains) < 1.6


def test_gradual_level_shift_and_its_responses():
    n = 200
    path = np.where(np.arange(n) >= 100, 3 * (1 - 0.5 ** (np.arange(n) - 99.0)), 0)
    y = pd.Series(
        path + 1e-3 * _series(n), index=pd.period_range("2000-01", periods=n, freq="M")
    )
    when = y.index[100]
    res = sp.arimax(
        y, (1, 0, 0), interventions={"law": ("step", when)}, transfer={"law": (1, 0)}
    )
    # step through 1.5 / (1 - 0.5 B): reaches 3
    assert res.params["law:omega0"] == pytest.approx(1.5, abs=1e-2)
    assert res.params["law:delta1"] == pytest.approx(0.5, abs=1e-2)
    assert res.gain.loc["law", "gain"] == pytest.approx(3.0, abs=1e-2)
    w, d = res.params["law:omega0"], res.params["law:delta1"]
    irf = res.impulse_response("law", 6)
    np.testing.assert_allclose(irf["response"], w * d ** np.arange(7), rtol=1e-12)
    cum = res.impulse_response("law", 400, cumulative=True)
    assert cum["response"].iloc[-1] == pytest.approx(res.gain.loc["law", "gain"])
    assert cum["std_error"].iloc[-1] == pytest.approx(res.gain.loc["law", "std_error"])
    # the parts add up to the series
    np.testing.assert_allclose(res.effects.sum(axis=1) + res.noise, y, atol=1e-12)
    fc = res.forecast(3)
    assert list(fc.index.astype(str)) == ["2016-09", "2016-10", "2016-11"]
    np.testing.assert_allclose(fc["forecast"], 3.0, atol=0.02)


def test_innovation_outlier_is_an_impulse_in_the_innovations():
    # one innovation of size 8 in an ARIMA(1,1,0): the outlier's effect is its
    # psi weights, and the innovation at that date is absorbed exactly
    rng = np.random.default_rng(4)
    e = rng.normal(size=200)
    e[90] += 8
    w = np.zeros(200)
    for t in range(1, 200):
        w[t] = 0.6 * w[t - 1] + e[t]
    y = np.cumsum(w)
    res = sp.arimax(y, (1, 1, 0), innovation_outliers=[90])
    assert res.residuals.iloc[90] == pytest.approx(0.0, abs=1e-8)
    phi = res.params["ar.L1"]
    psi = np.cumsum(phi ** np.arange(109.0))
    effect = res.effects["IO.90"].to_numpy()
    np.testing.assert_allclose(effect[90:199], res.params["IO.90"] * psi, rtol=1e-10)
    assert np.all(effect[:90] == 0)


def test_rows_before_the_series_feed_the_filter():
    rng = np.random.default_rng(6)
    x = 5 + rng.normal(size=300)
    u = np.zeros(300)
    for t in range(1, 300):
        u[t] = 0.9 * u[t - 1] + x[t]
    y = u + rng.normal(size=300)
    df = pd.DataFrame({"y": np.where(np.arange(300) < 100, np.nan, y), "x": x})
    with_past = sp.arimax("y", (0, 0, 0), data=df, transfer={"x": (1, 0)})
    cut = sp.arimax("y", (0, 0, 0), data=df.iloc[100:], transfer={"x": (1, 0)})
    assert with_past.n == cut.n == 200
    # with the past of x the truth fits (innovation variance one); without it the
    # filter starts 50 units away from where the series is
    assert with_past.sigma2 == pytest.approx(1.0, abs=0.25)
    assert with_past.params["x:delta1"] == pytest.approx(0.9, abs=0.02)
    assert cut.sigma2 > 3 * with_past.sigma2


def test_what_cannot_be_estimated_is_refused():
    y = pd.Series(_series())
    df = pd.DataFrame({"y": y, "x": np.arange(240.0), "txt": "a"})
    with pytest.raises(IdentificationFailure):  # the step is the constant
        sp.arimax(y, (1, 0, 0), interventions={"s": ("step", 0)})
    with pytest.raises(IdentificationFailure):  # constant once differenced twice
        sp.arimax("y", (0, 2, 1), data=df, exog="x")
    with pytest.raises(DataInsufficient):
        sp.arimax(y.iloc[:6], (2, 0, 2))
    with pytest.raises(DataInsufficient):
        sp.arimax(np.ones(50), (1, 0, 0))
    with pytest.raises(ColumnNotFound):
        sp.arimax("y", (1, 0, 0), data=df, transfer={"z": (1, 0)})
    bad = [
        dict(exog="txt", data=df),
        dict(transfer={"x": (1,)}, data=df),
        dict(transfer={"x": (1, -1)}, data=df),
        dict(interventions={"x": ("step", 5)}, data=df),
        dict(interventions={"s": ("jump", 5)}, data=df),
        dict(interventions={"s": ("step", 999)}, data=df),
        dict(trend="ct", data=df),
        dict(order=([1, 3], 0, 0), data=df),
        dict(order=(1, 1, 0), innovation_outliers=[0], data=df),
    ]
    for kw in bad:
        with pytest.raises(MethodIncompatibility):
            sp.arimax("y", **kw)


def test_outlier_effects_are_generalised_least_squares_estimates():
    # given the fitted ARMA coefficients, the additive effect is the
    # coefficient of a pulse: the maximiser of the likelihood in that direction
    y = _series(150, seed=8)
    fit = sp.arimax(y, (1, 0, 1), trend="n")
    out = sp.arima_outliers(fit, scale="ml")
    for t in (30, 100, 149):
        pulse = (np.arange(150) == t).astype(float)
        both = sp.arimax(y, (1, 0, 1), trend="n", exog=pd.Series(pulse, name="p"))
        base = fit.params.to_dict()

        def ll(w):
            return both._loglik_at(pd.Series({"p": w, **base}))

        w = out.statistics["ao_effect"].iloc[t]
        grid = [ll(w - 1e-3), ll(w), ll(w + 1e-3)]
        top = w + 1e-3 * 0.5 * (grid[0] - grid[2]) / (grid[0] - 2 * grid[1] + grid[2])
        assert top == pytest.approx(w, abs=1e-6)
        # statistic^2 = reduction of the sum of squares over sigma^2
        ratio = 2 * (ll(w) - ll(0.0)) / 150
        stat2 = 150 * (1 - np.exp(-ratio))
        assert out.statistics["ao_stat"].iloc[t] ** 2 == pytest.approx(stat2, rel=1e-5)


def test_false_alarm_rate_of_the_outlier_search():
    # for a mean with white noise the innovation statistic is the internally
    # studentised residual, whose exact distribution is a transformed t
    from scipy import stats

    n, hits = 100, 0
    for r in range(200):
        y = np.random.default_rng(r).normal(size=n)
        out = sp.arima_outliers(sp.arimax(y, (0, 0, 0)), kind="io", scale="ml")
        if r < 3:
            z = (y - y.mean()) / y.std()
            np.testing.assert_allclose(out.statistics["io_stat"], z, atol=1e-8)
        hits += len(out.outliers) > 0
    assert out.critical == pytest.approx(stats.norm.isf(0.05 / 200))
    c = out.critical
    t = c * np.sqrt((n - 2) / (n - 1 - c**2))
    level = 1 - (1 - 2 * stats.t.sf(t, n - 2)) ** n  # 0.036, below 0.05
    assert abs(hits / 200 - level) < 3 * np.sqrt(level * (1 - level) / 200)


def test_outlier_types_and_checks():
    y = _series(200, seed=9)
    io = y + np.r_[np.zeros(80), 9 * 0.5 ** np.arange(120.0)]
    ao = y + 9.0 * (np.arange(200) == 80)
    dates = pd.date_range("2001-01-01", periods=200, freq="D")
    for series, kind in ((io, "IO"), (ao, "AO")):
        res = sp.arima_outliers(sp.arima(pd.Series(series, dates), order=(1, 0, 0)))
        assert res.outliers.iloc[0]["type"] == kind
        assert res.outliers.index[0] == dates[80]
        assert "Bonferroni" in res.summary()
    fit = sp.arima(y, order=(1, 0, 0))
    with pytest.raises(MethodIncompatibility):
        sp.arima_outliers(fit, kind="ls")
    with pytest.raises(MethodIncompatibility):
        sp.arima_outliers(fit, alpha=0)
    with pytest.raises(MethodIncompatibility):
        sp.arima_outliers(y)
