"""Known-truth and contract tests of the threshold and smooth-transition
models: sp.tar, sp.tar_test, sp.prnd_test, sp.star, sp.star_test,
sp.stvar, sp.tvecm, sp.tvecm_test, sp.nnar and sp.tvar(grid=)."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _setar(n=300, seed=0):
    return sp.tar_simulate(
        [1.0, 0.5, 0.0, -0.3],
        [-0.6, 0.4],
        0.3,
        delay=2,
        sigma=(1.0, 0.6),
        n=n,
        seed=seed,
    )


def _lstar(n=500, seed=8):
    e = np.random.default_rng(seed).standard_normal(n + 100)
    y = np.zeros(n + 100)
    for t in range(2, n + 100):
        G = 1.0 / (1.0 + np.exp(-2.5 * (y[t - 2] - 0.2)))
        low = -1.5 + 0.6 * y[t - 1] - 0.5 * y[t - 2]
        y[t] = low * (1 - G) + (1.6 + 0.2 * y[t - 1] - 0.4 * y[t - 2]) * G + e[t]
    return y[100:]


def _vecm(n=400, seed=0, slope=-0.5, cut=-1.0):
    rng = np.random.default_rng(seed)
    y = np.zeros((n + 100, 2))
    for t in range(1, n + 100):
        w = y[t - 1, 0] - y[t - 1, 1]
        pull = [slope, 0.2] if w <= cut else [-0.1, 0.0]
        y[t] = y[t - 1] + np.array(pull) * w + rng.normal(size=2)
    return pd.DataFrame(y[100:], columns=["a", "b"])


# -- TAR --------------------------------------------------------------------


def test_tar_search_is_the_brute_force_minimum():
    y = _setar(150, seed=3)
    fit = sp.tar(y, 1, 2, 1, method="cls", trim=0.15)
    n, m = y.size, 2
    t = np.arange(m, n)
    X = np.column_stack([np.ones(n - m), y[t - 1], y[t - 2]])
    z, Y = y[t - 1], y[t]

    def rss(A, b):
        return float(np.sum((b - A @ np.linalg.lstsq(A, b, rcond=None)[0]) ** 2))

    best = min(
        (rss(X[z <= r][:, :2], Y[z <= r]) + rss(X[z > r], Y[z > r]), r)
        for r in np.sort(z)[int(np.floor(0.15 * z.size)) - 1 : -20]
        if (z <= r).mean() <= 0.86
    )
    assert fit.rss["low"] + fit.rss["high"] == pytest.approx(best[0], rel=1e-10)
    assert fit.threshold == best[1]


def test_tar_is_two_regressions_at_a_given_threshold():
    y = _setar(300, seed=1)
    fit = sp.tar(y, 1, 1, 2, threshold=0.3, order_select=False)
    t = np.arange(2, y.size)
    low = y[t - 2] <= 0.3
    df = pd.DataFrame({"y": y[t], "l1": y[t - 1]})
    for reg, keep in (("low", low), ("high", ~low)):
        ols = sp.regress("y ~ l1", data=df[keep])
        np.testing.assert_allclose(
            fit.params[[f"{reg}:_cons", f"{reg}:L1"]], ols.params, rtol=1e-10
        )
        np.testing.assert_allclose(
            fit.std_errors[[f"{reg}:_cons", f"{reg}:L1"]], ols.std_errors, rtol=1e-10
        )


def test_tar_recovers_threshold_delay_and_scale():
    y = _setar(3000, seed=5)
    fit = sp.tar(y, 3, 1, delay=[1, 2, 3])
    assert fit.delay == 2
    # the threshold estimate converges at rate n: 3000 observations put it
    # within a few order statistics of 0.3
    assert abs(fit.threshold - 0.3) < 0.05
    assert abs(fit.sigma2["low"] - 1.0) < 0.1 and abs(fit.sigma2["high"] - 0.36) < 0.05
    assert fit.orders == (3, 1)


def test_tar_scale_and_index():
    y = pd.Series(
        _setar(200, 2), index=pd.period_range("1950Q1", periods=200, freq="Q")
    )
    a, b = sp.tar(y, 2, 2), sp.tar(1000.0 * y + 5.0, 2, 2)
    assert b.threshold == pytest.approx(1000.0 * a.threshold + 5.0, rel=1e-9)
    assert a.orders == b.orders
    assert a.forecast(3).index[0] == pd.Period("2000Q1", freq="Q")
    assert a.residuals.index[-1] == y.index[-1]


def test_tar_forecast_first_step_is_the_regression_line():
    y = _setar(400, 4)
    fit = sp.tar(y, 1, 1, 2, threshold=0.3, order_select=False)
    reg = "low" if y[-2] <= 0.3 else "high"
    line = fit.params[f"{reg}:_cons"] + fit.params[f"{reg}:L1"] * y[-1]
    sd = np.sqrt(fit.rss[reg] / fit.n_regime[reg])
    out = fit.forecast(1, n_paths=20000, seed=1)
    assert out["forecast"].iloc[0] == pytest.approx(line, abs=5 * sd / np.sqrt(20000))
    half = (out["upper_95"] - out["lower_95"]).iloc[0] / 2
    assert half == pytest.approx(1.96 * sd, rel=0.06)


def test_tar_skeleton_of_a_linear_map_converges_to_its_mean():
    sim = sp.tar_simulate([1.0, 0.5], [1.0, 0.5], 0.0, n=400, seed=0)
    fit = sp.tar(sim, 1, 1, threshold=float(np.median(sim)), order_select=False)
    path = fit.skeleton(400)
    last = float(path[-1])
    reg = "low" if last <= fit.threshold else "high"
    assert last == pytest.approx(
        fit.params[f"{reg}:_cons"] + fit.params[f"{reg}:L1"] * last, abs=1e-8
    )


def test_tar_simulate_follows_its_recursion():
    e = np.array([0.1, -0.2, 0.3, 0.0])
    out = sp.tar_simulate(
        [1.0, 0.5],
        [-1.0, 0.2],
        0.0,
        sigma=(1.0, 2.0),
        n=4,
        burnin=0,
        start=[0.5],
        shocks=e,
    )
    y, want = 0.5, []
    for s in e:
        y = 1.0 + 0.5 * y + s if y <= 0 else -1.0 + 0.2 * y + 2.0 * s
        want.append(y)
    np.testing.assert_allclose(out, want, rtol=1e-12)


def test_tar_tests_hold_their_level_and_have_power():
    rng = np.random.default_rng(0)
    p = {"lr": [], "arranged": []}
    for _ in range(300):
        e = rng.standard_normal(200)
        y = np.zeros(200)
        for t in range(1, 200):
            y[t] = 0.4 * y[t - 1] + e[t]
        for k in p:
            p[k].append(sp.tar_test(y, 1, 1, method=k).pvalue)
    for k in p:  # 5% level, 300 samples: 4 standard errors are 0.05
        assert 0.0 < np.mean(np.array(p[k]) < 0.05) < 0.1
    for k in p:
        assert sp.tar_test(_setar(300, 1), 1, 2, method=k).pvalue < 1e-3


def test_prnd_test_is_standard_normal_under_independence():
    rng = np.random.default_rng(1)
    stat = np.array(
        [sp.prnd_test(rng.standard_normal(300), 8).statistic for _ in range(600)]
    )
    assert abs(stat.mean()) < 0.17 and abs(stat.std() - 1.0) < 0.12


# -- STAR --------------------------------------------------------------------


def test_star_is_a_local_minimum_with_coefficients_profiled_out():
    y = _lstar()
    fit = sp.star(y, order=2, delay=2)
    t = np.arange(2, y.size)
    X = np.column_stack([np.ones(t.size), y[t - 1], y[t - 2]])

    def ssr(g, c):
        G = 1.0 / (1.0 + np.exp(-g * (y[t - 2] - c)))[:, None]
        A = np.hstack([X * (1 - G), X * G])
        return float(np.sum((y[t] - A @ np.linalg.lstsq(A, y[t], rcond=None)[0]) ** 2))

    g, c = fit.params["gamma"], fit.params["c"]
    assert ssr(g, c) == pytest.approx(fit.ssr, rel=1e-10)
    for dg, dc in itertools.product((0.97, 1.0, 1.03), (-0.02, 0.0, 0.02)):
        assert ssr(g * dg, c + dc) >= fit.ssr * (1 - 1e-12)


@pytest.mark.parametrize("seed", [0, 3, 8])
def test_star_search_is_not_beaten_by_an_exhaustive_profile(seed):
    """Transitions close to a step are narrower than a grid for c: every gap
    between observed values has to be tried (seeds 0 and 3 end at a step)."""
    rng = np.random.default_rng(seed)
    y = np.zeros(400)
    for t in range(1, 400):
        G = 1.0 / (1.0 + np.exp(-4.0 * y[t - 1]))
        y[t] = 0.8 * y[t - 1] * (1 - G) - 0.6 * y[t - 1] * G + rng.normal()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sp.star(y)
    x, z = y[:-1], y[1:]
    X = np.column_stack([np.ones(x.size), x])
    s = np.sort(x)
    mid = (s[1:] + s[:-1]) / 2
    mid = mid[(mid > np.quantile(x, 0.1)) & (mid < np.quantile(x, 0.9))]
    best = np.inf
    for g in np.array([1.0, 4.0, 30.0, 200.0, 1000.0]) / np.std(x, ddof=1):
        for c in mid:
            G = 1.0 / (1.0 + np.exp(-np.clip(g * (x - c), -500, 500)))
            A = np.hstack([X * (1 - G)[:, None], X * G[:, None]])
            r = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
            best = min(best, float(r @ r))
    assert fit.ssr <= best * (1 + 1e-9)
    step = [str(w.message) for w in caught if "step" in str(w.message)]
    assert bool(step) == (seed != 8)
    assert x.min() <= fit.params["c"] <= x.max()
    if seed == 8:  # falls all the way to the largest observed value
        assert any("edge of the search range" in str(w.message) for w in caught)
    if seed == 0:  # the hint leads to the gradual fit
        assert "start=(1.3, 0.1328)" in step[0]
        gradual = sp.star(y, start=(1.3, 0.1328))
        assert gradual.params["gamma"] == pytest.approx(1.3, abs=0.01)
        assert gradual.ssr > fit.ssr


def test_star_test_size():
    rng = np.random.default_rng(3)
    p = []
    for _ in range(400):
        e = rng.standard_normal(150)
        y = np.zeros(150)
        for t in range(1, 150):
            y[t] = 0.5 * y[t - 1] + e[t]
        p.append(sp.star_test(y, order=1, delay=1).pvalue)
    assert abs(np.mean(np.array(p) < 0.1) - 0.1) < 0.06  # 4 standard errors


def test_stvar_with_one_equation_is_star():
    y = _lstar()
    a = sp.star(y, order=2, delay=2)
    b = sp.stvar(pd.DataFrame({"y": y}), lags=2, delay=2)
    np.testing.assert_allclose(b.params["gamma"], a.params["gamma"], rtol=1e-5)
    np.testing.assert_allclose(b.params["c"], a.params["c"], rtol=1e-5)
    np.testing.assert_allclose(b.params.iloc[:6], a.params.iloc[:6], rtol=1e-5)


def test_stvar_responses_at_a_fixed_regime_are_those_of_its_var():
    rng = np.random.default_rng(1)
    y = np.zeros((400, 2))
    for t in range(1, 400):
        G = 1 / (1 + np.exp(-3 * y[t - 1, 0]))
        y[t] = (0.8 * (1 - G) - 0.5 * G) * y[t - 1] + rng.normal(size=2)
    fit = sp.stvar(pd.DataFrame(y, columns=["a", "b"]), lags=1)
    A = fit.coefs["low"].loc[["L1.a", "L1.b"]].to_numpy().T
    P = np.linalg.cholesky(fit.sigma.to_numpy())
    irf = fit.irf("low", horizon=3)
    want = np.linalg.matrix_power(A, 3) @ P
    np.testing.assert_allclose(irf.iloc[3].to_numpy().reshape(2, 2), want.T, rtol=1e-10)


# -- TVECM ---------------------------------------------------------------------


def test_tvecm_search_is_the_brute_force_minimum():
    df = _vecm(120, seed=2)
    fit = sp.tvecm(df, lags=0, beta=1.0, n_thresholds=2, criterion="ssr", trim=0.15)
    Y = np.diff(df.to_numpy(), axis=0)
    w = (df["a"] - df["b"]).to_numpy()[:-1]
    X = np.column_stack([w, np.ones(w.size)])

    def ssr(keep):
        B = np.linalg.lstsq(X[keep], Y[keep], rcond=None)[0]
        return float(np.sum((Y[keep] - X[keep] @ B) ** 2))

    s = np.sort(w)
    k = int(np.ceil(0.15 * w.size))
    best = min(
        ssr(w <= s[i - 1]) + ssr((w > s[i - 1]) & (w <= s[j - 1])) + ssr(w > s[j - 1])
        for i in range(k, w.size - 2 * k + 1)
        for j in range(i + k, w.size - k + 1)
    )
    assert fit.ssr == pytest.approx(best, rel=1e-10)


def test_tvecm_recovers_threshold_and_vector():
    df = _vecm(3000, seed=1, slope=-0.7)
    fit = sp.tvecm(df)
    assert abs(fit.thresholds[0] + 1.0) < 0.25
    assert abs(fit.beta["b"] - 1.0) < 0.05
    for name, true in (
        ("a:low:ECT", -0.7),
        ("b:low:ECT", 0.2),
        ("a:high:ECT", -0.1),
        ("b:high:ECT", 0.0),
    ):
        assert abs(fit.params[name] - true) < 4 * fit.std_errors[name]
    # the joint search starts from the vector of the linear model
    linear = float(sp.tvecm_test(df, reps=0, n_grid=5).beta["b"])
    assert fit.log_likelihood >= sp.tvecm(df, beta=linear).log_likelihood - 1e-9


def test_tvecm_test_level_and_power():
    rng = np.random.default_rng(5)
    p = []
    for r in range(40):
        y = np.zeros((200, 2))
        e = rng.normal(size=(200, 2))
        for t in range(1, 200):
            w = y[t - 1, 0] - y[t - 1, 1]
            y[t] = y[t - 1] + np.array([-0.2, 0.1]) * w + e[t]
        df = pd.DataFrame(y, columns=["a", "b"])
        p.append(sp.tvecm_test(df, beta=1.0, reps=99, n_grid=15, seed=r).pvalue)
    # the median p-value of a valid test is near 0.5; 40 samples
    assert 0.25 < np.median(p) < 0.75
    strong = sp.tvecm_test(_vecm(400, 1), beta=1.0, reps=99, n_grid=30)
    assert strong.pvalue < 0.05


def test_tvecm_residual_bootstrap_and_seed():
    df = _vecm(150, seed=7)
    kw = dict(reps=30, n_grid=10, bootstrap="residual", seed=2)
    a, b = sp.tvecm_test(df, **kw), sp.tvecm_test(df, **kw)
    np.testing.assert_array_equal(a.boot, b.boot)
    assert a.statistic == pytest.approx(
        sp.tvecm_test(df, reps=0, n_grid=10).statistic, rel=1e-12
    )


def test_sup_wald_is_the_largest_over_every_pair_of_thresholds():
    df = _vecm(60, seed=4)
    res = sp.tvecm_test(
        df, beta=1.0, null="no_cointegration", trim=0.15, n_grid=None, reps=0
    )
    y = df.to_numpy()
    d = np.diff(y, axis=0)
    Y, Z = d[1:], np.column_stack([np.ones(len(d) - 1), d[:-1]])
    w = (y[:, 0] - y[:, 1])[1:-1]
    n, values = len(w), []
    cuts = np.sort(w)[int(np.ceil(0.15 * n)) - 1 : n - int(np.ceil(0.15 * n))]
    for i, low in enumerate(cuts):
        for high in cuts[i:]:
            X = np.column_stack([w * (w <= low), w * (w > high), Z])
            B = np.linalg.lstsq(X, Y, rcond=None)[0]
            S = (Y - X @ B).T @ (Y - X @ B) / n
            a = B[:2].ravel()  # (low, high) by equation
            V = np.kron(np.linalg.inv(X.T @ X)[:2, :2], S)
            values.append(a @ np.linalg.solve(V, a))
    assert res.n_candidates == len(values)
    assert res.statistic == pytest.approx(max(values), rel=1e-9)
    np.testing.assert_allclose(res.path["wald"], values, rtol=1e-8)


@pytest.mark.parametrize("null", ["linear", "no_cointegration"])
@pytest.mark.parametrize("lags", [1, 2])
def test_bootstrap_recursion_returns_the_data_from_their_own_residuals(
    null, lags, monkeypatch
):
    class InOrder:
        def integers(self, low, high, size):
            return np.broadcast_to(np.arange(high), size)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: InOrder())
    df = _vecm_fixed()
    res = sp.tvecm_test(
        df, lags=lags, beta=1.0, null=null, bootstrap="residual", reps=3, n_grid=20
    )
    np.testing.assert_allclose(res.boot, res.statistic, rtol=1e-7)


def _vecm_fixed():
    """Two related random walks without drawing from numpy's generators."""
    t = np.arange(120)
    a = np.cumsum(np.sin(t**1.7))
    return pd.DataFrame({"a": a + np.cos(t**2.1), "b": a})


def test_no_cointegration_test_level_and_power():
    kw = dict(beta=1.0, null="no_cointegration", trim=0.1, n_grid=12, reps=59)
    rejected = 0
    for r in range(40):  # two unrelated random walks
        y = np.random.default_rng(r).normal(size=(100, 2)).cumsum(axis=0)
        p = sp.tvecm_test(pd.DataFrame(y, columns=["a", "b"]), seed=r, **kw).pvalue
        rejected += p <= 0.1
    assert rejected <= 11  # binomial(40, 0.1): mean 4, four sd above is 11.6
    assert sp.tvecm_test(_vecm(400, 1), **kw).pvalue <= 0.05


def test_tvecm_forecast_first_step():
    df = _vecm(300, seed=3)
    fit = sp.tvecm(df, beta=1.0)
    w = df["a"].iloc[-1] - df["b"].iloc[-1]
    B = fit.coefs["low" if w <= fit.thresholds[0] else "high"]
    x = np.r_[w, 1.0, (df.iloc[-1] - df.iloc[-2]).to_numpy()]
    line = df.iloc[-1].to_numpy() + x @ B.to_numpy()
    out = fit.forecast(1, n_paths=20000)
    got = [out[("a", "forecast")].iloc[0], out[("b", "forecast")].iloc[0]]
    np.testing.assert_allclose(got, line, atol=5 * 1.1 / np.sqrt(20000))


# -- neural network ----------------------------------------------------------------


def test_nnar_gradient_and_reproducibility():
    from statspai.timeseries.neural_ar import _objective

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 2)), rng.normal(size=50)
    w = rng.normal(size=2 * 3 + 3 + 2)
    _, g = _objective(w, X, y, 2, True, 0.1)
    h = 1e-6
    num = [
        (
            _objective(w + h * d, X, y, 2, True, 0.1)[0]
            - _objective(w - h * d, X, y, 2, True, 0.1)[0]
        )
        / (2 * h)
        for d in np.eye(w.size)
    ]
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-5)
    z = _setar(200, 0)
    a, b = sp.nnar(z, 2, 2, repeats=3, seed=4), sp.nnar(z, 2, 2, repeats=3, seed=4)
    pd.testing.assert_frame_equal(a.weights, b.weights)


def test_nnar_with_a_linear_part_fits_at_least_as_well_as_the_ar():
    y = _setar(300, 6)
    fit = sp.nnar(y, 2, 1, skip=True, repeats=5, decay=0.0)
    X = np.column_stack([np.ones(298), y[1:-1], y[:-2]])
    e = y[2:] - X @ np.linalg.lstsq(X, y[2:], rcond=None)[0]
    assert fit.ssr <= e @ e * (1 + 1e-8)
    one = fit.forecast(1, n_paths=5000)
    step = fit._step(np.array([[y[-1], y[-2]]]))[0]
    assert one["skeleton"].iloc[0] == pytest.approx(step, rel=1e-12)


# -- TVAR grid -------------------------------------------------------------------------


def test_tvar_equally_spaced_grid():
    df = _vecm(300, seed=9).diff().dropna()
    fit = sp.tvar(df, lags=1, trim=0.15, grid=100)
    Y = df.to_numpy()
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    T, z = Y[1:], Y[:-1, 0]

    def ssr(keep):
        B = np.linalg.lstsq(X[keep], T[keep], rcond=None)[0]
        return float(np.sum((T[keep] - X[keep] @ B) ** 2))

    pts = np.linspace(np.percentile(z, 15), np.percentile(z, 85), 100)
    best = min((ssr(z <= g) + ssr(z > g), g) for g in pts)
    assert fit.threshold == pytest.approx(best[1], rel=1e-12)
    full = sp.tvar(df, lags=1, trim=0.15)
    low, high = np.sort(z)[[45, -46]]
    assert low <= full.threshold <= high
    with pytest.raises(MethodIncompatibility):
        sp.tvar(df, grid=1)


# -- refusals ------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda y, d: sp.tar(y, 1, 1, method="aic"),
        lambda y, d: sp.tar(y, 0.5),
        lambda y, d: sp.tar(y, 1, 1, 0),
        lambda y, d: sp.tar_test(y, 1, 1, method="wald"),
        lambda y, d: sp.tar_test(y, 1, 1, trim=0.0),
        lambda y, d: sp.star(y, 1, model="logistic"),
        lambda y, d: sp.star_test(y, 1, terms=9),
        lambda y, d: sp.stvar(d, lags=1, delay=2),
        lambda y, d: sp.stvar(d, ["a", "zz"]),
        lambda y, d: sp.tvecm(d, ["a"]),
        lambda y, d: sp.tvecm(d, beta=[1.0, 2.0]),
        lambda y, d: sp.tvecm(d, n_thresholds=3),
        lambda y, d: sp.tvecm(d, trim=0.4, n_thresholds=2),
        lambda y, d: sp.tvecm(d, threshold=[0.0, 1.0]),
        lambda y, d: sp.tvecm_test(d, bootstrap="wild"),
        lambda y, d: sp.tvecm_test(d, null="none"),
        lambda y, d: sp.tvecm_test(d, null="no_cointegration"),
        lambda y, d: sp.tvecm_test(
            d, beta=1.0, null="no_cointegration", bootstrap="fixed"
        ),
        lambda y, d: sp.nnar(y, [], 2),
        lambda y, d: sp.nnar(y, 1, 2, decay=-1),
        lambda y, d: sp.nnar(np.where(np.arange(y.size) == 50, np.nan, y)),
    ],
)
def test_options_that_cannot_be_used_are_refused(call):
    with pytest.raises(MethodIncompatibility) as err:
        call(_setar(150, 0), _vecm(100))
    assert err.value.recovery_hint


@pytest.mark.parametrize(
    "call",
    [
        lambda: sp.tar(np.ones(100), 1),
        lambda: sp.tar(np.random.default_rng(0).normal(size=12), 3),
        lambda: sp.tvecm(_vecm(100).iloc[:12]),
        lambda: sp.nnar(np.random.default_rng(0).normal(size=20), 2, 5),
        lambda: sp.star(np.random.default_rng(0).normal(size=10), 3),
    ],
)
def test_too_little_data_is_refused(call):
    with pytest.raises(DataInsufficient):
        call()
