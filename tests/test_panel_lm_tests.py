"""Known-truth checks of ``sp.panel_lm_test`` beyond the plm / Stata parity."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.panel.panel_lm import _slm


def _panel(N=25, T=6, seed=0, su=0.0, st=0.0, rho=0.0, drop=0.0):
    rng = np.random.default_rng(seed)
    u = np.repeat(np.arange(N), T)
    t = np.tile(np.arange(T), N)
    e = np.zeros((N, T))
    e[:, 0] = rng.normal(size=N)
    for s in range(1, T):
        e[:, s] = rho * e[:, s - 1] + np.sqrt(1 - rho**2) * rng.normal(size=N)
    d = pd.DataFrame({"id": u, "t": t, "x": rng.normal(size=N * T)})
    d["y"] = (
        1 + d.x + su * rng.normal(size=N)[u] + st * rng.normal(size=T)[t] + e.ravel()
    )
    return d[rng.uniform(size=len(d)) >= drop].reset_index(drop=True)


def test_slm_moments_equal_the_dense_trace_formula():
    d = _panel(drop=0.2, su=0.5)
    X = np.column_stack([np.ones(len(d)), d.x])
    M = np.eye(len(d)) - X @ np.linalg.pinv(X)
    e = M @ d.y.to_numpy()
    D = np.zeros((len(d), len(d)))
    factors = []
    for col, w in (("id", 1.0), ("t", 0.3)):
        codes = pd.factorize(d[col])[0]
        G = np.eye(codes.max() + 1)[codes]
        D += w * G @ G.T
        factors.append((codes, w))
    p = len(d) - 2
    DM = D @ M
    mean = np.trace(DM) / p
    var = 2 * (p * np.trace(DM @ DM) - np.trace(DM) ** 2) / (p**2 * (p + 2))
    z, m, sd = _slm(e, X, factors)
    assert m == pytest.approx(mean, rel=1e-12)
    assert sd == pytest.approx(np.sqrt(var), rel=1e-12)
    assert z == pytest.approx((e @ D @ e / (e @ e) - mean) / np.sqrt(var), rel=1e-12)


def test_slm_is_exactly_centred_and_scaled_under_normal_errors():
    """Mean 0 and variance 1 in finite samples, where Honda's statistic is
    centred below zero (its asymptotic mean ignores the fitted slopes)."""
    rng = np.random.default_rng(3)
    N, T, reps = 8, 4, 4000
    codes = np.repeat(np.arange(N), T)
    X = np.column_stack([np.ones(N * T), np.repeat(rng.normal(size=(N, 4)), T, 0)])
    M = np.eye(N * T) - X @ np.linalg.pinv(X)
    z, h = np.empty(reps), np.empty(reps)
    for r in range(reps):
        e = M @ rng.normal(size=N * T)
        z[r] = _slm(e, X, [(codes, 1.0)])[0]
        s = np.bincount(codes, weights=e)
        h[r] = (s @ s / (e @ e) - 1) * N * T / np.sqrt(2 * N * T * (T - 1))
    # 4 Monte Carlo standard errors
    assert abs(z.mean()) < 4 / np.sqrt(reps)
    assert abs(z.var() - 1) < 4 * np.sqrt((np.mean(z**4) - 1) / reps)
    assert h.mean() < -0.8


def test_size_and_robustness_in_a_short_panel():
    """Five periods. The tests of serial correlation have their level under
    the null, and the robust one keeps it when there is a unit effect; the
    scale of xttest1 / pbsytest does neither. The simulation vectorises the
    two statistics; their formula is tied to the function on one draw."""
    rng = np.random.default_rng(11)
    N, T, reps = 150, 5, 3000
    n, C, P = N * T, N * T * (T - 1) / 2, N * (T - 1)

    def statistics(e, scale):
        e = e - e.mean(axis=(1, 2), keepdims=True)
        ee = np.sum(e**2, axis=(1, 2))
        unit = 0.5 * n * (np.sum(e.sum(axis=2) ** 2, axis=1) - ee) / ee
        lagged = np.sum(e[:, :, 1:] ** 2, axis=(1, 2))
        lag = n * np.sum(e[:, :, 1:] * e[:, :, :-1], axis=(1, 2))
        lag = lag / (ee if scale == "score" else lagged)
        q = P / C
        return lag**2 / P, (lag - q * unit) ** 2 / (P * (1 - q))

    null = rng.normal(size=(reps, N, T))
    effect = null + 0.3 * rng.normal(size=(reps, N, 1))
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(N), T),
            "t": np.tile(np.arange(T), N),
            "y": effect[0].ravel(),
        }
    )
    size = {}
    for scale in ("score", "xttest1"):
        res = sp.panel_lm_test(
            d, "y ~ 1", id="id", time="t", test="alm", convention=scale
        )
        lm, alm = statistics(effect, scale)
        assert res.get("lm", "ar1")["statistic"] == pytest.approx(lm[0], rel=1e-10)
        assert res.get("alm", "ar1")["statistic"] == pytest.approx(alm[0], rel=1e-10)
        size[scale, "effect"] = (lm > 3.8415).mean(), (alm > 3.8415).mean()
        size[scale, "null"] = [(v > 3.8415).mean() for v in statistics(null, scale)]
    band = 4 * np.sqrt(0.05 * 0.95 / reps)  # four Monte Carlo standard errors
    assert max(abs(v - 0.05) for v in size["score", "null"]) < band
    assert size["score", "effect"][0] > 0.4  # the plain test is fooled
    assert size["score", "effect"][1] < 0.05 + band  # the robust one is not
    assert min(size["xttest1", "null"]) > 0.1
    assert size["xttest1", "effect"][1] > 0.1


def test_baltagi_li_score_and_information_on_a_panel_with_gaps():
    """The statistic equals the one from finite differences of the AR(1)
    random-effects log likelihood (score) with the dense information."""
    d = _panel(30, 6, seed=5, su=0.8, rho=0.3, drop=0.15)
    res = sp.panel_lm_test(d, "y ~ x", id="id", time="t", test="baltagi_li")
    fit = sp.panel(d, "y ~ x", entity="id", time="t", method="re", random_method="imle")
    s2e, s2u = fit.model_info["sigma_e"] ** 2, fit.model_info["sigma_u"] ** 2
    e = (d.y - fit.params["Intercept"] - fit.params["x"] * d.x).to_numpy()
    groups = [g.index.to_numpy() for _, g in d.groupby("id")]

    def cov(g, lam, su, se):
        gap = np.abs(np.subtract.outer(d.t.to_numpy()[g], d.t.to_numpy()[g]))
        R = np.where(gap == 0, 1.0, np.sign(lam) ** gap * np.abs(lam) ** gap)
        return su + se * R

    def ll(lam, su=s2u, se=s2e):
        out = 0.0
        for g in groups:
            V = cov(g, lam, su, se)
            out -= 0.5 * (np.linalg.slogdet(V)[1] + e[g] @ np.linalg.solve(V, e[g]))
        return out

    h = 1e-4
    score = (ll(h) - ll(-h)) / (2 * h)
    info = np.zeros((3, 3))
    for g in groups:
        Vi = np.linalg.inv(cov(g, 0.0, s2u, s2e))
        dV = [
            (cov(g, h, s2u, s2e) - cov(g, -h, s2u, s2e)) / (2 * h),
            np.ones((len(g), len(g))),
            np.eye(len(g)),
        ]
        info += [[0.5 * np.trace(Vi @ A @ Vi @ B) for B in dV] for A in dV]
    z = score * np.sqrt(np.linalg.inv(info)[0, 0])
    # central differences of step 1e-4
    np.testing.assert_allclose(res.table["statistic"], [z * z, z], rtol=1e-5)


def test_collinear_regressor_missing_rows_and_index_do_not_matter():
    d = _panel(drop=0.1, su=0.4)
    base = sp.panel_lm_test(d, "y ~ x", id="id", time="t").table["statistic"]
    e = d.assign(x2=2 * d.x)
    extra = pd.DataFrame({"id": [0], "t": [2], "x": [np.nan], "y": [1.0], "x2": [0.0]})
    e = pd.concat([e.sample(frac=1, random_state=1), extra], ignore_index=True)
    e.index = [f"r{i}" for i in range(len(e))]
    got = sp.panel_lm_test(e, "y ~ x + x2", id="id", time="t").table["statistic"]
    np.testing.assert_allclose(got, base, rtol=1e-9)


def test_refusals():
    d = _panel()
    with pytest.raises(MethodIncompatibility, match="test='lr'"):
        sp.panel_lm_test(d, "y ~ x", id="id", time="t", test="lr")
    with pytest.raises(MethodIncompatibility, match="both"):
        sp.panel_lm_test(d, "y ~ x", id="id", time="t", test="ghm", effect="time")
    with pytest.raises(DataInsufficient, match="two or more units"):
        sp.panel_lm_test(d[d.id == 0], "y ~ x", id="id", time="t")
    with pytest.raises(DataInsufficient, match="adjacent"):
        # every unit is seen once or twice, never in neighbouring periods
        sp.panel_lm_test(
            pd.concat([d[(d.t != 1) & (d.t < 3)], d[(d.t == 1)].assign(id=99 + d.id)]),
            "y ~ x",
            id="id",
            time="t",
            test="alm",
        )
