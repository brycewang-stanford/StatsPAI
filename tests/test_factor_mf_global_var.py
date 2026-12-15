"""sp.asymptotic_pca, sp.constrained_factor, sp.mfvar and sp.gvar: known
truth, independent constructions and edge cases."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


# ---------------------------------------------------------------- factors
def _panel(T=40, N=120, r=3, seed=2):
    rng = np.random.default_rng(seed)
    f, b = rng.normal(size=(T, r)), rng.normal(size=(N, r))
    return f, b, f @ b.T + rng.normal(size=(T, N))


def test_asymptotic_pca_equals_the_singular_value_decomposition():
    _, _, X = _panel()
    fit = sp.asymptotic_pca(X, 3)
    Z = X - X.mean(0)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    np.testing.assert_allclose(fit.eigenvalues[:3], s[:3] ** 2 / Z.size, rtol=1e-12)
    common = fit.factors.to_numpy() @ fit.loadings.to_numpy().T
    np.testing.assert_allclose(common, (u[:, :3] * s[:3]) @ vt[:3], atol=1e-11)
    np.testing.assert_allclose(fit.factors.T @ fit.factors / 40, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(fit.residual_variance, (Z - common).var(0), rtol=1e-11)


def test_number_of_factors_and_criteria():
    """The criteria of Bai and Ng written out, and the number they pick."""
    _, _, X = _panel()
    fit = sp.asymptotic_pca(X, max_factors=6)
    assert fit.n_factors == 3
    T, N = X.shape
    s2 = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2 / (N * T)
    g = (N + T) / (N * T)
    for k in range(7):
        v = np.log(s2[k:].sum())
        row = [
            v + k * g * np.log(1 / g),
            v + k * g * np.log(min(N, T)),
            v + k * np.log(min(N, T)) / min(N, T),
        ]
        np.testing.assert_allclose(fit.criteria.loc[k], row, rtol=1e-12)


def test_refined_factors_are_closer_with_unequal_noise():
    f, b, _ = _panel(60, 200, 1, 7)
    rng = np.random.default_rng(8)
    X = f @ b.T + rng.normal(size=(60, 200)) * np.where(np.arange(200) % 2, 0.3, 4.0)
    r = [
        abs(
            np.corrcoef(sp.asymptotic_pca(X, 1, refine=z).factors.iloc[:, 0], f[:, 0])[
                0, 1
            ]
        )
        for z in (False, True)
    ]
    assert r[1] > r[0] and r[1] > 0.99


def test_constrained_factors_minimise_the_residual_sum_of_squares():
    rng = np.random.default_rng(1)
    H = np.column_stack([np.ones(6), np.arange(6) - 2.5])
    x = rng.normal(size=(200, 2)) @ H.T * 0.4 + rng.normal(size=(200, 6))
    fit = sp.constrained_factor(x, H, n_factors=1)
    Z = (x - x.mean(0)) / x.std(0, ddof=1)
    np.testing.assert_allclose(H @ fit.omega.to_numpy(), fit.loadings, atol=1e-12)

    def rss(w):
        load = H @ w
        f = Z @ load / (load @ load)
        return np.sum((Z - np.outer(f, load)) ** 2)

    angle = np.linspace(0, np.pi, 20001)
    grid = min(rss(np.array([np.cos(a), np.sin(a)])) for a in angle[::20])
    ours = rss(fit.omega.to_numpy()[:, 0])
    assert ours <= grid + 1e-9
    assert fit.explained == pytest.approx(1 - ours / np.sum(Z**2), abs=1e-10)
    # H = I is an ordinary principal component analysis
    plain = sp.constrained_factor(x, np.eye(6), n_factors=2)
    assert plain.explained == pytest.approx(plain.explained_unconstrained, abs=1e-12)


def test_factor_refusals():
    _, _, X = _panel()
    with pytest.raises(MethodIncompatibility, match="criterion"):
        sp.asymptotic_pca(X, criterion="aic")
    with pytest.raises(MethodIncompatibility, match="demean"):
        sp.asymptotic_pca(X, demean="both")
    with pytest.raises(MethodIncompatibility):
        sp.constrained_factor(X[:, :4], np.ones((4, 2)))
    with pytest.raises(MethodIncompatibility):
        sp.constrained_factor(X[:, :4], np.eye(4)[:, :1], n_factors=2)
    with pytest.raises(MethodIncompatibility):
        sp.constrained_factor(X[:, :4], np.eye(3))


# -------------------------------------------------------- mixed frequencies
def _mixed(T=160, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros((3 * T, 2))
    for t in range(1, 3 * T):
        z[t] = np.array([[0.5, 0.2], [0.3, 0.4]]) @ z[t - 1] + rng.normal(size=2)
    month = pd.period_range("1990-01", periods=3 * T, freq="M")
    quarter = pd.period_range("1990Q1", periods=T, freq="Q")
    return pd.Series(z[:, 0], month, name="x"), pd.Series(z[2::3, 1], quarter, name="y")


def test_mfvar_is_the_var_of_the_stacked_vector():
    x, y = _mixed()
    fit = sp.mfvar(x, y, lags=2)
    wide = np.column_stack([x.to_numpy().reshape(-1, 3), y])
    design = np.column_stack([wide[1:-1], wide[:-2], np.ones(len(wide) - 2)])
    beta = np.linalg.lstsq(design, wide[2:], rcond=None)[0]
    names = ["x_1", "x_2", "x_3", "y"]
    ours = fit.params[[f"y:L1.{v}" for v in names] + [f"y:L2.{v}" for v in names]]
    np.testing.assert_allclose(ours, beta[:8, 3], atol=1e-11)
    assert (fit.ratio, fit.n_obs) == (3, 158)


def test_mfvar_aligns_dates_and_drops_incomplete_ends():
    x, y = _mixed()
    base = sp.mfvar(x, y).params
    a, b = x.to_timestamp(), y.to_timestamp()
    np.testing.assert_allclose(sp.mfvar(a, b).params, base, rtol=1e-12)
    # fiscal quarters, dated at their first or at their last day
    late = a.iloc[1:-2]
    for dates in (late.index[::3], late.index[2::3] + pd.offsets.MonthEnd(0)):
        fiscal = pd.Series(np.arange(len(dates)) % 7 * 1.0, dates, name="y")
        wide = sp.mfvar(late, fiscal).stacked
        np.testing.assert_array_equal(
            wide[["x_1", "x_2", "x_3"]], late.to_numpy().reshape(-1, 3)
        )
    short = sp.mfvar(a.iloc[1:-1], b)
    assert list(short.stacked.index)[0] == b.index[1]
    assert len(short.stacked) == len(b) - 2
    with pytest.raises(MethodIncompatibility, match="1995Q1"):
        sp.mfvar(a.drop(pd.Timestamp("1995-02-01")), b)


def test_mixed_granger_is_the_wald_test_of_the_regression():
    """One equation: ``T (RSS_0 - RSS_1) / RSS_1`` under the ML variance."""
    x, y = _mixed()
    fit = sp.mfvar(x, y, lags=1, se_df="ml")
    out = fit.mixed_granger("x", "y")
    wide = np.column_stack([x.to_numpy().reshape(-1, 3), y])
    target, ones = wide[1:, 3], np.ones(len(wide) - 1)

    def rss(D):
        e = target - D @ np.linalg.lstsq(D, target, rcond=None)[0]
        return e @ e

    full = rss(np.column_stack([wide[:-1], ones]))
    null = rss(np.column_stack([wide[:-1, 3], ones]))
    assert out["df"] == 3
    assert out["statistic"] == pytest.approx(len(target) * (null - full) / full)
    assert fit.mixed_granger("y", "x")["df"] == 3


def test_mixed_irf_orders_the_sub_periods():
    fit = sp.mfvar(*_mixed(), lags=1)
    out = fit.mixed_irf("x_2", periods=2)
    first = out[(out["response"] == "x") & (out["period"] == 0)]
    # recursive: the second month cannot move the first
    assert first["irf"].iloc[0] == 0 and first["irf"].iloc[1] > 0
    assert list(out.loc[out["response"] == "x", "step"]) == list(range(1, 10))
    assert list(out.loc[out["response"] == "y", "step"]) == [3, 6, 9]


def test_mfvar_refusals():
    x, y = _mixed()
    with pytest.raises(MethodIncompatibility, match="order"):
        sp.mfvar(x, y, order="first")
    with pytest.raises(MethodIncompatibility, match="ratio"):
        sp.mfvar(x.reset_index(drop=True), y.reset_index(drop=True), ratio=4)
    with pytest.raises(DataInsufficient):
        sp.mfvar(x.iloc[:30], y.iloc[:10], lags=3)
    with pytest.raises(MethodIncompatibility, match="causing"):
        sp.mfvar(x, y).mixed_granger("w", "y")


# ------------------------------------------------------------- global VAR
UNITS, VARS = ["A", "B", "C"], ["g", "i"]
W = pd.DataFrame(
    [[0, 0.7, 0.3], [0.8, 0, 0.2], [0.5, 0.5, 0]], index=UNITS, columns=UNITS
)


def _global(T=160, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros((T, 6))
    for t in range(1, T):
        z[t] = 0.5 * z[t - 1] + 0.05 * z[t - 1].sum() + rng.normal(size=6)
    rows = [
        {"u": UNITS[c], "t": t, "g": z[t, 2 * c], "i": z[t, 2 * c + 1]}
        for t in range(T)
        for c in range(3)
    ]
    return z, pd.DataFrame(rows)


def _by_hand(z):
    """Unit regressions and the stacked system, written without link
    matrices: unit ``A`` is closed, the others see the weighted averages."""
    T = len(z)
    own = {c: z[:, 2 * c : 2 * c + 2] for c in range(3)}
    G0, G1, U = np.eye(6), np.zeros((6, 6)), np.zeros((T - 1, 6))
    const = np.zeros(6)
    for c in range(3):
        star = sum(W.iloc[c, j] * own[j] for j in range(3))
        D = [own[c][:-1]]
        if c:
            D += [star[1:], star[:-1]]
        D = np.column_stack(D + [np.ones(T - 1)])
        b = np.linalg.lstsq(D, own[c][1:], rcond=None)[0].T
        at = slice(2 * c, 2 * c + 2)
        U[:, at] = own[c][1:] - D @ b.T
        G1[at, at] = b[:, :2]
        const[at] = b[:, -1]
        if c:
            for j in range(3):
                to = slice(2 * j, 2 * j + 2)
                G0[at, to] -= W.iloc[c, j] * b[:, 2:4]
                G1[at, to] += W.iloc[c, j] * b[:, 4:6]
    return G0, G1, const, U


def test_gvar_system_equals_a_hand_construction():
    z, data = _global()
    fit = sp.gvar(data, VARS, W, id="u", time="t", foreign={"A": []})
    G0, G1, const, U = _by_hand(z)
    np.testing.assert_allclose(fit.G0, G0, atol=1e-11)
    np.testing.assert_allclose(fit.G[0], G1, atol=1e-11)
    F = np.linalg.solve(G0, G1)
    np.testing.assert_allclose(fit.F[0], F, atol=1e-11)
    np.testing.assert_allclose(fit.sigma_u, U.T @ U / len(U), atol=1e-11)
    root = np.abs(np.linalg.eigvals(F)).max()
    assert fit.max_root == pytest.approx(root, abs=1e-11)
    ahead = fit.forecast(2)
    one = np.linalg.solve(G0, const) + F @ z[-1]
    two = np.linalg.solve(G0, const) + F @ one
    got = ahead.pivot(index="horizon", columns=["unit", "variable"], values="forecast")
    np.testing.assert_allclose(got[fit.columns], [one, two], atol=1e-10)


def test_gvar_responses_equal_their_formulas():
    """GIRF, generalised decomposition and persistence profile of Pesaran
    and Shin, element by element."""
    z, data = _global()
    fit = sp.gvar(data, VARS, W, id="u", time="t", foreign={"A": []})
    G0, G1, _, U = _by_hand(z)
    S, G0i = U.T @ U / len(U), np.linalg.inv(G0)
    C = [np.linalg.matrix_power(G0i @ G1, h) for h in range(5)]
    j = 3  # ("B", "i")
    out = fit.girf(("B", "i"), periods=4)
    for n, (u, v) in enumerate(fit.columns):
        path = out[(out["unit"] == u) & (out["variable"] == v)]["girf"]
        want = [(c @ G0i @ S[:, j])[n] / np.sqrt(S[j, j]) for c in C]
        np.testing.assert_allclose(path, want, atol=1e-11)
    share = fit.gfevd(4, normalize=False)
    i = 4  # ("C", "g")
    A = [c @ G0i for c in C[:4]]
    total = sum((a @ S @ a.T)[i, i] for a in A)
    part = sum((a @ S)[i, j] ** 2 for a in A) / S[j, j]
    assert share.loc[("C", "g"), ("B", "i")] == pytest.approx(part / total, rel=1e-9)
    b = np.zeros(6)
    b[[0, 2]] = 1.0, -1.0
    prof = fit.persistence_profile({("A", "g"): 1, ("B", "g"): -1}, periods=3)
    v = [b @ a @ S @ a.T @ b for a in A]
    np.testing.assert_allclose(prof, np.array(v) / v[0], rtol=1e-9)


def test_gvar_weak_exogeneity_is_the_nested_f_test():
    z, data = _global()
    fit = sp.gvar(data, VARS, W, id="u", time="t")
    out = fit.weak_exogeneity(lags=1).set_index(["unit", "variable"])
    own, star = z[:, 2:4], 0.8 * z[:, 0:2] + 0.2 * z[:, 4:6]
    y, ones = star[1:, 0], np.ones(len(z) - 1)

    def rss(D):
        e = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
        return e @ e

    small = rss(np.column_stack([ones, star[:-1]]))
    large = rss(np.column_stack([ones, star[:-1], own[:-1]]))
    F = (small - large) / 2 / (large / (len(y) - 5))
    row = out.loc[("B", [v for v in out.loc["B"].index if v.startswith("g")][0])]
    assert (row["df1"], row["df2"]) == (2, len(y) - 5)
    assert row["F"] == pytest.approx(F, rel=1e-9)


def test_gvar_bootstrap_bands_and_lag_dictionaries():
    _, data = _global(90)
    fit = sp.gvar(data, VARS, W, id="u", time="t", lags={"A": 2}, foreign_lags=0)
    assert len(fit.F) == 2
    a = fit.girf(("A", "g"), periods=3, reps=40, seed=1)
    b = fit.girf(("A", "g"), periods=3, reps=40, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert (a["lower"] <= a["upper"]).all()
    inside = (a["lower"] <= a["girf"]) & (a["girf"] <= a["upper"])
    assert inside.mean() > 0.7


def test_gvar_refusals():
    _, data = _global(60)
    with pytest.raises(MethodIncompatibility, match="weights"):
        sp.gvar(data, VARS, W.iloc[:2, :2], id="u", time="t")
    with pytest.raises(MethodIncompatibility, match="diagonal"):
        sp.gvar(data, VARS, W + np.eye(3), id="u", time="t")
    with pytest.raises(MethodIncompatibility, match="missing at t=0"):
        sp.gvar(data.iloc[1:], VARS, W, id="u", time="t")
    with pytest.raises(DataInsufficient):
        sp.gvar(data[data["t"] < 8], VARS, W, id="u", time="t")
