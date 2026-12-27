"""Known-truth and edge-case tests: rates, residual Moran tests, error models."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIError,
)


def _grid(r, c):
    out = {}
    for i in range(r):
        for j in range(c):
            near = ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            out[i * c + j] = [a * c + b for a, b in near if 0 <= a < r and 0 <= b < c]
    return out


def _dense(nb):
    W = np.zeros((len(nb), len(nb)))
    for i, js in nb.items():
        W[i, js] = 1.0
    return W


@pytest.fixture(scope="module")
def grid():
    nb = _grid(7, 8)
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {"x": rng.normal(size=56), "z": rng.uniform(1, 3, 56), "g": [1, 2] * 28}
    )
    Wr = _dense(nb)
    Wr = Wr / Wr.sum(1, keepdims=True)
    u = np.linalg.solve(np.eye(56) - 0.4 * Wr, rng.normal(size=56))
    df["y"] = 1 + df["x"] + u
    df["w"] = df["z"]
    return nb, df


# ------------------------------------------------------------------ rates


def test_eb_rates_shrink_towards_the_mean_and_small_areas_more():
    cases = np.array([0, 3, 10, 250])
    pop = np.array([10.0, 30.0, 100.0, 1000.0])
    res = sp.eb_rates(cases, pop)
    raw = cases / pop
    m = cases.sum() / pop.sum()
    lo, hi = np.minimum(raw, m), np.maximum(raw, m)
    assert np.all((res.eb >= lo - 1e-15) & (res.eb <= hi + 1e-15))
    assert np.all(np.diff(res.table["shrinkage"]) > 0)


def test_equal_rates_have_no_prior_variance():
    res = sp.eb_rates([2, 4, 6, 8], [20, 40, 60, 80])
    np.testing.assert_allclose(res.eb, 0.1, rtol=1e-14)
    assert res.parameters["variance"] == 0.0


def test_gamma_prior_is_recovered_and_the_posterior_is_calibrated():
    rng = np.random.default_rng(3)
    n, nu, alpha = 4000, 6.0, 5.0
    risk = rng.gamma(nu, 1 / alpha, n)
    expected = rng.uniform(2, 20, n)
    obs = rng.poisson(risk * expected)
    res = sp.eb_rates(obs, expected=expected, method="gamma")
    # sampling error of the moment estimates at n = 4000 is about 4 %
    assert res.parameters["nu"] == pytest.approx(nu, rel=0.15)
    assert res.parameters["alpha"] == pytest.approx(alpha, rel=0.15)
    eb = res.table["eb_relative_risk"].to_numpy()
    raw = obs / expected
    assert np.mean((eb - risk) ** 2) < 0.8 * np.mean((raw - risk) ** 2)
    # E[risk | data] = eb: the regression of the truth on eb has slope one
    assert np.polyfit(eb, risk, 1)[0] == pytest.approx(1.0, abs=0.05)


def test_gamma_prior_refuses_homogeneous_risks():
    with pytest.raises(ConvergenceFailure, match="no solution"):
        sp.eb_rates([10, 10, 10, 10, 10], [100.0] * 5, method="gamma")


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "median"},
        {"family": "gaussian"},
        {"method": "local"},
        {"convention": "other", "method": "global"},
    ],
)
def test_eb_rates_bad_options(kw):
    with pytest.raises((StatsPAIError, ValueError)):
        sp.eb_rates([1, 2, 3], [10, 20, 30], **kw)


def test_eb_rates_bad_counts():
    for cases, pop in (
        ([1, -2, 3], [10, 10, 10]),
        ([1, 2, 3], [10, 0, 10]),
        ([1, 2, np.nan], [10, 10, 10]),
        ([1, 2], [10, 10, 10]),
    ):
        with pytest.raises((StatsPAIError, ValueError)):
            sp.eb_rates(cases, pop)
    with pytest.raises(MethodIncompatibility):
        sp.eb_rates([12, 1, 1], [10, 10, 10], family="binomial")


def test_eb_rates_keep_the_index():
    idx = ["a", "b", "c", "d"]
    res = sp.eb_rates(pd.Series([1, 5, 2, 9], index=idx), [50.0, 60.0, 70.0, 80.0])
    assert list(res.table.index) == idx
    assert list(res.tidy().columns)
    assert "Empirical Bayes" in res.summary()


def test_eb_moran_has_the_right_size_under_unequal_populations():
    """Constant risk: the rejection rate of a 10 % test is 10 %."""
    rng = np.random.default_rng(5)
    w = sp.W(_grid(6, 6))
    w.transform = "R"
    pop = np.exp(rng.uniform(5, 9, 36))
    rejected = [
        sp.eb_moran(rng.poisson(0.01 * pop), pop, w, permutations=99, seed=i).p_sim
        <= 0.1
        for i in range(200)
    ]
    # 200 draws: Monte Carlo standard error 0.021
    assert abs(np.mean(rejected) - 0.1) < 0.07


def test_eb_moran_finds_a_cluster():
    w = sp.W(_grid(6, 6))
    w.transform = "R"
    pop = np.full(36, 2000.0)
    risk = np.where(np.arange(36) < 12, 0.03, 0.01)
    cases = np.round(pop * risk)
    res = sp.eb_moran(cases, pop, w, permutations=499, seed=0)
    assert res.p_sim == pytest.approx(1 / 500)


def test_constant_risk_moran_needs_population_of_every_unit():
    w = sp.W(_grid(3, 3))
    with pytest.raises((StatsPAIError, ValueError)):
        sp.moran(np.arange(9), w, population=[10.0] * 8)


# --------------------------------------------------------- residual Moran


def test_exact_residual_moran_matches_simulation(grid):
    nb, df = grid
    W = _dense(nb)
    X = np.column_stack([np.ones(56), df["x"]])
    M = np.eye(56) - X @ np.linalg.solve(X.T @ X, X.T)
    Wr = W / W.sum(1, keepdims=True)
    sims = M @ np.random.default_rng(1).normal(size=(56, 20000))
    draws = np.einsum("ij,ij->j", sims, Wr @ sims) / np.einsum("ij,ij->j", sims, sims)
    e = M @ df["y"].to_numpy()
    for method, tol in (("exact", 4.0), ("saddlepoint", 4.0)):
        out = sp.moran_residuals(
            e, W, X=X, details=True, method=method, alternative="greater"
        )
        p = np.mean(draws >= out.value)
        se = np.sqrt(max(p * (1 - p), 1e-4) / 20000)
        assert abs(out.p_norm - p) < tol * se + 5e-4


def test_local_residual_moran_sums_to_the_global_statistic(grid):
    nb, df = grid
    W = _dense(nb)
    X = np.column_stack([np.ones(56), df["x"]])
    e = df["y"] - X @ np.linalg.lstsq(X, df["y"], rcond=None)[0]
    tab = sp.moran_local_residuals(e, W, X=X)
    total = sp.moran_residuals(e, W, X=X, details=True).value
    assert tab["I"].mean() == pytest.approx(total, rel=1e-12)
    assert tab["p_value"].between(0, 1).all()
    assert (tab["minimum"] <= tab["I"]).all() and (tab["I"] <= tab["maximum"]).all()


def test_local_residual_moran_bad_method(grid):
    nb, df = grid
    with pytest.raises((StatsPAIError, ValueError)):
        sp.moran_local_residuals(df["y"] - df["y"].mean(), _dense(nb), method="boot")
    with pytest.raises((StatsPAIError, ValueError)):
        sp.moran_residuals(df["y"] - df["y"].mean(), _dense(nb), method="boot")


def test_aple_estimates_the_autoregressive_parameter():
    nb = _grid(20, 20)
    Wr = _dense(nb)
    Wr = Wr / Wr.sum(1, keepdims=True)
    rng = np.random.default_rng(2)
    A = np.linalg.inv(np.eye(400) - 0.5 * Wr)
    vals = []
    for _ in range(30):
        y = A @ rng.normal(size=400)
        vals.append(sp.aple(y - y.mean(), Wr))
    # close to the ML estimator of rho (Li, Calder and Cressie); the mean of
    # 30 draws has a standard error of about 0.012
    assert np.mean(vals) == pytest.approx(0.5, abs=0.06)


# ------------------------------------------------------------ correlogram


def test_geary_correlogram_first_order_is_geary(grid):
    nb, df = grid
    w = sp.W(nb)
    tab = sp.spatial_correlogram(df["y"], w, order=3, method="C")
    w1 = sp.W(nb)
    w1.transform = "R"
    res = sp.geary(df["y"], w1, permutations=0)
    assert tab["C"].iloc[0] == pytest.approx(res.value, rel=1e-13)
    # z is positive for positive autocorrelation (C below one), as in R
    assert np.sign(tab["z"].iloc[0]) == np.sign(1 - tab["C"].iloc[0])


# --------------------------------------------------------------- spautolm


def test_spautolm_sar_equals_the_error_model(grid):
    nb, df = grid
    a = sp.spautolm(_dense(nb), df, "y ~ x", row_normalize=True)
    b = sp.sem(_dense(nb), df, "y ~ x", vce="oim")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)
    # lambda: observed information; coefficients: spautolm reports the
    # generalised least-squares covariance, which is the expected information
    c = sp.sem(_dense(nb), df, "y ~ x", vce="eim")
    assert a.std_errors["lambda"] == pytest.approx(b.std_errors.iloc[2], rel=1e-5)
    np.testing.assert_allclose(a.std_errors.iloc[:2], c.std_errors.iloc[:2], rtol=1e-5)


@pytest.mark.parametrize("family", ["SAR", "SMA", "CAR"])
def test_spautolm_maximises_the_gaussian_likelihood(grid, family):
    """The estimate beats nearby lambdas in the directly written likelihood."""
    nb, df = grid
    W = _dense(nb)
    t = df["w"].to_numpy()
    res = sp.spautolm(W, df, "y ~ x", family=family, weights="w")
    X = np.column_stack([np.ones(56), df["x"]])
    y = df["y"].to_numpy()
    eye = np.eye(56)

    def loglik(lam):
        if family == "SAR":
            B = eye - lam * W
            P = B.T @ np.diag(t) @ B
        elif family == "SMA":
            B = np.linalg.inv(eye + lam * W)
            P = B.T @ np.diag(t) @ B
        else:
            r = np.sqrt(t)
            P = r[:, None] * (eye - lam * W) * r[None, :]
        b = np.linalg.solve(X.T @ P @ X, X.T @ P @ y)
        e = y - X @ b
        s2 = e @ P @ e / 56
        ld = np.linalg.slogdet(P)[1]
        return -28 * (np.log(2 * np.pi * s2) + 1) + 0.5 * ld

    lam = res.params["lambda"]
    top = loglik(lam)
    assert res.diagnostics["Log-Likelihood"] == pytest.approx(top, rel=1e-12)
    for d in (-1e-3, 1e-3):
        assert loglik(lam + d) < top
    h = 1e-4
    slope = (loglik(lam + h) - loglik(lam - h)) / (2 * h)
    assert abs(slope) < 1e-4


def test_spautolm_car_refuses_weights_without_a_joint_distribution(grid):
    nb, df = grid
    W = np.triu(_dense(nb))  # neither W nor T W is symmetric
    with pytest.raises(MethodIncompatibility, match="symmetric"):
        sp.spautolm(W, df, "y ~ x", family="CAR")


def test_spautolm_errors(grid):
    nb, df = grid
    W = _dense(nb)
    with pytest.raises((StatsPAIError, ValueError)):
        sp.spautolm(W, df, "y ~ x", family="ARMA")
    with pytest.raises((StatsPAIError, KeyError)):
        sp.spautolm(W, df, "y ~ x", weights="nope")
    with pytest.raises((StatsPAIError, ValueError)):
        sp.spautolm(W, df.assign(w=-1.0), "y ~ x", weights="w")
    with pytest.raises((StatsPAIError, ValueError)):
        sp.spautolm(W[:10, :10], df, "y ~ x")


def test_spautolm_omits_a_collinear_regressor(grid):
    # spatialreg::spautolm returns the fit without the dependent column.
    nb, df = grid
    W = _dense(nb)
    with pytest.warns(UserWarning, match="omitted|dropped"):
        got = sp.spautolm(W, df.assign(x2=2 * df["x"]), "y ~ x + x2")
    want = sp.spautolm(W, df, "y ~ x")
    assert list(got.params.index) == list(want.params.index)
    np.testing.assert_allclose(got.params, want.params, rtol=1e-9)
    np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-9)


def test_spautolm_does_not_depend_on_the_index(grid):
    nb, df = grid
    a = sp.spautolm(_dense(nb), df, "y ~ x")
    b = sp.spautolm(_dense(nb), df.set_index(df.index[::-1]), "y ~ x")
    np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())


# --------------------------------------------------------- spatial_hettest


def test_spatial_hettest_reduces_to_breusch_pagan_at_lambda_zero(grid):
    nb, df = grid
    fit = sp.slx(_dense(nb), df, "y ~ x")
    out = sp.spatial_hettest(fit, data=df, variables="z")
    e2 = np.asarray(fit.data_info["residuals"]) ** 2
    Z = np.column_stack([np.ones(56), df["z"]])
    f = Z @ np.linalg.lstsq(Z, e2, rcond=None)[0]
    r2 = 1 - np.sum((e2 - f) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    assert out["statistic"] == pytest.approx(56 * r2, rel=1e-10)
    assert out["p_value"] == pytest.approx(stats.chi2.sf(56 * r2, 1), rel=1e-10)


def test_spatial_hettest_errors(grid):
    nb, df = grid
    fit = sp.sar(_dense(nb), df, "y ~ x")
    with pytest.raises(ColumnNotFound):
        sp.spatial_hettest(fit, variables="nope")
    with pytest.raises(DataInsufficient):
        sp.spatial_hettest(fit, data=df.assign(one=1.0), variables="one")
    with pytest.raises(MethodIncompatibility):
        sp.spatial_hettest(sp.regress("y ~ x", data=df))
