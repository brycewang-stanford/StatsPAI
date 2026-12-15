"""sp.varma and the tools around it: identities, statsmodels, edge cases.
Comparisons with R MTS and Stata: reference_parity/test_varma_parity.py."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

A = np.array([[0.6, 0.1], [-0.2, 0.4]])
M = np.array([[0.4, -0.3], [0.1, 0.3]])
L = np.array([[1.0, 0.0], [0.5, 0.8]])


def _simulate(T=300, seed=1, ar=A, ma=M):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(T + 100, 2)) @ L.T
    z = np.zeros((T + 100, 2))
    for t in range(1, T + 100):
        z[t] = np.array([1.0, 2.0]) + ar @ z[t - 1] + e[t] + ma @ e[t - 1]
    return pd.DataFrame(z[100:], columns=["a", "b"])


DF = _simulate()


def _statsmodels(data, fit, p, q):
    from statsmodels.tsa.statespace.varmax import VARMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # identification advice
        model = VARMAX(
            data,
            order=(p, q),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
    blocks = [fit.const.to_numpy()]
    if p:
        blocks.append(np.hstack([fit.ar[i] for i in range(1, p + 1)]).ravel())
    if q:
        blocks.append(np.hstack([fit.ma[i] for i in range(1, q + 1)]).ravel())
    root = np.linalg.cholesky(fit.sigma_u.to_numpy())
    blocks.append(root[np.tril_indices(2)])
    return model, np.concatenate(blocks)


@pytest.mark.parametrize("p, q", [(1, 1), (0, 1)])
def test_exact_loglik_equals_the_kalman_filter(p, q):
    fit = sp.varma(DF, p=p, q=q, method="exact")
    model, theta = _statsmodels(DF, fit, p, q)
    assert fit.converged
    assert model.loglike(theta) == pytest.approx(fit.log_likelihood, abs=1e-6)
    # an interior maximum of the filter's likelihood as well
    assert np.abs(model.score(theta) / len(DF)).max() < 1e-5


def test_missing_values_equal_the_kalman_smoother():
    data = DF.copy()
    data.iloc[10, 0] = np.nan
    data.iloc[50:53] = np.nan
    data.iloc[0, 1] = np.nan
    fit = sp.varma(data, p=1, q=1, method="exact", missing="ml")
    model, theta = _statsmodels(data, fit, 1, 1)
    assert model.loglike(theta) == pytest.approx(fit.log_likelihood, abs=1e-6)
    smooth = model.smooth(theta)
    signal = model.ssm["design"][0] @ smooth.smoothed_state[:, 10]
    assert len(fit.missing) == 8
    row = fit.missing[(fit.missing["row"] == 10) & (fit.missing["variable"] == "a")]
    assert float(row["estimate"].iloc[0]) == pytest.approx(signal, abs=1e-6)
    ahead = smooth.get_forecast(4)
    ours = fit.forecast(4)
    np.testing.assert_allclose(ours[["a", "b"]], ahead.predicted_mean, atol=1e-6)
    np.testing.assert_allclose(ours[["a_se", "b_se"]], ahead.se_mean, atol=1e-6)


def test_pure_autoregression_is_the_VAR():
    """Conditional ML with q = 0 is least squares, and the delta-method
    errors of its responses are those of sp.var (Stata ``irf``)."""
    fit = sp.varma(DF, p=2, vce="eim")
    ols = sp.var(DF, lags=2, se_df="ml")
    assert fit.log_likelihood == pytest.approx(ols.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(fit.params[ols.params.index], ols.params, atol=1e-10)
    np.testing.assert_allclose(
        fit.std_errors[ols.params.index], ols.std_errors, rtol=1e-8
    )
    a = fit.irf(5, ci="asymptotic")
    b = sp.irf(ols, periods=5, ci="asymptotic")
    for key in a["irf"]:
        np.testing.assert_allclose(a["irf"][key], b["irf"][key], atol=1e-9)
        # central differences against analytic derivatives
        np.testing.assert_allclose(a["se"][key], b["se"][key], rtol=1e-5, atol=1e-9)


def test_constraints_hold_and_unconstrained_fit_is_higher():
    full = sp.varma(DF, p=1, q=1)
    tied = sp.varma(DF, p=1, q=1, constraints={"a:L1.b": 0, "b:L1.e.a": 0})
    assert tied.params["a:L1.b"] == 0 and tied.params["b:L1.e.a"] == 0
    assert tied.n_params == full.n_params - 2
    assert 0 < full.log_likelihood - tied.log_likelihood
    small = full.refine(1.0)
    weak = full.tvalues.abs() < 1.0
    assert (small.params[weak[weak].index] == 0).all()


def test_standard_errors_match_the_sampling_spread():
    """60 samples: each standard deviation has a Monte Carlo error of 9%,
    their average ratio one of about 5%."""
    draws, se = [], []
    for s in range(60):
        fit = sp.varma(_simulate(200, seed=1000 + s), p=1, q=1)
        keep = ["a:L1.a", "b:L1.b", "a:L1.e.a", "b:L1.e.b"]
        draws.append(fit.params[keep])
        se.append(fit.std_errors[keep])
    spread = np.std(draws, axis=0, ddof=1)
    assert np.mean(np.median(se, axis=0) / spread) == pytest.approx(1.0, abs=0.17)


def test_seasonal_model_expands_to_its_product():
    data = pd.DataFrame(
        np.random.default_rng(4).normal(size=(160, 2)), columns=["a", "b"]
    )
    fit = sp.varma(data, q=1, seasonal=(0, 1, 4), trend="n")
    left = np.array([[fit.params[f"{i}:L1.e.{j}"] for j in "ab"] for i in "ab"])
    right = np.array([[fit.params[f"{i}:SL4.e.{j}"] for j in "ab"] for i in "ab"])
    assert sorted(fit.ma) == [1, 4, 5]
    np.testing.assert_allclose(fit.ma[5], left @ right, atol=1e-14)
    other = sp.varma(data, q=1, seasonal=(0, 1, 4), trend="n", factor_order="seasonal")
    left = np.array([[other.params[f"{i}:L1.e.{j}"] for j in "ab"] for i in "ab"])
    right = np.array([[other.params[f"{i}:SL4.e.{j}"] for j in "ab"] for i in "ab"])
    np.testing.assert_allclose(other.ma[5], right @ left, atol=1e-14)


def test_psi_and_pi_weights_are_inverse_polynomials():
    fit = sp.varma(DF, p=1, q=1)
    psi, pi = fit.psi_weights(6), fit.pi_weights(6)
    a, m = fit.ar[1].to_numpy(), fit.ma[1].to_numpy()
    np.testing.assert_allclose(psi[1], a + m, atol=1e-14)
    np.testing.assert_allclose(psi[3], a @ a @ (a + m), atol=1e-14)
    # pi(B) psi(B) = I with pi(B) = I - sum pi_i B^i
    for h in range(1, 7):
        total = psi[h] - sum(pi[i - 1] @ psi[h - i] for i in range(1, h + 1))
        np.testing.assert_allclose(total, 0, atol=1e-12)


def test_overdifferenced_series_gives_a_unit_moving_average_root():
    """The difference of white noise: the exact likelihood peaks at or next
    to the unit circle."""
    z = pd.DataFrame(np.random.default_rng(3).normal(size=(200, 2))).diff().dropna()
    z.columns = ["a", "b"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.varma(z, q=1, method="exact")
    assert 0.97 < fit.max_ma_root <= 1.0 + 1e-8


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"p": -1}, "p"),
        ({}, "p"),
        ({"p": 1, "trend": "ct"}, "trend"),
        ({"p": 1, "method": "ols"}, "method"),
        ({"p": 1, "vce": "robust"}, "vce"),
        ({"p": 1, "constraints": {"a:L9.a": 0}}, "L9"),
        ({"kronecker": [1, 1], "p": 1}, "kronecker"),
        ({"kronecker": [1]}, "kronecker|Kronecker"),
        ({"q": 1, "seasonal": (0, 1)}, "seasonal"),
        ({"p": 1, "startup": "ones"}, "startup"),
    ],
)
def test_refusals_name_the_argument(kwargs, match):
    with pytest.raises(MethodIncompatibility, match=match) as info:
        sp.varma(DF, **kwargs)
    assert info.value.recovery_hint


def test_short_samples_and_gaps_are_refused():
    with pytest.raises(DataInsufficient):
        sp.varma(DF.iloc[:9], p=2, q=2)
    gap = DF.copy()
    gap.iloc[20, 0] = np.nan
    with pytest.raises(MethodIncompatibility, match="missing") as info:
        sp.varma(gap, p=1)
    assert "missing='ml'" in info.value.recovery_hint


# ------------------------------------------------------- order identification
def test_order_tables_find_a_moving_average():
    e = np.random.default_rng(0).normal(size=(601, 2))
    y = e[1:] + e[:-1] @ np.array([[0.7, 0.0], [0.5, 0.0]])
    assert sp.eccm(y, max_ar=3, max_ma=4).order == (0, 1)
    # only the first combination of the innovations enters with a lag
    assert sp.kronecker_index(y, lags=3).index == [1, 0]
    found = sp.scm_order(y, max_ar=2, max_ma=2)
    assert sorted(found.orders) == [(0, 0), (0, 1)]
    assert found.counts.loc[0, 1] == 2


def test_order_statistics_keep_their_level():
    """White noise: the first p-value of each table is uniform."""
    first, kron = [], []
    for s in range(400):
        y = np.random.default_rng(s).normal(size=(200, 2))
        first.append(sp.eccm(y, max_ar=0, max_ma=3).pvalues.iloc[0, 0])
        kron.append(sp.kronecker_index(y, lags=4).tests["pvalue"].iloc[0])
    # binomial standard error 0.011
    assert abs(np.mean(np.array(first) < 0.05) - 0.05) < 0.035
    assert abs(np.mean(np.array(kron) < 0.05) - 0.05) < 0.035


def test_order_tools_refuse_bad_input():
    y = np.random.default_rng(0).normal(size=(100, 2))
    with pytest.raises(MethodIncompatibility, match="test"):
        sp.eccm(y, test="both")
    with pytest.raises(MethodIncompatibility, match="alpha"):
        sp.scm_order(y, alpha=2.0)
    with pytest.raises(DataInsufficient):
        sp.kronecker_index(y[:12], lags=4)


# ------------------------------------------------- imputation and regression
def test_imputation_equals_the_gaussian_conditional_mean():
    """Against the joint normal of all observations of a VARMA(1, 1)."""
    S = L @ L.T
    T = 12
    cov = [np.zeros((2, 2)) for _ in range(T)]
    psi = [np.eye(2)] + [np.linalg.matrix_power(A, i) @ (A + M) for i in range(200)]
    for h in range(T):
        cov[h] = sum(psi[i + h] @ S @ psi[i].T for i in range(180))
    G = np.block(
        [[cov[i - j] if i >= j else cov[j - i].T for j in range(T)] for i in range(T)]
    )
    mean = np.tile(np.linalg.solve(np.eye(2) - A, [1.0, 2.0]), T)
    y = DF.to_numpy()[:T].ravel()
    lost = np.array([5, 10, 11, 23])
    seen = np.setdiff1d(np.arange(2 * T), lost)
    W = np.linalg.solve(G[np.ix_(seen, seen)], G[np.ix_(seen, lost)]).T
    expected = mean[lost] + W @ (y[seen] - mean[seen])
    errors = G[np.ix_(lost, lost)] - W @ G[np.ix_(seen, lost)]
    gap = DF.iloc[:T].to_numpy(copy=True)
    gap[lost // 2, lost % 2] = np.nan
    model = {"ar": [A], "ma": [M], "const": [1.0, 2.0], "sigma": S}
    out = sp.varma_impute(pd.DataFrame(gap, columns=["a", "b"]), model)
    assert out.method == "exact"
    np.testing.assert_allclose(out.estimates["estimate"], expected, atol=1e-9)
    np.testing.assert_allclose(out.vcov, errors, atol=1e-9)
    assert not out.data.isna().any().any()


def test_imputation_refuses_complete_data_and_bad_models():
    with pytest.raises(MethodIncompatibility, match="missing"):
        sp.varma_impute(DF, {"ar": [A], "sigma": np.eye(2)})
    gap = DF.copy()
    gap.iloc[3, 0] = np.nan
    with pytest.raises(MethodIncompatibility, match="sigma"):
        sp.varma_impute(gap, {"ar": [A]})


def test_regression_with_var_errors_solves_the_score_equations():
    rng = np.random.default_rng(5)
    n = 250
    x = rng.normal(size=(n, 2))
    u = np.zeros((n, 2))
    for t in range(1, n):
        u[t] = A @ u[t - 1] + L @ rng.normal(size=2)
    B = np.array([[1.0, 0.5, -0.5], [0.0, 1.0, 0.3]])
    y = np.column_stack([np.ones(n), x]) @ B.T + u
    df = pd.DataFrame(np.hstack([y, x]), columns=["y1", "y2", "x1", "x2"])
    fit = sp.reg_var_errors(df, ["y1", "y2"], ["x1", "x2"], lags=1)
    z = (fit.coef.to_numpy() - B).ravel() / fit.std_errors.to_numpy()[:6]
    assert np.abs(z).max() < 3.5
    # OLS of u on its lag at the estimates returns the same autoregression
    e = fit.errors.to_numpy()
    back = np.linalg.lstsq(e[:-1], e[1:], rcond=None)[0].T
    np.testing.assert_allclose(back, fit.ar[1], atol=1e-6)
    # lags=0 is equation-by-equation least squares
    plain = sp.reg_var_errors(df, ["y1", "y2"], ["x1", "x2"], lags=0)
    ols = np.linalg.lstsq(np.column_stack([np.ones(n), x]), y, rcond=None)[0].T
    np.testing.assert_allclose(plain.coef, ols, atol=1e-10)


def test_single_equation_matches_arima_with_regressors():
    rng = np.random.default_rng(0)
    x, u = rng.normal(size=300), np.zeros(300)
    for t in range(1, 300):
        u[t] = 0.7 * u[t - 1] + rng.normal()
    df = pd.DataFrame({"y": 1 + 2 * x + u, "x": x})
    fit = sp.reg_var_errors(df, ["y"], ["x"], lags=1)
    # conditional ML by the quasi-differenced regression on a fine grid
    from scipy.optimize import minimize_scalar

    def rss(rho):
        ys = df["y"].to_numpy()[1:] - rho * df["y"].to_numpy()[:-1]
        X = np.column_stack([np.full(299, 1 - rho), x[1:] - rho * x[:-1]])
        r = ys - X @ np.linalg.lstsq(X, ys, rcond=None)[0]
        return r @ r

    best = minimize_scalar(
        rss, bounds=(0, 0.99), method="bounded", options={"xatol": 1e-10}
    )
    assert fit.ar[1].iloc[0, 0] == pytest.approx(best.x, abs=1e-5)
    assert fit.sigma_u.iloc[0, 0] == pytest.approx(best.fun / 299, rel=1e-9)
