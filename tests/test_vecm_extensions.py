"""sp.svec, sp.coint_level_shift, johansen_lrtest(restricted_vectors=) and the
additions to VARResult / VECResult: known truth and edge cases. Comparisons
with Stata, vars and urca: reference_parity/test_var_extensions_parity.py."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

NAN = np.nan


def _system(T=250, seed=0):
    """Three series, one relation ``x - y`` with error correction."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(T, 3)) @ np.array([[1, 0.3, 0], [0, 1, 0.2], [0, 0, 1]])
    y = np.zeros((T, 3))
    for t in range(1, T):
        gap = y[t - 1, 0] - y[t - 1, 1]
        y[t] = y[t - 1] + np.array([-0.4, 0.1, 0.0]) * gap + e[t]
    return pd.DataFrame(y, columns=["x", "y", "z"])


DF = _system()


# ------------------------------------------------------------------- svec
def _fit(**kwargs):
    short = np.full((3, 3), NAN)
    short[0, 1] = 0
    long = np.full((3, 3), NAN)
    long[:, 2] = 0
    vecm = sp.vec(DF, ["x", "y", "z"], lags=1, rank=1)
    return vecm, sp.svec(vecm, short_run=short, long_run=long, **kwargs)


def test_svec_reproduces_the_covariance_and_the_zeros():
    vecm, fit = _fit()
    B = fit.short_run.to_numpy()
    np.testing.assert_allclose(B @ B.T, vecm.sigma_ml, atol=1e-10)
    assert B[0, 1] == 0 and (fit.long_run["shock3"] == 0).all()
    assert (np.diag(B) > 0).all()
    assert fit.n_restrictions == 3 and fit.overid is None


def test_svec_responses_converge_to_the_long_run_matrix():
    _, fit = _fit()
    far = fit.irf(300).query("period == 300")
    for shock in ("shock1", "shock2", "shock3"):
        path = far[far["shock"] == shock].set_index("response")["irf"]
        np.testing.assert_allclose(
            path[["x", "y", "z"]], fit.long_run[shock], atol=1e-9
        )
    shares = fit.fevd(10).groupby(["response", "period"])["fevd"].sum()
    np.testing.assert_allclose(shares, 1.0, atol=1e-12)


def test_svec_standard_errors_match_the_spread_of_the_covariance():
    """With the VECM coefficients held fixed the only sampling error is that
    of Sigma: identify B from 300 Wishart draws."""
    from statspai.timeseries import svec as mod

    vecm, fit = _fit()
    short = np.full((3, 3), NAN)
    short[0, 1] = 0
    long = np.full((3, 3), NAN)
    long[:, 2] = 0
    base = mod.System(
        vecm.alpha.to_numpy(),
        vecm.beta.to_numpy()[:3],
        [vecm._B[1:4].T],
        vecm.sigma_ml.to_numpy(),
        vecm.n_obs,
    )
    B = fit.short_run.to_numpy()
    np.testing.assert_allclose(
        mod.identify(base, short, long)["B"] ** 2, B**2, atol=1e-9
    )
    rng = np.random.default_rng(0)
    root = np.linalg.cholesky(base.sigma)
    draws = []
    for _ in range(300):
        u = rng.normal(size=(base.T, 3)) @ root.T
        one = mod.identify(base._replace(sigma=u.T @ u / base.T), short, long, near=B)[
            "B"
        ]
        same = np.sum(np.linalg.solve(base.sigma, one) * B, axis=0)
        draws.append(one * np.sign(same))
    spread = np.std(draws, axis=0, ddof=1)
    free = B != 0
    # Monte Carlo error of a standard deviation: 4%
    np.testing.assert_allclose(
        fit.short_run_se.to_numpy()[free], spread[free], rtol=0.15
    )


def test_svec_bootstrap_is_seeded_and_gives_bands():
    _, a = _fit(reps=30, seed=3)
    _, b = _fit(reps=30, seed=3)
    pd.testing.assert_frame_equal(a.short_run_se, b.short_run_se)
    band = a.irf(4)
    assert (band["lower"] <= band["upper"]).all()


def test_svec_refuses_unidentified_systems():
    vecm = sp.vec(DF, ["x", "y", "z"], lags=1, rank=1)
    with pytest.raises(IdentificationFailure, match="restriction"):
        sp.svec(vecm, long_run=[[NAN, NAN, 0]] * 3)
    # a second transitory shock with one relation: B would be singular
    with pytest.raises(MethodIncompatibility, match="transitory"):
        sp.svec(vecm, long_run=[[NAN, 0, 0]] * 3)
    with pytest.raises(MethodIncompatibility):
        sp.svec(vecm, short_run=np.ones((3, 3)))
    with pytest.raises(MethodIncompatibility):
        sp.svec(sp.var(DF, lags=2))


# ----------------------------------------------------------- level shift
def test_level_shift_statistic_does_not_depend_on_the_shift():
    """Generalised least squares is equivariant: with the date given, the
    size of the shift (and the level) has no effect."""
    moved = DF.copy()
    moved.iloc[120:, 0] += 50.0
    moved["z"] += 7.0
    a = sp.coint_level_shift(DF, lags=1, break_date=120)
    b = sp.coint_level_shift(moved, lags=1, break_date=120)
    np.testing.assert_allclose(a.table["statistic"], b.table["statistic"], rtol=1e-7)
    for r in (0, 1, 2):
        shift = b.deterministic[r].loc["_shift"] - a.deterministic[r].loc["_shift"]
        np.testing.assert_allclose(shift, [50.0, 0.0, 0.0], atol=1e-6)


def test_level_shift_finds_date_and_rank():
    moved = DF.copy()
    moved.iloc[120:, 0] += 8.0
    out = sp.coint_level_shift(moved, lags=1)
    assert (out.break_date, out.rank, out.break_estimated) == (120, 1, True)
    moved.index = pd.period_range("1990-01", periods=len(moved), freq="M")
    assert sp.coint_level_shift(moved, lags=1).break_date == pd.Period("2000-01", "M")
    trended = moved + np.arange(len(moved))[:, None] * np.array([0.2, 0.1, 0.3])
    assert sp.coint_level_shift(trended, lags=1, trend="ct").rank == 1


def test_level_shift_size_without_cointegration():
    """Two random walks, T = 200: near 8% at the 5% level (the limit law is
    reached slowly); least squares on the levels would reject in most."""
    hits = 0
    for s in range(150):
        y = np.cumsum(np.random.default_rng(s).normal(size=(200, 2)), axis=0)
        y[120:] += [5.0, -3.0]
        hits += sp.coint_level_shift(y, lags=0).table["pvalue"].iloc[0] < 0.05
    # 0.08 +/- 3 binomial standard errors
    assert hits / 150 < 0.15


def test_level_shift_pvalues_invert_the_critical_values():
    from statspai.timeseries.coint_level_shift import QUANTILES, lst_pvalue

    for trend in ("c", "ct"):
        for dim in range(1, 9):
            cv = QUANTILES[trend][dim]
            assert lst_pvalue(cv[13], dim, trend) == pytest.approx(0.05, abs=1e-12)
            assert 0 < lst_pvalue(cv[-1] * 2, dim, trend) < 0.001
            assert lst_pvalue(0.0, dim, trend) > 0.98


def test_level_shift_refusals():
    with pytest.raises(MethodIncompatibility, match="trend"):
        sp.coint_level_shift(DF, trend="n")
    with pytest.raises(MethodIncompatibility, match="break_date"):
        sp.coint_level_shift(DF, break_date=1)
    with pytest.raises(DataInsufficient):
        sp.coint_level_shift(DF.iloc[:15], lags=2)


# ------------------------------------------------- partly restricted space
def test_partly_restricted_space_is_the_maximum():
    """Against a direct optimisation of the concentrated likelihood."""
    from scipy.optimize import minimize

    from statspai.timeseries.cointegration import _johansen_residuals

    rng = np.random.default_rng(2)
    w = np.cumsum(rng.normal(size=(200, 2)), axis=0)
    y = np.column_stack([w[:, 0], w[:, 0] + rng.normal(size=200), w[:, 1], w.sum(1)])
    y[:, 2:] += rng.normal(size=(200, 2))
    data = pd.DataFrame(y, columns=list("abcd"))
    H = np.array([[1.0, 0], [-1, 0], [0, 1], [0, 0]])
    out = sp.johansen_lrtest(data, rank=2, lags=1, beta=H, restricted_vectors=1)
    R0, R1, T = _johansen_residuals(y, 1, "c", None)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T

    def log_det(b):
        C = S00 - S01 @ b @ np.linalg.solve(b.T @ S11 @ b, (S01 @ b).T)
        return np.linalg.slogdet(C)[1]

    lam = np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01)))
    lam = np.sort(lam.real)[::-1]
    free = np.linalg.slogdet(S00)[1] + np.log(1 - lam[:2]).sum()
    best = min(
        minimize(
            lambda v: log_det(np.column_stack([H @ v[:2], v[2:]])),
            np.random.default_rng(s).normal(size=6),
            method="BFGS",
            options={"gtol": 1e-9},
        ).fun
        for s in range(8)
    )
    assert out.statistic == pytest.approx(T * (best - free), abs=1e-6)
    # (p - s) - r2 restrictions on the r1 = 1 vector
    assert out.df == 1
    assert out.hypothesis == "beta_partial"


def test_partly_restricted_space_refusals():
    H = np.eye(3)[:, :2]
    with pytest.raises(MethodIncompatibility, match="restricted_vectors"):
        sp.johansen_lrtest(DF, rank=1, lags=1, beta=H, restricted_vectors=1)
    with pytest.raises(MethodIncompatibility, match="restricted_vectors"):
        sp.johansen_lrtest(
            DF, rank=2, lags=1, beta_known=[[1.0], [-1], [0]], restricted_vectors=1
        )


# --------------------------------------------- VARResult / VECResult additions
def test_dynamic_forecast_equals_a_hand_recursion():
    fit = sp.var(DF, ["x", "z"], lags=1)
    out = fit.forecast(3, dynamic=200)
    A = np.array([[fit.params[f"{i}:L1.{j}"] for j in "xz"] for i in "xz"])
    c = np.array([fit.params[f"{i}:_cons"] for i in "xz"])
    row = DF[["x", "z"]].to_numpy()[199]
    for h in range(3):
        row = c + A @ row
        np.testing.assert_allclose(out[["x", "z"]].iloc[h], row, atol=1e-10)
    with pytest.raises(MethodIncompatibility, match="dynamic"):
        fit.forecast(3, dynamic=0)


def test_predictions_are_the_fitted_values():
    fit = sp.var(DF, ["x", "z"], lags=2)
    xb, e = fit.predict(), fit.predict("residuals")
    np.testing.assert_allclose((xb + e)["x"], DF["x"].loc[xb.index], atol=1e-10)
    assert xb.index[0] == 2
    vecm = sp.vec(DF, ["x", "y", "z"], lags=1, rank=1)
    total = vecm.predict("xb") + vecm.predict("residuals")
    change = DF.diff().loc[total.index, ["x", "y", "z"]]
    np.testing.assert_allclose(total, change, atol=1e-10)
    np.testing.assert_allclose(
        vecm.predict("levels") + vecm.predict("residuals").to_numpy(),
        DF.loc[total.index],
        atol=1e-10,
    )
    with pytest.raises(MethodIncompatibility, match="kind"):
        fit.predict("stdf")


def test_exog_lags_equal_hand_made_columns():
    data = DF.diff().dropna().reset_index(drop=True)
    hand = data.assign(lz=data["z"].shift(1))
    a = sp.var(data, ["x", "y"], lags=1, exog=["z"], exog_lags=1)
    b = sp.var(hand.iloc[1:], ["x", "y"], lags=1, exog=["z", "lz"])
    # b loses one more row to its own lag, so compare on the same sample
    c = sp.var(hand.dropna(), ["x", "y"], lags=1, exog=["z", "lz"])
    assert b.n_obs == c.n_obs == a.n_obs - 1
    X = hand.iloc[1:]
    L = data.shift(1).iloc[1:]
    design = np.column_stack([L["x"], L["y"], np.ones(len(L)), X["z"], X["lz"]])
    beta = np.linalg.lstsq(design, X[["x", "y"]], rcond=None)[0]
    ours = a.coefs["x"].loc[["L1.x", "L1.y", "_cons", "z", "L1.z"], "coef"]
    np.testing.assert_allclose(ours, beta[:, 0], atol=1e-11)


def test_varsoc_grid_uses_one_sample():
    data = DF.diff().dropna()
    table = sp.varsoc(data, ["x", "y"], maxlag=2, exog=["z"], exog_lags=2)
    assert table.index.names == ["lag", "exog_lag"] and len(table) == 9
    assert table.attrs["n"] == len(data) - 2
    best = table["AIC"].idxmin()
    assert tuple(table.attrs["selected"]["AIC"]) == best
    # nested along both margins
    assert (table["LL"].unstack().diff().dropna() >= -1e-9).all().all()
    assert (table["LL"].unstack().diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()


@pytest.mark.parametrize("method", ["ols-cusum", "recursive-cusum", "score-cusum"])
def test_fluctuation_test_detects_a_break(method):
    rng = np.random.default_rng(0)
    y = rng.normal(size=(240, 2))
    still = sp.var(pd.DataFrame(y, columns=["a", "b"]), lags=1)
    y[120:, 0] += 2.0
    broken = sp.var(pd.DataFrame(y, columns=["a", "b"]), lags=1)
    assert not still.fluctuation_test(method)["reject"].any()
    out = broken.fluctuation_test(method)
    assert bool(out.loc["a", "reject"]) and not bool(out.loc["b", "reject"])


def test_cusum_of_equations_without_constant_keeps_its_level():
    """Residuals that do not sum to zero: the Brownian bridge law would
    reject in 27% of these samples at the 5% level."""
    from statspai.timeseries._var_stability import equation_stability

    rng = np.random.default_rng(1)
    hits = 0
    X = np.column_stack([rng.normal(0.5, 1, 200), rng.normal(size=200)])
    for _ in range(400):
        out = equation_stability(
            X, rng.normal(size=(200, 1)), ["e"], ["a", "b"], "ols-cusum", 0.15, 0.05
        )
        hits += bool(out["reject"].iloc[0])
    # binomial standard error 0.011
    assert hits / 400 < 0.085


def test_fluctuation_test_refusals():
    fit = sp.var(DF, ["x", "z"], lags=1)
    with pytest.raises(MethodIncompatibility, match="method"):
        fit.fluctuation_test("cusum")
    with pytest.raises(MethodIncompatibility, match="bandwidth"):
        fit.fluctuation_test("ols-mosum", bandwidth=1.5)
    with pytest.raises(DataInsufficient, match="window"):
        fit.fluctuation_test("moving-estimates", bandwidth=0.01)
