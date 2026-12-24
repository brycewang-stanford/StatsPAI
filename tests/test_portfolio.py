"""Portfolio optimisation, risk attribution, performance and views: closed
forms, optimality conditions and errors."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from statspai.portfolio import (
    black_litterman,
    copula_opinion_pooling,
    entropy_pooling,
    performance_measures,
    portfolio_frontier,
    portfolio_optimize,
    portfolio_risk,
)
from statspai.portfolio._qp import solve_qp


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(4)
    f = rng.standard_t(5, size=(240, 1)) * 0.01
    e = rng.standard_t(6, size=(240, 4)) * [0.01, 0.012, 0.006, 0.015]
    x = f * [1.0, 0.8, 0.3, 1.3] + e + [0.0008, 0.0004, 0.0002, 0.0012]
    days = pd.date_range("2023-01-02", periods=240, freq="B")
    return pd.DataFrame(x, columns=["a", "b", "c", "d"], index=days)


# ------------------------------------------------------------ quadratic core


def test_qp_satisfies_the_optimality_conditions():
    rng = np.random.default_rng(0)
    for k in range(40):
        n = int(rng.integers(3, 9))
        A = rng.normal(size=(n if k % 2 else n - 1, n))  # singular when even
        D, d = A.T @ A, rng.normal(size=n) * (k % 3 > 0)
        box = np.vstack([np.eye(n), -np.eye(n)])
        rhs = np.concatenate([np.zeros(n), np.full(n, -0.7)])
        x = solve_qp(D, d, np.ones((1, n)), np.ones(1), box, rhs, "test")
        assert abs(x.sum() - 1) < 1e-10
        assert np.min(box @ x - rhs) > -1e-10
        g = D @ x - d
        # no feasible transfer between two assets lowers the objective
        can_add, can_cut = x < 0.7 - 1e-9, x > 1e-9
        assert g[can_cut].max() <= g[can_add].min() + 1e-7 * (1 + np.abs(g).max())


# ------------------------------------------------------------- optimisation


def test_closed_forms_with_short_sales(returns):
    S, m = returns.cov().to_numpy(), returns.mean().to_numpy()
    one = np.ones(4)
    gmv = portfolio_optimize(returns, shorts=True)
    w = np.linalg.solve(S, one)
    np.testing.assert_allclose(gmv.weights, w / w.sum(), rtol=1e-10)
    tan = portfolio_optimize(returns, "tangency", rf=-0.002, shorts=True)
    w = np.linalg.solve(S, m + 0.002)
    np.testing.assert_allclose(tan.weights, w / w.sum(), rtol=1e-9)
    utility = portfolio_optimize(
        returns, "max_utility", risk_aversion=4, shorts=True, fully_invested=True
    )
    grad = m - 4 * S @ utility.weights.to_numpy()
    assert np.ptp(grad) < 1e-12  # equal marginal utility
    assert list(gmv.weights.index) == list("abcd")


def test_weights_do_not_depend_on_units(returns):
    for objective in ("min_variance", "tangency", "max_diversification", "risk_parity"):
        a = portfolio_optimize(returns, objective).weights
        b = portfolio_optimize(returns * 100, objective).weights
        np.testing.assert_allclose(a, b, atol=1e-8)


def test_long_only_tangency_has_the_highest_sharpe_ratio(returns):
    best = portfolio_optimize(returns, "tangency")
    w = np.random.default_rng(1).dirichlet(np.ones(4), size=20000)
    S, m = returns.cov().to_numpy(), returns.mean().to_numpy()
    ratio = w @ m / np.sqrt(np.einsum("ij,jk,ik->i", w, S, w))
    assert best.sharpe_ratio >= ratio.max()
    assert best.weights.min() >= 0


def test_risk_parity_equalises_contributions(returns):
    res = portfolio_optimize(returns, "risk_parity")
    risk = portfolio_risk(res.weights, returns)
    np.testing.assert_allclose(risk.table["percent"], 0.25, atol=1e-10)
    budget = [0.4, 0.3, 0.2, 0.1]
    res = portfolio_optimize(returns, "risk_parity", risk_budgets=budget)
    np.testing.assert_allclose(
        portfolio_risk(res.weights, returns).table["percent"], budget, atol=1e-10
    )
    es = portfolio_optimize(returns, "risk_parity", risk_measure="es", alpha=0.05)
    table = portfolio_risk(es.weights, returns, measure="es", ddof=1).table
    np.testing.assert_allclose(table["percent"], 0.25, atol=1e-8)


def test_two_uncorrelated_assets_by_hand():
    S = np.diag([0.04, 0.01])
    parity = portfolio_optimize(cov=S, objective="risk_parity")
    np.testing.assert_allclose(parity.weights, [1 / 3, 2 / 3], rtol=1e-10)
    md = portfolio_optimize(cov=S, objective="max_diversification")
    np.testing.assert_allclose(md.weights, [1 / 3, 2 / 3], rtol=1e-10)
    np.testing.assert_allclose(portfolio_optimize(cov=S).weights, [0.2, 0.8])


def test_cvar_portfolio_solves_the_rockafellar_uryasev_programme(returns):
    R = returns.to_numpy()
    T, n = R.shape
    for alpha in (0.05, 0.07):  # 12 and 16.8 scenarios in the tail
        res = portfolio_optimize(returns, "min_cvar", alpha=alpha)
        c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1 / (alpha * T))])
        A = np.hstack([-R, -np.ones((T, 1)), -np.eye(T)])
        lp = optimize.linprog(
            c,
            A_ub=A,
            b_ub=np.zeros(T),
            A_eq=[np.concatenate([np.ones(n), np.zeros(T + 1)])],
            b_eq=[1.0],
            bounds=[(0, None)] * n + [(None, None)] + [(0, None)] * T,
        )
        assert res.cvar == pytest.approx(lp.fun, rel=1e-9)
        # the reported value is the tail average of the portfolio itself
        loss = np.sort(-R @ res.weights.to_numpy())[::-1]
        k = alpha * T
        full = int(k)
        mean = (loss[:full].sum() + (k - full) * loss[full]) / k
        assert res.cvar == pytest.approx(mean, rel=1e-9)


def test_drawdown_limit_binds_and_is_respected(returns):
    free = portfolio_optimize(returns, "max_return")
    limit = 0.6 * free.max_drawdown
    res = portfolio_optimize(returns, "max_return", max_drawdown=limit)
    wealth = ((1 + returns).cumprod() - 1) @ res.weights
    path = np.concatenate([[0.0], wealth])
    drawdown = np.max(np.maximum.accumulate(path) - path)
    assert drawdown == pytest.approx(limit, rel=1e-8)
    assert res.final_return == pytest.approx(wealth.iloc[-1], rel=1e-10)
    assert res.final_return < free.final_return
    grid = np.random.default_rng(2).dirichlet(np.ones(4), size=5000)
    W = np.vstack([np.zeros(4), ((1 + returns).cumprod() - 1).to_numpy()]) @ grid.T
    ok = np.max(np.maximum.accumulate(W, axis=0) - W, axis=0) <= limit
    assert W[-1][ok].max() <= res.final_return


def test_linear_constraints_hold(returns):
    res = portfolio_optimize(
        returns, A_ub=[[1, 1, 0, 0]], b_ub=[0.3], A_eq=[[0, 0, 1, -2]], b_eq=[0.0]
    )
    w = res.weights
    assert w["a"] + w["b"] <= 0.3 + 1e-12
    assert w["c"] == pytest.approx(2 * w["d"])
    assert w.sum() == pytest.approx(1)


def test_frontier(returns):
    res = portfolio_frontier(returns, n_points=6)
    vol, ret = res.table["volatility"], res.table["target_return"]
    assert (np.diff(vol) > 0).all() and np.allclose(np.diff(ret, 2), 0, atol=1e-12)
    # volatility is convex in the target
    assert (np.diff(vol, 2) > -1e-12).all()
    one = portfolio_optimize(returns, target_return=ret.iloc[2])
    np.testing.assert_allclose(res.weights.iloc[2], one.weights, atol=1e-9)
    cvar = portfolio_frontier(returns, n_points=3, risk="cvar")
    assert (np.diff(cvar.table["cvar"]) > 0).all()


def test_optimize_errors(returns):
    with pytest.raises(MethodIncompatibility):
        portfolio_optimize(returns, "sharpe")
    with pytest.raises(IdentificationFailure, match="without limit"):
        portfolio_optimize(returns, "tangency", rf=0.01, shorts=True)
    with pytest.raises(MethodIncompatibility):
        portfolio_optimize(cov=returns.cov(), objective="min_cvar")
    with pytest.raises(MethodIncompatibility):
        portfolio_optimize(returns, target_return=1.0)
    with pytest.raises(MethodIncompatibility):
        portfolio_optimize(returns, upper=0.2)  # four assets cannot sum to one
    bad = returns.copy()
    bad.iloc[3, 1] = np.nan
    with pytest.raises(DataInsufficient):
        portfolio_optimize(bad)
    with pytest.raises(MethodIncompatibility):
        portfolio_optimize(returns, "tangency", alpha=0.1, max_drawdown=0.1)


# ------------------------------------------------------------ risk measures


@pytest.mark.parametrize(
    "measure, method",
    [
        ("sd", "normal"),
        ("var", "normal"),
        ("es", "normal"),
        ("var", "modified"),
        ("es", "modified"),
        ("es", "historical"),
    ],
)
def test_contributions_are_the_gradient_and_add_up(returns, measure, method):
    w = np.array([0.4, 0.1, 0.3, 0.2])
    kw = (
        dict(measure=measure)
        if measure == "sd"
        else dict(measure=measure, method=method, alpha=0.05)
    )
    res = portfolio_risk(w, returns, **kw)
    assert res.table["component"].sum() == pytest.approx(res.risk, rel=1e-10)
    assert res.table["percent"].sum() == pytest.approx(1.0)
    h = 1e-7
    for j in range(4):
        e = h * np.eye(4)[j]
        up = portfolio_risk(w + e, returns, **kw).risk
        down = portfolio_risk(w - e, returns, **kw).risk
        assert res.table["marginal"].iloc[j] == pytest.approx(
            (up - down) / (2 * h), rel=1e-5
        )


def test_modified_var_reduces_to_normal_without_higher_moments():
    # a symmetric sample with kurtosis 3
    a = np.array([-np.sqrt(3), 0, 0, 0, 0, np.sqrt(3)])
    x = pd.DataFrame({"x": np.tile(a, 10)})
    m = portfolio_risk([1.0], x, measure="var", method="modified", ddof=0).risk
    n = portfolio_risk([1.0], x, measure="var", method="normal", ddof=0).risk
    assert m == pytest.approx(n, rel=1e-12)
    assert n == pytest.approx(stats.norm.ppf(0.95))


def test_modified_var_warns_outside_its_range():
    # A left tail of one large loss: the Cornish-Fisher quantile turns back
    r = np.random.default_rng(0).normal(0, 0.01, size=(250, 2))
    r[10] = -0.4
    with pytest.warns(UserWarning, match="not monotone"):
        out = portfolio_risk([0.5, 0.5], r, measure="var", method="modified")
    z = np.linspace(-1.75, -1.55, 3)
    p = -(r @ [0.5, 0.5])
    s, k = stats.skew(-p), stats.kurtosis(-p)
    cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24
    cf -= (2 * z**3 - 5 * z) * s**2 / 36
    assert np.all(np.diff(cf) < 0) and np.isfinite(out.risk)


def test_performance_by_hand():
    r = pd.Series([0.10, -0.20, 0.05, 0.10])
    res = performance_measures(r, periods=4)
    wealth = np.array([1, 1.1, 0.88, 0.924, 1.0164])
    assert res.annual_return == pytest.approx(0.0164)
    assert res.max_drawdown == pytest.approx(0.2)
    under = np.sqrt(0.2**2 / 4)
    assert res.downside_deviation == pytest.approx(under)
    assert res.sortino_ratio == pytest.approx(r.mean() / under)
    assert res.omega_ratio == pytest.approx(0.25 / 0.20)
    dd = 1 - wealth / np.maximum.accumulate(wealth)
    assert res.pain_index == pytest.approx(dd[1:].mean())
    assert res.ulcer_index == pytest.approx(np.sqrt(np.mean(dd[1:] ** 2)))


def test_performance_against_itself_and_several_series(returns):
    res = performance_measures(returns[["a", "b"]], returns["a"])
    assert list(res.table.index) == ["a", "b"] or list(res.table.columns) == ["a", "b"]
    table = res.table if "beta" in res.table.columns else res.table.T
    assert table.loc["a", "beta"] == pytest.approx(1)
    assert table.loc["a", "tracking_error"] == pytest.approx(0, abs=1e-15)
    cov = returns.cov()
    assert table.loc["b", "beta"] == pytest.approx(
        cov.loc["a", "b"] / cov.loc["a", "a"]
    )


# -------------------------------------------------------------------- views


def test_black_litterman_is_the_bayesian_posterior(returns):
    S = returns.cov().to_numpy()
    m, tau = returns.mean().to_numpy(), 0.05
    P = np.array([[1.0, -1, 0, 0], [0, 0.5, 0.5, 0]])
    q, omega = np.array([0.002, 0.001]), np.diag([1e-6, 4e-6])
    res = black_litterman(S, P, q, mean=m, tau=tau, view_cov=omega)
    prior = np.linalg.inv(tau * S)
    V = np.linalg.inv(prior + P.T @ np.linalg.inv(omega) @ P)
    post = V @ (prior @ m + P.T @ np.linalg.solve(omega, q))
    np.testing.assert_allclose(res.mean, post, rtol=1e-9)
    np.testing.assert_allclose(res.mean_cov, V, rtol=1e-8)
    np.testing.assert_allclose(res["cov"], S + V, rtol=1e-10)
    sure = black_litterman(S, P, q, mean=m, view_cov=0.0)
    np.testing.assert_allclose(P @ sure.mean.to_numpy(), q, atol=1e-15)


def test_black_litterman_implied_returns_give_back_the_market(returns):
    S, w = returns.cov(), np.array([0.4, 0.3, 0.2, 0.1])
    res = black_litterman(S, market_weights=w, risk_aversion=3.0)
    np.testing.assert_allclose(res.mean, 3 * S.to_numpy() @ w)
    back = portfolio_optimize(
        mean=res.mean, cov=S, objective="max_utility", risk_aversion=3, shorts=True
    )
    np.testing.assert_allclose(back.weights, w, atol=1e-10)
    by_name = black_litterman(
        S, pd.DataFrame({"c": [1.0]}), [0.01], market_weights=w, risk_aversion=3.0
    )
    assert by_name.mean["c"] > res.mean["c"]
    with pytest.raises(MethodIncompatibility):
        black_litterman(S, [[1, 0, 0, 0]], [0.01])
    with pytest.raises(MethodIncompatibility):
        black_litterman(S, [[1, 0, 0, 0]], [0.01, 0.02], mean=np.zeros(4))


def test_entropy_pooling_is_the_minimum_relative_entropy(returns):
    small = returns.iloc[:40]
    res = entropy_pooling(small, ["a == 0.002", "c >= d"])
    p = np.asarray(res.probabilities)
    X = small.to_numpy()
    assert p.sum() == pytest.approx(1) and p.min() > 0
    assert X[:, 0] @ p == pytest.approx(0.002, abs=1e-12)
    assert (X[:, 2] - X[:, 3]) @ p >= -1e-12
    # same programme solved directly
    cons = [
        {"type": "eq", "fun": lambda v: v.sum() - 1},
        {"type": "eq", "fun": lambda v: 100 * (X[:, 0] @ v - 0.002)},
        {"type": "ineq", "fun": lambda v: 100 * ((X[:, 2] - X[:, 3]) @ v)},
    ]
    brute = optimize.minimize(
        lambda v: np.sum(v * np.log(v * 40)),
        np.full(40, 1 / 40),
        jac=lambda v: np.log(v * 40) + 1,
        constraints=cons,
        bounds=[(1e-12, 1)] * 40,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.relative_entropy == pytest.approx(brute.fun, abs=1e-8)
    np.testing.assert_allclose(p, brute.x, atol=1e-5)


def test_entropy_pooling_of_a_normal_market_shifts_the_mean():
    # exponential tilting of N(0, 1) to mean m is N(m, 1): entropy m^2 / 2
    z = stats.norm.ppf((np.arange(20000) + 0.5) / 20000)
    res = entropy_pooling(pd.DataFrame({"z": z}), ["z == 0.3"])
    assert res.relative_entropy == pytest.approx(0.045, rel=1e-3)
    assert res["cov"].iloc[0, 0] == pytest.approx(1.0, rel=2e-3)
    half = entropy_pooling(pd.DataFrame({"z": z}), ["z == 0.3"], confidence=0.5)
    assert half.mean["z"] == pytest.approx(0.15)
    with pytest.raises(IdentificationFailure):
        entropy_pooling(pd.DataFrame({"z": z}), ["z == 30"])
    with pytest.raises(MethodIncompatibility):
        entropy_pooling(pd.DataFrame({"z": z}), ["z is large"])


def test_opinion_pooling_imposes_the_view_distribution(returns):
    view = stats.uniform(-0.01, 0.03)
    P = [[1.0, -1.0, 0, 0]]
    full = copula_opinion_pooling(returns, P, [view])
    got = np.sort(full.scenarios.to_numpy() @ P[0])
    np.testing.assert_allclose(got, view.ppf((np.arange(240) + 0.5) / 240), atol=1e-12)
    # directions orthogonal to the view keep their scenarios
    for v in ([1.0, 1.0, 0, 0], [0, 0, 1.0, 0]):
        np.testing.assert_allclose(
            full.scenarios.to_numpy() @ v, returns.to_numpy() @ v, atol=1e-12
        )
    none = copula_opinion_pooling(returns, P, [view], confidence=0.0)
    np.testing.assert_allclose(none.scenarios, returns, atol=1e-12)
    half = copula_opinion_pooling(returns, P, [view], confidence=0.5)
    x = np.sort(half.scenarios.to_numpy() @ P[0])
    market = np.sort(returns.to_numpy() @ P[0])
    mix = 0.5 * view.cdf(x) + 0.5 * np.searchsorted(market, x) / 240
    np.testing.assert_allclose(mix, (np.arange(240) + 0.5) / 240, atol=3 / 240)
    with pytest.raises(MethodIncompatibility):
        copula_opinion_pooling(returns, P, [0.02])
    with pytest.raises(IdentificationFailure):
        copula_opinion_pooling(returns, [P[0], P[0]], [view, view])


def test_strict_tail_rule_is_the_mean_loss_beyond_the_sample_quantile():
    r = np.arange(1.0, 21.0) / 100 - 0.10  # -0.09, -0.08, ..., 0.10
    X = pd.DataFrame({"a": r, "b": r[::-1] / 2})
    for type, k in ((1, 1), (2, 2), (6, 2), (7, 2)):
        # alpha * T = 2: type 1 is the second order statistic, left out
        fit = sp.performance_measures(r, alpha=0.1, es_rule="strict", type=type)
        assert fit["es_historical"] == pytest.approx(-r[:k].mean(), rel=1e-14)
        q = float(sp.sample_quantile(r, 0.1, type=type))
        assert fit["var_historical"] == pytest.approx(-q, rel=1e-14)
        own = sp.portfolio_risk(
            [1, 0], X, measure="es", method="historical", alpha=0.1,
            es_rule="strict", type=type,
        )  # fmt: skip
        assert own.risk == pytest.approx(-r[:k].mean(), rel=1e-14)
        assert own.table["component"].sum() == pytest.approx(own.risk, rel=1e-14)
        var = sp.portfolio_risk(
            [1, 0], X, measure="var", method="historical", alpha=0.1, type=type
        )
        assert var.risk == pytest.approx(-q, rel=1e-12)


def test_strict_tail_rule_refusals():
    r = np.random.default_rng(0).normal(size=(30, 2)) / 100
    w = [0.5, 0.5]
    hist = dict(measure="es", method="historical")
    with pytest.raises(sp.MethodIncompatibility):
        sp.portfolio_risk(w, r, es_rule="half", **hist)
    with pytest.raises(sp.MethodIncompatibility):
        sp.portfolio_risk(w, r, es_rule="strict", type=10, **hist)
    with pytest.raises(sp.MethodIncompatibility):
        sp.portfolio_risk(w, r, measure="es", es_rule="strict")
    with pytest.raises(sp.MethodIncompatibility):
        sp.portfolio_risk(w, r, type=1, **hist)  # type= without a quantile
    with pytest.raises(sp.DataInsufficient):
        # the smallest value is the 1% quantile itself
        sp.portfolio_risk(w, r, alpha=0.01, es_rule="strict", type=1, **hist)
    with pytest.raises(sp.DataInsufficient):
        sp.performance_measures(r[:, 0], alpha=0.01, es_rule="strict", type=1)
