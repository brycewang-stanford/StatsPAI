"""Known truth and edge cases: DEA, its bootstrap, price optima, StoNED."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIError,
)

# one input, one output: every score can be read off a picture
ONE = pd.DataFrame(
    {
        "unit": list("ABCDEF"),
        "x": [20.0, 40.0, 40.0, 60.0, 70.0, 50.0],
        "y": [20.0, 30.0, 50.0, 40.0, 60.0, 20.0],
    }
)


@pytest.fixture(scope="module")
def two():
    rng = np.random.default_rng(4)
    K = 30
    X = rng.uniform(2, 20, (K, 2))
    s = np.sqrt(X[:, 0] * X[:, 1]) * np.exp(-np.abs(rng.normal(0, 0.3, K)))
    a = rng.uniform(0.2, 0.8, K)
    return pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "q": a * s, "r": (1 - a) * s})


def test_scores_by_hand():
    def score(**kw):
        return sp.dea(ONE, "x", "y", id="unit", **kw).efficiency

    # D = (60, 40): on the segment A-C the output 40 needs 33.33 of input
    assert score()["D"] == pytest.approx(100 / 3 / 60, rel=1e-12)
    assert score(rts="crs")["D"] == pytest.approx((40 / 60) / (50 / 40), rel=1e-12)
    assert score(rts="fdh")["D"] == pytest.approx(40 / 60, rel=1e-15)
    # output: at input 60 the segment C-E gives 50 + 20 / 30 * 10
    assert score(orientation="out")["D"] == pytest.approx((170 / 3) / 40, rel=1e-12)
    # hyperbolic: (60 G, 40 / G) on x = 40, y between 20 and 50: not binding
    G = score(orientation="graph")["D"]
    on = np.interp(60 * G, [20, 40, 70], [20, 50, 60])
    assert 40 / G == pytest.approx(on, rel=1e-10)
    # two units of A make 40 from 40
    assert score(rts="add")["D"] == pytest.approx(40 / 60, rel=1e-9)
    assert score(rts="add").loc["E"] == pytest.approx(60 / 70, rel=1e-9)


def test_superefficiency_by_hand():
    eff = sp.dea(ONE, "x", "y", id="unit", rts="crs", superefficiency=True).efficiency
    # without C the best productivity is 1 (A)
    assert eff["C"] == pytest.approx((50 / 40) / 1.0, rel=1e-12)
    with pytest.warns(AssumptionWarning, match="no feasible"):
        vrs = sp.dea(ONE, "x", "y", id="unit", superefficiency=True)
    assert np.isinf(vrs.efficiency["E"])
    assert vrs.table.loc["E", "status"] == "infeasible"


def test_scale_efficiency_and_returns():
    tab = sp.dea(ONE, "x", "y", id="unit", scale=True).table
    assert tab.loc["A", "returns"] == "irs"
    assert tab.loc["C", "returns"] == "crs"
    assert tab.loc["E", "returns"] == "drs"
    np.testing.assert_allclose(
        tab["scale_efficiency"], tab["crs_efficiency"] / tab["efficiency"]
    )


def test_targets_are_feasible_and_efficient(two):
    res = sp.dea(two, ["a", "b"], ["q", "r"])
    t = res.targets
    assert np.all(t[["a", "b"]].to_numpy() <= two[["a", "b"]].to_numpy() + 1e-9)
    assert np.all(t[["q", "r"]].to_numpy() >= two[["q", "r"]].to_numpy() - 1e-9)
    again = sp.dea(t, ["a", "b"], ["q", "r"], reference=two)
    np.testing.assert_allclose(again.efficiency, 1.0, atol=1e-8)
    assert again.table["slack_sum"].max() < 1e-6
    # score, slacks and targets fit together
    e = res.efficiency.to_numpy()[:, None]
    np.testing.assert_allclose(
        e * two[["a", "b"]].to_numpy() - res.slacks[["s_a", "s_b"]].to_numpy(),
        t[["a", "b"]].to_numpy(),
        atol=1e-8,
    )


def test_duality_and_nesting(two):
    X, Y = two[["a", "b"]].to_numpy(), two[["q", "r"]].to_numpy()
    res = {
        r: sp.dea(two, ["a", "b"], ["q", "r"], rts=r, slacks=False)
        for r in ("fdh", "vrs", "drs", "irs", "crs", "add")
    }
    d = res["vrs"].duals
    u, v = d[["u_a", "u_b"]].to_numpy(), d[["v_q", "v_r"]].to_numpy()
    g = d["gamma"].to_numpy()
    np.testing.assert_allclose((u * X).sum(axis=1), 1.0, rtol=1e-9)
    np.testing.assert_allclose(
        (v * Y).sum(axis=1) + g, res["vrs"].efficiency, rtol=1e-9
    )
    # every unit is on the right side of every supporting plane
    assert np.max(v @ Y.T + g[:, None] - u @ X.T) < 1e-9
    e = {k: r.efficiency.to_numpy() for k, r in res.items()}
    tol = 1e-9
    assert np.all(e["crs"] <= np.minimum(e["drs"], e["irs"]) + tol)
    assert np.all(np.maximum(e["drs"], e["irs"]) <= e["vrs"] + tol)
    assert np.all(e["vrs"] <= e["fdh"] + tol)
    assert np.all(e["crs"] <= e["add"] + tol) and np.all(e["add"] <= e["fdh"] + tol)
    out = sp.dea(two, ["a", "b"], ["q", "r"], rts="crs", orientation="out")
    np.testing.assert_allclose(out.efficiency * e["crs"], 1.0, rtol=1e-9)


def test_units_of_measurement_and_order_do_not_matter(two):
    a = sp.dea(two, ["a", "b"], ["q", "r"]).efficiency
    scaled = two.assign(a=two["a"] * 1e6, q=two["q"] * 1e-5)
    b = sp.dea(scaled, ["a", "b"], ["q", "r"]).efficiency
    np.testing.assert_allclose(a, b, rtol=1e-9)
    c = sp.dea(two.iloc[::-1], ["b", "a"], ["r", "q"]).efficiency
    np.testing.assert_allclose(a, c.loc[two.index], rtol=1e-9)


def test_directional_distance_and_farrell_score_agree(two):
    """Moving along the unit's own inputs gives one minus the input score."""
    farrell = sp.dea(two, ["a", "b"], ["q", "r"]).efficiency
    own = two[["a", "b"]].to_numpy()
    beta = sp.dea(two, ["a", "b"], ["q", "r"], direction=own).efficiency
    np.testing.assert_allclose(beta, 1 - farrell, atol=1e-9)
    named = sp.dea(two, ["a", "b"], ["q", "r"], direction={"a": "a", "b": "b"})
    np.testing.assert_allclose(named.efficiency, beta, atol=1e-12)
    # fdh+ with a directional measure against a fine grid of scales
    grid = np.linspace(0.8, 1.2, 4001)
    res = sp.dea(
        two,
        ["a", "b"],
        ["q", "r"],
        rts="fdh+",
        orientation="in-out",
        direction=[1, 1, 1, 1],
        peer_range=0.2,
    ).efficiency
    X, Y = own, two[["q", "r"]].to_numpy()
    for k in (0, 7, 19):
        room = (X[k] - grid[:, None, None] * X[None]).min(2)
        gain = (grid[:, None, None] * Y[None] - Y[k]).min(2)
        assert np.minimum(room, gain).max() == pytest.approx(res[k], abs=5e-3)
        assert np.minimum(room, gain).max() <= res[k] + 1e-9


def test_zero_quantities_are_allowed():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 0.0, 3.0], "y": [1.0, 1, 1]})
    for rts in ("vrs", "fdh", "crs"):
        eff = sp.dea(df, ["a", "b"], "y", rts=rts).efficiency
        np.testing.assert_allclose(eff[:2], 1.0, rtol=1e-9)
    # the third unit: 2/3 or more of its inputs against unit 2 or 1 alone
    assert sp.dea(df, ["a", "b"], "y", rts="fdh").efficiency[2] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "kw",
    [
        dict(rts="constant"),
        dict(orientation="sideways"),
        dict(orientation="in-out"),
        dict(orientation="graph", direction=1.0),
        dict(direction=[1.0, 2.0, 3.0]),
        dict(direction={"y": 1.0}),
        dict(direction="best"),
        dict(scale=True, rts="crs"),
        dict(rts="fdh+", peer_range=(1.1, 1.2)),
        dict(rts="add", superefficiency=True),
        dict(reference=np.ones(3)),
    ],
)
def test_dea_refuses_bad_options(kw):
    with pytest.raises(MethodIncompatibility):
        sp.dea(ONE, "x", "y", **kw)


def test_dea_refuses_bad_data():
    with pytest.raises(ColumnNotFound):
        sp.dea(ONE, "z", "y")
    with pytest.raises(DataInsufficient, match="missing"):
        sp.dea(ONE.assign(x=[np.nan, 1, 2, 3, 4, 5]), "x", "y")
    with pytest.raises(MethodIncompatibility, match="nonnegative"):
        sp.dea(ONE.assign(x=-ONE["x"]), "x", "y")
    with pytest.raises(MethodIncompatibility, match="both"):
        sp.dea(ONE, "x", "x")
    with pytest.raises(MethodIncompatibility, match="repeated"):
        sp.dea(ONE.assign(unit="A"), "x", "y", id="unit")


def test_result_methods():
    res = sp.dea(ONE, "x", "y", id="unit")
    peers = res.peers()
    assert set(peers.loc[peers["unit"] == "D", "peer"]) == {"A", "C"}
    w = peers.loc[peers["unit"] == "D"].set_index("peer")["weight"]
    assert w["C"] == pytest.approx(2 / 3, rel=1e-9)
    assert res.peer_counts()["A"] == 4
    assert res.tidy()["unit"].tolist() == list("ABCDEF")
    assert "On frontier  : 3" in res.summary()


# ---------------------------------------------------------------- prices


def test_cost_decomposition(two):
    res = sp.dea_optimal(
        two, ["a", "b"], ["q", "r"], input_prices={"a": 1.0, "b": 3.0}, rts="crs"
    )
    t = res.table
    np.testing.assert_allclose(t["overall"], t["technical"] * t["allocative"])
    assert t[["technical", "allocative", "overall"]].to_numpy().max() <= 1 + 1e-9
    np.testing.assert_allclose(
        res.quantities @ np.array([1.0, 3.0]), t["optimal"], rtol=1e-9
    )


def test_profit_without_bound_is_reported(two):
    kw = dict(input_prices=[0.1, 0.1], output_prices=[5.0, 5.0], objective="profit")
    with pytest.warns(AssumptionWarning, match="no maximum"):
        res = sp.dea_optimal(two, ["a", "b"], ["q", "r"], rts="crs", **kw)
    assert np.isinf(res.table["optimal"]).all()
    best = (5 * two[["q", "r"]].sum(axis=1) - 0.1 * two[["a", "b"]].sum(axis=1)).max()
    vrs = sp.dea_optimal(two, ["a", "b"], ["q", "r"], **kw)
    np.testing.assert_allclose(vrs.table["optimal"], best, rtol=1e-9)


def test_prices_are_checked(two):
    with pytest.raises(MethodIncompatibility, match="input_prices"):
        sp.dea_optimal(two, ["a", "b"], ["q", "r"])
    with pytest.raises(MethodIncompatibility, match="prices for"):
        sp.dea_optimal(two, ["a", "b"], ["q", "r"], input_prices=[1.0])
    with pytest.raises(MethodIncompatibility, match="objective"):
        sp.dea_optimal(two, "a", "q", input_prices=[1.0], objective="output")


# ------------------------------------------------------------- bootstrap


@pytest.mark.parametrize("rts", ["vrs", "crs", "drs", "irs"])
@pytest.mark.parametrize("orientation", ["in", "out"])
def test_batched_simplex_equals_the_linear_programs(two, rts, orientation):
    from statspai.frontier._dea_batch import radial_scores
    from statspai.frontier.dea import evaluate

    X, Y = two[["a", "b"]].to_numpy(), two[["q", "r"]].to_numpy()
    g = np.random.default_rng(0).uniform(0.7, 1.2, (30, 1))
    Xr, Yr = (X * g, Y) if orientation == "in" else (X, Y * g)
    fast = radial_scores(Xr, Yr, X, Y, rts, orientation)
    slow = evaluate(Xr, Yr, X, Y, rts, orientation)["eff"]
    np.testing.assert_allclose(fast, slow, rtol=1e-10)


def test_bootstrap_removes_most_of_the_bias():
    """Known efficiencies: the corrected scores are closer to the truth."""
    rng = np.random.default_rng(0)
    raw, fixed = [], []
    for s in range(8):
        x, u = rng.uniform(1, 10, 40), np.abs(rng.normal(0, 0.2, 40))
        df = pd.DataFrame({"x": x, "y": np.sqrt(x) * np.exp(-u)})
        tab = sp.dea_boot(df, "x", "y", reps=100, seed=s).table
        truth = np.exp(-2 * u)
        raw.append(np.mean(1 / tab["efficiency"] - 1 / truth))
        fixed.append(np.mean(1 / tab["bias_corrected"] - 1 / truth))
    assert np.mean(raw) < -0.05
    assert abs(np.mean(fixed)) < 0.6 * abs(np.mean(raw))


def test_bootstrap_is_reproducible_and_checked(two):
    kw = dict(reps=20, seed=3)
    a = sp.dea_boot(two, ["a", "b"], ["q", "r"], **kw)
    b = sp.dea_boot(two, ["a", "b"], ["q", "r"], **kw)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.replicates.shape == (20, 30)
    t = a.table
    np.testing.assert_allclose(t["bias"], t["efficiency"] - t["bias_corrected"])
    with pytest.raises(MethodIncompatibility):
        sp.dea_boot(two, "a", "q", orientation="graph")
    with pytest.raises(MethodIncompatibility):
        sp.dea_boot(two, "a", "q", rts="fdh")
    with pytest.raises(DataInsufficient, match="frontier"):
        sp.dea_boot(pd.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3]}), "x", "y")
    with pytest.warns(AssumptionWarning, match="very few"):
        sp.dea_boot(ONE, "x", "y", reps=5, seed=0)


# ------------------------------------------------------------- Malmquist


def test_malmquist_dea_recovers_a_uniform_shift():
    """Frontier up 10 %, efficiencies unchanged: TC = 1.1, EC = 1."""
    rng = np.random.default_rng(0)
    x, e = rng.uniform(1, 9, 15), rng.uniform(0.5, 1, 15)
    e[0] = 1.0
    parts = [
        pd.DataFrame({"id": range(15), "t": t, "x": x, "y": 1.1**t * x * e})
        for t in range(3)
    ]
    df = pd.concat(parts, ignore_index=True)
    tab = sp.malmquist(df, y="y", x=["x"], id="id", time="t", method="dea").index_table
    assert len(tab) == 30
    np.testing.assert_allclose(tab["tc"], 1.1, rtol=1e-9)
    np.testing.assert_allclose(tab["ec"], 1.0, rtol=1e-9)
    two_out = df.assign(y2=df["y"] * 2)
    m = sp.malmquist(
        two_out, y=["y", "y2"], x=["x"], id="id", time="t", method="dea"
    ).index_table
    np.testing.assert_allclose(m["m_index"], 1.1, rtol=1e-9)


def test_malmquist_options_belong_to_their_method():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 2],
            "t": [0, 1, 0, 1],
            "x": [1.0, 2, 3, 4],
            "y": [1.0, 2, 2, 3],
        }
    )
    args = dict(x=["x"], id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="stochastic"):
        sp.malmquist(df, y="y", method="dea", cost=True, **args)
    with pytest.raises(MethodIncompatibility, match="method='dea'"):
        sp.malmquist(df, y="y", rts="vrs", **args)
    with pytest.raises(MethodIncompatibility, match="one output"):
        sp.malmquist(df, y=["y"], **args)
    with pytest.raises(MethodIncompatibility, match="method must"):
        sp.malmquist(df, y="y", method="dfa", **args)
    with pytest.raises(DataInsufficient):
        sp.malmquist(df[df["t"] == 0], y="y", method="dea", **args)


# ---------------------------------------------------------- CNLS / StoNED


def test_cnls_returns_a_concave_curve_unchanged():
    x = np.linspace(1, 10, 25)
    df = pd.DataFrame({"x": x, "y": 2 + np.sqrt(x)})
    res = sp.cnls(df, "y", "x")
    np.testing.assert_allclose(res.fitted, df["y"], atol=1e-6)
    # the slope at each point is between the two adjacent chords
    chord = np.diff(df["y"]) / np.diff(x)
    b = res.coefficients["x"].to_numpy()
    assert np.all(b[1:-1] <= chord[:-1] + 1e-5) and np.all(b[1:-1] >= chord[1:] - 1e-5)
    mid = pd.DataFrame({"x": [(x[3] + x[4]) / 2]})
    assert res.predict(mid)[0] >= (df["y"][3] + df["y"][4]) / 2 - 1e-6


def test_cnls_single_regressor_against_concave_regression():
    """One regressor: slopes as ordered nonnegative increments (NNLS)."""
    from scipy.optimize import nnls

    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(1, 10, 30))
    y = np.log(x) + rng.normal(0, 0.2, 30)
    # concave increasing = a + sum_j c_j min(x - x_1, x_j - x_1), c_j >= 0
    B = np.minimum.outer(x - x[0], x[1:] - x[0])
    Q = np.column_stack([np.ones(30), -np.ones(30), B])
    w, _ = nnls(Q, y, maxiter=10000)
    res = sp.cnls(pd.DataFrame({"x": x, "y": y}), "y", "x")
    np.testing.assert_allclose(res.fitted, Q @ w, atol=2e-6)


def test_cnls_returns_to_scale_and_the_line_through_the_origin():
    rng = np.random.default_rng(3)
    x = rng.uniform(1, 5, 20)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(0, 0.3, 20)})
    crs = sp.cnls(df, "y", "x", rts="crs")
    np.testing.assert_allclose(crs.fitted, x * (x @ df["y"]) / (x @ x), rtol=1e-7)
    ssr = {r: sp.cnls(df, "y", "x", rts=r) for r in ("vrs", "drs", "irs")}
    assert ssr["drs"].coefficients["const"].min() > -1e-7
    assert ssr["irs"].coefficients["const"].max() < 1e-7
    assert ssr["vrs"].ssr <= min(ssr["drs"].ssr, ssr["irs"].ssr) + 1e-8
    assert max(ssr["drs"].ssr, ssr["irs"].ssr) <= crs.ssr + 1e-8


def test_multiplicative_fit_is_the_minimum_in_logs():
    rng = np.random.default_rng(5)
    x = rng.uniform(1, 10, 30)
    df = pd.DataFrame({"x": x, "y": np.sqrt(x) * np.exp(rng.normal(0, 0.2, 30))})
    best = sp.cnls(df, "y", "x", error="multiplicative")
    approx = sp.cnls(df, "y", "x", error="multiplicative", criterion="relative")
    assert best.ssr < approx.ssr
    # constant returns: the slope is the geometric mean of y / x
    crs = sp.cnls(df, "y", "x", rts="crs", error="multiplicative")
    slope = np.exp(np.mean(np.log(df["y"] / x)))
    np.testing.assert_allclose(crs.fitted, slope * x, rtol=1e-6)


def test_cnls_with_repeated_regressors():
    """Integer regressors: equal rows share one value, the fit is unchanged."""
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(1, 8, 40))
    df = pd.DataFrame({"x": x, "y": np.sqrt(x) + rng.normal(0, 0.2, 40)})
    res = sp.cnls(df, "y", "x")
    nudged = df.assign(x=x + np.arange(40) * 1e-7)
    assert res.ssr == pytest.approx(sp.cnls(nudged, "y", "x").ssr, rel=1e-4)
    assert pd.Series(res.fitted).groupby(x).std().max() < 1e-12
    # one regressor and constant returns: the least squares ray
    ray = sp.cnls(df, "y", "x", rts="crs")
    slope = (df["x"] @ df["y"]) / (df["x"] @ df["x"])
    np.testing.assert_allclose(ray.fitted, slope * x, rtol=1e-8)


def test_stoned_recovers_the_components():
    # In 30 samples of this design the spread of sigma_u is 0.08, that of
    # sigma_v 0.045 and that of the mean gap of the frontier 0.07; the mean
    # over six samples is held to three standard errors plus the bias (0.04)
    # that the convex regression has at n = 80.
    rows = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n = 80
        x = rng.uniform(1, 10, n)
        u, v = np.abs(rng.normal(0, 0.4, n)), rng.normal(0, 0.15, n)
        df = pd.DataFrame({"x": x, "y": 2 * x**0.6 + v - u})
        res = sp.stoned(df, "y", "x", error="additive")
        rank = stats.spearmanr(res.efficiency, -u)[0]
        gap = np.mean(res.frontier - 2 * x**0.6)
        rows.append([res.sigma_u, res.sigma_v, gap, rank])
    sigma_u, sigma_v, gap, rank = np.mean(rows, axis=0)
    assert abs(sigma_u - 0.4) < 0.14
    assert abs(sigma_v - 0.15) < 0.06
    assert abs(gap) < 0.13
    assert rank > 0.5


def test_conditional_mean_of_the_inefficiency():
    from statspai.frontier.stoned import _conditional_mean

    su, sv = 0.4, 0.15
    for total in (-0.3, 0.0, 0.2, 1.0):

        def dens(u, total=total):
            return np.exp(-0.5 * (u / su) ** 2 - 0.5 * ((total - u) / sv) ** 2)

        num = integrate.quad(lambda u: u * dens(u), 0, 4, points=[max(total, 0.1)])[0]
        den = integrate.quad(dens, 0, 4, points=[max(total, 0.1)])[0]
        got = _conditional_mean(np.array([total]), su, sv)[0]
        assert got == pytest.approx(num / den, rel=1e-8)


def test_stoned_reports_wrong_skewness():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, 60)
    y = 5 + x + np.abs(rng.normal(0, 1, 60))  # skewed the other way
    with pytest.warns(AssumptionWarning, match="skewed against"):
        res = sp.stoned(pd.DataFrame({"x": x, "y": y}), "y", "x")
    assert res.sigma_u == 0.0
    np.testing.assert_allclose(res.efficiency, 1.0)


def test_stoned_and_cnls_refuse_bad_input():
    df = pd.DataFrame({"x": np.arange(1.0, 9), "y": np.arange(1.0, 9) ** 0.5})
    with pytest.raises(DataInsufficient, match="every observation"):
        sp.stoned(df, "y", "x")
    with pytest.raises(StatsPAIError):
        sp.cnls(df.assign(y=-df["y"]), "y", "x", error="multiplicative")
    with pytest.raises(MethodIncompatibility):
        sp.cnls(df, "y", "x", shape="s-shaped")
    with pytest.raises(MethodIncompatibility):
        sp.stoned(df, "y", "x", method="ml")
    with pytest.raises(DataInsufficient):
        sp.cnls(df.iloc[:2], "y", "x")
