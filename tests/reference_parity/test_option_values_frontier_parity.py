"""Frontiers: variances, distributions, efficiency predictors, scale returns.

``sp.frontier``, ``sp.xtfrontier``, ``sp.zisf``, ``sp.lcsf``,
``sp.malmquist``, ``sp.metafrontier``, ``sp.dea_optimal`` and ``sp.cnls`` for
option values that no earlier comparison used. References: Stata 18
``frontier``, R Benchmarking, and likelihoods written in R from the published
densities (``_fixtures/_generate_option_values_frontier_{Stata.do,R.R}``).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

import statspai as sp

HERE = pathlib.Path(__file__).parent
FIX = HERE / "_fixtures"
R = json.loads((FIX / "option_values_frontier_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "option_values_frontier_Stata.csv", skipinitialspace=True)
TE = pd.read_csv(FIX / "option_values_frontier_te_Stata.csv").set_index(["t", "id"])
IN, OUT = ["x1", "x2"], ["y1", "y2"]
DISTS = {
    "hnormal": "half-normal",
    "exponential": "exponential",
    "tnormal": "truncated-normal",
}
VARIANCES = {
    "oim": {},
    "opg": {"vce": "opg"},
    "robust": {"vce": "robust"},
    "cluster": {"cluster": "g"},
}


def _panel() -> pd.DataFrame:
    d = pd.read_csv(HERE.parent / "r_parity" / "data" / "29_panel_sfa.csv")
    return d.assign(neg=-d["lny"], g=d["unit"])


def _malm() -> pd.DataFrame:
    d = pd.read_csv(FIX / "frontier_struct_malm.csv")
    return d.assign(neg=-d["y"])


def _mixture(name: str) -> pd.DataFrame:
    d = pd.read_csv(FIX / f"frontier_struct_{name}.csv")
    return d.assign(neg=-d["y"], g=np.arange(len(d)) % 40)


def _stata(key: str) -> pd.DataFrame:
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert "ERROR" not in ref.index and len(ref) > 0
    return ref


# ------------------------------------------------------ variance estimators


@pytest.mark.parametrize("vce", ["robust", "opg", "cluster"])
@pytest.mark.parametrize("dist", ["hnormal", "exponential"])
@pytest.mark.parametrize("side", ["p", "c"])
def test_frontier_variances(side, dist, vce):
    y = "lny" if side == "p" else "neg"
    fit = sp.frontier(
        _panel(),
        y,
        ["lnk", "lnl"],
        dist=DISTS[dist],
        cost=side == "c",
        **VARIANCES[vce],
    )
    ref = _stata(f"{side}_{dist}_{vce}")
    assert fit.diagnostics["log_likelihood"] == pytest.approx(ref["b"]["ll"], rel=1e-12)
    # Stata reports log variances, sp.frontier log standard deviations
    names = [("lnk", f"{y}:lnk", 1.0), ("lnl", f"{y}:lnl", 1.0)]
    names += [("Intercept", f"{y}:_cons", 1.0)]
    names += [(f"ln_sigma_{s}", f"lnsig2{s}:_cons", 0.5) for s in "vu"]
    assert len(names) == len(fit.params) == len(ref) - 1
    for ours, theirs, half in names:
        b, se = ref["b"][theirs] * half, ref["se"][theirs] * half
        assert fit.params[ours] == pytest.approx(b, rel=1e-8)
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-8)


@pytest.mark.parametrize("vce", ["opg", "robust", "cluster"])
def test_true_fixed_effects_variances(vce):
    """``frontier`` with unit dummies. ``vce='robust'`` clusters on the unit in
    a panel, so Stata's row-wise estimator is one cluster per row here."""
    d = _panel()
    d["firm"] = d["unit"] // 5
    d["t"] = d.groupby("firm").cumcount()
    d["row"] = np.arange(len(d))
    d["y2"] = d["lny"] - 1.5 * np.abs(np.sin(1.7 * np.arange(1, 301))) ** 3
    how = {"robust": {"vce": "robust", "cluster": "row"}}.get(vce, {"vce": vce})
    fit = sp.xtfrontier(
        d, "y2", ["lnk", "lnl"], id="firm", time="t", model="tfe", **how
    )
    ref = _stata(f"tfe_{vce}")
    assert fit.diagnostics["log_likelihood"] == pytest.approx(ref["b"]["ll"], rel=1e-11)
    names = [
        ("lnk", "y2:lnk", 1.0),
        ("lnl", "y2:lnl", 1.0),
        ("Intercept", "y2:_cons", 1.0),
    ]
    names += [(f"ln_sigma_{s}", f"lnsig2{s}:_cons", 0.5) for s in "vu"]
    names += [(f"_firm_{j}", f"y2:{j}.firm", 1.0) for j in range(1, 10)]
    assert len(names) == len(fit.params)
    for ours, theirs, half in names:
        b, se = ref["b"][theirs] * half, ref["se"][theirs] * half
        assert abs(fit.params[ours] - b) <= 1e-7 * max(abs(b), se)
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-6)


def _written_out(fit, ref: dict, vce: str) -> None:
    ll = fit.diagnostics["log_likelihood"]
    assert ll == pytest.approx(ref["ll"], rel=1e-12)
    b, se = np.array(ref["b"]), np.array(ref[vce])
    scale = np.maximum(np.abs(b), se)
    np.testing.assert_allclose(fit.params / scale, b / scale, rtol=0, atol=1e-6)
    np.testing.assert_allclose(fit.std_errors, se, rtol=1e-6)


@pytest.mark.parametrize("vce", list(VARIANCES))
def test_truncated_normal_frontier(vce):
    """Stata refuses ``vce(robust)`` here and returns zeros for
    ``vce(opg)``."""
    fit = sp.frontier(
        _panel(), "lny", ["lnk", "lnl"], dist="truncated-normal", **VARIANCES[vce]
    )
    ref = R["cs_tn"]
    order = ["Intercept", "lnk", "lnl", "ln_sigma_v", "ln_sigma_u", "mu"]
    assert sorted(order) == sorted(fit.params.index)
    b, se = np.array(ref["b"]), np.array(ref[vce])
    np.testing.assert_allclose(fit.params[order], b, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[order], se, rtol=1e-6)


@pytest.mark.parametrize("vce", list(VARIANCES))
@pytest.mark.parametrize("cost", [False, True])
def test_zisf_variances(cost, vce):
    y = "neg" if cost else "y"
    fit = sp.zisf(_mixture("zisf"), y, IN, cost=cost, **VARIANCES[vce])
    _written_out(fit, R["zisf_c" if cost else "zisf_p"], vce)


@pytest.mark.parametrize("vce", list(VARIANCES))
def test_lcsf_variances(vce):
    fit = sp.lcsf(_mixture("lcsf"), "y", IN, z_class=["z"], **VARIANCES[vce])
    _written_out(fit, R["lcsf"], vce)


@pytest.mark.parametrize("vce", ["oim", "opg", "robust", "cluster"])
@pytest.mark.parametrize("dist", ["hn", "tn"])
@pytest.mark.parametrize("model", ["ti", "tvd"])
def test_panel_frontier_variances(model, dist, vce):
    """One score per unit: clustering by unit is ``vce='robust'``."""
    fit = sp.xtfrontier(
        _panel(),
        "lny",
        ["lnk", "lnl"],
        id="unit",
        time="year",
        model=model,
        dist="half-normal" if dist == "hn" else "truncated-normal",
        vce=vce,
    )
    _written_out(fit, R[f"{model}_{dist}"], "robust" if vce == "cluster" else vce)


def test_the_search_ends_at_the_maximum_whatever_the_rounding():
    """The last Newton step gains less than the rounding error of the
    likelihood; it used to be refused for some of these data sets."""
    rng = np.random.default_rng(1)
    for _ in range(14):
        d = _panel()
        for v in ("lny", "lnk", "lnl"):
            d[v] *= 1 + rng.integers(-2, 3, len(d)) * 1.1e-16
        fit = sp.xtfrontier(
            d,
            "lny",
            ["lnk", "lnl"],
            id="unit",
            time="year",
            model="tvd",
            dist="truncated-normal",
        )
        se = np.array(R["tvd_tn"]["oim"])
        # 120 such data sets: at most 3.1e-8. One step short of the maximum it
        # was 2.5e-7 on macOS and 1.3e-6 on Windows.
        np.testing.assert_allclose(fit.std_errors, se, rtol=1.5e-7)


def test_rounding_does_not_reach_the_standard_errors():
    """``mu`` is nearly free here (-1.3 with a standard error of 8.3).

    With differences of the likelihood its standard error moved by up to 4e-6
    under last-digit noise, and by platform; Stata is 9.4e-7 away.
    """
    d = _malm()
    one = d[d["t"] == 2]
    ref = _stata("t2_tnormal_c")
    rng = np.random.default_rng(3)
    base = None
    for _ in range(12):
        o = one.copy()
        for v in ["neg", *IN]:
            o[v] *= 1 + rng.integers(-2, 3, len(o)) * 1.1e-16
        fit = sp.frontier(o, "neg", IN, dist="truncated-normal", cost=True)
        se = fit.std_errors
        base = se if base is None else base
        np.testing.assert_allclose(se, base, rtol=5e-8)
        assert se["Intercept"] == pytest.approx(ref["se"]["neg:_cons"], rel=1e-6)


# ------------------------------------------- distributions and predictors


@pytest.mark.parametrize("method", ["bc", "jlms"])
@pytest.mark.parametrize("dist", list(DISTS))
@pytest.mark.parametrize("side", ["p", "c"])
def test_efficiency_predictors(side, dist, method):
    d = _malm()
    y = "y" if side == "p" else "neg"
    for t, one in d.groupby("t"):
        fit = sp.frontier(
            one, y, IN, dist=DISTS[dist], cost=side == "c", te_method=method
        )
        ref = _stata(f"t{t}_{dist}_{side}")
        names = [f"{y}:x1", f"{y}:x2", f"{y}:_cons"]
        b, se = ref["b"][names], ref["se"][names]
        ours = ["x1", "x2", "Intercept"]
        np.testing.assert_allclose(fit.params[ours], b, rtol=1e-6)
        np.testing.assert_allclose(fit.std_errors[ours], se, rtol=1e-6)
        te = TE.loc[t].loc[one["id"]]
        if method == "jlms":
            want = np.exp(-te[f"u_{dist}_{side}"])
        else:
            # the cost frontier of -y is the mirror image; Stata reports
            # E[exp(u)] for cost and sp.frontier E[exp(-u)]
            want = te[f"te_{dist}_p"]
        np.testing.assert_allclose(fit.efficiency(), want, rtol=1e-6)


def _components(dist: str, side: str):
    y = "y" if side == "p" else "neg"
    names = [f"{y}:_cons", f"{y}:x1", f"{y}:x2"]
    return {t: _stata(f"t{t}_{dist}_{side}")["b"][names].to_numpy() for t in (1, 2, 3)}


@pytest.mark.parametrize("efficiency", ["bc", "jlms"])
@pytest.mark.parametrize("dist", list(DISTS))
@pytest.mark.parametrize("side", ["p", "c"])
def test_malmquist_of_stata_frontiers(side, dist, efficiency):
    d = _malm()
    res = sp.malmquist(
        d,
        "y" if side == "p" else "neg",
        IN,
        id="id",
        time="t",
        dist=DISTS[dist],
        cost=side == "c",
        efficiency=efficiency,
    )
    beta, sign = _components(dist, side), 1.0 if side == "p" else -1.0
    level = (
        TE[f"te_{dist}_p"] if efficiency == "bc" else np.exp(-TE[f"u_{dist}_{side}"])
    )
    x = d.assign(one=1.0).set_index(["t", "id"])[["one", *IN]]
    assert len(res.index_table) == 160
    for t, rows in res.index_table.groupby("t_from"):
        ids = rows["id"]
        mean_x = (x.loc[t].loc[ids] + x.loc[t + 1].loc[ids]).to_numpy() / 2
        tc = np.exp(sign * mean_x @ (beta[t + 1] - beta[t]))
        ec = level.loc[t + 1].loc[ids].to_numpy() / level.loc[t].loc[ids].to_numpy()
        np.testing.assert_allclose(rows["tc"], tc, rtol=1e-6)
        np.testing.assert_allclose(rows["ec"], ec, rtol=1e-6)
        np.testing.assert_allclose(rows["m_index"], ec * tc, rtol=1e-6)


@pytest.mark.parametrize("te_method", ["bc", "jlms"])
@pytest.mark.parametrize("dist", list(DISTS))
def test_metafrontier_of_stata_frontiers(dist, te_method):
    """The periods stand for groups. The envelope is the least-sum linear
    programme on Stata's group frontiers, solved here in its dual form."""
    d = _malm()
    fit = sp.metafrontier(
        d, "y", IN, group="t", dist=DISTS[dist], te_method=te_method, envelope="own"
    )
    beta = _components(dist, "p")
    for t, b in beta.items():
        np.testing.assert_allclose(fit.beta_groups[t], b, rtol=1e-6)
    x = np.column_stack([np.ones(len(d)), d[IN]])
    own = np.array([row @ beta[t] for row, t in zip(x, d["t"])])
    # max own'w subject to x'w = sum(x), w >= 0
    dual = linprog(-own, A_eq=x.T, b_eq=x.sum(axis=0), method="highs")
    assert dual.status == 0
    meta = x @ fit.beta_meta.to_numpy()
    assert meta.sum() == pytest.approx(-dual.fun, rel=1e-8)
    assert (meta - own).min() > -1e-7
    level = (
        TE[f"te_{dist}_p"] if te_method == "bc" else np.exp(-TE[f"u_{dist}_p"])
    ).loc[list(zip(d["t"], d["id"]))]
    np.testing.assert_allclose(fit.te_group, level, rtol=1e-6)
    np.testing.assert_allclose(fit.tgr, np.exp(own - meta), rtol=1e-6)
    np.testing.assert_allclose(fit.te_meta, level * np.exp(own - meta), rtol=1e-6)


def test_malmquist_overflow_threshold():
    d = _malm()
    plain = sp.malmquist(d, "y", IN, id="id", time="t").index_table
    cut = float(plain["m_index"].median())
    with pytest.warns(UserWarning, match="overflow_threshold"):
        capped = sp.malmquist(
            d, "y", IN, id="id", time="t", overflow_threshold=cut
        ).index_table
    for name in ("m_index", "ec", "tc"):
        want = plain[name].where(plain[name].abs() <= cut)
        pd.testing.assert_series_equal(capped[name], want)


# ------------------------------------------------------- returns to scale


@pytest.mark.parametrize("rts", ["drs", "irs", "fdh"])
@pytest.mark.parametrize("orientation", ["in", "out"])
def test_dea_malmquist(rts, orientation):
    res = sp.malmquist(
        pd.read_csv(FIX / "dea_panel.csv"),
        y="y",
        x=IN,
        id="unit",
        time="year",
        method="dea",
        rts=rts,
        orientation=orientation,
    )
    ref = pd.DataFrame(R[f"malm_{rts}_{orientation}"]).apply(
        pd.to_numeric, errors="coerce"
    )
    both = res.index_table.merge(
        ref, left_on=["unit", "year_to"], right_on=["id", "time"], suffixes=("", "_R")
    )
    assert len(both) == len(res.index_table) == 22
    # R's output efficiencies are above one, so its index is the reciprocal
    power = 1.0 if orientation == "in" else -1.0
    ok = both["m_index"].notna()
    assert ok.sum() >= 8
    np.testing.assert_allclose(both["m_index"][ok], both["m"][ok] ** power, rtol=1e-9)
    np.testing.assert_allclose(both["tc"][ok], both["tc_R"][ok] ** power, rtol=1e-9)
    np.testing.assert_allclose(both["ec"], both["ec_R"] ** power, rtol=1e-9)
    # infeasible comparisons: missing here, 0, infinite or missing in R
    assert not np.any(np.isfinite(both["m"][~ok]) & (both["m"][~ok] > 0))


def test_optima_on_the_scaled_hull():
    units = pd.read_csv(FIX / "dea_units.csv")
    for more in ({}, {"peer_range": 0.15}, {"peer_range": (0.85, 1.15)}):
        cost = sp.dea_optimal(
            units, IN, OUT, input_prices=["w1", "w2"], rts="fdh+", **more
        )
        ref = R["cost_fdh+"]
        np.testing.assert_allclose(cost.table["optimal"], ref["cost"], rtol=1e-9)
        np.testing.assert_allclose(cost.quantities, ref["x"], rtol=1e-9)
        revenue = sp.dea_optimal(
            units,
            IN,
            OUT,
            output_prices=["p1", "p2"],
            objective="revenue",
            rts="fdh+",
            **more,
        )
        ref = R["revenue_fdh+"]
        np.testing.assert_allclose(revenue.table["optimal"], ref["revenue"], rtol=1e-9)
        np.testing.assert_allclose(revenue.quantities, ref["y"], rtol=1e-9)
    # one scale only is the free disposal hull, which R was compared on
    prices = {"input_prices": ["w1", "w2"]}
    one = sp.dea_optimal(units, IN, OUT, rts="fdh+", peer_range=(1, 1), **prices)
    hull = sp.dea_optimal(units, IN, OUT, rts="fdh", **prices)
    np.testing.assert_allclose(one.table["optimal"], hull.table["optimal"], rtol=1e-9)


@pytest.mark.parametrize("rts", ["drs", "irs"])
@pytest.mark.parametrize("orientation", ["in", "out"])
def test_bootstrap_starts_from_the_dea_scores(rts, orientation):
    """The draws are random; the scores they perturb are those of ``sp.dea``,
    which are compared with R for every technology."""
    units = pd.read_csv(FIX / "dea_units.csv")
    boot = sp.dea_boot(
        units, IN, OUT, rts=rts, orientation=orientation, reps=20, seed=1
    )
    plain = sp.dea(units, IN, OUT, rts=rts, orientation=orientation)
    np.testing.assert_allclose(boot.table["efficiency"], plain.efficiency, rtol=1e-12)


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("rts", ["crs", "drs", "irs"])
def test_convex_regression_under_returns_to_scale(rts, cost, relative):
    """Certificate that no admissible direction lowers the criterion.

    ``stoned`` of Benchmarking stops with an error for ``RTS`` drs and irs.
    The admissible fits form a cone, so ``p`` minimises the sum of squares if
    and only if ``(y - p)'q <= 0`` for every admissible ``q`` and
    ``(y - p)'p = 0``; the first condition is a linear programme.
    """
    df = pd.read_csv(FIX / "stoned.csv")
    name = "c" if cost else "y"
    more = {"error": "multiplicative", "criterion": "relative"} if relative else {}
    fit = sp.cnls(df, name, IN, shape="convex" if cost else "concave", rts=rts, **more)
    y, p, X = df[name].to_numpy(), fit.fitted.to_numpy(), df[IN].to_numpy()
    w = 1 / y**2 if relative else np.ones(len(y))
    e = w * (y - p)
    assert abs(e @ p) < 1e-7 * (w * y @ y)
    n, m = X.shape
    s = -1.0 if cost else 1.0
    rows, equal = [], []
    for h in range(n):
        tangent = np.zeros(n + n * m)  # the intercept q_h - b_h'x_h
        tangent[h] = 1.0
        tangent[n + h * m : n + h * m + m] = -X[h]
        if rts == "crs":
            equal.append(tangent)
        else:
            # concave technology: drs has intercepts >= 0, irs <= 0;
            # a convex cost function the other way round
            up = (rts == "drs") != cost
            rows.append(-tangent if up else tangent)
        for i in range(n):
            if i != h:  # s (q_i - q_h - b_h'(x_i - x_h)) <= 0
                row = np.zeros(n + n * m)
                row[i], row[h] = s, -s
                row[n + h * m : n + h * m + m] = -s * (X[i] - X[h])
                rows.append(row)
    A = np.array(rows)
    z = np.concatenate([p, fit.coefficients[IN].to_numpy().ravel()])
    assert (A @ z).max() < 1e-6  # admissible itself
    if equal:
        assert np.abs(np.array(equal) @ z).max() < 1e-6
    lp = linprog(
        -np.concatenate([e, np.zeros(n * m)]),
        A_ub=A,
        b_ub=np.zeros(len(A)),
        A_eq=np.array(equal) if equal else None,
        b_eq=np.zeros(len(equal)) if equal else None,
        bounds=[(-1, 1)] * n + [(0, None)] * (n * m),
        method="highs",
    )
    assert lp.status == 0
    assert -lp.fun < 1e-6 * np.abs(e).sum()
    second = sp.stoned(
        df,
        name,
        IN,
        cost=cost,
        rts=rts,
        **({"error": "multiplicative", "criterion": "relative"} if relative else {}),
    )
    np.testing.assert_allclose(second.fit.fitted, p, rtol=1e-10)
