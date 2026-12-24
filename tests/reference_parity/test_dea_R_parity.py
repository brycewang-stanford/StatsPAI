"""DEA, bootstrap, price optima, Malmquist and StoNED: R ``Benchmarking``.

Fixture: ``_fixtures/_generate_dea_R.R`` (Benchmarking 0.33, lpSolveAPI, R
4.5.2) on simulated units. The reference values are stored with 12 decimals.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

import statspai as sp
from statspai.exceptions import AssumptionWarning

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "dea_R.json").read_text(encoding="utf-8"))
IN, OUT = ["x1", "x2"], ["y1", "y2"]
CONVEX = ("vrs", "drs", "crs", "irs")

pytestmark = pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")


def _num(v):
    table = {"NaN": np.nan, "NA": np.nan, "Inf": np.inf, "-Inf": -np.inf, None: np.nan}
    flat = [
        float(table.get(x, x)) if not isinstance(x, float) else x for x in np.ravel(v)
    ]
    return np.array(flat, dtype=float).reshape(np.shape(v))


def _same(ours, ref, atol=5e-12, rtol=1e-11):
    ours, ref = np.asarray(ours, dtype=float), _num(ref)
    inf = np.isinf(ref)
    np.testing.assert_array_equal(ours[inf], ref[inf])
    np.testing.assert_allclose(ours[~inf], ref[~inf], atol=atol, rtol=rtol)


@pytest.fixture(scope="module")
def units():
    return pd.read_csv(FIX / "dea_units.csv")


# ------------------------------------------------------------------- dea


@pytest.mark.parametrize("orientation", ["in", "out"])
@pytest.mark.parametrize(
    "rts", ["fdh", "vrs", "drs", "crs", "irs", "irs2", "add", "fdh+"]
)
def test_scores_and_slacks(units, rts, orientation):
    ref = R[f"dea_{rts}_{orientation}"]
    res = sp.dea(units, IN, OUT, rts=rts, orientation=orientation)
    _same(res.efficiency, ref["eff"])
    if rts == "irs2":
        # dea(SLACK = TRUE) reports the slacks of the convex "irs" program
        # here; weights that respect irs2 leave more slack for some units
        assert np.all(res.table["slack_sum"] >= _num(ref["sum"]) - 1e-9)
        L = res.lambdas.to_numpy()
        assert np.all((L < 1e-9) | (L > 1 - 1e-9))
    elif rts != "fdh":
        _same(res.table["slack_sum"], ref["sum"], atol=5e-11)


@pytest.mark.parametrize("rts", ["fdh", "vrs", "drs", "crs", "irs", "fdh+"])
def test_graph_orientation(units, rts):
    res = sp.dea(units, IN, OUT, rts=rts, orientation="graph")
    # dea() stops its bisection at about 5e-7; under constant returns the
    # exact score is the square root of the input score
    _same(res.efficiency, R[f"dea_{rts}_graph"]["eff"], atol=1e-6)
    if rts == "crs":
        e = sp.dea(units, IN, OUT, rts="crs").efficiency
        np.testing.assert_allclose(res.efficiency, np.sqrt(e), rtol=1e-12)


@pytest.mark.parametrize("orientation", ["in", "out"])
@pytest.mark.parametrize("rts", CONVEX)
def test_weights_slacks_and_multipliers(units, rts, orientation):
    ref = R[f"dual_{rts}_{orientation}"]
    res = sp.dea(units, IN, OUT, rts=rts, orientation=orientation)
    _same(res.lambdas, ref["lambda"])
    _same(res.slacks, np.hstack([_num(ref["sx"]), _num(ref["sy"])]), atol=5e-11)
    # units on the frontier have many supporting planes; the others one
    off = np.abs(res.efficiency.to_numpy() - 1) > 1e-6
    assert off.sum() >= 11
    ours = res.duals.to_numpy()[:, :4]
    _same(ours[off], np.hstack([_num(ref["ux"]), _num(ref["vy"])])[off])


@pytest.mark.parametrize("orientation", ["in", "out"])
@pytest.mark.parametrize("rts", CONVEX)
def test_superefficiency(units, rts, orientation):
    res = sp.dea(units, IN, OUT, rts=rts, orientation=orientation, superefficiency=True)
    _same(res.efficiency, R[f"sdea_{rts}_{orientation}"])


def test_superefficiency_fdh_and_graph(units):
    kw = dict(superefficiency=True, slacks=False)
    _same(sp.dea(units, IN, OUT, rts="fdh", **kw).efficiency, R["sdea_fdh_in"])
    res = sp.dea(units, IN, OUT, rts="crs", orientation="graph", **kw)
    _same(res.efficiency, R["sdea_crs_graph"], atol=1e-6)  # bisection in R


@pytest.mark.parametrize("rts", ["vrs", "crs", "fdh"])
@pytest.mark.parametrize(
    "orientation, key, direction",
    [("in", "in", [2, 1]), ("out", "out", [1, 2]), ("in-out", "inout", [2, 1, 1, 2])],
)
def test_directional(units, rts, orientation, key, direction):
    res = sp.dea(units, IN, OUT, rts=rts, orientation=orientation, direction=direction)
    _same(res.efficiency, R[f"dir_{rts}_{key}"])


@pytest.mark.parametrize("orientation, goods", [("in", IN), ("out", OUT)])
def test_multidirectional(units, orientation, goods):
    ref = R[f"mea_{orientation}"]
    res = sp.dea(units, IN, OUT, orientation=orientation, direction="mea")
    _same(res.efficiency, ref["eff"])
    _same(res.direction[goods], ref["direct"])


@pytest.mark.parametrize("rts", ["vrs", "crs", "drs", "irs", "fdh"])
def test_additive_model(units, rts):
    res = sp.dea(units, IN, OUT, rts=rts, orientation="additive")
    _same(res.efficiency, R[f"additive_{rts}"])


def test_peer_range_and_reference_units(units):
    a = sp.dea(units, IN, OUT, rts="fdh+", peer_range=(0.7, 1.2))
    _same(a.efficiency, R["fdhplus_param"])
    for ref in (np.arange(24) < 12, units.iloc[:12]):
        b = sp.dea(units, IN, OUT, rts="crs", reference=ref)
        _same(b.efficiency, R["xref"])


# ---------------------------------------------------------------- prices


@pytest.mark.parametrize("rts", ["vrs", "drs", "crs", "irs", "fdh"])
def test_cost_and_revenue_optima(units, rts):
    ref = R[f"cost_{rts}"]
    res = sp.dea_optimal(units, IN, OUT, input_prices=["w1", "w2"], rts=rts)
    _same(res.table["optimal"], ref["cost"])
    _same(res.quantities, ref["xopt"])
    ref = R[f"revenue_{rts}"]
    res = sp.dea_optimal(
        units, IN, OUT, output_prices=["p1", "p2"], objective="revenue", rts=rts
    )
    _same(res.table["optimal"], ref["revenue"])
    _same(res.quantities, ref["yopt"])


def test_common_prices(units):
    res = sp.dea_optimal(units, IN, OUT, input_prices=[1.5, 3.0])
    _same(res.table["optimal"], R["cost_common"])


def test_profit_optimum(units):
    kw = dict(input_prices=["w1", "w2"], output_prices=["p1", "p2"], objective="profit")
    ref = R["profit_vrs"]
    res = sp.dea_optimal(units, IN, OUT, rts="vrs", **kw)
    _same(res.table["optimal"], ref["profit"])
    _same(res.quantities, np.hstack([_num(ref["xopt"]), _num(ref["yopt"])]))
    # profit.opt(RTS = "fdh") lets a firm produce nothing (all weights zero);
    # the free disposal hull has no such point unless it is observed
    hull = sp.dea_optimal(units, IN, OUT, rts="fdh", **kw)
    _same(np.maximum(hull.table["optimal"], 0.0), R["profit_fdh"]["profit"])
    np.testing.assert_allclose(hull.table["optimal"], res.table["optimal"], rtol=1e-10)


# ------------------------------------------------------------- bootstrap


@pytest.mark.parametrize("orientation", ["in", "out"])
def test_bootstrap_formulas_on_the_replicates_of_R(orientation):
    """Bias, corrected score, variance and interval from dea.boot's own draws."""
    from statspai.frontier.dea_boot import _finish

    ref = R[f"boot_raw_{orientation}"]
    eff, boot = _num(ref["eff"]), _num(ref["boot"]).T
    if orientation == "in":
        eff, boot = 1 / eff, 1 / boot
    tab = _finish(eff, boot, orientation, 0.05, None, 0.0, "vrs", {}).table
    _same(tab["bias"], ref["bias"])
    _same(tab["bias_corrected"], ref["bc"])
    _same(tab[["ci_lower", "ci_upper"]], ref["ci"], rtol=1e-10)
    _same(tab["se"] ** 2, ref["var"])


@pytest.mark.parametrize(
    "rts, orientation, bandwidth",
    [("vrs", "in", 0.038), ("vrs", "out", 0.0425), ("crs", "in", 0.0646)],
)
def test_bootstrap_distribution(units, rts, orientation, bandwidth):
    """Same resampling law as dea.boot (3000 replications).

    dea.boot does not report its bandwidth. The values here make the *sum* of
    the biases agree; that the 24 biases and 48 interval ends then agree one
    by one is the test. The default rule differs from these by at most 0.015.
    """
    ref = R[f"boot_{rts}_{orientation}"]
    kw = dict(rts=rts, orientation=orientation, reps=600, seed=0)
    tab = sp.dea_boot(units, IN, OUT, bandwidth=bandwidth, **kw).table
    se = _num(ref["var"]) ** 0.5
    noise = se * np.sqrt(1 / 600 + 1 / 3000)
    gap = np.abs(tab["bias_corrected"] - _num(ref["bc"]))
    assert np.all(gap < 4.5 * noise + 1e-3)
    ends = np.abs(tab[["ci_lower", "ci_upper"]].to_numpy() - _num(ref["ci"]))
    # standard error of a 2.5 % quantile: about 2.7 standard errors of a mean
    assert np.all(ends < 4.5 * 2.7 * noise[:, None] + 2e-3)


# ------------------------------------------------------------- Malmquist


@pytest.mark.parametrize("rts", ["crs", "vrs"])
@pytest.mark.parametrize("orientation", ["in", "out"])
def test_malmquist(rts, orientation):
    panel = pd.read_csv(FIX / "dea_panel.csv")
    res = sp.malmquist(
        panel,
        y="y",
        x=IN,
        id="unit",
        time="year",
        method="dea",
        rts=rts,
        orientation=orientation,
    )
    ref = R[f"malm_{rts}_{orientation}"]
    theirs = pd.DataFrame({k: _num(ref[k]) for k in ("id", "time", "m", "tc", "ec")})
    both = res.index_table.merge(
        theirs,
        left_on=["unit", "year_to"],
        right_on=["id", "time"],
        suffixes=("", "_R"),
    )
    assert len(both) == len(res.index_table) == 22
    # R's output efficiencies are above one, so its index is the reciprocal
    power = 1.0 if orientation == "in" else -1.0
    with np.errstate(divide="ignore"):
        m, tc = both["m"] ** power, both["tc_R"] ** power
    ok = both["m_index"].notna()
    np.testing.assert_allclose(both["m_index"][ok], m[ok], rtol=1e-10)
    np.testing.assert_allclose(both["tc"][ok], tc[ok], rtol=1e-10)
    np.testing.assert_allclose(both["ec"], both["ec_R"] ** power, rtol=1e-10)
    # infeasible comparisons: missing here, 0, infinite or missing in R
    assert not np.any(np.isfinite(both["m"][~ok]) & (both["m"][~ok] > 0))
    assert ok.all() == (rts == "crs")


# ---------------------------------------------------------------- StoNED


def _stoned(key):
    _, rts, cost, mult, method = key.split("_")
    df = pd.read_csv(FIX / "stoned.csv")
    return sp.stoned(
        df,
        "c" if cost == "1" else "y",
        IN,
        cost=cost == "1",
        rts=rts,
        # R switches to multiplicative errors when RTS = "crs"
        error="multiplicative" if mult == "1" or rts == "crs" else "additive",
        method=method.lower(),
        criterion="relative",
    )


@pytest.mark.parametrize("key", [k for k in R if k.startswith("stoned")])
def test_stoned(key):
    ref = R[key]
    res = _stoned(key)
    # the fit of R is the solution of a ridge-regularised program with a
    # constraint residual of about 1e-10: 8e-6 from the minimum, see
    # test_convex_regression_is_the_minimum and the condition below
    np.testing.assert_allclose(res.fit.fitted, ref["fit"], rtol=1e-5)
    np.testing.assert_allclose(res.frontier, ref["front"], rtol=1e-5)
    assert res.sigma_u == pytest.approx(ref["sigma_u"], rel=1e-5)


@pytest.mark.parametrize("cost", ["0", "1"])
@pytest.mark.parametrize("mult", ["0", "1"])
def test_first_stage_of_r_is_not_orthogonal_to_its_residuals(cost, mult):
    """A multiple of an admissible fit is admissible, so at the minimum the
    fit is orthogonal to its residuals (in units of y when the errors are
    multiplicative). Ours is, to 1e-11 of the sum of squares; the fit R
    reports misses it by 1e-8 to 1e-6, which is its distance from ours."""
    key = f"stoned_vrs_{cost}_{mult}_MM"
    y = pd.read_csv(FIX / "stoned.csv")["c" if cost == "1" else "y"].to_numpy()
    w = 1 / y if mult == "1" else np.ones(len(y))

    def miss(fit):
        fit = np.asarray(fit, dtype=float)
        return abs(np.sum(w**2 * (y - fit) * fit)) / np.sum(w**2 * y**2)

    ours, theirs = miss(_stoned(key).fit.fitted), miss(R[key]["fit"])
    assert ours < 1e-11 and theirs > 1e3 * ours and theirs > 1e-9


@pytest.mark.parametrize("cost", [False, True])
def test_convex_regression_is_the_minimum(cost):
    """Certificate for the first stage: no admissible direction lowers the SSR.

    The admissible fits form a convex cone, so ``p`` minimises the sum of
    squares if and only if ``(y - p)'q <= 0`` for every admissible ``q`` and
    ``(y - p)'p = 0``. The first condition is a linear program.
    """
    df = pd.read_csv(FIX / "stoned.csv")
    name = "c" if cost else "y"
    fit = sp.cnls(df, name, IN, shape="convex" if cost else "concave")
    y, p, X = df[name].to_numpy(), fit.fitted.to_numpy(), df[IN].to_numpy()
    e = y - p
    assert abs(e @ p) < 1e-7 * (y @ y)
    n, m = X.shape
    s = -1.0 if cost else 1.0
    rows = []
    for h in range(n):
        for i in range(n):
            if i != h:  # s (q_i - q_h - b_h'(x_i - x_h)) <= 0
                row = np.zeros(n + n * m)
                row[i], row[h] = s, -s
                row[n + h * m : n + h * m + m] = -s * (X[i] - X[h])
                rows.append(row)
    A = np.array(rows)
    z = np.concatenate([p, fit.coefficients[IN].to_numpy().ravel()])
    assert (A @ z).max() < 1e-7  # admissible itself
    lp = linprog(
        -np.concatenate([e, np.zeros(n * m)]),
        A_ub=A,
        b_ub=np.zeros(len(A)),
        bounds=[(-1, 1)] * n + [(0, None)] * (n * m),
        method="highs",
    )
    assert lp.status == 0
    assert -lp.fun < 1e-6 * np.abs(e).sum()
    ref = _num(R[f"stoned_vrs_{int(cost)}_0_MM"]["fit"])
    assert fit.ssr <= float(np.sum((y - ref) ** 2)) * (1 + 1e-9)


def test_no_unexpected_warnings(units):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.dea(units, IN, OUT, scale=True)
        sp.dea_optimal(units, IN, OUT, input_prices=[1, 1])
    with pytest.warns(AssumptionWarning, match="no feasible comparison"):
        sp.dea(units, IN, OUT, superefficiency=True)
