"""sp.fit_scm against what a linear model implies in closed form."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

GRAPH = "z -> x -> m -> y; z -> y; x -> y"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    z = rng.normal(size=600)
    x = 0.8 * z + rng.normal(size=600)
    m = 0.5 * x + rng.normal(size=600)
    y = 2 * m - z + 0.7 * x + rng.normal(size=600)
    return pd.DataFrame({"z": z, "x": x, "m": m, "y": y})


@pytest.fixture(scope="module")
def scm(data):
    return sp.fit_scm(data, GRAPH)


def test_coefficients_are_those_of_regress(data, scm):
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    ols = sp.regress("y ~ z + x + m", data=data).params
    for p in "zxm":
        assert b["y", p] == pytest.approx(ols[p], rel=1e-10)


def test_book_counterfactual():
    """Molak (2023), ch. 7: abduct the noise of one unit by hand."""
    rng = np.random.default_rng(1)
    S, Q = rng.random(size=(2, 500))
    X = 0.14 * S + 0.1 * rng.random(500)
    Y = 0.7 * X + 0.11 * Q + 0.32 * S + 0.24 * rng.random(500)
    P = 0.43 * X + 0.21 * Y + 0.22 * rng.random(500)
    df = pd.DataFrame({"S": S, "Q": Q, "X": X, "Y": Y, "P": P})
    unit = {"S": 0.5, "Q": 0.4, "X": 0.5, "Y": 0.75, "P": 0.34}
    by = sp.regress("Y ~ S + Q + X", data=df).params
    bp = sp.regress("P ~ X + Y", data=df).params
    y_new = unit["Y"] + by["X"] * (0.21 - unit["X"])
    p_new = unit["P"] + bp["X"] * (0.21 - unit["X"]) + bp["Y"] * (y_new - unit["Y"])
    g = "S -> X; S -> Y; Q -> Y; X -> Y; X -> P; Y -> P"
    got = sp.fit_scm(df, g).counterfactual(unit, do={"X": 0.21}).iloc[0]
    assert got["Y"] == pytest.approx(y_new, abs=1e-10)
    assert got["P"] == pytest.approx(p_new, abs=1e-10)
    assert (got["S"], got["Q"], got["X"]) == (0.5, 0.4, 0.21)


def test_total_effect_is_the_sum_over_paths(scm):
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    total = b["y", "x"] + b["y", "m"] * b["m", "x"]
    res = scm.average_effect("y", "x", n_boot=0)
    assert res.estimate == pytest.approx(total, abs=1e-10)
    assert np.isnan(res.se)
    twice = scm.average_effect("y", "x", treated=3.0, control=1.0, n_boot=0)
    assert twice.estimate == pytest.approx(2 * total, abs=1e-10)
    shift = scm.average_effect(
        "y", "x", treated=lambda v: v + 1, control=lambda v: v, n_boot=0
    )
    assert shift.estimate == pytest.approx(total, abs=1e-10)


def test_bootstrap_se_matches_the_long_regression(data, scm):
    """The effect of x through every path is also the slope of y on x given
    z. The two estimators differ in finite samples (the path version is the
    more precise one), but the interval must cover the same truth, 1.7, and
    the standard error cannot exceed that of the regression by much."""
    res = scm.average_effect("y", "x", n_boot=60)
    ols = sp.regress("y ~ x + z", data=data, vce="robust")
    assert res.ci[0] < 1.7 < res.ci[1]
    assert 0.5 * ols.std_errors["x"] < res.se < 1.15 * ols.std_errors["x"]
    one, two = (scm.average_effect("y", "x", n_boot=5).se for _ in "ab")
    assert one == two


def test_no_effect_upstream(scm):
    assert scm.average_effect("z", "x", n_boot=0).estimate == 0.0


def test_observational_and_interventional_moments(data, scm):
    draw = scm.sample(40000, seed=2)
    # the fitted linear model reproduces the covariances of the arrows it has
    np.testing.assert_allclose(draw.mean(), data[draw.columns].mean(), atol=0.06)
    assert np.cov(draw["z"], draw["x"])[0, 1] == pytest.approx(
        np.cov(data["z"], data["x"])[0, 1], abs=0.05
    )
    one = scm.interventional({"x": 1.0}, n=500, seed=4)
    two = scm.interventional({"x": 2.0}, n=500, seed=4)
    total = scm.average_effect("y", "x", n_boot=0).estimate
    np.testing.assert_allclose(two["y"] - one["y"], total, atol=1e-10)
    pd.testing.assert_series_equal(one["z"], two["z"])


def test_factual_action_returns_the_row(data, scm):
    row = data.iloc[[7]]
    same = scm.counterfactual(row, {"x": float(row["x"].iloc[0])})
    np.testing.assert_allclose(same, row[same.columns], atol=1e-12)
    assert list(same.index) == [7]


def test_noise_rebuilds_the_data(data, scm):
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    u = scm.noise()
    np.testing.assert_allclose(
        b["m", "(Intercept)"] + b["m", "x"] * data["x"] + u["m"], data["m"], atol=1e-12
    )
    np.testing.assert_array_equal(u["z"], data["z"])


def test_arrow_strength_closed_form(data, scm):
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    s = scm.arrow_strength("y").set_index("parent")["strength"]
    for p in "zxm":
        assert s[p] == pytest.approx(b["y", p] ** 2 * data[p].var(ddof=0), rel=1e-10)


def test_distribution_change_closed_form(scm):
    """Only the equation of x moves, by 1.5: E[y] moves by 1.5 * effect."""
    rng = np.random.default_rng(6)
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    u = scm.noise().to_numpy()[rng.integers(0, 600, 3000)]
    cols = list(scm.noise().columns)
    e = {c: u[:, k] for k, c in enumerate(cols)}

    def line(v, **pa):
        return b[v, "(Intercept)"] + sum(b[v, p] * x for p, x in pa.items())

    z = e["z"]
    x = line("x", z=z) + e["x"] + 1.5
    m = line("m", x=x) + e["m"]
    y = line("y", z=z, x=x, m=m) + e["y"]
    new = pd.DataFrame({"z": z, "x": x, "m": m, "y": y})
    out = scm.distribution_change(new, "y", n=20000)
    part = out.set_index("node")["contribution"]
    effect = scm.average_effect("y", "x", n_boot=0).estimate
    # the other three move only by the resampling: sd(y)/sqrt(3000) = 0.07
    assert part["x"] == pytest.approx(1.5 * effect, abs=0.15)
    assert part[["z", "m", "y"]].abs().max() < 0.2
    assert out["share"].sum() == pytest.approx(1.0)
    # efficiency: the parts add up to the change between the fitted means
    assert part.sum() == pytest.approx(y.mean() - scm.data["y"].mean(), abs=0.02)


def test_an_injected_fault_is_traced_to_its_source(scm):
    rows = scm.sample(1, seed=3)
    b = scm.coefficients().set_index(["child", "parent"])["coefficient"]
    rows["m"] += 8.0
    rows["y"] += 8.0 * b["y", "m"]
    parts = scm.attribute_anomaly(rows, "y").iloc[0]
    assert parts[["z", "x", "m", "y"]].idxmax() == "m"
    assert parts["m"] > 0.8 * parts["score"]
    assert parts[["z", "x", "m", "y"]].sum() == pytest.approx(parts["score"])
    scores = scm.anomaly_scores(rows).iloc[0]
    assert scores.idxmax() == "m"  # y itself is unsurprising given m


def test_labels_and_nonlinear_mechanisms():
    rng = np.random.default_rng(4)
    n = 3000
    z = rng.normal(size=n)
    d = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-z)), "yes", "no")
    y = np.sin(2 * z) + 1.5 * (d == "yes") + 0.3 * rng.normal(size=n)
    df = pd.DataFrame({"z": z, "d": d, "y": y})
    scm = sp.fit_scm(df, "z -> d; z -> y; d -> y", regressor="spline")
    res = scm.average_effect("y", "d", treated="yes", control="no", n_boot=0)
    assert res.estimate == pytest.approx(1.5, abs=0.05)  # SE about 0.013
    # the logit reproduces the share of each label exactly (its score
    # equation), so do(z = z) would too; under do(z=0) the truth is 1/2
    share = (scm.interventional({"z": 0.0}, n=20000)["d"] == "yes").mean()
    assert share == pytest.approx(0.5, abs=0.05)
    with pytest.raises(IdentificationFailure, match="labels downstream"):
        scm.counterfactual(df.iloc[:2], {"z": 1.0})
    # acting on the label itself is fine: nothing needs its noise
    cf = scm.counterfactual(df.iloc[:2], {"d": "yes"})
    beta = scm.coefficients()
    assert beta.empty or "y" not in set(beta["child"])  # spline, not linear
    moved = cf["y"] - df["y"].iloc[:2]
    already = df["d"].iloc[:2] == "yes"
    assert already.tolist() == [True, False]
    assert moved[0] == pytest.approx(0.0, abs=1e-12)
    assert moved[1] == pytest.approx(res.estimate, abs=1e-8)  # additive fit


def test_check_flags_a_wrong_mechanism():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, 400)
    df = pd.DataFrame({"x": x, "y": x**2 + 0.3 * rng.normal(size=400)})
    linear = sp.fit_scm(df, "x -> y").check()["pvalue"].iloc[0]
    spline = sp.fit_scm(df, "x -> y", regressor="spline").check()["pvalue"].iloc[0]
    assert linear < 1e-6 < 0.05 < spline


def test_unobserved_nodes():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 2)), columns=["x", "y"])
    with pytest.raises(IdentificationFailure, match="common cause"):
        sp.fit_scm(df, "x -> y; x <-> y")


def test_refusals(data):
    with pytest.raises(MethodIncompatibility, match="sp.dag"):
        sp.fit_scm(data, {"x": ["z"]})
    with pytest.raises(MethodIncompatibility, match="not in the graph"):
        sp.fit_scm(data, GRAPH, mechanisms={"w": "linear"})
    with pytest.raises(MethodIncompatibility, match="does not suit"):
        sp.fit_scm(data, GRAPH, mechanisms={"y": "empirical"})
    with pytest.raises(DataInsufficient, match="complete rows"):
        sp.fit_scm(data.iloc[:5], GRAPH)
    with pytest.raises(IdentificationFailure, match="collinear"):
        sp.fit_scm(data.assign(w=2 * data["z"]), "z -> y; w -> y")
    with pytest.raises(MethodIncompatibility, match="names variables|must name"):
        sp.fit_scm(data, GRAPH).interventional({})
    holes = data.copy()
    holes.loc[0, "m"] = np.nan
    with pytest.warns(AssumptionWarning, match="1 of 600 rows"):
        assert sp.fit_scm(holes, GRAPH).n_obs == 599
