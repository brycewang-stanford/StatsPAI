"""Shift interventions and conditional densities: known truth, refusals."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm
from sklearn.dummy import DummyRegressor

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

FAST = dict(
    outcome_learner="linear",
    density_learner="linear",
    density_method="location_scale",
)
FREE = (None, None)


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    w, v = rng.normal(size=n), rng.normal(size=n)
    a = 0.5 * w + 0.5 * v + rng.normal(size=n)
    return pd.DataFrame(dict(w=w, v=v, a=a, y=1.5 * a + w + v + rng.normal(size=n)))


# ---------------------------------------------------------------- densities


@pytest.mark.parametrize(
    "kwargs", [dict(), dict(smooth=False), dict(bins="equal_range", n_bins=12)]
)
def test_hazard_density_integrates_to_one(kwargs):
    d = _data(800)
    f = sp.conditional_density(d, "a", ["w", "v"], learner="linear", **kwargs)
    grid = np.linspace(d["a"].min(), d["a"].max(), 8001)
    at = pd.DataFrame(dict(w=np.full(8001, 0.7), v=-0.2))
    dens = f.predict(at, at=grid)
    # 3e-3: trapezoid rule across the jumps of the histogram
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=3e-3)
    assert (dens > 0).all()
    assert f.predict(at.iloc[:1], at=99.0).iloc[0] == 0.0


def _distance(fit, truth):
    grid = np.linspace(-6, 6, 400)
    total = 0.0
    for w in (-1.0, 0.0, 1.0):
        at = pd.DataFrame(dict(w=np.full(400, w), v=0.0))
        total += np.abs(fit.predict(at, at=grid) - truth(grid, w)).sum() * 12 / 399
    return total / 3  # between 0 and 2


def test_densities_approach_the_truth():
    """A spread that depends on w: hazards adapt, a fixed scale does not."""
    rng = np.random.default_rng(1)
    n = 5000
    w = rng.normal(size=n)
    d = pd.DataFrame(dict(w=w, v=rng.normal(size=n)))
    d["a"] = w + np.exp(0.4 * w) * rng.normal(size=n)

    def truth(a, at):
        return norm.pdf(a, at, np.exp(0.4 * at))

    X, kw = ["w", "v"], dict(learner="linear")
    hazard = sp.conditional_density(d, "a", X, **kw)
    few = sp.conditional_density(d.iloc[:300], "a", X, **kw)
    fixed = sp.conditional_density(d, "a", X, method="location_scale", **kw)
    assert _distance(hazard, truth) < 0.2 < _distance(fixed, truth)
    assert _distance(hazard, truth) < 0.7 * _distance(few, truth)


def test_the_number_of_bins_minimises_the_cross_validated_loss():
    f = sp.conditional_density(_data(700), "a", ["w"], learner="linear")
    best = f.cv_table.loc[f.cv_table["neg_log_lik"].idxmin(), "n_bins"]
    assert f.n_bins == best
    assert "neg_log_lik" in f.summary()


# ------------------------------------------------------------------- shifts


def test_linear_truth_line_and_effects():
    """Y is linear in A: the effect of a shift is 1.5 times the shift."""
    r = sp.tmle_shift(
        _data(), "y", "a", ["w", "v"], shift=[-0.5, 0.5, 1.0], bounds=FREE, **FAST
    )
    eff = r.detail[r.detail["quantity"] == "effect"]
    assert (np.abs(eff["estimate"] - 1.5 * eff["shift"]) < 3.5 * eff["se"]).all()
    line = r.model_info["msm"]
    assert abs(line.loc["slope", "estimate"] - 1.5) < 3.5 * line.loc["slope", "se"]
    assert (eff["band_lower"] < eff["ci_lower"]).all()
    # by hand: least squares of the means on the shifts, and of their
    # influence functions row by row
    means = r.detail[r.detail["quantity"] == "mean"]["estimate"].to_numpy()
    X = np.c_[np.ones(3), [-0.5, 0.5, 1.0]]
    P = np.linalg.pinv(X)
    ic = r.model_info["influence_functions"].to_numpy() @ P.T
    np.testing.assert_allclose(line["estimate"], P @ means, rtol=1e-10)
    np.testing.assert_allclose(
        line["se"], ic.std(axis=0, ddof=1) / np.sqrt(len(ic)), rtol=1e-10
    )


def test_bounds_keep_units_inside():
    """Beyond the bound nobody moves: effect 1.5 delta P(A <= u - delta)."""
    d = _data(6000, 2)
    r = sp.tmle_shift(d, "y", "a", ["w", "v"], shift=0.5, bounds=(None, 1.0), **FAST)
    share = norm.cdf(0.5 / np.sqrt(1.5))
    assert r.model_info["share_moved"][0] == pytest.approx(share, abs=0.02)
    assert abs(r.estimate - 0.75 * share) < 3.5 * r.se


def test_multiplicative_shift_of_a_binary_outcome():
    rng = np.random.default_rng(3)
    n = 3000
    w = rng.normal(size=n)
    a = np.exp(0.3 * w + 0.4 * rng.normal(size=n))
    d = pd.DataFrame(dict(w=w, a=a))
    d["y"] = (rng.uniform(size=n) < expit(a + w - 1.5)).astype(int)
    r = sp.tmle_shift(
        d,
        "y",
        "a",
        ["w"],
        shift=0.8,
        shift_type="multiplicative",
        bounds=FREE,
        outcome_learner="linear",
        density_learner="linear",
        n_bins=12,
    )
    W = np.random.default_rng(4).normal(size=(2, 1_000_000))
    big = np.exp(0.3 * W[0] + 0.4 * W[1])
    truth = np.mean(expit(0.8 * big + W[0] - 1.5) - expit(big + W[0] - 1.5))
    assert abs(r.estimate - truth) < 3.5 * r.se


@pytest.mark.filterwarnings("ignore:tmle_shift. density ratios")
@pytest.mark.parametrize("estimator", ["tmle", "onestep"])
def test_double_robustness(estimator):
    d = _data(5000, 5)
    X = ["w", "v"]
    # an outcome model without the treatment: its plug-in effect is zero
    flat = {**FAST, "outcome_learner": DummyRegressor()}
    r = sp.tmle_shift(
        d, "y", "a", X, shift=0.5, bounds=FREE, trim=1.0, estimator=estimator, **flat
    )
    assert abs(r.estimate - 0.75) < 3.5 * r.se
    # a density that ignores the confounders
    wrong = {**FAST, "density_learner": DummyRegressor()}
    r = sp.tmle_shift(
        d, "y", "a", X, shift=0.5, bounds=FREE, estimator=estimator, **wrong
    )
    assert abs(r.estimate - 0.75) < 3.5 * r.se


def test_targeting_solves_the_score_equation():
    d = _data(900, 6)
    for how in (dict(), dict(fluctuation="standard"), dict(estimator="onestep")):
        r = sp.tmle_shift(d, "y", "a", ["w", "v"], shift=[0.5, 1.0], **FAST, **how)
        assert np.abs(r.model_info["influence_functions"].mean()).max() < 1e-8


def test_agrees_with_lmtp():
    """The same parameter from a classifier for the density ratio."""
    d = _data(3000, 7)
    a = sp.tmle_shift(d, "y", "a", ["w", "v"], shift=0.5, bounds=FREE, **FAST)
    b = sp.lmtp(d, "y", ["a"], shift=0.5, baseline=["w", "v"], folds=5)
    assert abs(a.estimate - b.model_info["effect"]) < a.se


def test_constant_weights_and_clusters():
    d = _data(500, 8)
    d["k"], d["c"] = 3.0, np.repeat(np.arange(100), 5)
    X = ["w", "v"]
    base = sp.tmle_shift(d, "y", "a", X, shift=0.5, **FAST)
    same = sp.tmle_shift(d, "y", "a", X, shift=0.5, weights="k", **FAST)
    assert same.estimate == pytest.approx(base.estimate, rel=1e-8)
    by = sp.tmle_shift(d, "y", "a", X, shift=0.5, cluster="c", **FAST)
    ic = by.model_info["influence_functions"].iloc[:, 0] - (d["y"] - d["y"].mean())
    sums = ic.groupby(d["c"]).sum()
    assert by.se == pytest.approx(np.sqrt(100) * sums.std() / 500, rel=1e-6)


def test_little_support_warns():
    d = _data(800, 9)
    with pytest.warns(AssumptionWarning, match="little support"):
        sp.tmle_shift(d, "y", "a", ["w", "v"], shift=3.0, bounds=FREE, trim=1.0, **FAST)


def _shares(result):
    return result.model_info["diagnostics"]["share_outside_support"]


def test_a_shift_out_of_the_data_warns():
    """Every treatment lands where nobody was observed. The density ratios are
    all zero, so the ratio warning stays silent and only this one speaks."""
    d = _data(600, 9)
    beyond = 2 * float(np.ptp(d["a"]))
    with pytest.warns(AssumptionWarning, match="100% at shift") as seen:
        r = sp.tmle_shift(d, "y", "a", ["w", "v"], shift=beyond, bounds=FREE, **FAST)
    assert _shares(r) == [1.0]
    assert r.model_info["ratio_max"][beyond] == pytest.approx(0, abs=1e-100)
    texts = [w for w in seen if "observed range" in str(w.message)]
    assert texts[0].message.diagnostics["share_outside_support"] == {beyond: 1.0}


@pytest.mark.filterwarnings("ignore:tmle_shift")
@pytest.mark.parametrize("weights", [None, "k"])
def test_the_share_outside_the_data_is_a_count(weights):
    d = _data(500, 11).sample(frac=1, random_state=0)
    d.index = [f"id{i}" for i in range(len(d))]
    d["k"] = np.where(d["w"] > 0, 3.0, 1.0)
    d.iloc[:7, d.columns.get_loc("y")] = np.nan  # not in the estimation sample
    grid = [-2.0, 0.5, 4.0]
    kw = dict(shift=grid, bounds=FREE, weights=weights, **FAST)
    r = sp.tmle_shift(d, "y", "a", ["w", "v"], **kw)
    used = d.dropna()
    k = used["k"] if weights else np.ones(len(used))
    low, high = used["a"].min(), used["a"].max()
    assert r.model_info["diagnostics"]["observed_range"] == (low, high)
    want = [
        np.average((used["a"] + s < low) | (used["a"] + s > high), weights=k)
        for s in grid
    ]
    np.testing.assert_allclose(_shares(r), want, rtol=1e-12)


def test_inside_the_data_nothing_is_said(recwarn):
    d = _data(800, 12)
    r = sp.tmle_shift(d, "y", "a", ["w", "v"], shift=[-1.0, 1.0], **FAST)
    assert _shares(r) == [0.0, 0.0]  # the default bounds keep units inside
    # multiplicative, towards zero: inside by construction
    m = sp.tmle_shift(
        d,
        "y",
        "a",
        ["w", "v"],
        shift=0.9,
        shift_type="multiplicative",
        bounds=FREE,
        **FAST,
    )
    assert _shares(m) == [0.0]
    assert not [w for w in recwarn if "observed range" in str(w.message)]


@pytest.mark.parametrize(
    "kwargs, words",
    [
        (dict(shift=0.0), "other than 0"),
        (dict(shift=[0.5, 0.5]), "distinct"),
        (dict(shift=-1.0, shift_type="multiplicative"), "above 0"),
        (dict(shift=100.0), "moves nobody"),
        (dict(estimator="aipw"), "estimator must be"),
        (dict(trim=0.2), "trim must be"),
        (dict(density_method="kernel"), "method must be"),
    ],
)
def test_refusals(kwargs, words):
    with pytest.raises(MethodIncompatibility, match=words):
        sp.tmle_shift(_data(100), "y", "a", ["w", "v"], **{**FAST, **kwargs})


def test_discrete_variables_are_refused():
    d = _data(200)
    d["a"] = (d["a"] > 0).astype(int)
    with pytest.raises(MethodIncompatibility, match="continuous treatment"):
        sp.tmle_shift(d, "y", "a", ["w"], shift=1.0, **FAST)
    with pytest.raises(MethodIncompatibility, match="distinct values"):
        sp.conditional_density(d, "a", ["w"], learner="linear")
    with pytest.raises(MethodIncompatibility, match="scale_learner belongs"):
        sp.conditional_density(d, "y", ["w"], scale_learner="linear")


def test_text_covariates():
    d = _data(600, 10)
    d["g"] = np.where(d["w"] > 0, "up", "down")
    d["up"] = (d["w"] > 0).astype(float)
    a = sp.tmle_shift(d, "y", "a", ["g", "v"], shift=0.5, **FAST)
    b = sp.tmle_shift(d, "y", "a", ["up", "v"], shift=0.5, **FAST)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-8)
    f = sp.conditional_density(d, "a", ["g"], learner="linear", n_bins=6)
    h = sp.conditional_density(d, "a", ["up"], learner="linear", n_bins=6)
    np.testing.assert_allclose(f.predict(d), h.predict(d), rtol=1e-8)
    with pytest.raises(MethodIncompatibility, match="not in the fitted"):
        f.predict(pd.DataFrame(dict(g=["sideways"])), at=0.0)
