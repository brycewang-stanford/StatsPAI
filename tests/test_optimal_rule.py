"""Optimal treatment rules: known values, budgets, arms, double robustness."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.dummy import DummyClassifier, DummyRegressor

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

LINEAR = dict(
    outcome_learner="linear", propensity_learner="linear", blip_learner="linear"
)
BEST = norm.pdf(0)  # E max(x, 0), x standard normal


def _data(n=8000, seed=0, gain=None):
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-0.5 * x - 0.5 * z))
    a = (rng.uniform(size=n) < p).astype(int)
    blip = x if gain is None else gain(x)
    y = 1 + z + a * blip + rng.normal(size=n)
    return pd.DataFrame(dict(x=x, z=z, a=a, y=y, p=p))


def _within(result, truth, k=3.5):
    assert abs(result.estimate - truth) < k * result.se


def test_value_and_contrasts_of_a_known_rule():
    d = _data()
    r = sp.optimal_rule(d, "y", "a", ["x", "z"], **LINEAR)
    _within(r, 1 + BEST)
    tab = r.detail.set_index("parameter")
    # E[Y(0)] = E[Y(1)] = 1: the whole gain comes from choosing
    for name, truth in [
        ("E[Y(0)]", 1.0),
        ("E[Y(1)]", 1.0),
        ("rule - 0", BEST),
        ("rule - 1", BEST),
    ]:
        assert abs(tab.loc[name, "estimate"] - truth) < 3.5 * tab.loc[name, "se"]
    arm = r.assignment["arm"].to_numpy()
    assert np.mean(arm == (d["x"] > 0)) > 0.97
    assert r.predict(pd.DataFrame(dict(x=[-1.0, 1.0], z=[0.0, 0.0]))).tolist() == [0, 1]


def test_influence_functions_are_centred_and_give_the_table():
    d = _data(900, 3)
    for estimator in ("tmle", "onestep"):
        r = sp.optimal_rule(d, "y", "a", ["x", "z"], estimator=estimator, **LINEAR)
        ic = r.model_info["influence_functions"]
        # the targeting step solves the score equation; onestep by construction
        assert np.abs(ic.mean()).max() < 1e-8
        np.testing.assert_allclose(ic.std() / np.sqrt(900), r.detail["se"], rtol=1e-12)


@pytest.mark.parametrize("kappa", [0.1, 0.3])
def test_budget_treats_the_largest_gains(kappa):
    """With x normal the value is phi(Phi^-1(1 - kappa)) above no treatment."""
    d = _data(8000, 1)
    r = sp.optimal_rule(d, "y", "a", ["x", "z"], budget=kappa, **LINEAR)
    _within(r, 1 + norm.pdf(norm.ppf(1 - kappa)))
    assert r.model_info["share_treated"] == pytest.approx(kappa, abs=0.01)
    assert r.model_info["threshold"] == pytest.approx(norm.ppf(1 - kappa), abs=0.1)


def test_a_slack_budget_changes_nothing():
    d = _data(1500, 2)
    a = sp.optimal_rule(d, "y", "a", ["x", "z"], **LINEAR)
    b = sp.optimal_rule(d, "y", "a", ["x", "z"], budget=0.9, **LINEAR)
    pd.testing.assert_frame_equal(a.detail, b.detail)


def test_a_budget_splits_ties():
    """One binary rule covariate: a share of the better group is treated."""
    rng = np.random.default_rng(4)
    n = 6000
    x = rng.integers(0, 2, n)
    a = rng.integers(0, 2, n)
    d = pd.DataFrame(dict(x=x, a=a, y=a * (2 * x - 1) + rng.normal(size=n)))
    r = sp.optimal_rule(d, "y", "a", ["x"], budget=0.2, propensity=0.5, **LINEAR)
    prob = r.predict(pd.DataFrame(dict(x=[0, 1])), type="prob")[1]
    assert prob[0] == 0.0
    assert prob[1] == pytest.approx(0.2 / x.mean(), rel=1e-10)
    _within(r, 0.2)


def test_three_arms():
    """Gains 0, x, z over arm 0: E max(0, x, z) = 3 / (2 sqrt(pi)) - ..."""
    rng = np.random.default_rng(5)
    n = 8000
    x, z = rng.normal(size=n), rng.normal(size=n)
    a = rng.choice(["a", "b", "c"], n)
    y = (a == "b") * x + (a == "c") * z + rng.normal(size=n)
    d = pd.DataFrame(dict(x=x, z=z, a=a, y=y))
    r = sp.optimal_rule(
        d, "y", "a", ["x", "z"], propensity=np.full((n, 3), 1 / 3), **LINEAR
    )
    # E max(0, M) with M the larger of two normals: integral of 1 - Phi(t)^2
    grid = np.linspace(0, 9, 90_001)
    truth = float(np.trapezoid(1 - norm.cdf(grid) ** 2, grid))
    _within(r, truth)
    arm = np.array(["a", "b", "c"])[np.argmax(np.c_[np.zeros(n), x, z], axis=1)]
    assert np.mean(r.assignment["arm"] == arm) > 0.95


def test_minimising_the_negative_outcome_is_the_same_rule():
    d = _data(1200, 6)
    d["m"] = -d["y"]
    a = sp.optimal_rule(d, "y", "a", ["x", "z"], budget=0.3, **LINEAR)
    b = sp.optimal_rule(d, "m", "a", ["x", "z"], budget=0.3, maximize=False, **LINEAR)
    assert b.estimate == pytest.approx(-a.estimate, rel=1e-8)
    assert b.se == pytest.approx(a.se, rel=1e-8)
    assert a.assignment["arm"].equals(b.assignment["arm"])
    np.testing.assert_allclose(b.assignment["gain_1"], -a.assignment["gain_1"])


@pytest.mark.parametrize(
    "wrong",
    [
        dict(outcome_learner=DummyRegressor()),
        dict(propensity_learner=DummyClassifier(strategy="prior")),
    ],
)
def test_double_robustness(wrong):
    """One wrong nuisance leaves rule and value consistent."""
    d = _data(12_000, 7)
    r = sp.optimal_rule(d, "y", "a", ["x", "z"], **{**LINEAR, **wrong})
    _within(r, 1 + BEST)
    assert np.mean(r.assignment["arm"] == (d["x"] > 0)) > 0.95


def test_the_default_super_learner_finds_a_nonlinear_rule():
    """Gain x^2 - 1: no linear rule does better than a constant one."""
    d = _data(1500, 8, gain=lambda x: x**2 - 1)
    r = sp.optimal_rule(d, "y", "a", ["x", "z"], n_folds=2, inner_folds=1)
    best = np.abs(d["x"]) > 1
    assert np.mean(r.assignment["arm"] == best) > 0.85
    # E (x^2 - 1)+ = 2 phi(1)
    assert 0.7 * 2 * norm.pdf(1) < r.estimate - 1 < 1.15 * 2 * norm.pdf(1)


def test_realistic_rules_keep_to_arms_that_are_used():
    rng = np.random.default_rng(9)
    n = 4000
    x = rng.normal(size=n)
    a = (rng.uniform(size=n) < 1 / (1 + np.exp(2 * x))).astype(int)
    d = pd.DataFrame(dict(x=x, a=a, y=a * x + rng.normal(size=n)))
    r = sp.optimal_rule(d, "y", "a", ["x"], min_propensity=0.1, **LINEAR)
    cut = np.log(9) / 2  # P(a = 1 | x) = .1
    new = pd.DataFrame(dict(x=[-1.0, 0.5 * cut, 1.4 * cut]))
    assert r.predict(new).tolist() == [0, 1, 0]


def test_rule_on_a_subset_of_the_confounders():
    d = _data(8000, 10)
    d["y"] += d["a"] * d["z"]  # the gain is x + z; the rule may only see x
    r = sp.optimal_rule(d, "y", "a", ["x", "z"], rule_covariates=["x"], **LINEAR)
    _within(r, 1 + BEST)
    full = sp.optimal_rule(d, "y", "a", ["x", "z"], **LINEAR)
    _within(full, 1 + np.sqrt(2) * BEST)


def test_dropped_rows_weights_and_clusters():
    d = _data(600, 11)
    d["w"], d["c"] = 2.0, np.repeat(np.arange(100), 6)
    base = sp.optimal_rule(d, "y", "a", ["x", "z"], **LINEAR)
    same = sp.optimal_rule(d, "y", "a", ["x", "z"], weights="w", **LINEAR)
    assert same.estimate == pytest.approx(base.estimate, rel=1e-8)
    assert same.se == pytest.approx(base.se, rel=1e-8)
    by = sp.optimal_rule(d, "y", "a", ["x", "z"], cluster="c", **LINEAR)
    ic = by.model_info["influence_functions"].iloc[:, 0]
    sums = ic.groupby(d["c"]).sum()
    assert by.se == pytest.approx(np.sqrt(100) * sums.std() / 600, rel=1e-6)


@pytest.mark.parametrize(
    "kwargs, words",
    [
        (dict(budget=1.2), "budget must be inside"),
        (dict(reference=5), "not a level"),
        (dict(estimator="aipw"), "estimator must be"),
        (dict(propensity=np.full((60, 2), 0.6)), "add up to one"),
        (dict(rule_covariates=[]), "at least one covariate"),
        (dict(blip_learner="ols"), "unknown learner"),
        (dict(min_propensity=0.1, propensity=0.5), "Drop one|propensity was given"),
    ],
)
def test_refusals(kwargs, words):
    with pytest.raises(MethodIncompatibility, match=words):
        sp.optimal_rule(_data(60), "y", "a", ["x", "z"], **{**LINEAR, **kwargs})


def test_poor_overlap_warns():
    rng = np.random.default_rng(12)
    x = rng.normal(size=1500)
    a = (rng.uniform(size=1500) < 1 / (1 + np.exp(-4 * x))).astype(int)
    d = pd.DataFrame(dict(x=x, a=a, y=a * x + rng.normal(size=1500)))
    with pytest.warns(AssumptionWarning, match="min_propensity|rests on"):
        sp.optimal_rule(d, "y", "a", ["x"], **LINEAR)


def test_text_covariates_in_the_fit_and_in_new_data():
    """A text column is its indicators, here and for new units."""
    rng = np.random.default_rng(13)
    n = 1500
    g = rng.choice(["a", "b", "c"], n)
    t = rng.integers(0, 2, n)
    gain = pd.Series(g).map({"a": -1.0, "b": 1.0, "c": 2.0}).to_numpy()
    d = pd.DataFrame(dict(g=g, t=t, y=t * gain + rng.normal(size=n)))
    d["b"], d["c"] = (d["g"] == "b") * 1.0, (d["g"] == "c") * 1.0
    r = sp.optimal_rule(d, "y", "t", ["g"], **LINEAR)
    by_hand = sp.optimal_rule(d, "y", "t", ["b", "c"], **LINEAR)
    assert r.estimate == pytest.approx(by_hand.estimate, rel=1e-8)
    assert r.predict(pd.DataFrame(dict(g=["c", "a", "b"]))).tolist() == [1, 0, 1]
    with pytest.raises(MethodIncompatibility, match="not in the fitted"):
        r.predict(pd.DataFrame(dict(g=["z"])))
