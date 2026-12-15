"""Survival curves by TMLE: Kaplan-Meier as a special case, known truth."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.dummy import DummyClassifier

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

LINEAR = dict(
    outcome_learner="linear", propensity_learner="linear", censoring_learner="linear"
)
K = 5


def _hazard(t, a, x):
    return expit(-1.8 - 0.6 * a + 0.6 * x + 0.1 * t)


def _data(n=2500, seed=0):
    """Treatment and censoring both depend on x, as does the event."""
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    a = (r.uniform(size=n) < expit(0.5 * x)).astype(int)
    event, cens = np.full(n, 99), np.full(n, 99)
    for t in range(K, 0, -1):
        event[r.uniform(size=n) < _hazard(t, a, x)] = t
        cens[r.uniform(size=n) < expit(-2.2 + 0.4 * x)] = t
    last = np.minimum(cens, K)
    d = pd.DataFrame(dict(x=x, a=a, t=np.minimum(event, last)))
    d["e"] = (event <= last).astype(int)
    return d


def _truth():
    x = np.random.default_rng(99).normal(size=400_000)
    out = []
    for a in (0, 1):
        s = np.cumprod([1 - _hazard(t, a, x) for t in range(1, K + 1)], axis=0)
        out.append(s.mean(axis=1))
    return np.array(out)


def _rows(r, quantity):
    return r.detail[r.detail["quantity"] == quantity]


@pytest.mark.parametrize("estimator", ["tmle", "onestep"])
def test_without_covariates_it_is_kaplan_meier(estimator):
    d = _data(700)
    r = sp.survival_tmle(d, "t", "e", "a", [], n_folds=1, estimator=estimator)
    got = _rows(r, "survival")
    for a in (0, 1):
        one = d[d["a"] == a]
        s, var = 1.0, 0.0
        for t in range(1, K + 1):
            at_risk = (one["t"] >= t).sum()
            dead = ((one["t"] == t) & (one["e"] == 1)).sum()
            s *= 1 - dead / at_risk
            var += dead / (at_risk * (at_risk - dead))
            row = got[(got["arm"] == a) & (got["time"] == t)].iloc[0]
            assert row["estimate"] == pytest.approx(s, abs=1e-9)
            # Greenwood; the influence function divides by n - 1
            assert row["se"] == pytest.approx(s * np.sqrt(var), rel=2e-3)


def test_truth_under_confounding_and_dependent_censoring():
    d = _data(5000, 1)
    r = sp.survival_tmle(d, "t", "e", "a", ["x"], **LINEAR)
    S = _truth()
    got = _rows(r, "survival")
    z = (got["estimate"].to_numpy() - S.ravel()) / got["se"].to_numpy()
    assert np.abs(z).max() < 3.5
    diff = _rows(r, "survival_diff")
    assert abs(r.estimate - (S[1] - S[0])[-1]) < 3.5 * r.se
    assert r.estimate == diff["estimate"].iloc[-1]
    # area under the steps: one in the first period, S(t - 1) after it
    area = 1 + S[:, :-1].sum(axis=1)
    rmst = _rows(r, "rmst")
    assert (np.abs(rmst["estimate"] - area) < 3.5 * rmst["se"]).all()
    # Kaplan-Meier by arm is off by far more than its standard error
    raw = sp.survival_tmle(d, "t", "e", "a", [], n_folds=1)
    assert abs(raw.estimate - (S[1] - S[0])[-1]) > 3.5 * raw.se


@pytest.mark.parametrize(
    "wrong",
    [
        dict(outcome_learner=DummyClassifier(strategy="prior")),
        dict(
            propensity_learner=DummyClassifier(strategy="prior"),
            censoring_learner=DummyClassifier(strategy="prior"),
        ),
    ],
)
def test_double_robustness(wrong):
    """Right hazards, or right treatment and censoring models, are enough."""
    d = _data(8000, 2)
    r = sp.survival_tmle(d, "t", "e", "a", ["x"], **{**LINEAR, **wrong}, n_folds=2)
    S = _truth()
    got = _rows(r, "survival")
    z = (got["estimate"].to_numpy() - S.ravel()) / got["se"].to_numpy()
    assert np.abs(z).max() < 3.5


def test_influence_functions_match_the_table():
    d = _data(800, 3)
    r = sp.survival_tmle(d, "t", "e", "a", ["x"], **LINEAR)
    ic = r.model_info["influence_functions"]
    assert ic.shape == (800, len(r.detail))
    np.testing.assert_allclose(ic.std() / np.sqrt(800), r.detail["se"], rtol=1e-10)
    assert (np.abs(ic.mean()) < 1e-4 * r.detail["se"].to_numpy()).all()


def test_competing_events_add_up():
    r = np.random.default_rng(4)
    d = _data(3000, 4)
    d.loc[(d["e"] == 1) & (r.uniform(size=3000) < 0.4), "e"] = 2
    fit = sp.survival_tmle(d, "t", "e", "a", ["x"], cause=2, **LINEAR)
    inc = _rows(fit, "cuminc").pivot_table("estimate", ["arm", "time"], "cause")
    surv = _rows(fit, "survival").set_index(["arm", "time"])["estimate"]
    np.testing.assert_allclose(inc.sum(axis=1) + surv, 1.0, atol=1e-12)
    # the types are a coin flip at the event, so 40 percent are of type 2
    F = 1 - _truth()
    est = _rows(fit, "cuminc").set_index("cause").loc[2]
    z = (est["estimate"].to_numpy() - 0.4 * F.ravel()) / est["se"].to_numpy()
    assert np.abs(z).max() < 3.5
    assert fit.estimand == "F2(5 | 1) - F2(5 | 0)"


def test_continuous_time_in_periods():
    """Exponential times with an effect on the rate and no confounding."""
    r = np.random.default_rng(5)
    n = 4000
    a, x = r.integers(0, 2, n), r.normal(size=n)
    event = r.exponential(1 / np.exp(-0.5 * a))
    cens = r.uniform(0, 6, n)
    d = pd.DataFrame(dict(a=a, x=x, t=np.minimum(event, cens)))
    d["e"] = (event <= cens).astype(int)
    grid = np.linspace(0.1, 2, 20)
    fit = sp.survival_tmle(
        d, "t", "e", "a", ["x"], time_grid=grid, times=[1.0, 2.0], n_folds=2, **LINEAR
    )
    got = _rows(fit, "survival")
    assert got["time"].tolist() == pytest.approx([1, 2, 1, 2])
    rate = np.exp(-0.5 * got["arm"])
    z = (got["estimate"] - np.exp(-rate * got["time"])) / got["se"]
    assert np.abs(z).max() < 3.5


def test_three_arms_weights_and_clusters():
    d = _data(1500, 6)
    d["a"] = np.random.default_rng(7).choice(["lo", "mid", "no"], 1500)
    d["w"], d["c"] = 2.0, np.repeat(np.arange(300), 5)
    fit = sp.survival_tmle(
        d, "t", "e", "a", ["x"], reference="no", times=[3, 5], **LINEAR
    )
    diff = _rows(fit, "survival_diff")
    assert diff["arm"].tolist() == ["lo", "lo", "mid", "mid"]
    same = sp.survival_tmle(
        d, "t", "e", "a", ["x"], reference="no", times=[3, 5], weights="w", **LINEAR
    )
    np.testing.assert_allclose(same.detail["estimate"], fit.detail["estimate"])
    by = sp.survival_tmle(d, "t", "e", "a", ["x"], cluster="c", **LINEAR)
    sums = by.model_info["influence_functions"].iloc[:, 0].groupby(d["c"]).sum()
    assert by.detail["se"].iloc[0] == pytest.approx(
        np.sqrt(300) * sums.std() / 1500, rel=1e-6
    )


@pytest.mark.parametrize(
    "change, kwargs, words",
    [
        (dict(e=0.5), {}, "0 for censored"),
        (dict(t=0), {}, "must be positive"),
        ({}, dict(reference=7), "not a level"),
        ({}, dict(cause=3), "not an event type"),
        ({}, dict(times=[9]), "between 1 and 5"),
        ({}, dict(time_grid=[2, 1]), "increasing"),
        ({}, dict(estimator="km"), "estimator must be"),
        (dict(a=1), {}, "takes 1 values"),
    ],
)
def test_refusals(change, kwargs, words):
    with pytest.raises(MethodIncompatibility, match=words):
        sp.survival_tmle(
            _data(100).assign(**change), "t", "e", "a", ["x"], **LINEAR, **kwargs
        )


def test_an_arm_without_events_is_refused():
    d = _data(200, 8)
    d.loc[d["a"] == 1, "e"] = 0
    with pytest.raises(DataInsufficient, match="fewer than 5 events"):
        sp.survival_tmle(d, "t", "e", "a", ["x"], **LINEAR)


def test_text_covariates():
    d = _data(800, 9)
    d["g"] = np.where(d["x"] > 0, "up", "down")
    d["up"] = (d["x"] > 0).astype(float)
    a = sp.survival_tmle(d, "t", "e", "a", ["g"], **LINEAR)
    b = sp.survival_tmle(d, "t", "e", "a", ["up"], **LINEAR)
    np.testing.assert_allclose(a.detail["estimate"], b.detail["estimate"], rtol=1e-7)
