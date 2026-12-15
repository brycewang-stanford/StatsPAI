"""``sp.hmm``: recursions by enumeration, invariances, known truth, refusals."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)
from statspai.timeseries._hmm_core import (
    Emission,
    backward,
    forward,
    stationary,
    viterbi,
)

P3 = np.array([[0.8, 0.15, 0.05], [0.3, 0.6, 0.1], [0.05, 0.25, 0.7]])


def _chain(n, P, rng):
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(len(P), p=P[s[t - 1]])
    return s


def test_recursions_against_the_sum_over_all_paths():
    y = np.array([0.3, -1.0, np.nan, 2.5, 2.0, -0.4])
    par = np.array([[-1.0, 0.0, 2.0], [0.7, 1.0, 0.5]])
    delta = np.array([0.5, 0.2, 0.3])
    logb = Emission("gaussian").log_density(y, par)
    dens = np.where(
        np.isnan(y)[:, None], 1.0, stats.norm.pdf(y[:, None], par[0], par[1])
    )
    joint = {}
    for path in itertools.product(range(3), repeat=6):
        w = delta[path[0]] * dens[0, path[0]]
        for t in range(1, 6):
            w *= P3[path[t - 1], path[t]] * dens[t, path[t]]
        joint[path] = w
    total = sum(joint.values())
    ll, alpha, scale, b = forward(logb, P3, delta)
    gamma, xi = backward(alpha, scale, b, P3)
    assert ll == pytest.approx(np.log(total), abs=1e-12)
    for t, j in itertools.product(range(6), range(3)):
        share = sum(w for p, w in joint.items() if p[t] == j) / total
        assert gamma[t, j] == pytest.approx(share, abs=1e-12)
    for i, j in itertools.product(range(3), repeat=2):
        count = sum(
            w * sum(p[t] == i and p[t + 1] == j for t in range(5))
            for p, w in joint.items()
        )
        assert xi[i, j] == pytest.approx(count / total, abs=1e-12)
    path, logp = viterbi(logb, np.log(P3), np.log(delta))
    best = max(joint, key=lambda p: joint[p])
    assert tuple(path) == best and logp == pytest.approx(np.log(joint[best]))


def test_stationary_distribution():
    d = stationary(P3)
    np.testing.assert_allclose(d @ P3, d, atol=1e-14)
    assert d.sum() == pytest.approx(1.0)


def test_normal_model_equals_mswitch():
    rng = np.random.default_rng(3)
    s = _chain(300, np.array([[0.95, 0.05], [0.1, 0.9]]), rng)
    y = np.where(s == 0, 1 + rng.normal(size=300), -1 + 2.5 * rng.normal(size=300))
    a = sp.hmm(y, 2, initial="stationary")
    b = sp.mswitch(y, states=2, switch_variance=True, starts=1)
    # the same likelihood in two programs and two parametrisations
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-6)
    stay = sorted(np.diag(b.transition.to_numpy()))
    np.testing.assert_allclose(sorted(np.diag(a.transition)), stay, atol=1e-4)


def test_units_and_missing_values():
    rng = np.random.default_rng(5)
    s = _chain(300, np.array([[0.9, 0.1], [0.2, 0.8]]), rng)
    y = np.array([0.0, 4.0])[s] + rng.normal(size=300)
    a, b = sp.hmm(y, 2), sp.hmm(1e4 * y - 7, 2)
    np.testing.assert_allclose(b.params[2:4], 1e4 * a.params[2:4], rtol=1e-5)
    np.testing.assert_allclose(b.std_errors[:4], 1e4 * a.std_errors[:4], rtol=1e-4)
    assert a.log_likelihood - b.log_likelihood == pytest.approx(300 * np.log(1e4))
    y[100:110] = np.nan
    c = sp.hmm(y, 2)
    assert c.smoothed.notna().all().all() and c.model_info["n_observed"] == 290
    # far from the data the state probabilities drift towards the long run
    gap = (c.smoothed.iloc[95:115, 0] - c.stationary.iloc[0]).abs()
    assert gap.iloc[9:11].max() < gap.iloc[[0, -1]].max()


def test_recovers_the_truth_with_calibrated_standard_errors():
    P = np.array([[0.9, 0.1], [0.2, 0.8]])
    truth = np.array([3.0, 10.0, 0.9, 0.2])
    z, hits = [], []
    for r in range(12):
        rng = np.random.default_rng(r)
        s = _chain(400, P, rng)
        y = rng.poisson(np.array([3.0, 10.0])[s])
        res = sp.hmm(y, 2, family="poisson", n_starts=3)
        keep = ["rate[1]", "rate[2]", "p[1->1]", "p[2->1]"]
        z.append((res.params[keep] - truth) / res.std_errors[keep])
        hits.append(np.mean(res.states.to_numpy() - 1 == s))
    z = np.array(z)
    # 12 replications: the mean of z has s.d. 0.27, its s.d. 0.19
    assert np.abs(z.mean(axis=0)).max() < 1.0
    assert z.std(axis=0).min() > 0.45 and z.std(axis=0).max() < 1.7
    assert np.mean(hits) > 0.95


def test_forecasts_and_reading():
    rng = np.random.default_rng(7)
    s = _chain(200, np.array([[0.9, 0.1], [0.1, 0.9]]), rng)
    y = pd.Series(
        rng.poisson(np.array([2.0, 12.0])[s]),
        index=pd.period_range("1980", periods=200, freq="M"),
    )
    res = sp.hmm("n", 2, data=pd.DataFrame({"n": y}), family="poisson")
    far = res.forecast(400)
    assert str(far.index[0]) == "1996-09"
    pi, lam = res.stationary.to_numpy(), res.params.iloc[:2].to_numpy()
    assert far["mean"].iloc[-1] == pytest.approx(pi @ lam)
    assert far["sd"].iloc[-1] ** 2 == pytest.approx(
        pi @ (lam + lam**2) - (pi @ lam) ** 2
    )
    np.testing.assert_allclose(
        res.durations, 1 / (1 - np.diag(res.transition.to_numpy()))
    )
    assert "Expected stays" in res.summary()
    assert res.aic == pytest.approx(-2 * res.log_likelihood + 2 * 5)
    # the score of the filter: the last filtered row is the last smoothed one
    np.testing.assert_allclose(res.filtered.iloc[-1], res.smoothed.iloc[-1])


def test_common_variance_is_the_restricted_model():
    rng = np.random.default_rng(8)
    s = _chain(250, np.array([[0.9, 0.1], [0.2, 0.8]]), rng)
    y = np.array([0.0, 3.0])[s] + rng.normal(size=250)
    a, b = sp.hmm(y, 2), sp.hmm(y, 2, variance="common")
    assert b.params["sigma[1]"] == b.params["sigma[2]"]
    assert b.n_params == a.n_params - 1
    assert 0 <= a.log_likelihood - b.log_likelihood < 6
    # a state that can shrink onto repeated values has no maximum otherwise
    with pytest.raises(ConvergenceFailure):
        sp.hmm(np.r_[np.full(60, 1.0), np.full(60, 2.0), 3.0, 4.0, 5.0], 3)


def test_refusals():
    y = np.random.default_rng(0).poisson(3, size=60).astype(float)
    with pytest.raises(DataInsufficient):
        sp.hmm(y[:8], 2)
    with pytest.raises(DataInsufficient):
        sp.hmm(np.repeat([1.0, 2.0], 50), 2)
    for kw in (
        {"family": "binomial"},
        {"variance": "full"},
        {"initial": "uniform"},
        {"n_states": 1},
        {"n_starts": 0},
    ):
        with pytest.raises(MethodIncompatibility):
            sp.hmm(y, **kw)
    with pytest.raises(MethodIncompatibility):
        sp.hmm(y + 0.5, family="poisson")
