"""``sp.bayes_changepoint`` against R MCMCpack and against enumeration.

R samples the Markov change-point model of Chib (1998); the fixture
``bayes_changepoint.json`` holds its means, Monte Carlo standard errors,
state probabilities and Chib marginal likelihoods. The function integrates
the same model exactly, so the differences are R's simulation error.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import special

import statspai as sp

FIX = Path(__file__).parent / "_fixtures" / "bayes_changepoint.json"


@pytest.fixture(scope="module")
def ref():
    return json.loads(FIX.read_text(encoding="utf-8"))


@pytest.mark.parametrize("m", [1, 2])
def test_poisson_change_points_match_mcmcpack(ref, m):
    y, f = np.array(ref["y"], dtype=float), ref["fits"][m - 1]
    fit = sp.bayes_changepoint(y, n_changes=m, prior=(2, 1), change_prior=(4, 1))
    z = (fit.params.to_numpy() - f["mean"]) / np.array(f["se"])
    assert np.abs(z).max() < 4.0
    assert np.abs(fit.std_errors.to_numpy() / f["sd"] - 1).max() < 0.03
    # 20,000 kept draws: standard error below .0036 times the inefficiency
    assert np.abs(fit.regimes().to_numpy() - np.array(f["prob_state"])).max() < 0.02
    # ours conditions the prior on all m changes happening in the sample
    stay = [special.beta(3 + d, 2) / special.beta(4, 1) for d in range(1, len(y))]
    inside = 0.0
    for d in itertools.product(range(1, len(y)), repeat=m):
        if sum(d) < len(y):
            inside += np.prod([stay[k - 1] for k in d])
    lml = fit.log_marginal_likelihood + np.log(inside)
    assert abs(lml - f["logmarglike"]) < 0.15  # Chib's ordinate by simulation


def segment(y, w, prior):
    """Gamma-Poisson marginal likelihood and posterior mean of one regime."""
    a, b = prior
    s, t = y.sum(), w.sum()
    out = a * np.log(b) - special.gammaln(a) + special.gammaln(a + s)
    out += (
        (y * np.log(w)).sum() - (a + s) * np.log(b + t) - special.gammaln(y + 1).sum()
    )
    return out, (a + s) / (b + t)


@pytest.mark.parametrize("change_prior", ["uniform", (3, 1.5)])
@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_enumeration_of_all_configurations(m, change_prior):
    rng = np.random.default_rng(0)
    y = np.r_[rng.poisson(4, 6), rng.poisson(1, 7)].astype(float)
    n, w = y.size, rng.uniform(0.5, 2, y.size)
    fit = sp.bayes_changepoint(
        y, n_changes=m, prior=(2, 1.0), change_prior=change_prior, exposure=w
    )
    logp, logprior, means, starts = [], [], [], []
    for cut in itertools.combinations(range(1, n), m):
        edge = (0, *cut, n)
        parts = [segment(y[a:b], w[a:b], (2, 1.0)) for a, b in zip(edge, edge[1:])]
        lp = 0.0
        if change_prior != "uniform":
            for a, b in zip(edge, cut):  # the last regime absorbs
                lp += special.betaln(3 + b - a - 1, 2.5) - special.betaln(3, 1.5)
        logprior.append(lp)
        logp.append(lp + sum(p[0] for p in parts))
        means.append([p[1] for p in parts])
        starts.append(cut)
    total = special.logsumexp(logp)
    want = total - special.logsumexp(logprior)
    assert fit.log_marginal_likelihood == pytest.approx(want, abs=1e-9)
    p = np.exp(np.array(logp) - total)
    assert np.allclose(fit.params, p @ np.array(means), atol=1e-9)
    if m:
        pmf = np.zeros((n, m))
        for q, cut in zip(p, starts):
            pmf[list(cut), range(m)] += q
        assert np.abs(fit.probabilities().to_numpy() - pmf).max() < 1e-10
        draws = fit.rvs(20_000, seed=1)
        share = draws["change1"].value_counts(normalize=True)
        share = share.reindex(range(n), fill_value=0.0).to_numpy()
        assert np.abs(share - pmf[:, 0]).max() < 4.5 * 0.5 / np.sqrt(20_000)
        se = draws["rate1"].std() / np.sqrt(20_000)
        assert abs(draws["rate1"].mean() - fit.params.iloc[0]) < 4 * se


def test_number_of_changes_under_equal_prior_probabilities():
    rng = np.random.default_rng(1)
    y = np.r_[rng.poisson(5, 25), rng.poisson(1, 25)]
    fit = sp.bayes_changepoint(y, n_changes=range(4), prior=(2, 1))
    one = [
        sp.bayes_changepoint(y, n_changes=m, prior=(2, 1)).log_marginal_likelihood
        for m in range(4)
    ]
    assert np.allclose(fit.n_changes_posterior, special.softmax(one), atol=1e-12)
    assert fit.n_changes == int(np.argmax(one)) == 1
