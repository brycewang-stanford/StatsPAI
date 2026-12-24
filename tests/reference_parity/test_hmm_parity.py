"""``sp.hmm`` against depmixS4 1.5.4 (estimated first state) and HiddenMarkov
1.8.14 (stationary start, Viterbi path), R 4.5.

Fixture: ``_fixtures/_generate_hmm.R`` (R's ``discoveries``, a simulated count
series with a zero transition, weekly returns of R's DAX).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.timeseries._hmm_core import Emission, forward

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "hmm_r.json").read_text("utf-8")
)
CASES = {
    "discoveries": (2, "poisson"),
    "sim": (3, "poisson"),
    "dax": (2, "gaussian"),
}


@pytest.mark.parametrize("key", sorted(CASES))
def test_estimates_and_smoothed_probabilities_equal_depmix(key):
    k, family = CASES[key]
    ref = REF["free"][key]
    res = sp.hmm(np.array(REF["data"][key], float), k, family=family)
    # depmixS4's likelihood, polished from its EM estimates by Newton steps on
    # numDeriv's derivatives (EM alone stops 1e-4 standard errors short)
    assert res.log_likelihood == pytest.approx(ref["loglik"], rel=1e-12)
    assert ref["loglik_em"] <= ref["loglik"] + 1e-12
    assert res.n_params == ref["df"] and res.converged
    resp = np.array(ref["response"], float)
    mean = np.exp(resp[0]) if family == "poisson" else resp[0]
    np.testing.assert_allclose(res.params.iloc[:k], mean, rtol=1e-7)
    if family == "gaussian":
        np.testing.assert_allclose(res.params.iloc[k : 2 * k], resp[1], rtol=1e-7)
    np.testing.assert_allclose(res.transition, ref["P"], atol=1e-8)
    np.testing.assert_allclose(res.smoothed, ref["smoothed"], atol=1e-8)


@pytest.mark.parametrize("key", sorted(CASES))
def test_standard_errors_equal_depmix(key):
    k, family = CASES[key]
    # the extrapolated Hessian of depmix's likelihood. depmix's own
    # standardError() takes one difference step and is off by up to 0.7%:
    # it is kept in the fixture as se_depmix and compared at the end
    rtol = 5e-7
    ref = REF["free"][key]
    res = sp.hmm(np.array(REF["data"][key], float), k, family=family)
    se = np.array([np.nan if v == "NA" else v for v in ref["se"]], float)
    order = np.array(ref["order"]) - 1  # depmix's labels, by increasing mean
    p_se = se[k : k + k * k].reshape(k, k)[np.ix_(order, order)]
    resp = se[k + k * k :].reshape(k, -1)[order]
    mine = res.std_errors.to_numpy()
    if family == "poisson":  # depmix reports the log rate
        head = mine[:k] / res.params.iloc[:k].to_numpy()
        np.testing.assert_allclose(head, resp[:, 0], rtol=rtol)
        tail = mine[k:]
    else:
        np.testing.assert_allclose(mine[: 2 * k], resp.T.ravel(), rtol=rtol)
        tail = mine[2 * k :]
    ours = tail.reshape(k, k)
    both = np.isfinite(ours) & (p_se > 0)  # not a probability held at zero
    assert both.sum() >= 4
    np.testing.assert_allclose(ours[both], p_se[both], rtol=rtol)
    own = np.array([np.nan if v == "NA" else v for v in ref["se_depmix"]], float)
    given = np.isfinite(own) & (se > 0)
    np.testing.assert_allclose(own[given], se[given], rtol=1e-2)


def test_standard_errors_equal_the_extrapolated_hessian():
    y = np.array(REF["data"]["dax"], float)
    res = sp.hmm(y, 2)
    start = np.array([1.0, 0.0])
    assert res.initial.iloc[0] == pytest.approx(1.0, abs=1e-6)
    x0 = np.r_[res.params.iloc[:4], res.transition.iloc[:, 0]]
    unit = np.array([0.2, 0.2, 0.2, 0.2, 0.02, 0.02])

    def loglik(x):
        P = np.array([[x[4], 1 - x[4]], [x[5], 1 - x[5]]])
        dens = Emission("gaussian").log_density(y, x[:4].reshape(2, 2))
        return forward(dens, P, start)[0]

    def hessian(h):
        E, out = np.diag(h * unit), np.empty((6, 6))
        for i in range(6):
            for j in range(6):
                out[i, j] = sum(
                    a * b * loglik(x0 + a * E[i] + b * E[j])
                    for a in (1, -1)
                    for b in (1, -1)
                ) / (4 * E[i, i] * E[j, j])
        return out

    H = (4 * hessian(0.01) - hessian(0.02)) / 3
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    mine = res.std_errors.iloc[[0, 1, 2, 3, 4, 6]]
    np.testing.assert_allclose(mine, se, rtol=1e-6)


@pytest.mark.parametrize("key", sorted(CASES))
def test_stationary_start_and_viterbi_path_equal_hiddenmarkov(key):
    k, family = CASES[key]
    ref = REF["stationary"][key]
    y = np.array(REF["data"][key], float)
    res = sp.hmm(y, k, family=family, initial="stationary")
    # the R side is optim() on HiddenMarkov's likelihood, then Newton steps
    assert res.log_likelihood == pytest.approx(ref["loglik"], rel=1e-12)
    np.testing.assert_allclose(res.transition, ref["P"], atol=1e-8)
    np.testing.assert_array_equal(res.states, ref["viterbi"])
