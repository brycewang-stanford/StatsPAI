"""The score of ``sp.causal_bert`` against R ``AIPW`` on given nuisances.

``sp.causal_bert`` is a neural estimator: per fold it trains a document
encoder under a propensity head and two outcome heads, then puts the
held-out predictions into the augmented inverse-probability score. The
training is random and has no R or Stata counterpart (the published
implementations are in Python); the last step is deterministic. Here the
learner is replaced by one that returns the nuisance values stored in
``_fixtures/causal_bert_score.csv``, so the call exercises everything after
the network: fold bookkeeping, propensity trimming, the score, the
influence-function standard error and the interval. The R package ``AIPW``
computes that score from the same values (``AIPW_nuis``,
``_fixtures/_generate_causal_bert_score_R.R``).

This file says nothing about how well the network learns; the known-truth
runs for that are in ``tests/test_neural_graph_text.py`` (PyTorch needed).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_text import causal_bert as cb

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "causal_bert_score_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "causal_bert_score.csv", float_precision="round_trip")


@pytest.fixture
def given_nuisances(monkeypatch):
    """Replace the network by the stored nuisance values (no PyTorch)."""

    def fit_predict(inputs, cov, y, d, train, held, encoder, options, seed):
        assert len(np.intersect1d(train, held)) == 0
        one_check = [{"outcome": 1.0, "propensity": 1.0}]
        return (
            DATA["mu0"].to_numpy()[held],
            DATA["mu1"].to_numpy()[held],
            DATA["ps"].to_numpy()[held],
            ([0.0], one_check),
        )

    monkeypatch.setattr(cb, "_fit_predict", fit_predict)
    monkeypatch.setattr(cb, "_torch", lambda: None)


@pytest.mark.parametrize("key", ["t01", "t05"])
def test_ate_score_equals_r_aipw(given_nuisances, key):
    ref = REF["ate"][key]
    res = sp.causal_bert(
        DATA, "y", "t", embeddings=["e1", "e2"], trim=ref["trim"], n_folds=3
    )
    assert res.n_obs == REF["n"]
    # sums of 300 terms in a different order: rounding only
    np.testing.assert_allclose(res.estimate, float(ref["estimate"]), rtol=1e-12)
    np.testing.assert_allclose(res.se, float(ref["se"]), rtol=1e-12)
    assert res.model_info["n_trimmed"] == ref["n_trimmed"]
    z = 1.959963984540054
    np.testing.assert_allclose(
        res.ci, [res.estimate - z * res.se, res.estimate + z * res.se], rtol=1e-12
    )


def test_att_score_is_the_doubly_robust_att_moment(given_nuisances):
    # No R function takes given nuisances for the effect on the treated
    # with this moment (AIPW's ATT row is a different estimator), so this
    # is the identity: psi = (d - (1 - d) e / (1 - e)) (y - mu0) / P(d = 1),
    # influence psi - d / P(d = 1) * estimate, e trimmed to [0.01, 0.99].
    res = sp.causal_bert(
        DATA, "y", "t", embeddings=["e1", "e2"], estimand="ATT", n_folds=3
    )
    d = DATA["t"].to_numpy(dtype=float)
    y = DATA["y"].to_numpy()
    e = np.clip(DATA["ps"].to_numpy(), 0.01, 0.99)
    share = d.mean()
    odds = e / (1 - e)
    treated_mean = np.sum(d * (y - DATA["mu0"])) / d.sum()
    reweighted = np.sum((1 - d) * odds * (y - DATA["mu0"])) / d.sum()
    np.testing.assert_allclose(res.estimate, treated_mean - reweighted, rtol=1e-12)
    psi = (d - (1 - d) * odds) * (y - DATA["mu0"]) / share
    infl = psi - d / share * res.estimate
    np.testing.assert_allclose(
        res.se,
        np.sqrt(np.sum((infl - infl.mean()) ** 2) / (len(d) - 1) / len(d)),
        rtol=1e-12,
    )
