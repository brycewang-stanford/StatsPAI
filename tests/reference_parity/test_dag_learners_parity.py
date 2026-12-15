"""sp.golem against gcastle and sp.notears_mlp against the authors' package.

Reference numbers: _fixtures/_generate_dag_learners.py (gcastle 1.0.4,
notears 3.0, torch).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_discovery.golem import _score
from statspai.causal_discovery.notears_mlp import _MLPProblem

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "dag_learners.json").read_text(
        encoding="utf-8"
    )
)


def frame(case):
    X = np.array(case["data"])
    return pd.DataFrame(X, columns=list("abcdef")[: X.shape[1]])


@pytest.mark.parametrize("case", REF["golem"])
def test_golem_objective_and_gradient(case):
    X = frame(case).to_numpy()
    X = X - X.mean(axis=0)
    B, l1 = np.array(case["point"]), case["lambda1"]
    value, grad = _score(B, X.T @ X, case["noise"] == "equal", 5.0)
    assert value + l1 * np.abs(B).sum() == pytest.approx(
        case["score_at_point"], rel=1e-12
    )
    off = 1.0 - np.eye(len(B))  # gcastle zeroes the diagonal
    np.testing.assert_allclose(
        (grad + l1 * np.sign(B)) * off, case["gradient_at_point"], atol=1e-12
    )


@pytest.mark.parametrize("case", REF["golem"])
def test_golem_solution(case):
    res = sp.golem(frame(case), noise=case["noise"])
    ours, ref = res["weights"].to_numpy(), np.array(case["weights"])
    # gcastle stops after 20,000 Adam steps, which leaves it hovering within
    # its step size (1e-3) of the optimum; hence 5e-3 here, and an objective
    # that must not be above its own.
    np.testing.assert_allclose(ours, ref, atol=5e-3)
    X = frame(case).to_numpy()
    X = X - X.mean(axis=0)
    at_ref = _score(ref, X.T @ X, case["noise"] == "equal", 5.0)[0]
    assert res["score"] <= at_ref + case["lambda1"] * np.abs(ref).sum()
    assert res["dag"].to_numpy().tolist() == case["graph"]


@pytest.mark.parametrize("case", REF["notears_mlp"])
def test_notears_mlp_objective_and_gradient(case):
    p = _MLPProblem(
        np.array(case["data"]), case["hidden"], case["lambda1"], case["lambda2"]
    )
    value, grad = p.objective(np.array(case["start"]), 3.0, 0.7)
    assert value == pytest.approx(case["objective_at_start"], rel=1e-12)
    np.testing.assert_allclose(grad, case["gradient_at_start"], atol=1e-12)


@pytest.mark.parametrize("case", REF["notears_mlp"])
def test_notears_mlp_from_the_same_start(case):
    p = _MLPProblem(
        np.array(case["data"]), case["hidden"], case["lambda1"], case["lambda2"]
    )
    theta, h = p.solve(np.array(case["start"]), 100, 1e-8, 1e16)
    W, ref = np.sqrt(p.squared_weights(theta)), np.array(case["weights"])
    assert h <= 1e-8
    # L-BFGS-B stops on a relative change of 2e-9 in the objective, which is
    # flat near the optimum: the weights agree to about 1e-2.
    np.testing.assert_allclose(W, ref, atol=2e-2)
    np.testing.assert_array_equal(W > 0.3, ref > 0.3)
