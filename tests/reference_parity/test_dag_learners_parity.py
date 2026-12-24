"""sp.golem against gcastle and sp.notears_mlp against the authors' package.

Reference numbers: _fixtures/_generate_dag_learners.py (gcastle 1.0.4,
notears 3.0, torch).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy.linalg import expm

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
    # gcastle stops after 20,000 Adam steps of 1e-3, within 1e-3 of the
    # optimum. Its objective minimised to machine precision from there (by
    # the generator, gradient from gcastle's own model) is our answer.
    minimum = np.array(case["weights_at_minimum"])
    np.testing.assert_allclose(ours, minimum, rtol=0, atol=5e-7)
    assert np.abs(ref - minimum).max() < 1e-3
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


def _exact_solution(p, theta):
    """The NOTEARS-MLP programme solved exactly on the graph of ``theta``.

    At an acyclic graph the constraint has a zero gradient, so a solution is
    a stationary point of the penalised loss over the weights whose parent
    is not a descendant of its child. L-BFGS-B from ``theta``, then Newton
    steps on the weights that are not at their bound of zero.
    """
    d, m = p.d, p.m
    reach = expm((np.sqrt(p.squared_weights(theta)) > 0.01).astype(float))
    allowed = [[i != j and reach[j, i] < 1e-12 for i in range(d)] for j in range(d)]
    first = np.repeat(np.array(allowed), m, axis=0).ravel()
    bias = np.ones(d * m, bool)
    # the bias of the first layer is split in two; hold one half
    free = np.r_[first, bias, first, ~bias, np.ones(d * m + d, bool)]
    none = np.zeros(d * m * d, bool)
    signed = np.r_[none, bias, none, bias, np.ones(d * m + d, bool)]
    base = np.where(free | signed, theta, 0.0)
    positive = ~signed[free]

    def loss(y):
        full = base.copy()
        full[free] = y
        value, grad = p.objective(full, 0.0, 0.0)
        return value, grad[free]

    y = optimize.minimize(
        loss,
        base[free],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None) if q else (None, None) for q in positive],
        options=dict(ftol=0.0, gtol=1e-12, maxcor=50, maxiter=50000, maxfun=500000),
    ).x
    for _ in range(30):
        at_zero = (y <= 1e-9) & positive & (loss(y)[1] > 0)
        y = np.where(at_zero, 0.0, y)
        move = np.flatnonzero(~at_zero)
        steps = 1e-5 * np.eye(len(y))[move]
        H = np.array([loss(y + e)[1][move] - loss(y - e)[1][move] for e in steps])
        H = (H + H.T) / 4e-5
        step = np.linalg.lstsq(H, loss(y)[1][move], rcond=1e-9)[0]
        y[move] -= step
        if np.abs(step).max() < 1e-11:
            break
    assert np.abs(loss(y)[1][move]).max() < 1e-12
    assert np.linalg.eigvalsh(H)[0] > -1e-12  # a minimum
    base[free] = y
    return np.sqrt(p.squared_weights(base))


@pytest.mark.parametrize("case", REF["notears_mlp"])
def test_notears_mlp_from_the_same_start(case):
    """Both stop short of the solution, and the solution is the same.

    L-BFGS-B stops each inner problem on a relative change of 2e-9 in an
    objective that is flat near its optimum. The reference ends up to 3e-2
    from the exact solution on its graph and so do we; solved exactly from
    either end point, the weights agree to 1e-12.
    """
    p = _MLPProblem(
        np.array(case["data"]), case["hidden"], case["lambda1"], case["lambda2"]
    )
    theta, h = p.solve(np.array(case["start"]), 100, 1e-8, 1e16)
    W, ref = np.sqrt(p.squared_weights(theta)), np.array(case["weights"])
    assert h <= 1e-8
    np.testing.assert_array_equal(W > 0.3, ref > 0.3)
    end = np.array(case["end"])
    np.testing.assert_allclose(np.sqrt(p.squared_weights(end)), ref, atol=1e-12)
    exact = _exact_solution(p, end)
    np.testing.assert_allclose(_exact_solution(p, theta), exact, rtol=0, atol=1e-10)
    stopped_short = np.abs(ref - exact).max()
    # Rounding decides where each search stops: 3e-5 to 8e-4 from the solution
    # in the first case, where the reference happened to stop at 2e-4.
    assert np.abs(W - exact).max() <= max(3 * stopped_short, 3e-3)
    assert np.abs(W - ref).max() <= max(4 * stopped_short, 4e-3)
