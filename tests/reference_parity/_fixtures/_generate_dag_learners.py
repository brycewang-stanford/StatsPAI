"""Reference solutions for sp.golem (gcastle) and sp.notears_mlp (the
authors' package ``notears``), both run as black boxes, for
tests/reference_parity/test_dag_learners_parity.py.

Needs torch, gcastle and notears. Writes dag_learners.json beside this file.
"""

import json
import logging
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy import optimize
from castle.algorithms import GOLEM
from castle.algorithms.gradient.notears.torch.golem_utils.golem_model import GolemModel
from notears.nonlinear import NotearsMLP, notears_nonlinear, squared_loss

logging.disable(logging.CRITICAL)
torch.set_num_threads(1)


def linear(seed, n, d, unequal):
    r = np.random.default_rng(seed)
    o = r.permutation(d)
    B = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            if r.random() < 0.45:
                B[o[a], o[b]] = r.choice([-1, 1]) * r.uniform(0.6, 1.6)
    sd = r.uniform(0.6, 1.6, d) if unequal else np.ones(d)
    X = r.normal(size=(n, d)) * sd @ np.linalg.inv(np.eye(d) - B)
    return np.round(X, 4), B


def golem_minimum(X, l1, equal, W):
    """gcastle's own objective minimised to machine precision from its answer."""
    d = X.shape[1]
    off = ~np.eye(d, dtype=bool).ravel()

    def objective(b):
        B = (b[: d * d] - b[d * d :]).reshape(d, d)
        m = GolemModel(len(X), d, 0.0, 5.0, equal, B_init=B)
        m(torch.tensor(X))
        m.score.backward()
        g = m._B.grad.numpy().ravel()
        return m.score.item() + l1 * b.sum(), np.r_[g + l1, -g + l1]

    fit = optimize.minimize(
        objective,
        np.r_[np.maximum(W.ravel(), 0), np.maximum(-W.ravel(), 0)],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None) if o else (0, 0) for o in off] * 2,
        options=dict(ftol=0.0, gtol=1e-12, maxcor=30, maxiter=20000, maxfun=200000),
    )
    return (fit.x[: d * d] - fit.x[d * d :]).reshape(d, d)


golem = []
for s in range(4):
    unequal = s >= 2
    raw, B = linear(s, 250, 4 + s % 2, unequal)
    X = raw - raw.mean(axis=0)
    d = X.shape[1]
    torch.set_default_dtype(torch.float32)
    start = None
    if unequal:
        g = GOLEM(num_iter=2e4)
        g.learn(X)
        start = np.array(g.weight_causal_matrix)
    l1 = 0.002 if unequal else 0.02
    g = GOLEM(num_iter=2e4, equal_variances=not unequal, lambda_1=l1, B_init=start)
    g.learn(X)
    at = np.round(np.random.default_rng(s).normal(size=(d, d)) * 0.3, 4)
    np.fill_diagonal(at, 0.0)
    torch.set_default_dtype(torch.float64)
    m = GolemModel(len(X), d, l1, 5.0, not unequal, B_init=at)
    m(torch.tensor(X))
    m.score.backward()
    golem.append(
        {
            "data": raw.tolist(),
            "truth": B.tolist(),
            "noise": "unequal" if unequal else "equal",
            "lambda1": l1,
            "point": at.tolist(),
            "score_at_point": m.score.item(),
            "gradient_at_point": m._B.grad.numpy().tolist(),
            "weights": np.array(g.weight_causal_matrix, float).tolist(),
            "weights_at_minimum": golem_minimum(
                X, l1, not unequal, np.array(g.weight_causal_matrix, float)
            ).tolist(),
            "graph": np.array(g.causal_matrix).astype(int).tolist(),
        }
    )

torch.set_default_dtype(torch.double)
mlp = []
for s in range(3):
    r = np.random.default_rng(100 + s)
    n, d, m = 120, 3, 4
    a = r.uniform(-2, 2, n)
    b = np.sin(1.5 * a) * 1.5 + 0.3 * r.normal(size=n)
    c = [b**2, np.tanh(2 * b) + a, np.abs(b) + 0.5 * a][s] + 0.3 * r.normal(size=n)
    X = np.round(np.c_[c, a, b], 4)
    model = NotearsMLP([d, m, 1])
    first = [np.round(r.uniform(-1, 1, (d * m, d)) / np.sqrt(d), 4) for _ in "pn"]
    fbias = [np.round(r.uniform(-1, 1, d * m) / np.sqrt(d), 4) for _ in "pn"]
    second = np.round(r.uniform(-1, 1, (d, m)) / np.sqrt(m), 4)
    sbias = np.round(r.uniform(-1, 1, d) / np.sqrt(m), 4)
    with torch.no_grad():
        model.fc1_pos.weight.copy_(torch.tensor(first[0]))
        model.fc1_pos.bias.copy_(torch.tensor(fbias[0]))
        model.fc1_neg.weight.copy_(torch.tensor(first[1]))
        model.fc1_neg.bias.copy_(torch.tensor(fbias[1]))
        model.fc2[0].weight.copy_(torch.tensor(second.reshape(d, m, 1)))
        model.fc2[0].bias.copy_(torch.tensor(sbias.reshape(d, 1)))
    theta = np.concatenate(
        [first[0].ravel(), fbias[0], first[1].ravel(), fbias[1], second.ravel(), sbias]
    )
    Xt = torch.tensor(X)
    h = model.h_func()
    # the augmented Lagrangian of the package at rho = 3, alpha = 0.7
    obj = squared_loss(model(Xt), Xt) + 1.5 * h * h + 0.7 * h
    obj = obj + 0.5 * 0.01 * model.l2_reg() + 0.02 * model.fc1_l1_reg()
    obj.backward()
    grad = np.concatenate([q.grad.numpy().ravel() for q in model.parameters()])
    W = notears_nonlinear(model, X, 0.02, 0.01, w_threshold=0)
    mlp.append(
        {
            "data": X.tolist(),
            "hidden": m,
            "lambda1": 0.02,
            "lambda2": 0.01,
            "start": theta.tolist(),
            "objective_at_start": obj.item(),
            "gradient_at_start": grad.tolist(),
            "weights": W.tolist(),
            "end": np.concatenate(
                [q.detach().numpy().ravel() for q in model.parameters()]
            ).tolist(),
        }
    )
out = {
    "versions": {
        **{p: version(p) for p in ("gcastle", "notears", "torch", "scipy")},
    },
    "golem": golem,
    "notears_mlp": mlp,
}
Path(__file__).with_name("dag_learners.json").write_text(
    json.dumps(out), encoding="utf-8"
)
