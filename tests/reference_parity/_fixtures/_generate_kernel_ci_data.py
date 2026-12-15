"""Data and causal-learn p-values behind kernel_ci_*.json / .csv.

Run in an environment with causal-learn and gcastle (both were run as
black boxes), then run _generate_kernel_ci.R, which adds the dHSIC tests
and the graphs of pcalg from the same p-values:

    python _generate_kernel_ci_data.py
    Rscript _generate_kernel_ci.R
"""

import json
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from castle.common.independence_tests import CITest
from causallearn.utils.KCI.KCI import KCI_CInd, KCI_UInd

HERE = Path(__file__).parent
SHAPES = [np.sin, lambda v: v**2 / 2, np.tanh, np.cos, lambda v: v]


def draw(seed, n, d):
    """A random nonlinear additive-noise DAG and a sample from it."""
    r = np.random.default_rng(seed)
    order = r.permutation(d)
    X = np.zeros((n, d))
    for k, j in enumerate(order):
        e = r.normal(size=n) * 0.6
        for i in order[:k]:
            if r.random() < 0.45:
                e = e + 1.2 * SHAPES[r.integers(5)](1.2 * X[:, i])
        X[:, j] = e
    return np.round(X, 5)


def kci(X, i, j, S, **kw):
    if S:
        test = KCI_CInd(**kw)
        test.thresh = 0.0  # keep every eigenvalue in the null moments
        p, s = test.compute_pvalue(X[:, [i]], X[:, [j]], X[:, list(S)])
    else:
        Z = (X - X.mean(0)) / X.std(0, ddof=1)
        p, s = KCI_UInd(**kw).compute_pvalue(Z[:, [i]], Z[:, [j]])
    return float(s), float(p)


rows, tables = [], {}
for seed in range(8):
    d = 4 + seed % 2
    X = draw(seed, 120 if seed < 4 else 210, d)
    frame = pd.DataFrame(X, columns=list("abcde")[:d])
    frame.insert(0, "dataset", seed)
    rows.append(frame)
    table = []
    for i, j in combinations(range(d), 2):
        rest = [k for k in range(d) if k not in (i, j)]
        for size in range(d - 1):
            for S in combinations(rest, size):
                s, p = kci(X, i, j, S)
                table.append({"x": i, "y": j, "S": list(S), "stat": s, "p": p})
    s, p = kci(X, 0, 1, (2, 3), est_width="median")
    tables[str(seed)] = {
        "d": d,
        "tests": table,
        "median_width": {"x": 0, "y": 1, "S": [2, 3], "stat": s, "p": p},
    }
pd.concat(rows).to_csv(HERE / "kernel_ci_data.csv", index=False)

# Cressie-Read: 3- and 4-level tables, where scipy's chi2_contingency (which
# gcastle calls) applies no continuity correction.
r = np.random.default_rng(7)
n = 400
z = r.integers(0, 3, n)
x = (z + r.integers(0, 3, n) * (r.random(n) < 0.6)) % 3
y = (z + x * (r.random(n) < 0.3) + r.integers(0, 4, n) * (r.random(n) < 0.7)) % 4
w = r.integers(0, 3, n)
D = np.column_stack([x, y, z, w]).astype(int)
cr = []
for S in ([], [2], [3], [2, 3]):
    s, dof, p = CITest.cressie_read(D, 0, 1, S)
    cr.append({"S": S, "stat": float(s), "dof": int(dof), "p": float(p)})

out = {
    "versions": {p: version(p) for p in ("causal-learn", "gcastle", "scipy", "numpy")},
    "kci": tables,
    "cressie_read": {"data": D.tolist(), "tests": cr},
}
(HERE / "kernel_ci_causal_learn.json").write_text(json.dumps(out), encoding="utf-8")
