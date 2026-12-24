"""ANM p-values of causal-learn and RESIT graphs of lingam (both run as
black boxes) for tests/reference_parity/test_anm_resit_parity.py.

Needs causal-learn and lingam. Writes anm_resit.json beside this file.
"""

import json
import warnings
from importlib.metadata import version
from pathlib import Path

import lingam
import lingam.resit
import numpy as np
from causallearn.search.FCMBased.ANM.ANM import ANM
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")


def z(X):
    return (X - X.mean(0)) / X.std(0, ddof=1)


rng = np.random.default_rng(0)
pairs = []
for k in range(6):
    x = rng.normal(size=120)
    y = [np.tanh(2 * x), x**3 / 4 + x, x][k % 3] + 0.4 * (
        rng.normal(size=120) if k < 3 else rng.uniform(-1, 1, 120)
    )
    D = np.round(np.c_[x, y], 5)
    S = z(D)
    f, b = ANM().cause_or_effect(S[:, [0]], S[:, [1]])
    pairs.append({"data": D.tolist(), "forward": float(f), "backward": float(b)})

graphs = []
calls = []
_hsic = lingam.resit.hsic_test_gamma


def logged(*args):
    out = _hsic(*args)
    calls.append([float(v) for v in out])
    return out


lingam.resit.hsic_test_gamma = logged
for s in range(14):
    # beyond 100 rows lingam takes its bandwidth from the first 100
    r, n = np.random.default_rng(s), 100 if s < 12 else 160
    a = r.uniform(-2, 2, n)
    b = np.sin(2 * a) + 0.3 * r.uniform(-1, 1, n)
    c = b**2 + 0.5 * a + 0.3 * r.uniform(-1, 1, n)
    e = np.tanh(c - a) + 0.3 * r.normal(size=n)
    # 9 digits: with 5 the ninth neighbour is tied up to rounding once
    D = np.round(np.c_[e, b, c, a], 9)
    calls.clear()
    m = lingam.RESIT(regressor=KNeighborsRegressor(9), alpha=0.05).fit(z(D))
    graphs.append(
        {
            "data": D.tolist(),
            "order": [int(i) for i in m.causal_order_],
            # lingam stores A[child, parent]
            "adjacency": m.adjacency_matrix_.T.astype(int).tolist(),
            # statistic and p-value of the pruning tests, in lingam's order
            "tests": calls[-6:],
        }
    )
out = {
    "versions": {p: version(p) for p in ("causal-learn", "lingam", "scikit-learn")},
    "columns": ["e", "b", "c", "a"],
    "anm": pairs,
    "resit": graphs,
}
Path(__file__).with_name("anm_resit.json").write_text(json.dumps(out), encoding="utf-8")
