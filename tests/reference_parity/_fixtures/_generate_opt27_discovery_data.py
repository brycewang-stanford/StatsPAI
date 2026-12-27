"""Data of ``test_opt27_discovery_R_parity.py`` (``opt27_discovery_data.csv``).

* ``g0`` to ``g9``: linear Gaussian variables on known graphs, 1,500 rows,
  coefficients away from zero, so the conditional independence tests are not
  close calls. ``g0`` is a kite (all its edges are undirected in the CPDAG)
  on which one required edge calls for Meek's fourth rule.
* ``c0`` to ``c3``: five categorical variables with two to four levels.
* ``n0``, ``n1``: three variables of an additive-noise model, the second one
  rounded, so it has ties.

``opt27_discovery_chain.csv`` is the chain a -> c -> b.

    python tests/reference_parity/_fixtures/_generate_opt27_discovery_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


#: graphs without a collider, so every edge of the CPDAG is undirected
CHORDAL = {
    # a kite: a -> c, e, b;  c -> e;  e -> b, and b -> v4
    0: {0: [], 1: [0], 2: [0, 1], 3: [0, 2], 4: [3]},
    # a strip of triangles
    1: {0: [], 1: [0], 2: [0, 1], 3: [1, 2], 4: [2, 3], 5: [3, 4]},
}


def gaussian(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(900 + seed)
    if seed in CHORDAL:
        parents = CHORDAL[seed]
    else:
        parents = {j: [i for i in range(j) if rng.random() < 0.5] for j in range(6)}
    d = len(parents)
    X = np.zeros((1500, d))
    for j in range(d):
        X[:, j] = rng.normal(size=len(X)) * rng.uniform(0.8, 1.2)
        for k, i in enumerate(parents[j]):
            sign = (-1) ** k if seed in CHORDAL else rng.choice([-1, 1])
            X[:, j] += sign * rng.uniform(0.5, 0.9) * X[:, i]
    order = np.arange(d) if seed in CHORDAL else rng.permutation(d)
    return pd.DataFrame(X[:, order], columns=[f"v{i}" for i in range(d)])


def categorical(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(700 + seed)
    n = 1500
    a = rng.integers(0, 3, n)
    b = rng.integers(0, 2, n)
    c = (a + b + (rng.random(n) < 0.35) * rng.integers(0, 4, n)) % 4
    d = np.where(rng.random(n) < 0.7, (c > 1).astype(int), rng.integers(0, 3, n))
    e = np.where(rng.random(n) < 0.55, a, rng.integers(0, 3, n))
    out = pd.DataFrame({"v0": a, "v1": b, "v2": c, "v3": d, "v4": e})
    return out[[f"v{i}" for i in rng.permutation(5)]].set_axis(out.columns, axis=1)


def additive_noise(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(500 + seed)
    a = rng.uniform(-2, 2, 160)
    b = np.sin(1.5 * a) + 0.4 * rng.uniform(-1, 1, 160)
    if seed == 1:
        b = np.round(b, 1)
    c = b**2 + 0.5 * a + 0.4 * rng.uniform(-1, 1, 160)
    return pd.DataFrame({"v0": c, "v1": b, "v2": a})


if __name__ == "__main__":
    parts = [gaussian(k).assign(case=f"g{k}") for k in range(10)]
    parts += [categorical(k).assign(case=f"c{k}") for k in range(4)]
    parts += [additive_noise(k).assign(case=f"n{k}") for k in range(2)]
    frame = pd.concat(parts)[["case"] + [f"v{i}" for i in range(6)]]
    rng = np.random.default_rng(1)
    a, e1, e2 = rng.normal(size=(3, 1000))
    chain = pd.DataFrame({"a": a, "c": a + e1, "b": a + e1 + e2}).round(3)
    chain.to_csv(
        HERE / "opt27_discovery_chain.csv", index=False, lineterminator="\n"
    )
    frame.round(3).to_csv(
        HERE / "opt27_discovery_data.csv", index=False, lineterminator="\n"
    )
