"""Data for tests/reference_parity/test_bootstrap_edges_bnlearn_parity.py.

Writes, next to this script:

* ``bootstrap_edges_gaussian.csv`` (300 rows, five numeric columns) and
  ``bootstrap_edges_discrete.csv`` (400 rows, four categorical columns);
* ``bootstrap_edges_resamples.json``: for each data set and seed, the row
  indices (0-based) of every resample ``sp.bootstrap_edges`` draws, i.e.
  ``numpy.random.default_rng(seed).integers(0, n, n)`` called ``n_boot``
  times in sequence. R cannot reproduce numpy's generator, so the R side
  reads the indices and refits on exactly the same resampled rows;
* ``bootstrap_edges_graphs.json``: three fixed lists of partially directed
  graphs (arcs and undirected edges), the input of the comparison of the
  counting rule alone with ``bnlearn::custom.strength``.

    python tests/reference_parity/_fixtures/_generate_bootstrap_edges_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N_BOOT = 40
SEEDS = {"gaussian": 11, "discrete": 12}


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 300
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = 0.8 * a + 0.7 * b + rng.normal(size=n)
    d = 0.6 * c + rng.normal(size=n)
    e = 0.15 * a + rng.normal(size=n)
    gauss = pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}).round(4)
    gauss.to_csv(HERE / "bootstrap_edges_gaussian.csv", index=False)

    n2 = 400
    u = rng.integers(0, 2, n2)
    v = rng.integers(0, 3, n2)
    w = np.where(rng.random(n2) < 0.75, (u + v) % 3, rng.integers(0, 3, n2))
    x = np.where(rng.random(n2) < 0.6, w % 2, rng.integers(0, 2, n2))
    lev = np.array(["p", "q", "r"])
    disc = pd.DataFrame({"u": lev[u], "v": lev[v], "w": lev[w], "x": lev[x]})
    disc.to_csv(HERE / "bootstrap_edges_discrete.csv", index=False)

    resamples = {}
    for name, frame in (("gaussian", gauss), ("discrete", disc)):
        g = np.random.default_rng(SEEDS[name])
        m = len(frame)
        resamples[name] = {
            "seed": SEEDS[name],
            "n_boot": N_BOOT,
            "index": [g.integers(0, m, m).tolist() for _ in range(N_BOOT)],
        }
    (HERE / "bootstrap_edges_resamples.json").write_text(
        json.dumps(resamples), encoding="utf-8"
    )

    lists = {}
    for k, (p, count) in enumerate(((4, 25), (5, 60), (6, 7))):
        nodes = [f"n{i}" for i in range(p)]
        graphs = []
        for _ in range(count):
            order = rng.permutation(p)
            arcs, und = [], []
            for i in range(p):
                for j in range(i + 1, p):
                    r = rng.random()
                    if r < 0.35:
                        arcs.append([nodes[order[i]], nodes[order[j]]])
                    elif r < 0.5:
                        und.append(sorted([nodes[order[i]], nodes[order[j]]]))
            graphs.append({"arcs": arcs, "undirected": und})
        lists[f"list{k}"] = {"nodes": nodes, "graphs": graphs}
    (HERE / "bootstrap_edges_graphs.json").write_text(
        json.dumps(lists), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
