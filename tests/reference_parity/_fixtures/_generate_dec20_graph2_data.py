"""Data for the ``dec20_graph2`` comparisons (interference, proximal,
surrogate index, transport identification, MDP policy value).

Written once; every side (StatsPAI, R) reads the same bytes. Floats are
written with 17 significant digits and must be read back with
``float_precision="round_trip"``.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_dec20_graph2_data.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FMT = "%.17g"


def two_stage(rng: np.random.Generator) -> pd.DataFrame:
    """Two-stage randomized design with two saturations (0.3 and 0.7), 22
    groups each, unequal group sizes (7 to 11, so every group has two or
    more units in each arm); the treated count of a group is
    ``round(saturation * size)``."""
    rows = []
    sats = rng.permutation(np.repeat([0.3, 0.7], 22))
    for g, a in enumerate(sats):
        n = int(rng.integers(7, 12))
        m = int(round(a * n))
        d = np.zeros(n, dtype=int)
        d[rng.choice(n, m, replace=False)] = 1
        u = rng.normal()
        y = 1.0 + 0.4 * u + (1.5 + 0.5 * u) * d + 2.0 * a * (1 - 0.3 * d)
        y = y + rng.normal(size=n)
        rows.append(pd.DataFrame({"id": g + 1, "A": a, "Z": d, "Y": y}))
    return pd.concat(rows, ignore_index=True)


def spill(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for c in range(70):
        n = int(rng.integers(3, 8))
        d = rng.integers(0, 2, size=n)
        frac = (d.sum() - d) / (n - 1)
        y = 0.5 + 1.2 * d + 0.9 * frac + 0.3 * rng.normal() + rng.normal(size=n)
        rows.append(pd.DataFrame({"cl": c + 1, "d": d, "y": y}))
    return pd.concat(rows, ignore_index=True)


def network(rng: np.random.Generator):
    """14 units, 7 treated: C(14, 7) = 3432 assignments (enumerable)."""
    n = 14
    while True:
        upper = np.triu(rng.random((n, n)) < 0.28, 1)
        adj = (upper | upper.T).astype(int)
        if adj.sum(axis=1).min() >= 1:
            break
    z = np.zeros(n, dtype=int)
    z[rng.choice(n, 7, replace=False)] = 1
    share = adj @ z / adj.sum(axis=1)
    y = 0.3 + 0.8 * z + 1.1 * share + rng.normal(size=n)
    nodes = pd.DataFrame({"unit": np.arange(n), "Z": z, "Y": y})
    i, j = np.nonzero(np.triu(adj, 1))
    edges = pd.DataFrame({"i": i, "j": j})
    return nodes, edges


def pci(rng: np.random.Generator) -> pd.DataFrame:
    n = 900
    u = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.4, size=n).astype(float)
    d = (rng.random(n) < 1 / (1 + np.exp(-(0.2 + 0.8 * u + 0.4 * x1)))).astype(int)
    dc = 0.5 * u + 0.3 * x1 + rng.normal(size=n)
    z1 = 0.9 * u + 0.2 * x1 + rng.normal(size=n)
    z2 = 0.6 * u - 0.3 * x2 + rng.normal(size=n)
    w1 = 0.8 * u + 0.3 * x2 + rng.normal(size=n)
    w2 = 0.7 * u + 0.1 * x1 + rng.normal(size=n)
    y = 1.0 + 1.5 * d + 1.2 * u + 0.5 * x1 - 0.4 * x2 + rng.normal(size=n)
    yc = 0.5 + 0.7 * dc + 1.0 * u + 0.5 * x1 + rng.normal(size=n)
    return pd.DataFrame(
        {
            "y": y,
            "d": d,
            "yc": yc,
            "dc": dc,
            "z1": z1,
            "z2": z2,
            "w1": w1,
            "w2": w2,
            "x1": x1,
            "x2": x2,
        }
    )


def surrogate(rng: np.random.Generator):
    n_e, n_o = 600, 900

    def draw(n, treated):
        x = rng.normal(size=n)
        u = rng.normal(size=n)
        t = (rng.random(n) < 0.5).astype(int) if treated else np.zeros(n, int)
        s1 = 0.5 * t + 0.4 * x + 0.6 * u + rng.normal(size=n)
        s2 = 0.3 * t - 0.2 * x + 0.5 * u + rng.normal(size=n)
        s3 = 0.7 * s1 + 0.4 * s2 + 0.2 * x + rng.normal(size=n)
        w1 = 0.9 * u + rng.normal(size=n)
        w2 = 0.7 * u + 0.3 * x + rng.normal(size=n)
        w3 = 0.5 * u - 0.2 * x + rng.normal(size=n)
        y = 1.0 + 0.8 * s3 + 0.3 * s1 + 0.5 * x + 0.9 * u + rng.normal(size=n)
        return pd.DataFrame(
            {
                "t": t,
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "w1": w1,
                "w2": w2,
                "w3": w3,
                "x": x,
                "y": y,
            }
        )

    exp = draw(n_e, True).drop(columns=["y", "w1", "w2", "w3"])
    obs = draw(n_o, False).drop(columns=["t"])
    return exp, obs


def mdp(rng: np.random.Generator) -> pd.DataFrame:
    """One trajectory of 700 periods; three states; binary action taken
    with a state-dependent known probability."""
    T = 700
    p_act = np.array([0.3, 0.5, 0.6])
    trans = {
        0: np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]]),
        1: np.array([[0.3, 0.4, 0.3], [0.1, 0.4, 0.5], [0.3, 0.3, 0.4]]),
    }
    x = np.zeros(T, dtype=int)
    a = np.zeros(T, dtype=int)
    y = np.zeros(T)
    s = 0
    for t in range(T):
        x[t] = s
        a[t] = int(rng.random() < p_act[s])
        y[t] = 0.5 * s + 0.8 * a[t] - 0.3 * s * a[t] + rng.normal()
        s = int(rng.choice(3, p=trans[a[t]][s]))
    return pd.DataFrame({"t": np.arange(T), "x": x, "a": a, "p": p_act[x], "y": y})


def selection_diagrams() -> list:
    """Every DAG on the ordered nodes W, X, M, Y (edges only from earlier
    to later, X -> ... -> Y reachable) crossed with one selection node S
    pointing into exactly one of W, X, M, Y: 4 * 2^6 candidates, kept when
    Y is a descendant of X."""
    order = ["W", "X", "M", "Y"]
    pairs = list(itertools.combinations(order, 2))
    out = []
    for mask in range(1 << len(pairs)):
        edges = [p for k, p in enumerate(pairs) if mask >> k & 1]
        children = {v: [b for a, b in edges if a == v] for v in order}
        reach, stack = set(), ["X"]
        while stack:
            for c in children[stack.pop()]:
                if c not in reach:
                    reach.add(c)
                    stack.append(c)
        if "Y" not in reach:
            continue
        for target in order:
            out.append(
                {
                    "id": f"g{mask:02d}_{target}",
                    "edges": [list(e) for e in edges] + [["S", target]],
                }
            )
    return out


def main() -> None:
    rng = np.random.default_rng(20261220)
    two_stage(rng).to_csv(
        HERE / "dec20_graph2_twostage.csv", index=False, float_format=FMT
    )
    spill(rng).to_csv(HERE / "dec20_graph2_spill.csv", index=False, float_format=FMT)
    nodes, edges = network(rng)
    nodes.to_csv(HERE / "dec20_graph2_net_nodes.csv", index=False, float_format=FMT)
    edges.to_csv(HERE / "dec20_graph2_net_edges.csv", index=False)
    pci(rng).to_csv(HERE / "dec20_graph2_pci.csv", index=False, float_format=FMT)
    exp, obs = surrogate(rng)
    exp.to_csv(HERE / "dec20_graph2_surr_exp.csv", index=False, float_format=FMT)
    obs.to_csv(HERE / "dec20_graph2_surr_obs.csv", index=False, float_format=FMT)
    mdp(rng).to_csv(HERE / "dec20_graph2_mdp.csv", index=False, float_format=FMT)
    (HERE / "dec20_graph2_seldiag.json").write_text(
        json.dumps(selection_diagrams(), indent=0) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
