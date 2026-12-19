"""Data for tests/reference_parity/test_network_exposure_r_parity.py.

A 14-node undirected network (a ring with four chords and one pendant
node, degrees 1 to 4), outcomes, and three realised treatment vectors in
which all four Aronow-Samii exposure cells occur. Fourteen nodes keep the
full randomisation distribution enumerable (2^14 assignments), which is
how the R side obtains exact exposure probabilities.

Writes ``network_exposure_nodes.csv`` (``unit``, ``y``, ``z1``..``z3``) and
``network_exposure_edges.csv`` (``from``, ``to``; 1-based, each edge once).

    python tests/reference_parity/_fixtures/_generate_network_exposure_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N = 14


def edges():
    ring = [(i, i % 13 + 1) for i in range(1, 14)]  # nodes 1..13 in a ring
    chords = [(1, 5), (3, 9), (6, 11), (8, 13)]
    return ring + chords + [(2, 14)]  # node 14 hangs off node 2


def main() -> None:
    rng = np.random.default_rng(20261220)
    e = pd.DataFrame(edges(), columns=["from", "to"])
    A = np.zeros((N, N), dtype=int)
    for a, b in edges():
        A[a - 1, b - 1] = A[b - 1, a - 1] = 1
    cols = {"unit": np.arange(1, N + 1), "y": np.round(rng.normal(2.0, 1.5, N), 6)}
    found = 0
    while found < 3:
        z = (rng.random(N) < 0.5).astype(int)
        any_nb = (A @ z) > 0
        cells = {(int(a), bool(b)) for a, b in zip(z, any_nb)}
        if len(cells) == 4:
            found += 1
            cols[f"z{found}"] = z
    pd.DataFrame(cols).to_csv(HERE / "network_exposure_nodes.csv", index=False)
    e.to_csv(HERE / "network_exposure_edges.csv", index=False)


if __name__ == "__main__":
    main()
