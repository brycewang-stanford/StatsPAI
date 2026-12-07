"""Categorical data with latent common causes, for the FCI background-
knowledge / categorical-test parity test.

Writes ``fci_discrete_data.csv``: 8 data sets stacked (column ``case``).
Each is a random DAG on 8 nodes with two or three levels per node, of which
two root-side nodes are hidden after the data are drawn. A node takes the
level ``(sum of its parents' levels + noise) mod k``, the noise being 0 with
probability 0.7. 600 or 2000 rows.

Run from the repository root, then ``_generate_fci_bk_pcalg.R``:

    python tests/reference_parity/_fixtures/_generate_fci_discrete_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
P_TOTAL, N_HIDDEN = 8, 2


def main() -> None:
    frames = []
    for case in range(8):
        rng = np.random.default_rng(20261208 + case)
        n = 600 if case < 4 else 2000
        levels = rng.choice([2, 3], P_TOTAL)
        present = np.triu(rng.random((P_TOTAL, P_TOTAL)) < 0.35, 1)
        X = np.zeros((n, P_TOTAL), dtype=int)
        for j in range(P_TOTAL):
            k = int(levels[j])
            parents = np.flatnonzero(present[:, j])
            base = X[:, parents].sum(axis=1) if parents.size else 0
            noise = np.where(rng.random(n) < 0.7, 0, rng.integers(1, k, n))
            X[:, j] = (base + noise) % k
        hidden = rng.choice(P_TOTAL // 2, N_HIDDEN, replace=False)
        keep = [j for j in range(P_TOTAL) if j not in set(hidden)]
        obs = X[:, rng.permutation(keep)]
        df = pd.DataFrame(obs, columns=[f"v{i}" for i in range(obs.shape[1])])
        df.insert(0, "case", case)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(HERE / "fci_discrete_data.csv", index=False)
    print(f"{len(frames)} cases, {len(out)} rows")


if __name__ == "__main__":
    main()
