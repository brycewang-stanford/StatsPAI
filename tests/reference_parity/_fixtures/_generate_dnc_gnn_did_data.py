"""Data for tests/reference_parity/test_dnc_gnn_did_r_parity.py.

``dnc_gnn_did_panel.csv``: 120 units in 6 periods (``id``, ``time``,
``treat``, ``y``, ``nco``, ``nce``). ``treat`` is the unit's first treated
period (3, 4 or 5) and 0 for the 70 never-treated units. ``nco`` and
``nce`` are a negative-control outcome and exposure that load on the same
unobserved unit factor as the outcome trend.

``dnc_gnn_did_embedding.csv``: two network features per unit (``id``,
``deg``, ``clust``), the ``embedding`` argument.

``dnc_gnn_did_resamples.json``: the unit positions of the 100 bootstrap
resamples the function draws, ``numpy.random.default_rng(seed).choice(120,
size=120, replace=True)`` in sequence, for seed 0 and seed 7.

    python tests/reference_parity/_fixtures/_generate_dnc_gnn_did_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N, T, N_BOOT = 120, 6, 100


def main() -> None:
    rng = np.random.default_rng(20261220)
    u = rng.normal(size=N)
    deg = rng.poisson(4, size=N) + 1
    clust = rng.uniform(0, 1, size=N)
    first = np.where(
        rng.random(N) < 1 / (1 + np.exp(-0.8 * u)) * 0.8, rng.integers(3, 6, N), 0
    )
    rows = []
    for i in range(N):
        for t in range(1, T + 1):
            on = first[i] > 0 and t >= first[i]
            y = (
                0.5 * u[i] * t
                + 0.1 * deg[i] * (t >= 3)
                + 1.2 * on
                + rng.normal(scale=0.6)
            )
            nco = 0.7 * u[i] + rng.normal(scale=0.5)
            nce = 0.6 * u[i] + rng.normal(scale=0.5)
            rows.append((i + 1, t, int(first[i]), y, nco, nce))
    panel = pd.DataFrame(rows, columns=["id", "time", "treat", "y", "nco", "nce"])
    panel[["y", "nco", "nce"]] = panel[["y", "nco", "nce"]].round(6)
    panel.to_csv(HERE / "dnc_gnn_did_panel.csv", index=False)
    emb = pd.DataFrame({"id": np.arange(1, N + 1), "deg": deg, "clust": clust})
    emb["clust"] = emb["clust"].round(6)
    emb.to_csv(HERE / "dnc_gnn_did_embedding.csv", index=False)
    out = {}
    for seed in (0, 7):
        g = np.random.default_rng(seed)
        out[str(seed)] = [
            g.choice(N, size=N, replace=True).tolist() for _ in range(N_BOOT)
        ]
    (HERE / "dnc_gnn_did_resamples.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
