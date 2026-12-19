"""Data for tests/reference_parity/test_cluster_staggered_did_parity.py.

``cluster_staggered_data.csv``: 54 clusters observed in 9 periods, three to
six members each (``cluster``, ``member``, ``time``, ``first_treat``,
``y``). Eighteen clusters start treatment in period 4, eighteen in period
6, eighteen never (``first_treat`` 0). The effect grows with exposure and
differs by cohort, so the event-study rows are not all alike.

``cluster_staggered_resamples.json``: the cluster indices (0-based, into
the sorted cluster ids) of the 100 bootstrap resamples
``sp.cluster_staggered_rollout`` draws, i.e.
``numpy.random.default_rng(0).integers(0, 54, 54)`` called 100 times. R
cannot reproduce numpy's generator; it reads the indices and recomputes
the estimate on exactly those resamples.

    python tests/reference_parity/_fixtures/_generate_cluster_staggered_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N_CLUSTERS, N_PERIODS, N_BOOT = 54, 9, 100


def main() -> None:
    rng = np.random.default_rng(20261220)
    rows = []
    for c in range(N_CLUSTERS):
        first = (4, 6, 0)[c % 3]
        fe = rng.normal()
        members = int(rng.integers(3, 7))
        for t in range(1, N_PERIODS + 1):
            shock = rng.normal(scale=0.4)
            on = first > 0 and t >= first
            effect = (1.0 + 0.3 * (t - first) + (0.5 if first == 6 else 0.0)) * on
            for m in range(members):
                y = 1.0 + fe + 0.2 * t + effect + shock + rng.normal(scale=0.5)
                rows.append((c + 101, m, t, first, round(float(y), 6)))
    cols = ["cluster", "member", "time", "first_treat", "y"]
    pd.DataFrame(rows, columns=cols).to_csv(
        HERE / "cluster_staggered_data.csv", index=False
    )
    g = np.random.default_rng(0)
    draws = [g.integers(0, N_CLUSTERS, size=N_CLUSTERS).tolist() for _ in range(N_BOOT)]
    (HERE / "cluster_staggered_resamples.json").write_text(
        json.dumps({"seed": 0, "n_boot": N_BOOT, "index": draws}), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
