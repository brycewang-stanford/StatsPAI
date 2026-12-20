"""Data and recorded resamples for ``test_bjs_pretrend_joint_replay_parity``.

``bjs_pretrend_boot_data.csv``: 48 units in 16 regions, 8 periods, cohorts
first treated in periods 4, 5, 6 (12 units each) and 12 never treated (0),
region shocks with an autoregressive path, so the leads are correlated.

``bjs_pretrend_boot_draws.json``: the clusters that
``sp.bjs_pretrend_joint`` draws (``numpy.random.default_rng(seed).choice``
over the cluster ids in order of appearance, one call per replication),
which the R script refits.

    python tests/reference_parity/_fixtures/_generate_bjs_pretrend_boot_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CASES = {"unit": ("unit", 11, 120), "region": ("region", 12, 120)}


def main() -> None:
    rng = np.random.default_rng(20261220)
    n, periods = 48, 8
    first = np.tile([4, 5, 6, 0], n // 4)
    region = np.arange(n) // 3
    shock = np.zeros((16, periods))
    shock[:, 0] = rng.normal(size=16)
    for t in range(1, periods):
        shock[:, t] = 0.6 * shock[:, t - 1] + 0.5 * rng.normal(size=16)
    unit_fe = rng.normal(size=n)
    rows = []
    for i in range(n):
        for t in range(1, periods + 1):
            on = first[i] > 0 and t >= first[i]
            y = unit_fe[i] + 0.2 * t + shock[region[i], t - 1]
            y += (0.5 + 0.1 * (t - first[i])) * on + 0.4 * rng.normal()
            rows.append((i + 1, region[i] + 1, t, first[i], round(float(y), 6)))
    data = pd.DataFrame(rows, columns=["unit", "region", "time", "first", "y"])
    data.to_csv(HERE / "bjs_pretrend_boot_data.csv", index=False, lineterminator="\n")

    draws = {}
    for name, (col, seed, n_boot) in CASES.items():
        ids = pd.Index(data[col].unique())
        g = np.random.default_rng(seed)
        draws[name] = {
            "cluster": col,
            "seed": seed,
            "n_boot": n_boot,
            "picks": [
                g.choice(ids, size=len(ids), replace=True).tolist()
                for _ in range(n_boot)
            ],
        }
    (HERE / "bjs_pretrend_boot_draws.json").write_text(
        json.dumps(draws) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
