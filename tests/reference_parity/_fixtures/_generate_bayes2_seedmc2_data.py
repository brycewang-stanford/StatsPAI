"""Data for the second seed-replication study of the 2026-12-20 parity round
(package bayes2): two correlated binary outcomes for sp.bayes_mvprobit and a
noisy AR(1) series for sp.smc_filter.

    python _generate_bayes2_seedmc2_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(2026122002)
    n = 150
    d = pd.DataFrame({"x": rng.normal(size=n)})
    e = rng.multivariate_normal([0, 0], [[1.0, 0.5], [0.5, 1.0]], size=n)
    d["y1"] = (0.2 + 0.7 * d["x"] + e[:, 0] > 0).astype(int)
    d["y2"] = (-0.3 - 0.5 * d["x"] + e[:, 1] > 0).astype(int)
    # state x_t = 0.8 x_{t-1} + N(0, 0.5^2) from its stationary law,
    # observed with N(0, 1) noise
    s = np.empty(n)
    s[0] = rng.normal(0, 0.5 / np.sqrt(1 - 0.64))
    for t in range(1, n):
        s[t] = 0.8 * s[t - 1] + 0.5 * rng.normal()
    d["obs"] = s + rng.normal(size=n)
    d.to_csv(
        Path(__file__).parent / "bayes2_seedmc2_data.csv",
        index=False,
        float_format="%.17g",
    )


if __name__ == "__main__":
    main()
