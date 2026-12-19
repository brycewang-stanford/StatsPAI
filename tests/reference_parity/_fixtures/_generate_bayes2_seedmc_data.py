"""Data for the Stata side of the seed-replication study of the 2026-12-20
parity round (package bayes2): a binary outcome with two regressors for
sp.bayes_custom and a growth curve for sp.bayes_nl. The bayesm side reads
the committed bayes_choice_iv.csv and bayes_choice_groups.csv.

    python _generate_bayes2_seedmc_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(2026122001)
    n = 60
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(0.3 + 0.9 * d["x1"] - 0.6 * d["x2"])))
    d["b"] = (rng.random(n) < p).astype(int)
    d["age"] = np.linspace(1.0, 30.0, n)
    d["size"] = 2.6 - 1.0 * 0.85 ** d["age"] + 0.1 * rng.normal(size=n)
    d.to_csv(
        Path(__file__).parent / "bayes2_seedmc_data.csv",
        index=False,
        float_format="%.17g",
    )


if __name__ == "__main__":
    main()
