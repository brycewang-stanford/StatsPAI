"""Panel for the doubly robust AS / WAS comparison: 250 units, 4 periods,
no missing rows, continuous treatment moving in both directions."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20261214)
    rows = []
    for g in range(1, 251):
        d, a = rng.uniform(0, 4), rng.normal()
        for t in range(1, 5):
            if t > 1 and rng.random() < 1 / (1 + np.exp(0.8 - 0.3 * d)):
                d = d + rng.choice([-1, 1]) * rng.uniform(0.5, 1.5) + 0.2
            y = a + 0.3 * t * (1 + 0.5 * d) + 1.2 * d + 0.1 * d * d
            rows.append((g, t, round(d, 5), round(y + rng.normal() * 0.5, 5)))
    out = Path(__file__).with_name("dcdh_stat_dr.csv")
    pd.DataFrame(rows, columns=["g", "t", "d", "y"]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
