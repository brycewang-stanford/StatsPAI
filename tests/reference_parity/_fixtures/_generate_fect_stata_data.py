"""Panel for the comparison with Stata's fect: 50 units, 20 periods, two
weak factors, two covariates, staggered treatment, 3 % of rows missing."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(4)
    n, t = 50, 20
    factors = np.cumsum(rng.normal(size=(t, 2)), axis=0) * 0.6
    loadings = rng.normal(size=(n, 2))
    treated = rng.permutation(n)[:16]
    d = np.zeros((n, t), dtype=int)
    for i in treated:
        d[i, rng.integers(11, 17) :] = 1
    loadings[treated] += 0.7
    x1, x2 = rng.normal(size=(n, t)), rng.normal(size=(n, t))
    x2 += 0.5 * loadings @ factors.T / 3
    y = (
        rng.normal(size=(n, 1))
        + 0.3 * np.cumsum(rng.normal(size=t))
        + loadings @ factors.T
        + d
        + 0.5 * x1
        - 0.3 * x2
        + 0.8 * rng.normal(size=(n, t))
    )
    out = pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n + 1), t),
            "t": np.tile(np.arange(1, t + 1), n),
            "d": d.ravel(),
            "x1": x1.ravel().round(5),
            "x2": x2.ravel().round(5),
            "y": y.ravel().round(5),
        }
    )
    out = out[rng.random(len(out)) > 0.03]
    out.to_csv(Path(__file__).with_name("fect_stata.csv"), index=False)


if __name__ == "__main__":
    main()
