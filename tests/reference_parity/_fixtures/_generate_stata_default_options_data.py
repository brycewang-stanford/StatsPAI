"""Data for ``_generate_stata_default_options.do`` (synthetic, 240 rows).

One small panel that feeds every command whose Stata default differs from
the StatsPAI default on purpose. Run this first, then the do-file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261214)
    n_id, n_t = 48, 5
    n = n_id * n_t
    ident = np.repeat(np.arange(1, n_id + 1), n_t)
    u = np.repeat(rng.normal(0, 0.6, n_id), n_t)
    x1, x2, z = rng.normal(size=(3, n))
    x1 = x1 + 0.5 * u
    e = rng.normal(size=n)
    d = 0.8 * z + 0.5 * e + rng.normal(size=n)
    y = 1 + 0.5 * x1 - 0.3 * x2 + u + e * np.exp(0.2 * x1)
    e1, e2 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=n).T
    mean = np.exp(0.5 + 0.3 * x1 - 0.2 * x2)
    ties = rng.exponential(1 / np.exp(0.4 * x1 - 0.3 * x2))
    other = rng.exponential(1.5, n)
    stop = np.minimum(np.minimum(ties, other), 2.0)
    df = pd.DataFrame(
        {
            "id": ident,
            "t": np.tile(np.arange(1, n_t + 1), n_id),
            "x1": x1,
            "x2": x2,
            "z": z,
            "d": d,
            "y": y,
            "yiv": 1 + 0.7 * d + 0.4 * x2 + e,
            "cost": rng.gamma(2.0, mean / 2.0),
            "igcost": rng.wald(mean, 4.0),
            "fw": rng.integers(1, 4, n),
            "count": rng.poisson(np.exp(0.2 + 0.3 * x1 + 0.5 * u)),
            "owns": (0.2 + 0.5 * x1 + e1 > 0).astype(int),
            "rents": (-0.1 - 0.4 * x2 + e2 > 0).astype(int),
            "time": stop,
            "cause": np.where(stop == ties, 1, np.where(stop == other, 2, 0)),
        }
    )
    # rounded so that the CSV holds the exact numbers both programs read
    floats = df.select_dtypes("float").columns
    df[floats] = df[floats].round(6)
    df.to_csv(HERE / "stata_default_options_data.csv", index=False)


if __name__ == "__main__":
    main()
