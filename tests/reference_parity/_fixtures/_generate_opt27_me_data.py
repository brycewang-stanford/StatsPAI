"""Data of ``_generate_opt27_me.R`` / ``.do``: mixed models on untidy data.

Groups of 2 to 11 rows with ids that are not consecutive and rows in random
order, a second factor crossed with them, missing values in a regressor, the
offset and an outcome, and an offset that carries weight.

python tests/reference_parity/_fixtures/_generate_opt27_me_data.py
"""

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(2713)
    ids = np.sort(rng.choice(np.arange(1, 400), 45, replace=False))
    size = rng.integers(2, 12, len(ids))
    g = np.repeat(np.arange(len(ids)), size)
    n = len(g)
    r = rng.integers(0, 9, n)
    u, s, c = rng.normal(0, 0.5, 45), rng.normal(0, 0.35, 45), rng.normal(0, 0.4, 9)
    x, z = rng.normal(size=n), rng.normal(size=n)
    lexp = np.log(rng.uniform(0.5, 4, n))
    eta = 0.3 + 0.4 * x - 0.3 * z + u[g] + s[g] * x + c[r]
    mu = np.exp(eta + lexp)
    latent = eta + lexp + rng.logistic(size=n)
    d = pd.DataFrame(
        {
            "id": ids[g],
            "rater": np.array([2, 5, 6, 11, 14, 15, 23, 30, 41])[r],
            "state": 100 + 7 * (g // 5),
            "arm": np.where(rng.random(n) < 0.4, 3, 8),
            "x": x,
            "z": z,
            "lexp": lexp,
            "ypo": rng.poisson(mu),
            "ynb": rng.poisson(mu * rng.gamma(2.5, 1 / 2.5, n)),
            "yga": rng.gamma(3.0, mu / 3.0),
            "ybi": (latent > 0.9).astype(int),
            "yor": 1 + (latent > -0.5) + (latent > 1) + (latent > 2.5),
        }
    )
    d["yli"] = eta + lexp + rng.normal(size=n) * np.where(d.arm == 3, 0.6, 1.3)
    d = d.sample(frac=1, random_state=4).reset_index(drop=True).round(12)
    d["x2"] = 2 * d.x - 3
    for col, rows in {"x": [4, 77], "lexp": [30], "yli": [55, 56]}.items():
        d.loc[rows, col] = np.nan
    d.to_csv(HERE / "opt27_me.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
