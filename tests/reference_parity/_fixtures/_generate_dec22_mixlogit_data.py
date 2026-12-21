"""Data of the seed-replication study dec22_mixlogit (2026-12-22).

    python _generate_dec22_mixlogit_data.py

Writes dec22_mixlogit.csv: 150 decision makers, 12 choice occasions each,
3 alternatives, two attributes with random coefficients and no constants.
The coefficients are drawn from one bivariate normal, mean (-1.5, 1.0),
standard deviations (0.7, 0.6), correlation -0.3; type-I extreme value
errors. Values are rounded to four decimals so that every side reads the
same numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N, T, J = 150, 12, 3


def main() -> None:
    rng = np.random.default_rng(20261222)
    sd = np.array([0.7, 0.6])
    cov = np.outer(sd, sd) * np.array([[1.0, -0.3], [-0.3, 1.0]])
    beta = rng.multivariate_normal([-1.5, 1.0], cov, size=N)
    person = np.repeat(np.arange(N), T * J)
    case = np.repeat(np.arange(N * T), J)
    alt = np.tile(np.arange(1, J + 1), N * T)
    price = np.round(rng.uniform(0.5, 2.0, N * T * J), 4)
    feat = (rng.uniform(size=N * T * J) < 0.4).astype(int)
    u = beta[person, 0] * price + beta[person, 1] * feat + rng.gumbel(size=len(person))
    best = u.reshape(N * T, J).argmax(axis=1)
    choice = (np.arange(J)[None, :] == best[:, None]).astype(int).ravel()
    pd.DataFrame(
        {"person": person, "case": case, "alt": alt, "price": price,
         "feat": feat, "choice": choice}
    ).to_csv(HERE / "dec22_mixlogit.csv", index=False)


if __name__ == "__main__":
    main()
