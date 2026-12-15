"""Synthetic data for the discrete-choice parity fixtures (``b7_*``).

Run from the repository root; it writes ``b7_discrete.csv`` (one row per
person), ``b7_rank.csv`` (one row per person and alternative, a ranking) and
``b7_mvp.csv`` (several binary outcomes and the uniform draws both sides use).
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def discrete() -> pd.DataFrame:
    rng = np.random.default_rng(20261214)
    n = 700
    d = pd.DataFrame(
        {
            "x1": rng.normal(size=n).round(3),
            "x2": rng.normal(size=n).round(3),
            "b": rng.integers(0, 2, n),
            "g": rng.integers(1, 41, n),
            "half": rng.integers(0, 2, n),
        }
    )
    gumbel = rng.gumbel(size=(n, 4))
    util = np.column_stack(
        [np.zeros(n), 0.5 * d.x1, 0.8 * d.x1 - 0.4 * d.x2, 0.3 * d.b - 0.5 * d.x1]
    )
    d["y"] = (util + gumbel).argmax(axis=1) + 1
    latent = 0.8 * d.x1 - 0.5 * d.x2 + 0.4 * d.b
    noise = rng.logistic(size=n) * np.exp(0.25 * d.x2)
    d["o"] = np.digitize(latent + noise, [-1.2, 0.1, 1.5]) + 1
    return d


def ranking() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n, J = 150, 5
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n + 1), J),
            "alt": np.tile(np.arange(1, J + 1), n),
            "a": rng.normal(size=n * J).round(3),
            "c": rng.normal(size=n * J).round(3),
        }
    )
    d["region"] = (d.id - 1) // 5 + 1
    u = 0.9 * d.a - 0.6 * d.c + rng.gumbel(size=n * J)
    d["rank"] = u.groupby(d.id).rank().astype(int)  # 5 = the best
    d["tied"] = np.ceil(d["rank"] / 2).astype(int)  # {1,2}, {3,4}, {5}
    d["partial"] = np.where(d["rank"] <= 2, 0, d["tied"])  # two unranked
    return d


def multivariate() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    d = pd.DataFrame(
        {"x": rng.normal(size=n).round(3), "z": rng.normal(size=n).round(3)}
    )
    d["g"] = rng.integers(1, 31, n)
    R = np.array([[1, 0.5, 0.2], [0.5, 1, -0.3], [0.2, -0.3, 1]])
    e = rng.normal(size=(n, 3)) @ np.linalg.cholesky(R).T
    d["y1"] = (0.2 + 0.6 * d.x + e[:, 0] > 0).astype(int)
    d["y2"] = (-0.1 + 0.4 * d.x - 0.5 * d.z + e[:, 1] > 0).astype(int)
    d["y3"] = (0.3 * d.z + e[:, 2] > 0).astype(int)
    for m in range(1, 4):
        for r in range(1, 11):
            d[f"u{m}_{r}"] = rng.uniform(size=n).round(6)
    return d


if __name__ == "__main__":
    discrete().to_csv(HERE / "b7_discrete.csv", index=False)
    ranking().to_csv(HERE / "b7_rank.csv", index=False)
    multivariate().to_csv(HERE / "b7_mvp.csv", index=False)
