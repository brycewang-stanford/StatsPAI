"""Synthetic repeated-choice data for the ``b7_choice_*`` fixtures.

Run from the repository root. ``b7_choice.csv`` (long format, 150 people x 3
situations x 4 alternatives) has alternatives with different error scales;
``b7_mixed.csv`` (200 x 6 x 3) has correlated positive random tastes and
an error component of the third alternative.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent


def choices() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n_people, n_sit, J = 150, 3, 4
    n = n_people * n_sit
    d = pd.DataFrame(
        {
            "case": np.repeat(np.arange(1, n + 1), J),
            "pid": np.repeat(np.arange(1, n_people + 1), n_sit * J),
            "alt": np.tile(list("abcd"), n),
            "price": rng.uniform(0, 3, n * J).round(3),
            "time": rng.normal(size=n * J).round(3),
        }
    )
    income = rng.normal(size=n_people).round(3)
    d["income"] = income[d.pid - 1]
    taste = -0.9 + 0.6 * rng.normal(size=n_people)
    j = np.tile(np.arange(J), n)
    const = np.array([0.0, 0.3, -0.2, 0.1])
    slope = np.array([0.0, 0.4, 0.0, -0.3])
    scale = np.array([1.0, 1.4, 0.7, 1.0])
    u = (
        const[j]
        + slope[j] * d.income
        + taste[d.pid - 1] * d.price
        + 0.5 * d.time
        + scale[j] * rng.gumbel(size=n * J)
    )
    d["choice"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    return d


def mixed() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    n_people, n_sit, J = 200, 6, 3
    n = n_people * n_sit
    person = np.repeat(np.arange(n_people), n_sit * J)
    d = pd.DataFrame(
        {
            "case": np.repeat(np.arange(1, n + 1), J),
            "pid": person + 1,
            "alt": np.tile(np.arange(1, J + 1), n),
            "a": rng.normal(size=n * J).round(3),
            "b": rng.normal(size=n * J).round(3),
            "c": rng.normal(size=n * J).round(3),
        }
    )
    z = rng.normal(size=(n_people, 2))
    # N(0.5, 1) given that it is positive
    taste_a = 0.5 + norm.ppf(1 - (1 - norm.cdf(z[:, 0])) * norm.cdf(0.5))
    taste_b = 3 / (1 + np.exp(-(0.2 + 0.8 * z[:, 0] + 1.8 * z[:, 1])))
    u = (
        taste_a[person] * d.a
        + taste_b[person] * d.b
        + (-0.5 + 0.9 * rng.uniform(-1, 1, n_people))[person] * d.c
        + 0.9 * (d.alt == 3) * rng.normal(size=n_people)[person]
        + rng.gumbel(size=n * J)
    )
    d["choice"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    return d


if __name__ == "__main__":
    mixed().to_csv(HERE / "b7_mixed.csv", index=False)
    choices().to_csv(HERE / "b7_choice.csv", index=False)
