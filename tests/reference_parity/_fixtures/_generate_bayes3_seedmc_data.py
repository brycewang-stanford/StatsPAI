"""Committed data of the third Bayesian seed-replication round (parity round
2026-12-20, package blocked): one small data set per sampler, written once.

    python _generate_bayes3_seedmc_data.py

The protocol and the margins are in ``_generate_bayes3_seedmc_py.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(HERE / f"bayes3_{name}.csv", index=False, float_format="%.17g")


def local_level(rng: np.random.Generator) -> pd.DataFrame:
    """Random walk (sd 0.5) observed with noise (sd 1), 120 dates."""
    level = 3.0 + np.cumsum(0.5 * rng.normal(size=120))
    return pd.DataFrame({"y": level + rng.normal(size=120)})


def survival(rng: np.random.Generator) -> pd.DataFrame:
    """Exponential durations censored at 2, regressors with mean zero."""
    x = rng.normal(size=90)
    z = np.repeat([-0.5, 0.5], 45)
    t = rng.exponential(1.0 / np.exp(0.6 * x - 0.5 * z))
    return pd.DataFrame(
        {
            "id": np.arange(1, 91),
            "time": np.minimum(t, 2.0),
            "died": (t < 2.0).astype(int),
            "x": x - x.mean(),
            "z": z,
        }
    )


def regression(rng: np.random.Generator) -> pd.DataFrame:
    """Four regressors on different scales, two with an effect."""
    n = 60
    common = rng.normal(size=n)
    X = 0.5 * common[:, None] + rng.normal(size=(n, 4))
    y = 1.0 + 0.8 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(size=n)
    d = pd.DataFrame(X * np.array([1.0, 2.0, 0.5, 5.0]), columns=list("abcd"))
    d["y"] = y
    return d


def mixture(rng: np.random.Generator) -> pd.DataFrame:
    """Two normals, 60 / 40, with different variances."""
    first = rng.random(150) < 0.6
    y = np.where(first, rng.normal(-1.5, 0.7, 150), rng.normal(2.0, 1.0, 150))
    return pd.DataFrame({"y": y})


def methods(rng: np.random.Generator) -> pd.DataFrame:
    """Two methods, 30 subjects with 4 pairs, correlated errors."""
    g = np.repeat(np.arange(1, 31), 4)
    v = rng.normal(5.0, 2.0, 30)[g - 1]
    w = rng.normal(0.0, 0.7, 30)[g - 1]
    e = rng.normal(size=(120, 2)) @ np.array([[0.8, 0.4], [0.0, 0.9]])
    return pd.DataFrame(
        {"id": g, "old": v + e[:, 0], "new": 1.0 + 0.9 * v + w + e[:, 1]}
    )


def strata(rng: np.random.Generator) -> pd.DataFrame:
    """Experiment with two-sided non-compliance, one standardised covariate,
    a binary and a (standardised) normal outcome."""
    n = 500
    x = rng.normal(size=n)
    x = (x - x.mean()) / x.std()
    u = np.column_stack([np.zeros(n), -0.5 + 0.8 * x, -0.7 - 0.6 * x])
    g = np.argmax(u + rng.gumbel(size=(n, 3)), axis=1)  # complier, never, always
    z = rng.permutation(np.arange(n) % 2)
    w = np.where(g == 2, 1, np.where(g == 1, 0, z))
    eta = np.array([-0.8, 0.9, -0.2])[g] + 0.5 * x + 1.6 * w * (g == 0)
    b = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(int)
    y = np.array([0.0, 2.0, -1.5])[g] + 0.4 * x + 1.5 * w * (g == 0)
    y = y + rng.normal(size=n)
    y = (y - y.mean()) / y.std()
    return pd.DataFrame({"z": z, "w": w, "x": x, "b": b, "y": y})


def panel(rng: np.random.Generator) -> pd.DataFrame:
    """Treated unit and three donors, 20 periods before and 8 after. Every
    unit has mean 0 and sd 1 before treatment, which is the scale bsynth
    works on whatever it is given."""
    t = np.arange(28)
    f = np.cumsum(rng.normal(size=(28, 2)), axis=0)
    D = np.column_stack(
        [f[:, 0], f[:, 1], 0.5 * f[:, 0] - 0.5 * f[:, 1]]
    ) + 0.5 * rng.normal(size=(28, 3))
    pre = t < 20
    D = (D - D[pre].mean(axis=0)) / D[pre].std(axis=0, ddof=1)
    y = D @ np.array([0.6, 0.3, 0.1]) + 0.35 * rng.normal(size=28)
    y = (y - y[pre].mean()) / y[pre].std(ddof=1)
    y = y + 1.5 * ~pre
    cols = {"TR": y, "d1": D[:, 0], "d2": D[:, 1], "d3": D[:, 2]}
    return pd.concat(
        [
            pd.DataFrame(
                {"unit": u, "time": t, "y": v, "d": ((u == "TR") & ~pre).astype(int)}
            )
            for u, v in cols.items()
        ]
    )


def main() -> None:
    made = [local_level, survival, regression, mixture, methods, strata, panel]
    for j, make in enumerate(made):
        write(make(np.random.default_rng([20261220, j])), make.__name__)


if __name__ == "__main__":
    main()
