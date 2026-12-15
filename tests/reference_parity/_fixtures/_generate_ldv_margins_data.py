"""Synthetic data shared by the margins / SPost parity fixtures.

Run from this folder: ``python _generate_ldv_margins_data.py`` (numpy
2.x). Writes ``ldv_margins_counts.csv`` (counts with extra zeros),
``ldv_margins_choice.csv`` (long choice data, four alternatives, two of
them correlated), ``ldv_margins_durations.csv`` and
``ldv_margins_frailty.csv`` (censored durations, without and with gamma
heterogeneity).
"""

import numpy as np
import pandas as pd


def counts() -> pd.DataFrame:
    rng = np.random.default_rng(20261214)
    n = 900
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n).round(4),
            "z": rng.normal(size=n).round(4),
            "f": rng.integers(0, 2, n),
            "g": rng.integers(1, 4, n),
        }
    )
    mu = np.exp(0.4 + 0.4 * d.x - 0.3 * d.f + 0.2 * (d.g == 3))
    a = 0.6
    lam = mu * rng.gamma(1 / a, a, n)
    pz = 1 / (1 + np.exp(1 - 0.7 * d.z + 0.5 * d.f))
    d["y"] = np.where(rng.random(n) < pz, 0, rng.poisson(lam))
    return d


def choice() -> pd.DataFrame:
    rng = np.random.default_rng(77)
    n = 400
    names = ["air", "bus", "car", "train"]
    inc = rng.normal(3, 1, n).round(4)
    d = pd.DataFrame({"id": np.repeat(np.arange(1, n + 1), 4), "alt": names * n})
    d["altn"] = np.tile([1, 2, 3, 4], n)
    d["cost"] = (np.tile([4, 1.5, 2, 2.5], n) + rng.normal(0, 0.8, 4 * n)).round(4)
    d["time"] = (np.tile([1, 4, 3, 3.2], n) + rng.normal(0, 0.7, 4 * n)).round(4)
    d["inc"] = np.repeat(inc, 4)
    asc = np.tile([0, 0.2, 0.8, 0.5], n)
    gi = np.tile([0.5, -0.3, 0, 0], n)
    e = rng.gumbel(size=4 * n)
    share = np.repeat(rng.normal(0, 0.8, n), 4) * np.isin(d.alt, ["bus", "train"])
    u = -0.6 * d.cost - 0.5 * d.time + asc + gi * d.inc + share + e
    u = u.to_numpy().reshape(n, 4)
    d["ch"] = (u == u.max(1, keepdims=True)).astype(int).ravel()
    return d


def durations() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 500
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n).round(4),
            "f": rng.integers(0, 2, n),
            "g": rng.integers(1, 4, n),
        }
    )
    noise = np.log(-np.log(rng.random(n))) / 1.4
    t = np.exp(1.2 + 0.4 * d.x - 0.5 * d.f + 0.15 * (d.g == 2) + noise)
    c = rng.uniform(1, 14, n)
    d["t"] = np.maximum(np.minimum(t, c), 0.01).round(5)
    d["died"] = (t <= c).astype(int)
    return d


def frailty() -> pd.DataFrame:
    rng = np.random.default_rng(9)
    n = 1200
    d = pd.DataFrame({"x": rng.normal(size=n).round(4), "f": rng.integers(0, 2, n)})
    a = rng.gamma(1 / 0.8, 0.8, n)
    t = np.exp(1.2 + 0.4 * d.x - 0.5 * d.f + np.log(-np.log(rng.random(n)) / a) / 1.6)
    c = rng.uniform(2, 30, n)
    d["t"] = np.maximum(np.minimum(t, c), 0.01).round(5)
    d["died"] = (t <= c).astype(int)
    return d


if __name__ == "__main__":
    counts().to_csv("ldv_margins_counts.csv", index=False)
    choice().to_csv("ldv_margins_choice.csv", index=False)
    durations().to_csv("ldv_margins_durations.csv", index=False)
    frailty().to_csv("ldv_margins_frailty.csv", index=False)
