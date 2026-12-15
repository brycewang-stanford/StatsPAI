"""Synthetic data for the Bayesian choice, mixture and hierarchical checks.

Run from the repository root; writes the CSV files that
``_generate_bayes_choice.R`` and ``_generate_bayes_choice.do`` read and the
tests use. All data are simulated here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(HERE / f"bayes_choice_{name}.csv", index=False, float_format="%.6g")


def pick(u: np.ndarray, J: int) -> np.ndarray:
    u = u.reshape(-1, J)
    return (u == u.max(axis=1, keepdims=True)).astype(int).ravel()


def panel(rng: np.random.Generator) -> pd.DataFrame:
    """80 people, 6 choices among three brands."""
    N, T, J = 80, 6, 3
    z = rng.normal(size=N).round(2)
    z = (z - z.mean()).round(6)
    b = np.column_stack([-1.2 + 0.4 * z, 0.8 - 0.2 * z])
    b += rng.normal(size=(N, 2)) @ np.linalg.cholesky([[0.6, 0.2], [0.2, 0.4]]).T
    d = pd.DataFrame(
        {
            "person": np.repeat(np.arange(N), T * J),
            "case": np.repeat(np.arange(N * T), J),
            "brand": np.tile([1, 2, 3], N * T),
            "price": rng.normal(size=N * T * J).round(3),
            "feat": rng.binomial(1, 0.4, N * T * J),
            "z": np.repeat(z, T * J),
        }
    )
    who = d["person"].to_numpy()
    v = b[who, 0] * d["price"] + b[who, 1] * d["feat"]
    v = v + np.tile([0.0, 0.3, -0.3], N * T)
    d["choice"] = pick(v.to_numpy() + rng.gumbel(size=len(d)), J)
    return d


def mixture(rng: np.random.Generator) -> pd.DataFrame:
    n = 90
    k = np.repeat([0, 1], [50, 40])
    mean = np.array([[-1.0, 0.5], [1.5, 1.5]])[k]
    x = mean + rng.normal(size=(n, 2)) @ np.array([[0.7, 0.3], [0.0, 0.6]])
    return pd.DataFrame(x.round(4), columns=["x1", "x2"])


def iv(rng: np.random.Generator) -> pd.DataFrame:
    n = 150
    L = np.linalg.cholesky(0.6 * np.array([[1.0, 0.6], [0.6, 1.0]]))
    e = 0.4 * (np.exp(rng.normal(size=(n, 2)) @ L.T + 1.0) - np.exp(1.3))
    z, w = rng.normal(size=(n, 2)), rng.normal(size=n)
    d = z @ [0.8, 0.5] + 0.3 * w + e[:, 0]
    y = 1.0 + 0.7 * d - 0.5 * w + e[:, 1]
    out = pd.DataFrame({"y": y, "d": d, "w": w, "z1": z[:, 0], "z2": z[:, 1]})
    return out.round(4)


def ratings(rng: np.random.Generator) -> pd.DataFrame:
    n, p, k = 100, 5, 7
    tau, sig = rng.normal(0, 1.1, n), np.exp(rng.normal(0.1, 0.35, n))
    S = np.full((p, p), 0.3) + 0.7 * np.eye(p)
    y = np.array([3.0, 3.5, 4.0, 4.5, 5.0]) + tau[:, None]
    y = y + sig[:, None] * (rng.normal(size=(n, p)) @ np.linalg.cholesky(S).T)
    x = np.clip(np.round(y), 1, k).astype(int)
    return pd.DataFrame(x, columns=[f"q{j + 1}" for j in range(p)])


def groups(rng: np.random.Generator) -> pd.DataFrame:
    """25 groups of 8 with own error variances; a count and a binary."""
    G, m = 25, 8
    g = np.repeat(np.arange(G), m)
    z = rng.normal(size=G).round(3)
    z = (z - z.mean()).round(6)
    b = np.column_stack([1.0 + 0.5 * z, -0.5 + 0.3 * z])
    b += rng.normal(size=(G, 2)) @ np.linalg.cholesky([[0.5, 0.1], [0.1, 0.3]]).T
    s = np.sqrt(1.0 / rng.gamma(3.0, 1.0 / 2.0, G))
    x = rng.normal(size=G * m)
    eta = b[g, 0] + b[g, 1] * x
    out = pd.DataFrame({"g": g, "x": x.round(4), "z": z[g]})
    out["y"] = (eta + s[g] * rng.normal(size=G * m)).round(4)
    out["count"] = rng.poisson(np.exp(0.5 * eta + 0.4 * rng.normal(size=G * m)))
    out["yes"] = (eta + rng.logistic(size=G * m) > 0).astype(int)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(20261214)
    save(panel(rng), "panel")
    save(mixture(rng), "mixture")
    save(iv(rng), "iv")
    save(ratings(rng), "ratings")
    save(groups(rng), "groups")
