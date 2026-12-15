"""Simulated data for ``_generate_latent_models_Stata.do``: ``latent_models.csv``.

160 panels of five rows, sorted by panel (Stata's ``xtheckman`` needs the
sort, see the .do file). Run from the repository root:
python tests/reference_parity/_fixtures/_generate_latent_models_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "latent_models.csv"


def main() -> None:
    rng = np.random.default_rng(23)
    n, t = 800, 5
    ident = np.repeat(np.arange(n // t), t)
    x, z, w = np.round(rng.normal(size=(3, n)), 3)
    # random effects and errors of the panel selection model
    re = rng.multivariate_normal([0, 0], [[0.6, 0.35], [0.35, 0.7]], size=n // t)
    e = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=n)
    s = (0.3 + 0.5 * x + 0.8 * z + re[ident, 1] + e[:, 1] > 0).astype(int)
    y = 1 + 0.5 * x - 0.3 * w + re[ident, 0] + 1.2 * e[:, 0]
    # one latent variable per row
    u = rng.normal(size=n)
    logis = rng.logistic(size=(2, n))
    y1 = u + rng.normal(size=n)
    y2 = 0.4 + 0.8 * u + rng.normal(size=n)
    y3 = (0.2 + 1.2 * u + logis[0] > 0).astype(int)
    y4 = np.digitize(1.1 * u + logis[1], [-1.0, 1.2])
    d = (0.4 * x + 0.8 * z + u + rng.normal(size=n) > 0).astype(int)
    cnt = rng.poisson(np.exp(0.1 + 0.4 * x + 0.4 * d + 0.5 * u))
    # correlated random intercepts of a count and a binary response
    a, a2 = rng.normal(size=(2, n // t))[:, ident]
    c1 = rng.poisson(np.exp(0.2 + 0.4 * x + 0.5 * a))
    b1 = (0.1 + 0.5 * z + 0.8 * a + 0.8 * a2 + rng.logistic(size=n) > 0).astype(int)
    # three-way treatment with correlated unobservables
    l1, l2 = rng.normal(size=(2, n))
    g = rng.gumbel(size=(3, n))
    V = np.vstack([g[0], -0.2 + 0.5 * x + 2 * z + l1 + g[1], 0.1 + 2 * w + l2 + g[2]])
    m = V.argmax(axis=0)
    mu = np.exp(0.3 + 0.3 * x + 0.5 * (m == 1) - 0.4 * (m == 2) + 0.5 * l1 - 0.3 * l2)
    visits = rng.poisson(mu * rng.gamma(2.0, 0.5, size=n))
    cost = np.round(mu * rng.gamma(2.0, 0.5, size=n) + 0.005, 4)
    hit = 0.3 * x + 0.8 * (m == 1) - 0.5 * (m == 2) + 0.6 * l1 - 0.5 * l2
    score = np.round(1 + hit + rng.normal(size=n), 4)
    # two counts with two latent classes
    cl = rng.random(n) < 0.35
    h1, h2 = rng.gamma(2.0, 0.5, size=(2, n))
    k1 = rng.poisson(h1 * np.exp(np.where(cl, 2.2 + 0.2 * x, 0.3 + 0.5 * x)))
    k2 = rng.poisson(h2 * np.exp(np.where(cl, 1.6 - 0.3 * x, 0.2 * x)))
    pd.DataFrame(
        {
            "id": ident,
            "g": ident // 4,
            "x": x,
            "z": z,
            "w": w,
            "s": s,
            "y": np.round(np.where(s == 1, y, np.nan), 4),
            "y1": np.round(y1, 4),
            "y2": np.round(y2, 4),
            "y3": y3,
            "y4": y4,
            "d": d,
            "cnt": cnt,
            "c1": c1,
            "b1": b1,
            "m": m,
            "visits": visits,
            "cost": cost,
            "score": score,
            "k1": k1,
            "k2": k2,
        }
    ).to_csv(OUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
