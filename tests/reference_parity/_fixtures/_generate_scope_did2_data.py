"""Data for the DiD / RD / meta-learner option rows of ``scope_did2_*``.

Writes ``scope_did2_two_period.csv`` (two-period panel, 480 units, a weight
constant within unit, 24 clusters), ``scope_did2_learner.csv`` (cross-section
with folds nested in clusters and folds over rows), ``scope_did2_rd.csv``
(running variable with a fuzzy treatment, a covariate and clusters, a few of
them missing) and
``scope_did2_bacon.csv`` (staggered panel, always-treated units, two units with
a missing year). Numbers are rounded to six decimals, so R, Stata and pandas
parse the same values.

    python tests/reference_parity/_fixtures/_generate_scope_did2_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent


def two_period() -> pd.DataFrame:
    rng = np.random.default_rng(20261223)
    n = 480
    cl = np.arange(n) % 24
    x1, x2 = rng.normal(size=(2, n))
    shock = rng.normal(0, 0.4, size=(24, 2))
    treat = rng.binomial(1, 1 / (1 + np.exp(-(0.2 + 0.5 * x1 - 0.3 * x2))))
    sub = rng.binomial(1, 1 / (1 + np.exp(-(0.1 + 0.4 * x2))))
    w = rng.uniform(0.3, 4.0, n)
    a = rng.normal(size=n)
    rows = []
    for t in (0, 1):
        y = (
            1 + a + 0.5 * x1 + 0.4 * treat + 0.3 * sub + shock[cl, t]
            + t * (0.6 + 0.4 * x1 + 0.2 * x2 * sub + 0.3 * treat)
            + 1.2 * t * treat * sub
            + rng.normal(0, 0.7 + 0.3 * treat, n)
        )  # fmt: skip
        rows.append(
            pd.DataFrame(
                dict(id=np.arange(1, n + 1), post=t, treat=treat, sub=sub)
            ).assign(x1=x1, x2=x2, w=w, cl=cl + 1, y=y)
        )
    return pd.concat(rows).sort_values(["id", "post"])


def _kfold(n: int) -> np.ndarray:
    out = np.empty(n, dtype=int)
    split = KFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n))
    for k, (_, test) in enumerate(split):
        out[test] = k
    return out


def learner() -> pd.DataFrame:
    rng = np.random.default_rng(71)
    n = 900
    g = np.arange(n) % 45
    x1, x2, x3 = rng.normal(size=(3, n))
    d = rng.binomial(1, 1 / (1 + np.exp(-(0.2 + 0.6 * x1 - 0.4 * x2))))
    a = 0.5 + 0.7 * x1 + 0.3 * x3 + rng.normal(size=n)
    u = rng.normal(0, 0.5, 45)[g]
    e = rng.normal(size=n)
    y = 1 + x1 + 0.5 * x2 + (1 + 0.5 * x2) * d + u + e
    yc = 1 + x1 + 0.5 * x2 + (1 + 0.5 * x2) * a + u + e
    w = rng.uniform(0.3, 3.0, n)
    # The partitions sp.metalearner draws by default: over whole clusters
    # with cluster= (``fold``), over rows without it (``fold_row``).
    fold = _kfold(45)[g]
    return pd.DataFrame(
        dict(x1=x1, x2=x2, x3=x3, d=d, a=a, y=y, yc=yc, w=w, g=g, fold=fold)
    ).assign(fold_row=_kfold(n))


def rd() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 1500
    x = 2 * rng.beta(2, 3, n) - 0.9
    z = 0.4 * x + rng.normal(0, 0.5, n)
    d = rng.binomial(1, np.where(x >= 0, 0.85, 0.12))
    g = rng.integers(0, 60, n).astype(float)
    y = 0.5 * x - 0.8 * x**2 + 0.9 * d + 0.5 * z + rng.normal(0, 0.1, 60)[g.astype(int)]
    y = y + rng.normal(0, 0.4, n) * (1 + 0.5 * np.abs(x))
    miss = g.copy()
    miss[::50] = np.nan
    return pd.DataFrame(dict(y=y, x=x, z=z, d=d, g=g, gmiss=miss, xm=np.round(x, 2)))


def bacon() -> pd.DataFrame:
    rng = np.random.default_rng(9)
    rows = []
    for i in range(1, 81):
        first = [1, 4, 6, 8, 99][i % 5]
        a, w = rng.normal(), rng.uniform(0.5, 3)
        for t in range(1, 11):
            d = int(t >= first)
            y = a + 0.1 * t + d * (0.5 + 0.15 * (t - first)) + rng.normal(0, 0.5)
            if (i, t) in {(7, 5), (11, 9)}:
                continue
            rows.append(dict(id=i, t=t, first=first, d=d, y=y, w=w))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, make in dict(
        two_period=two_period, learner=learner, rd=rd, bacon=bacon
    ).items():
        make().round(6).to_csv(HERE / f"scope_did2_{name}.csv", index=False)
