"""Data for the RD / bunching parity closure fixtures (2026-12-20).

Three files, each read as the same bytes by StatsPAI and by R / Stata:

* ``rd_closure.csv``: 1,500 units with a continuous score ``x`` (cutoff 0),
  a jump of 0.6 in ``y``, eight covariates (``z1`` shifts the outcome,
  ``z2`` is correlated with the score, the rest are noise), a second score
  ``x2``, a neighbour score ``xn`` and ``fold``, the five-fold split that
  scikit-learn's ``KFold(5, shuffle=True, random_state=0)`` draws.
* ``rd_closure_time.csv``: a daily series of 400 points with AR(1) errors
  and a level shift of 1.5 at ``t = 200.5``.
* ``bunching_closure.csv``: 12,000 earnings draws with excess mass just
  below a threshold at 10,000 and missing mass above it.

    python tests/reference_parity/_fixtures/_generate_rd_closure_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def _rd() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    n = 1500
    x = rng.uniform(-1, 1, n)
    z = rng.normal(size=(n, 8))
    z[:, 1] = 0.4 * x + z[:, 1]
    above = (x >= 0).astype(float)
    y = (
        0.6 * above
        + 0.8 * x
        - 0.5 * x**2
        + 0.3 * above * x
        + 0.7 * z[:, 0]
        + 0.2 * z[:, 1]
        + rng.normal(scale=0.4 + 0.2 * np.abs(x), size=n)
    )
    x2 = rng.uniform(-1, 1, n)
    xn = 0.3 * x + rng.uniform(-0.7, 0.7, n)
    df = pd.DataFrame({"y": y, "x": x})
    for j in range(8):
        df[f"z{j + 1}"] = z[:, j]
    df["x2"] = x2
    df["xn"] = xn
    df["y2"] = (
        0.8 * ((x >= 0) & (x2 >= 0))
        + 0.5 * x
        + 0.3 * x2
        + rng.normal(scale=0.3, size=n)
    )
    # The folds sp.rd_flex(n_folds=5, random_state=0) draws, written out so
    # that R cross-fits on the same split.
    from sklearn.model_selection import KFold

    fold = np.empty(n, dtype=int)
    for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=0).split(x)):
        fold[test] = k
    df["fold"] = fold
    return df


def _time() -> pd.DataFrame:
    rng = np.random.default_rng(20261221)
    n = 400
    t = np.arange(1, n + 1, dtype=float)
    e = np.zeros(n)
    eps = rng.normal(scale=0.6, size=n)
    for i in range(1, n):
        e[i] = 0.5 * e[i - 1] + eps[i]
    y = 2.0 + 0.004 * (t - 200.5) + 1.5 * (t > 200.5) + e
    return pd.DataFrame({"t": t, "y": y})


def _bunching() -> pd.DataFrame:
    rng = np.random.default_rng(20261222)
    z = rng.gamma(shape=6.0, scale=1900.0, size=12000)
    move = (z > 10000) & (z <= 10900) & (rng.uniform(size=z.size) < 0.6)
    z[move] = 10000 - rng.uniform(0, 240, move.sum())
    return pd.DataFrame({"earn": z})


def main() -> None:
    for name, frame in (
        ("rd_closure.csv", _rd()),
        ("rd_closure_time.csv", _time()),
        ("bunching_closure.csv", _bunching()),
    ):
        frame.to_csv(HERE / name, index=False, float_format="%.17g")
        print(f"wrote {HERE / name} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
