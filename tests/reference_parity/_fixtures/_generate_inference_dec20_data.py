"""Data for the classic-inference comparisons of the 2026-12-20 parity round.

Writes three files that R, Stata and the tests read as the same bytes:

* ``inference_dec20.csv`` (240 rows): a small experiment with groups.

  - ``y`` outcome (skewed), ``y2`` a second measurement of the same unit
    (paired with ``y``), ``x``, ``w`` covariates;
  - ``d`` 0 / 1 treatment, completely randomized; ``b`` a second 0 / 1
    variable associated with ``d``;
  - ``g`` 12 groups of unequal size; ``dc`` a treatment assigned to whole
    groups; ``blk`` 4 blocks and ``db`` a treatment randomized within them;
  - ``r3`` (3 levels) and ``c4`` (4 levels) for an r x c table.

* ``inference_dec20_ppi.csv`` (460 rows): ``lab`` = 1 for the 60 labelled
  rows, ``x1``, ``x2``, the outcome ``y`` (empty on unlabelled rows) and the
  prediction ``f`` on every row.

* ``inference_dec20_target.csv`` (300 rows): ``x`` and ``w`` in a target
  population whose covariates are shifted away from the experiment's.

Every value is rounded to six decimals before it is written, so the text is
exact in decimal and no program has to guess a seventeenth digit.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_inference_dec20_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def experiment() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    sizes = np.array([8, 12, 15, 17, 18, 20, 21, 22, 24, 25, 28, 30])
    assert sizes.sum() == 240
    g = np.repeat(np.arange(1, 13), sizes)
    n = len(g)
    u = rng.normal(0.0, 0.7, 12)[g - 1]
    x = rng.normal(size=n) + 0.5 * u
    w = rng.normal(size=n) + 0.6 * rng.normal(0.0, 1.0, 12)[g - 1]
    d = rng.permutation(np.repeat([0, 1], [130, 110]))
    b = (rng.uniform(size=n) < 0.35 + 0.25 * d).astype(int)
    dc = np.isin(g, [2, 3, 6, 9, 10, 12]).astype(int)
    blk = np.arange(n) % 4 + 1
    db = np.zeros(n, dtype=int)
    for k, share in zip(range(1, 5), (0.3, 0.4, 0.5, 0.6)):
        rows = np.flatnonzero(blk == k)
        take = rng.permutation(rows)[: int(round(share * len(rows)))]
        db[take] = 1
    e = rng.gamma(2.0, 1.0, n) - 2.0
    y = 1 + 0.6 * d + 0.4 * dc + 0.3 * db + 0.8 * x - 0.5 * w + u + e
    y2 = y - 0.25 + rng.normal(0.0, 0.8, n)
    r3 = rng.integers(1, 4, n)
    c4 = np.clip(r3 + rng.integers(0, 3, n) - (rng.uniform(size=n) < 0.3), 1, 4)
    return pd.DataFrame(
        {
            "y": np.round(y, 6),
            "y2": np.round(y2, 6),
            "x": np.round(x, 6),
            "w": np.round(w, 6),
            "d": d,
            "b": b,
            "g": g,
            "dc": dc,
            "blk": blk,
            "db": db,
            "r3": r3,
            "c4": c4.astype(int),
        }
    )


def ppi() -> pd.DataFrame:
    rng = np.random.default_rng(20261221)
    n, big = 60, 400
    x1 = rng.normal(size=n + big)
    x2 = rng.uniform(-1, 1, n + big)
    y = 1 + 1.5 * x1 - 0.7 * x2 + rng.normal(size=n + big)
    f = 0.2 + 0.9 * y + rng.normal(0.0, 0.6, n + big)
    lab = np.repeat([1, 0], [n, big])
    out = pd.DataFrame(
        {
            "lab": lab,
            "x1": np.round(x1, 6),
            "x2": np.round(x2, 6),
            "y": np.round(y, 6),
            "f": np.round(f, 6),
        }
    )
    out.loc[out["lab"] == 0, "y"] = np.nan
    return out


def target() -> pd.DataFrame:
    rng = np.random.default_rng(20261222)
    x = rng.normal(0.5, 1.1, 300)
    w = rng.normal(-0.4, 0.9, 300) + 0.2 * x
    return pd.DataFrame({"x": np.round(x, 6), "w": np.round(w, 6)})


if __name__ == "__main__":
    experiment().to_csv(HERE / "inference_dec20.csv", index=False)
    ppi().to_csv(HERE / "inference_dec20_ppi.csv", index=False)
    target().to_csv(HERE / "inference_dec20_target.csv", index=False)
