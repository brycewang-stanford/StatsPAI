"""Data for tests/reference_parity/test_mhbounds_parity.py.

A stratified sample with a 0/1 outcome and treatment, plus the columns the
options of Stata ``rmhbounds`` read: integer weights, a weight with zeros,
two support indicators and an outcome with missing values. All columns are
integers (or empty), so every reader gets the same values.

Run from the repository root:
    python tests/reference_parity/_fixtures/_generate_mhbounds_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(11)
    n = 400
    s = rng.integers(1, 9, size=n)
    d = (rng.uniform(size=n) < 0.25 + 0.05 * (s % 3)).astype(int)
    y = (rng.uniform(size=n) < 0.3 + 0.04 * s + 0.15 * d).astype(int)
    w = np.where(d == 1, 1, rng.integers(1, 4, size=n))
    df = pd.DataFrame({"y": y, "d": d, "s": s, "w": w, "one": 1, "sup": 1})
    i = np.arange(1, n + 1)
    df["sup2"] = (i % 5 > 0).astype(int)
    df["w2"] = np.where(i % 7 == 0, 0, df["w"])
    df["yy"] = df["y"].astype("Int64")
    df.loc[:2, "yy"] = pd.NA
    # matched pairs: one treated and one control per pair
    pair = np.repeat(np.arange(1, 121), 2)
    dp = np.tile([1, 0], 120)
    yp = (rng.uniform(size=240) < 0.35 + 0.2 * dp).astype(int)
    here = Path(__file__).parent
    df.to_csv(here / "mhbounds_data.csv", index=False)
    pd.DataFrame({"pair": pair, "d": dp, "y": yp}).to_csv(
        here / "mhbounds_pairs.csv", index=False
    )


if __name__ == "__main__":
    main()
