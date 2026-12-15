"""Designs for ``_generate_stata_collinear.do`` (synthetic, 150 rows).

Collinear sets whose members keep different sums of squares, so that the
column Stata omits is not settled by rounding; one near-collinear column on
each side of the 1e-9 tolerance of ``regress``; a dummy-variable trap with
uneven groups.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(914)
    n = 150
    df = pd.DataFrame({"x1": rng.integers(-50, 50, n)})
    for j in (2, 3, 4):
        df[f"x{j}"] = rng.integers(-50, 50, n)
    df["s1"] = 3 * df.x1 - 7 * df.x2
    df["s2"] = 2 * df.x3 + 5 * df.x4 - 3 * df.x1
    df["s3"] = 4 * df.x2 - 6 * df.x4
    df["tiny"] = (2 * df.x2 + 3 * df.x3) / 1024  # exact in binary
    g = rng.choice(4, size=n, p=[0.1, 0.45, 0.25, 0.2])
    for j in range(4):
        df[f"g{j}"] = (g == j).astype(int)
    # what x1 and x2 do not explain of a draw, scaled so that x2 keeps
    # 4e-9 (near_in) and 2.5e-10 (near_out) of its sum of squares
    Z = np.column_stack([np.ones(n), df.x1, df.x2])
    e = rng.normal(size=n)
    r = e - Z @ np.linalg.lstsq(Z, e, rcond=None)[0]
    r *= np.sqrt(((df.x2 - df.x2.mean()) ** 2).sum() / (r @ r))
    df["near_in"] = df.x1 + 2 * df.x2 + 2 * np.sqrt(4e-9) * r
    df["near_out"] = df.x1 + 2 * df.x2 + 2 * np.sqrt(2.5e-10) * r
    df["w"] = rng.integers(1, 6, n)
    df["c"] = rng.integers(1, 31, n)
    df["d"] = np.round(0.02 * df.x1 + rng.normal(size=n), 4)
    df["y"] = np.round(0.5 * df.d + 0.01 * df.x2 + rng.normal(size=n), 4)
    df.to_csv(HERE / "stata_collinear_data.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
