"""Data of ``_generate_opt27_panel_absorb.R`` / ``.do``: made to hurt.

Unbalanced, non-consecutive ids and years, missing values, two firms with one
row (one of them alone in its region, so that a cluster disappears with it),
zero weights, a regressor collinear with the others and the firm effects.

python tests/reference_parity/_fixtures/_generate_opt27_panel_absorb_data.py
"""

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
FIRMS = [3, 7, 8, 20, 21, 22, 35, 41, 57, 58, 90, 91]
FIRMS += [92, 130, 131, 200, 201, 202, 203, 310, 311, 400, 402, 404]
YEARS = [1998, 1999, 2001, 2002, 2003, 2006, 2007, 2009]


def main() -> None:
    rng = np.random.default_rng(2712)
    rows = []
    for j, firm in enumerate(FIRMS):
        region = [11, 12, 15, 19, 30, 44][j % 6]
        a = rng.normal()
        rows += [(firm, t, region, a) for t in YEARS if rng.random() >= 0.25]
    rows += [(999, 2001, 77, 0.4), (998, 2003, 30, 0.1)]
    d = pd.DataFrame(rows, columns=["firm", "year", "region", "a"])
    n = len(d)
    d["x1"] = rng.normal(size=n) + 0.5 * d.a
    d["x2"] = rng.normal(size=n) + 0.3 * d.x1
    d["w"] = np.round(rng.uniform(0.3, 4, n), 3)
    d["w0"] = d.w.where(d.index % 9 != 0, 0.0)
    d["y"] = 1 + 0.5 * d.x1 - 0.3 * d.x2 + d.a + 0.05 * (d.year - 2000)
    d["y"] += rng.normal(size=n) * (1 + 0.5 * np.abs(d.x1))
    d["e"] = rng.normal(size=n)
    rank = d.firm.rank(method="dense")
    d["g0"] = rank - rank.mean()
    d.loc[[5, 40], "x2"] = np.nan
    d.loc[[9], "w"] = np.nan
    d.loc[[60], "y"] = np.nan
    d = d.drop(columns="a").round(12)
    # exact in x1, x2 and the firm effects, up to rounding
    d["x3"] = 2 * d.x1 - d.x2 + 0.37 * rank
    d["x4"] = 2 * d.x1 - d.x2
    d.to_csv(HERE / "opt27_panel_absorb.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
