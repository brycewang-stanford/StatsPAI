"""Simulated data for ``_generate_erm_Stata.do``: one CSV, ``erm.csv``.

Errors of the outcome, the continuous endogenous covariate ``w``, the
treatment and the selection rule are jointly normal. Run from the repository
root: python tests/reference_parity/_fixtures/_generate_erm_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "erm.csv"


def main() -> None:
    rng = np.random.default_rng(18)
    n = 900
    C = np.array([[1, 0.5, 0.4, 0.4], [0.5, 1, 0.2, 0.25], [0.4, 0.2, 1, 0.15]])
    C = np.vstack([C, [0.4, 0.25, 0.15, 1]])
    e = rng.multivariate_normal(np.zeros(4), C, size=n)
    x1, x2, z1, z2, z3 = np.round(rng.normal(size=(5, n)), 3)
    w = np.round(0.5 + 0.6 * x1 + 0.8 * z1 + 1.2 * e[:, 1], 4)
    tstar = 0.2 + 0.5 * x1 + 0.9 * z2 + e[:, 2]
    s = (0.6 + 0.4 * x2 + 0.8 * z3 + e[:, 3] > 0).astype(int)
    t = (tstar > 0).astype(int)
    base = 0.5 * x1 - 0.4 * x2
    ya = 1 + base + 0.7 * w + 1.5 * e[:, 0]
    yb = 1 + base + (0.8 + 0.3 * x1) * t + 1.5 * e[:, 0]
    star_w = 0.1 + base + 0.5 * w + e[:, 0]
    star_t = 0.1 + base + (0.8 + 0.3 * x1) * t + e[:, 0]
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "z1": z1,
            "z2": z2,
            "z3": z3,
            "g": np.arange(n) // 15,
            "w": w,
            "t": t,
            "t3": np.digitize(tstar, [-0.5, 0.7]),
            "s": s,
            "ya": np.round(ya, 4),
            "yb": np.round(yb, 4),
            "ysel": np.round(np.where(s == 1, ya, np.nan), 4),
            "p1": (star_w > 0).astype(int),
            "p2": (star_t > 0).astype(int),
            "o1": np.digitize(star_w, [-0.4, 0.9]) + 1,
            "o2": np.digitize(star_t, [-0.4, 0.9]) + 1,
            "lo": np.where(ya < -1.5, np.nan, np.floor(ya)),
            "hi": np.where(ya > 4, np.nan, np.floor(ya) + 1),
        }
    )
    df["p1s"] = df.p1.where(df.s == 1)
    df.to_csv(OUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
