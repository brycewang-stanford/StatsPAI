"""Panels for ``sp.lp_did(one_off=True)``: shocks that last one period.

A quarter of the units are never hit. The others are hit one to four times at
random dates from period 1 on, so shocks fall inside the stabilization window
of an earlier one and some fall in two consecutive periods. The effect peaks
in the period after the shock and fades over three. ``lp_did_one_off_gaps``
is the same panel with about six percent of the rows removed.

    python tests/reference_parity/_fixtures/_generate_lp_did_one_off_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PROFILE = [1.0, 2.0, 1.0, 0.5]


def build() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    n_units, T = 200, 30
    rows = []
    for i in range(1, n_units + 1):
        d = np.zeros(T + 1, dtype=int)  # 1-based periods
        if rng.random() > 0.25:
            hits = rng.choice(np.arange(1, T + 1), size=int(rng.integers(1, 5)))
            d[hits] = 1
            if rng.random() < 0.15:
                d[min(int(hits[0]) + 1, T)] = 1
        alpha = float(rng.normal())
        for t in range(1, T + 1):
            effect = sum(b * d[t - k] for k, b in enumerate(PROFILE) if t - k >= 1)
            y = alpha + 0.2 * t + effect + float(rng.normal(0.0, 0.6))
            rows.append({"unit": i, "time": t, "d": int(d[t]), "y": y})
    return pd.DataFrame(rows)


def main() -> None:
    df = build()
    df.to_csv(HERE / "lp_did_one_off_panel.csv", index=False, float_format="%.17g")
    keep = np.random.default_rng(20261221).random(len(df)) > 0.06
    df[keep].to_csv(HERE / "lp_did_one_off_gaps.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
