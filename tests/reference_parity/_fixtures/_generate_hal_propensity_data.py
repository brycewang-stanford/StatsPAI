"""Data for ``test_hal_propensity_R_parity.py``.

``hal_propensity_data.csv``, n = 260 with 250 complete rows: covariates with
ties (one decimal), five levels and two levels, a quarter treated, a
continuous outcome. ``given`` is an unbalanced partition for the penalty
search; ``drawn`` holds the folds that ``sp.hal_tmle(C_propensity=None)``
draws on the complete rows (-1 on the others).

    python tests/reference_parity/_fixtures/_generate_hal_propensity_data.py
    R_LIBS=~/.cache/statspai-refs/Rlib Rscript \
        tests/reference_parity/_fixtures/_generate_hal_propensity_R.R
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

OUT = pathlib.Path(__file__).parent / "hal_propensity_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261229)
    n = 260
    x1 = np.round(rng.normal(size=n), 1)
    x2 = rng.integers(0, 5, n)
    x3 = rng.integers(0, 2, n)
    x4 = np.round(rng.gamma(2.0, size=n), 3)
    index = -1.7 + 1.1 * (x1 > 0.3) + 0.4 * x2 * x3 - 0.3 * x4
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-index))).astype(int)
    y = np.round(1 + 0.8 * d + np.sin(2 * x1) + 0.2 * x2 + rng.normal(size=n), 4)
    df = pd.DataFrame(dict(y=y, d=d, x1=x1, x2=x2, x3=x3, x4=x4))
    df.loc[rng.choice(n, 10, replace=False), "x1"] = np.nan
    df["given"] = rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])
    df["drawn"] = -1
    full = np.flatnonzero(df["x1"].notna())
    a = df["d"].to_numpy()[full]
    split = StratifiedKFold(5, shuffle=True, random_state=42).split(a, a)
    for k, (_, held_out) in enumerate(split):
        df.loc[full[held_out], "drawn"] = k
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.name}: {len(full)} complete rows, {a.mean():.3f} treated")


if __name__ == "__main__":
    main()
