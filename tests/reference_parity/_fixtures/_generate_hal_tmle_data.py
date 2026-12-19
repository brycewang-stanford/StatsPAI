"""Data for ``test_hal_tmle_R_parity.py`` (written once, read by both sides).

``hal_tmle_data.csv``, n = 200: three covariates rounded to three decimals,
a confounded binary treatment and a continuous outcome with a smooth and a
step component (true additive effect 0.8).

    python tests/reference_parity/_fixtures/_generate_hal_tmle_data.py
    R_LIBS=~/.statspai-rlib-pc-forest2 Rscript \
        tests/reference_parity/_fixtures/_generate_hal_tmle_R.R
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "hal_tmle_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261221)
    n = 200
    x1, x2, x3 = (np.round(rng.normal(size=n), 3) for _ in range(3))
    ps = 1 / (1 + np.exp(-(0.5 * x1 + 0.3 * x2)))
    d = (rng.uniform(size=n) < ps).astype(int)
    y = 1.0 + 0.8 * d + np.sin(2 * x1) + 0.5 * (x2 > 0) + 0.5 * rng.normal(size=n)
    df = pd.DataFrame(dict(y=np.round(y, 4), d=d, x1=x1, x2=x2, x3=x3))
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
