"""Write mte_mtefe.csv for tests/reference_parity/test_mte_mtefe_parity.py.

1,500 rows from a generalised Roy model with a logistic first stage, two
instruments (one continuous and bounded, one with three values) and a
marginal treatment effect that falls and then flattens in the resistance
to treatment. No covariates: with covariates Stata's ``mtefe`` restricts
the model to be additively separable, which ``sp.mte`` does not.

The column ``balanced`` marks a subsample with exactly as many treated as
untreated rows (the surplus of the larger arm is dropped from the end of
the file). On it a degrees-of-freedom factor computed by arm equals the
pooled one, so robust standard errors can be compared without conversion.

Values are rounded to six decimals. Run once: ``python _generate_mte_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    rng = np.random.default_rng(20261222)
    n = 1500
    z1 = rng.uniform(-2, 2, size=n)
    z2 = rng.integers(0, 3, size=n).astype(float)
    v = rng.uniform(size=n)
    p = 1 / (1 + np.exp(-(0.1 + 0.8 * z1 + 0.5 * (z2 - 1))))
    d = (v < p).astype(int)
    y0 = 0.5 + 0.8 * v + 0.7 * rng.normal(size=n)
    y1 = y0 + 1.8 - 2.6 * v + 1.2 * v**2
    y = np.where(d == 1, y1, y0)
    df = pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2}).round(6)
    surplus = int(abs(2 * d.sum() - n))
    larger = 1 if 2 * d.sum() > n else 0
    drop = df.index[df["d"] == larger][-surplus:] if surplus else []
    df["balanced"] = 1
    df.loc[drop, "balanced"] = 0
    df.to_csv(HERE / "mte_mtefe.csv", index=False, lineterminator="\n")
