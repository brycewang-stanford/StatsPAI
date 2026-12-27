"""Data of ``test_opt27_fixest_R_parity.py``: ``opt27_fixest.csv``.

An unbalanced firm-year panel: firm ids that are not consecutive, industries
that nest the firms, seven singletons, missing values in the outcome and the
regressors, an exactly collinear ``x3`` and shuffled rows.

    python _generate_opt27_fixest_data.py   (from the repository root)
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(270127)
rows = []
firms = rng.choice(np.arange(100, 900), 45, replace=False)
for j, f in enumerate(firms):
    ind = int(f) % 9 * 7 + 3
    yrs = np.sort(rng.choice(np.arange(2001, 2013), rng.integers(1, 11), replace=False))
    a = rng.normal()
    lat = 30 + rng.normal() * 2
    lon = -90 + rng.normal() * 2
    for t in yrs:
        x1 = rng.normal() + 0.4 * a
        x2 = rng.exponential()
        e = rng.normal() * (1 + 0.6 * abs(x1)) + 0.5 * rng.normal()
        y = 1 + 0.7 * x1 - 0.3 * x2 + a + 0.05 * (t - 2001) + e
        mu = np.exp(0.2 + 0.35 * x1 - 0.2 * x2 + 0.3 * a)
        c = rng.poisson(mu * rng.gamma(2, 0.5))
        b = int(
            rng.uniform() < 1 / (1 + np.exp(-(0.3 + 0.6 * x1 - 0.3 * x2 + 0.5 * a)))
        )
        rows.append(
            (
                int(f),
                ind,
                int(t),
                y,
                c,
                b,
                x1,
                x2,
                round(rng.uniform(0.2, 4), 3),
                lat,
                lon,
            )
        )
d = pd.DataFrame(rows, columns="firm ind year y c b x1 x2 w lat lon".split())
d["x3"] = 2 * d.x1 - d.x2  # exact collinear
for col, k in (("x1", 5), ("y", 4), ("x2", 3)):
    d.loc[rng.choice(len(d), k, replace=False), col] = np.nan
d["x3"] = 2 * d.x1 - d.x2
d = d.sample(frac=1, random_state=3).reset_index(drop=True)
d.to_csv(
    "tests/reference_parity/_fixtures/opt27_fixest.csv",
    index=False,
    float_format="%.17g",
    lineterminator="\n",
)
print(
    d.shape,
    d.firm.nunique(),
    d.ind.nunique(),
    d.year.nunique(),
    (d.groupby("firm").size() == 1).sum(),
)
