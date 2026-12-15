"""Synthetic data for the multi-level GLMM parity tests (numpy only).

Rows: occasions in subjects (``sub``) in clusters (``cl``) in regions
(``reg``, a coarser clustering column without a random effect), crossed with
raters (``rater``).  Run: python _generate_glmm_multilevel_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
rows = []
rater_eff = rng.normal(0, 0.6, 9)
for cl in range(1, 31):
    u, ux = rng.normal(0, [0.8, 0.3])
    for sub in range(1, 1 + rng.integers(2, 6)):
        v = rng.normal(0, 0.9)
        grp = int(rng.integers(0, 2))
        for occ in range(1, 1 + rng.integers(2, 7)):
            x = round(rng.normal(), 3)
            w = round(rng.uniform(-1, 1), 3)
            f = int(rng.integers(1, 4))
            rater = int(rng.integers(1, 10))
            lin = 0.2 + 0.6 * x + 0.4 * grp - 0.3 * (f == 2) + 0.5 * (f == 3)
            eta = lin + u + ux * x + v
            etac = lin + u + rater_eff[rater - 1]
            rows.append(
                dict(
                    reg=(cl - 1) // 3 + 1,
                    cl=cl,
                    sub=sub,
                    occ=occ,
                    rater=rater,
                    x=x,
                    w=w,
                    grp=grp,
                    f=f,
                    ybin=int(rng.uniform() < 1 / (1 + np.exp(-eta))),
                    ycr=int(rng.uniform() < 1 / (1 + np.exp(-etac))),
                    ycnt=int(rng.poisson(np.exp(-0.3 + 0.5 * (lin + u + v)))),
                    ynb=int(
                        rng.poisson(np.exp(0.2 + 0.5 * (lin + u)) * rng.gamma(2, 0.5))
                    ),
                    ygam=round(np.exp(0.3 * lin + 0.5 * u) * rng.gamma(3, 1 / 3), 5),
                    yord=int(
                        np.searchsorted(
                            [-0.4, 0.7, 1.9],
                            lin + u + np.exp(0.4 * w) * rng.logistic(),
                        )
                        + 1
                    ),
                    yop=int(
                        np.searchsorted(
                            [-0.5, 0.4, 1.4],
                            0.6 * lin + 0.6 * u + np.exp(0.35 * w) * rng.normal(),
                        )
                        + 1
                    ),
                    ycon=round(lin + u + ux * x + v + rng.normal(0, 0.7), 4),
                )
            )
d = pd.DataFrame(rows)
d["ygam"] = d["ygam"].clip(lower=1e-4)
d.to_csv(Path(__file__).with_name("glmm_multilevel_data.csv"), index=False)
