"""Data of ``test_opt27_design_R_parity.py``.

* ``opt27_design_population.csv``: 160 units with both potential outcomes, a
  covariate, the units sampled, their arm, and who answered.
* ``opt27_design_ab.csv``: an A/B test with two pre-experiment covariates,
  clusters, a missing outcome, and the fold scikit-learn's ``KFold(4,
  shuffle=True, random_state=1)`` gives every complete row.
* ``opt27_design_factorial.csv``: a replicated 2^4 with text levels, three
  runs lost.

    python tests/reference_parity/_fixtures/_generate_opt27_design_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).parent


def _write(frame, name):
    frame.round(6).to_csv(HERE / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    rng = np.random.default_rng(27)
    n = 160
    x = rng.normal(size=n)
    y0 = 1 + 0.6 * x + rng.normal(size=n)
    pop = pd.DataFrame({"x": x, "Y0": y0, "Y1": y0 + 0.4 + 0.5 * x})
    pop["sampled"] = (rng.random(n) < 0.6).astype(int)
    pop["Z"] = (rng.random(n) < 0.4).astype(int)
    pop["answered"] = (rng.random(n) < 0.8 - 0.2 * pop["Z"]).astype(int)
    _write(pop, "opt27_design_population")

    n = 240
    g = np.repeat(np.arange(24), 10)
    x1, x2 = rng.normal(size=(2, n))
    d = (g % 3 == 0).astype(int)
    y = 0.3 * d + x1 + 0.4 * x2**2 + rng.normal(size=24)[g] * 0.3
    y = y + rng.normal(size=n) * 0.5
    ab = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "g": g}).round(6)
    ab.loc[[7, 100], "y"] = np.nan
    ab.loc[33, "x2"] = np.nan
    complete = np.flatnonzero(ab.notna().all(axis=1))
    ab["fold"] = -1
    folds = KFold(4, shuffle=True, random_state=1).split(complete)
    for k, (_, test) in enumerate(folds):
        ab.loc[complete[test], "fold"] = k
    _write(ab, "opt27_design_ab")

    levels = {"temp": ["high", "low"], "time": [10, 20], "p": [1, 2], "op": ["u", "v"]}
    rows = pd.MultiIndex.from_product(list(levels.values())).to_frame(index=False)
    rows.columns = list(levels)
    rows = pd.concat([rows, rows], ignore_index=True)
    s = [np.where(rows[c] == levels[c][1], 1.0, -1.0) for c in levels]
    rows["y"] = 50 + 3 * s[0] - 2 * s[1] + 1.5 * s[0] * s[2] + rng.normal(size=32)
    rows["note"] = np.arange(32) % 2
    rows = rows.drop(index=[3, 17, 30])
    _write(rows, "opt27_design_factorial")
