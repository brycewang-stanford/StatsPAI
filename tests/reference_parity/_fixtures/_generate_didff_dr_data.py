"""Data of test_didff_doubly_robust_parity.py.

200 units over five years in three cohorts and a never-treated group, with a
cohort choice that depends on two covariates. The rows are shuffled and the
unit is a string. Further columns turn the same rows into

* ``keep``: 0 for the rows left out of the unbalanced panel,
* ``y_na``, ``x1_na``: missing values, with one extreme outcome on a row whose
  covariate is missing,
* ``g_early``, ``y_early``: ten units treated in the first year, one of them
  with an extreme outcome,
* ``w``, ``w_row``, ``w_zero``: weights by unit, by row, and zero for 25 units.

    python tests/reference_parity/_fixtures/_generate_didff_dr_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261228)
    n, periods = 200, 5
    x1, x2 = rng.normal(size=n), rng.exponential(size=n) - 1
    score = np.column_stack(
        [
            np.zeros(n),
            0.4 * x1 - 0.3 * x2 - 0.4,
            0.5 * x1 + 0.13 * x2**2 - 0.5,
            -0.3 * x1 + 0.2 * x2 - 0.6,
        ]
    )
    prob = np.exp(score)
    prob /= prob.sum(1, keepdims=True)
    g = np.array([[0, 2003, 2004, 2005][rng.choice(4, p=p)] for p in prob])
    level = 0.6 * x1 + rng.normal(size=n)
    d = pd.DataFrame(
        {
            "unit": np.repeat([f"u{(k * 7919) % 9973:04d}" for k in range(n)], periods),
            "year": np.tile(np.arange(2001, 2001 + periods), n),
            "g": np.repeat(g, periods),
            "x1": np.repeat(x1.round(4), periods),
            "x2": np.repeat(x2.round(4), periods),
            "w": np.repeat(rng.uniform(0.3, 2.5, n).round(3), periods),
        }
    )
    s = d["year"] - 2000
    treated = (d["g"] > 0) & (d["year"] >= d["g"])
    d["y"] = (
        np.repeat(level, periods)
        + 0.2 * s * (1 + 0.5 * d["x1"] + 0.2 * d["x2"] ** 2)
        + treated * (0.5 + 0.2 * (d["year"] - d["g"]))
        + rng.normal(size=len(d))
    ).round(5)
    d["id"] = pd.factorize(d["unit"], sort=True)[0] + 1
    d["w_row"] = (d["w"] * rng.uniform(0.5, 1.5, len(d))).round(4)
    d["w_zero"] = d["w"].where(~d["id"].isin(rng.choice(n, 25, False) + 1), 0.0)
    d["keep"] = (rng.random(len(d)) > 0.12).astype(int)
    d["y_na"] = d["y"].where(rng.random(len(d)) > 0.04)
    d["x1_na"] = d["x1"].where(rng.random(len(d)) > 0.03)
    d.loc[d.index[d["x1_na"].isna() & d["y_na"].notna()][0], "y_na"] = 25.0
    early = d["id"].isin(rng.choice(n, 10, False) + 1)
    d["g_early"] = d["g"].where(~early, 2001)
    d["y_early"] = d["y"]
    d.loc[d.index[early][0], "y_early"] = 30.0
    d = d.sample(frac=1, random_state=1).reset_index(drop=True)
    d["row"] = np.arange(1, len(d) + 1)
    d.to_csv(HERE / "didff_dr_panel.csv", index=False)


if __name__ == "__main__":
    main()
