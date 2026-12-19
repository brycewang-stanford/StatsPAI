"""Data of the Bayesian closure round (2026-12-20, package bayes1).

Writes ``bayes1_data.csv`` and ``bayes1_mte.csv`` once. Both sides read the
same bytes: the R
generators (``_generate_bayes1_R.R``, ``_generate_bayes1_r2_R.R``) and
``tests/reference_parity/test_bayes1_*_parity.py``. Values are rounded to
six decimals so that the decimal text is the number on every platform.

Run: ``python tests/reference_parity/_fixtures/_generate_bayes1_data.py``
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 60
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n) + 0.4 * x1
    # heteroskedastic errors: the Bayesian bootstrap and least squares differ
    y = 1.0 + 0.8 * x1 - 0.5 * x2 + rng.normal(size=n) * (0.6 + 0.5 * np.abs(x1))
    ybin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.3 + 1.2 * x1)))).astype(int)
    group = np.repeat(["a", "b", "c"], n // 3)
    exposure = rng.uniform(0.5, 3.0, size=n)
    count = rng.poisson(1.7 * exposure)
    duration = rng.exponential(1 / 0.7, size=n)
    trials = rng.integers(3, 12, size=n)
    succ = rng.binomial(trials, 0.35)
    se = rng.uniform(0.2, 0.9, size=n)
    df = pd.DataFrame(
        {
            "y": y.round(6),
            "x1": x1.round(6),
            "x2": x2.round(6),
            "ybin": ybin,
            "group": group,
            "count": count,
            "exposure": exposure.round(6),
            "duration": duration.round(6),
            "trials": trials,
            "succ": succ,
            "se": se.round(6),
        }
    )
    df.to_csv(HERE / "bayes1_data.csv", index=False)

    # A selection model for Stata mtefe (policy weights): binary treatment d,
    # instrument z, covariate x, outcome with selection on gains.
    rng = np.random.default_rng(20261221)
    n = 400
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    v = rng.normal(size=n)
    d = (0.2 + 0.5 * x + 0.9 * z > v).astype(int)
    u0 = rng.normal(size=n) + 0.3 * v
    u1 = rng.normal(size=n) - 0.4 * v
    yy = np.where(d == 1, 1.0 + 0.5 * x + u1, 0.2 + 0.3 * x + u0)
    pd.DataFrame({"y": yy.round(6), "d": d, "x": x.round(6), "z": z.round(6)}).to_csv(
        HERE / "bayes1_mte.csv", index=False
    )


if __name__ == "__main__":
    main()
