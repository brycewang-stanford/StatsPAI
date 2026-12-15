"""Synthetic clustered durations for the sp.survreg / sp.mestreg fixtures.

60 groups of 3 to 10 rows; Weibull durations with a Gaussian random
intercept (sd 0.6) and a random slope on x1 (sd 0.4) in the log hazard;
administrative censoring at 6; an entry time on every third row.
``t2`` / ``e2`` is a second duration with two nested random intercepts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(20261214)
    size = rng.integers(3, 11, 60)
    g = np.repeat(np.arange(1, 61), size)
    n = g.size
    x1 = rng.normal(size=n).round(4)
    x2 = rng.integers(0, 2, n)
    u0 = rng.normal(0, 0.6, 60)[g - 1]
    u1 = rng.normal(0, 0.4, 60)[g - 1]
    lin = -1.6 + 0.5 * x1 + 0.7 * x2 + u0 + u1 * x1
    t = (rng.exponential(size=n) / np.exp(lin)) ** (1 / 1.4)
    t = np.maximum(t, 0.01).round(4)
    e = (t < 6).astype(int)
    t = np.minimum(t, 6.0)
    t0 = np.where(np.arange(n) % 3 == 0, (0.4 * t).round(4), 0.0)
    sup = (g - 1) // 5 + 1
    # second duration with intercepts of the 12 ``sup`` (sd 0.8) and of ``g``
    v = rng.normal(0, 0.8, 12)[sup - 1] + rng.normal(0, 0.6, 60)[g - 1]
    t2 = (rng.exponential(size=n) / np.exp(-1.2 + 0.5 * x1 + v)) ** (1 / 1.4)
    t2 = np.maximum(t2, 0.01).round(4)
    e2 = (t2 < 6).astype(int)
    t2 = np.minimum(t2, 6.0)
    pd.DataFrame(
        {
            "sup": sup,
            "g": g,
            "x1": x1,
            "x2": x2,
            "t": t,
            "e": e,
            "t0": t0,
            "t2": t2,
            "e2": e2,
        }
    ).to_csv(HERE / "survival_models_data.csv", index=False)


if __name__ == "__main__":
    main()
