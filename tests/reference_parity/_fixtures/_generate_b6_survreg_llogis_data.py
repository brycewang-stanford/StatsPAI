"""Write ``b6_survreg_llogis_entry.csv`` (fixed seed).

Run from anywhere::

    python tests/reference_parity/_fixtures/_generate_b6_survreg_llogis_data.py

A log-logistic lifespan with delayed entry, shaped like the Health and
Lifestyle Survey sample of Jones et al., *Applied Health Economics*,
section 6.8: entry at the interview age (18-95), a 20-year follow-up,
``sigma = 0.085`` and a rare ``sick`` dummy. Each lifespan is drawn from
the distribution conditional on survival to the entry age, by inverting
``S(t) = 1 / (1 + exp((log t - x'b) / sigma))`` on ``(0, S(age))``.

On this sample ``sp.survreg(dist="loglogistic")`` up to 1.49 ran ``sick``
off to about -6 from its zero start (log-likelihood -2814.0 against the
maximum -2753.3) and reported ``converged=True``. Values are rounded to
four (``lnage``: nine) decimals so Stata and Python read the same doubles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "b6_survreg_llogis_entry.csv"


def make(seed: int = 14, n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 95, n)
    sick = (rng.random(n) < 0.03 * (age / 50)).astype(float)
    retd = (age > 63).astype(float) * (rng.random(n) < 0.9)
    male = (rng.random(n) < 0.45).astype(float)
    xb = 4.47 - 0.1 * sick - 0.055 * male - 0.01 * retd
    sigma = 0.085
    s0 = 1.0 / (1.0 + np.exp((np.log(age) - xb) / sigma))
    v = rng.random(n) * s0
    lifespan = np.exp(xb + sigma * np.log((1.0 - v) / v))
    cens = age + 20.0
    df = pd.DataFrame(
        {
            "age": age,
            "lifespan": np.minimum(lifespan, cens),
            "death": (lifespan <= cens).astype(int),
            "sick": sick,
            "retd": retd,
            "male": male,
        }
    ).round(4)
    df = df[df["lifespan"] > df["age"]].reset_index(drop=True)
    df["lnage"] = np.log(df["age"]).round(9)
    return df


if __name__ == "__main__":
    make().to_csv(OUT, index=False)
    print(f"wrote {OUT}")
