"""Data for the DMP regression-sensitivity parity fixtures (2026-12-22).

``dmp_regsens.csv``: 600 observations of an outcome ``y`` with a positive
medium-regression coefficient on the treatment ``x``, a second outcome
``y2`` with a negative one, three calibration controls ``w1``-``w3``, a
continuous non-calibration control ``w0`` and a six-level group ``g``
(absorbed as fixed effects, Stata ``i.g``). Values are written with ten
significant digits so R, Stata and pandas parse the same doubles.

    python tests/reference_parity/_fixtures/_generate_dmp_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(20261222)
    n = 600
    g = rng.integers(1, 7, n)
    fe = np.array([0.0, 0.4, -0.3, 0.8, 0.1, -0.6])[g - 1]
    w1 = rng.normal(size=n) + 0.3 * fe
    w2 = 0.5 * w1 + rng.normal(size=n)
    w3 = rng.normal(size=n)
    w0 = rng.normal(size=n) + 0.2 * w3
    u = rng.normal(size=n)  # the omitted variable, not written out
    x = 0.6 * w1 - 0.4 * w2 + 0.3 * w3 + 0.5 * w0 + fe + 0.5 * u + rng.normal(size=n)
    y = (
        0.35 * x
        + 0.8 * w1
        + 0.3 * w2
        - 0.5 * w3
        + 0.4 * w0
        + fe
        + u
        + 2 * rng.normal(size=n)
    )
    y2 = -0.8 * x + 0.5 * w1 - 0.2 * w3 + fe + u + 2 * rng.normal(size=n)
    df = pd.DataFrame(dict(y=y, y2=y2, x=x, w1=w1, w2=w2, w3=w3, w0=w0, g=g))
    df.to_csv(HERE / "dmp_regsens.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
