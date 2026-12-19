"""Data for the ``sp.frontdoor`` fixture (Stata ``sem`` / ``regress``).

800 units: a continuous treatment ``d`` and outcome ``y`` share an
unobserved cause, the mediator ``m`` carries the whole effect of ``d``, and
``x1`` is a pre-treatment covariate of all three.

    python tests/reference_parity/_fixtures/_generate_frontdoor_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "frontdoor_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 800
    u = rng.normal(size=n)
    x1 = rng.normal(size=n)
    d = 0.8 * u + 0.5 * x1 + rng.normal(size=n)
    m = 0.6 * d + 0.3 * x1 + rng.normal(size=n)
    y = 1.5 * m + 1.0 * u + 0.4 * x1 + rng.normal(size=n)
    pd.DataFrame({"y": y, "d": d, "m": m, "x1": x1}).to_csv(
        OUT, index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
