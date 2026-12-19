"""Write ``xtpoisson_re_panel.csv``: an unbalanced count panel.

    python tests/reference_parity/_fixtures/_generate_xtpoisson_re_data.py

150 units with 2 to 7 rows each, two regressors (one correlated within the
unit), a positive exposure, and a gamma unit effect with variance 0.5:
``y ~ Poisson(nu_i * e_it * exp(0.3 + 0.5 x1 - 0.4 x2))``. Values are
rounded to 6 decimals before ``y`` is drawn, so the CSV holds exactly the
numbers the DGP used and every reader parses the same doubles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20261220)
    rows = []
    for i in range(1, 151):
        t_i = int(rng.integers(2, 8))
        nu = rng.gamma(2.0, 0.5)
        c = rng.normal()
        for t in range(1, t_i + 1):
            x1 = round(float(0.6 * c + rng.normal()), 6)
            x2 = round(float(rng.uniform(-1, 1)), 6)
            e = round(float(rng.uniform(0.5, 3.0)), 6)
            mu = nu * e * np.exp(0.3 + 0.5 * x1 - 0.4 * x2)
            rows.append((i, t, x1, x2, e, int(rng.poisson(mu))))
    out = pd.DataFrame(rows, columns=["id", "t", "x1", "x2", "e", "y"])
    out.to_csv(
        Path(__file__).with_name("xtpoisson_re_panel.csv"),
        index=False,
        lineterminator="\n",
    )


if __name__ == "__main__":
    main()
