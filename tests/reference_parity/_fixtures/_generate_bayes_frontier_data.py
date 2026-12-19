"""Write the two data sets of the ``sp.bayes_frontier`` likelihood fixture.

    python tests/reference_parity/_fixtures/_generate_bayes_frontier_data.py

* ``bayes_frontier_cs.csv``: 400 firms, ``y = 1 + 0.5 x1 + 0.3 x2 + v - u``
  with ``v ~ N(0, 0.2^2)`` and ``u ~ Exp(mean 0.3)``; ``c = -y`` is the same
  frontier read as a cost function.
* ``bayes_frontier_panel.csv``: 80 firms x 5 periods with a time-invariant
  ``u_i ~ N+(0.2, 0.3^2)`` and ``v ~ N(0, 0.25^2)``.

Values are rounded to 6 decimals so every CSV reader parses the same doubles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261221)
    n = 400
    cs = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)}).round(6)
    y = 1 + 0.5 * cs.x1 + 0.3 * cs.x2 + 0.2 * rng.normal(size=n)
    cs["y"] = (y - rng.exponential(0.3, n)).round(6)
    cs["c"] = -cs["y"]
    cs.to_csv(HERE / "bayes_frontier_cs.csv", index=False, lineterminator="\n")

    units, periods = 80, 5
    u = stats.truncnorm.rvs(-0.2 / 0.3, np.inf, 0.2, 0.3, size=units, random_state=rng)
    pn = pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, units + 1), periods),
            "t": np.tile(np.arange(1, periods + 1), units),
            "x1": rng.normal(size=units * periods).round(6),
            "x2": rng.normal(size=units * periods).round(6),
        }
    )
    noise = 0.25 * rng.normal(size=len(pn))
    pn["y"] = (1 + 0.5 * pn.x1 + 0.3 * pn.x2 + noise - u[pn.id - 1]).round(6)
    pn.to_csv(HERE / "bayes_frontier_panel.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
