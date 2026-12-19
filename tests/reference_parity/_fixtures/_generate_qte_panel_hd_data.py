"""Panel for the quantile treatment effect comparison (seed fixed).

70 units over 8 periods, staggered binary treatment whose effect grows with the
error (a fan across quantiles), unit effects correlated with treatment, and
eight candidate controls of which three matter. Rounded to 1e-6 so that R and
Python parse the same doubles. Read by ``_generate_qte_panel_hd_R.R`` and by
``test_qte_panel_hd_parity.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261220)
    n_units, n_periods, p = 70, 8, 8
    unit = np.repeat(np.arange(1, n_units + 1), n_periods)
    time = np.tile(np.arange(1, n_periods + 1), n_units)
    effect = rng.normal(0.0, 0.8, n_units)
    start = rng.integers(3, 12, n_units)  # never treated when start > 8
    x = rng.normal(size=(unit.size, p))
    x[:, 0] += 0.5 * effect[unit - 1]
    d = (time >= start[unit - 1]).astype(float)
    e = rng.normal(size=unit.size)
    y = (
        1.0
        + effect[unit - 1]
        + 0.1 * time
        + d * (1.0 + 0.6 * e)
        + 0.8 * x[:, 0]
        - 0.5 * x[:, 1]
        + 0.3 * x[:, 2]
        + e
    )
    out = pd.DataFrame({"unit": unit, "time": time, "y": y, "d": d.astype(int)})
    for j in range(p):
        out[f"x{j + 1}"] = x[:, j]
    out.round(6).to_csv(HERE / "qte_panel_hd.csv", index=False)


if __name__ == "__main__":
    main()
