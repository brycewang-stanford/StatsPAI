"""Data for test_parts_m1_ivqreg_parity.py (simulated; seeds below).

python tests/reference_parity/_fixtures/_generate_parts_m1_ivqreg_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def draw(seed: int, n: int, n_inst: int, n_endog: int) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    x = g.normal(size=n)
    z = g.normal(size=(n, n_inst))
    u = g.normal(size=n)
    if n_inst == 1:  # one weak-ish instrument, n = 250
        d = (0.35 * z[:, 0] + 0.3 * x + 0.6 * u + 0.7 * g.normal(size=n))[:, None]
    else:
        pi = np.array([[0.6, 0.3], [0.4, -0.5], [0.2, 0.4]])[:, :n_endog]
        d = z @ pi + 0.3 * x[:, None] + 0.5 * u[:, None]
        d = d + 0.6 * g.normal(size=(n, n_endog))
    y = 1 + 1.2 * d[:, 0] + 0.4 * x + (1 + 0.3 * d[:, 0]) * u
    if n_endog == 2:
        y = y - 0.7 * d[:, 1]
    out = {"y": y, "x": x}
    out.update({f"d{j + 1}": d[:, j] for j in range(n_endog)})
    out.update({f"z{j + 1}": z[:, j] for j in range(n_inst)})
    return pd.DataFrame(out).round(6)


draw(15, 250, 1, 1).to_csv(HERE / "parts_m1_ivqreg_small.csv", index=False)
draw(7, 800, 3, 2).to_csv(HERE / "parts_m1_ivqreg_multi.csv", index=False)
