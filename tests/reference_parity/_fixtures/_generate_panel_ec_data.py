"""Synthetic panel for the error-components parity fixtures.

40 units, 7 periods, unit and time effects, AR(1) errors, two simultaneous
equations. ``keep`` marks an unbalanced subsample without gaps (units enter
late or leave early), ``holes`` one with gaps inside units.

    python tests/reference_parity/_fixtures/_generate_panel_ec_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20261214)
    N, T = 40, 7
    unit = np.repeat(np.arange(1, N + 1), T)
    t = np.tile(np.arange(1, T + 1), N)
    u, p = unit - 1, t - 1
    L = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 1.2]]))

    def ec(scale_u, scale_t, scale_e):
        a = rng.normal(size=(N, 2)) @ L.T * scale_u
        lam = rng.normal(size=(T, 2)) @ L.T * scale_t
        e = np.zeros((N, T, 2))
        shock = rng.normal(size=(N, T, 2)) @ L.T * scale_e
        e[:, 0] = shock[:, 0]
        for s in range(1, T):
            e[:, s] = 0.3 * e[:, s - 1] + shock[:, s]
        return a[u] + lam[p] + e[u, p]

    x = np.column_stack(
        [
            0.8 * rng.normal(size=N)[u] + rng.normal(size=N * T) + 0.1 * p * j
            for j in range(4)
        ]
    )
    w = rng.integers(0, 2, size=N)[u].astype(float)
    err = ec(1.2, 0.5, 1.0)
    # y1 = 1 + 0.6 y2 + x1 - 0.5 x2 + 0.4 w + e1 ; y2 = -0.5 + 0.3 y1 + 0.8 x3
    # + 0.5 x4 + e2
    r1 = 1 + x[:, 0] - 0.5 * x[:, 1] + 0.4 * w + err[:, 0]
    r2 = -0.5 + 0.8 * x[:, 2] + 0.5 * x[:, 3] + err[:, 1]
    y1 = (r1 + 0.6 * r2) / (1 - 0.18)
    y2 = (r2 + 0.3 * r1) / (1 - 0.18)
    y = 2 + 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.3 * w + ec(1.0, 0.6, 0.9)[:, 0]
    first = rng.choice([1, 1, 1, 2, 3], size=N)[u]
    last = rng.choice([7, 7, 7, 6, 5], size=N)[u]
    keep = ((t >= first) & (t <= last)).astype(int)
    holes = (rng.uniform(size=N * T) > 0.15).astype(int)
    d = pd.DataFrame(
        {
            "id": unit,
            "t": t,
            "y": y,
            "y1": y1,
            "y2": y2,
            "x1": x[:, 0],
            "x2": x[:, 1],
            "x3": x[:, 2],
            "x4": x[:, 3],
            "w": w,
            "keep": keep,
            "holes": holes,
        }
    )
    out = Path(__file__).with_name("panel_ec_data.csv")
    d.to_csv(out, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
