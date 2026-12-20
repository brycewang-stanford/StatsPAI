"""Committed data of the tree cases of the ``seed1`` seed study (2026-12-20).

    python _generate_seed1_data.py

``seed1_bart.csv``: 120 rows, three regressors on a grid of 21 values (so that
the cut points are the same midpoints on both sides) and a nonlinear function
with an interaction. ``seed1_bart_points.csv``: the points where the
regression function is compared. ``seed1_tree.csv``: 45 rows, regressors with
6 and 3 values and a weak signal: the exact posterior of one tree can be
computed, and samplers of one tree move between its modes.

The other cases use files that are already committed
(``bayes_choice_panel.csv``, ``bayes_choice_mixture.csv``, ``tvp_var_sv.csv``,
``stochvol_returns.csv``, ``bart_causal_data.csv``).
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    r = np.random.default_rng(20261220)
    n = 45
    d = pd.DataFrame({"x1": r.integers(0, 6, n), "x2": r.integers(0, 3, n)})
    d["y"] = (0.25 * (d.x1 >= 3) + r.normal(size=n)).round(4)
    d.to_csv(HERE / "seed1_tree.csv", index=False)

    r = np.random.default_rng(20261221)
    n = 120
    x = r.integers(0, 21, (n, 3)) / 20.0
    f = 2.0 * np.sin(np.pi * x[:, 0]) + 1.5 * x[:, 1] * (x[:, 0] > 0.5)
    d = pd.DataFrame(x, columns=["x1", "x2", "x3"])
    d["y"] = (f + 0.7 * r.normal(size=n)).round(4)
    d.to_csv(HERE / "seed1_bart.csv", index=False, float_format="%.6g")
    p = pd.DataFrame(
        [
            [0.1, 0.2, 0.5],
            [0.1, 0.8, 0.5],
            [0.3, 0.5, 0.2],
            [0.5, 0.5, 0.8],
            [0.7, 0.2, 0.5],
            [0.7, 0.9, 0.5],
            [0.9, 0.5, 0.2],
            [0.9, 0.9, 0.9],
        ],
        columns=["x1", "x2", "x3"],
    )
    p.to_csv(HERE / "seed1_bart_points.csv", index=False)


if __name__ == "__main__":
    main()
