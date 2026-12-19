"""Data for ``test_fairness_metrics_r_parity.py``.

Writes ``fairness_metrics_data.csv``: 480 rows of a scored binary
classification with a three-level protected attribute (``g3``, text labels;
``g3n`` holds the same levels as the numbers 1, 2, 3), a binary one
(``g2``), the true label, a score and the 0/1 prediction at 0.5, and two
numeric features that depend on the protected attribute.
``_generate_fairness_metrics_R.R`` reads the same bytes.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_fairness_metrics_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 480
    g3n = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    g2 = (rng.uniform(size=n) < 0.4 + 0.1 * (g3n == 2)).astype(int)
    x1 = 0.6 * (g3n == 2) - 0.4 * (g3n == 3) + 0.5 * g2 + rng.normal(size=n)
    x2 = 0.3 * g3n - 0.7 * g2 + rng.standard_t(5, size=n)
    index = -0.2 + 0.9 * x1 - 0.5 * x2 + 0.4 * (g3n == 3)
    label = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-index))).astype(int)
    noisy = index + 0.5 * (g3n == 2) - 0.3 * g2 + rng.normal(0, 0.8, size=n)
    score = 1.0 / (1.0 + np.exp(-noisy))
    data = pd.DataFrame(
        {
            "g3": np.array(["a", "b", "c"])[g3n - 1],
            "g3n": g3n,
            "g2": g2,
            "label": label,
            "score": score,
            "pred": (score > 0.5).astype(int),
            "x1": x1,
            "x2": x2,
        }
    )
    data.to_csv(HERE / "fairness_metrics_data.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
