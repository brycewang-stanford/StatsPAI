"""Data for ``test_causal_bert_score_parity.py``.

``causal_bert_score.csv``: 300 rows with an outcome ``y``, a binary
treatment ``t``, two embedding columns, and *given* nuisance values
``mu0``, ``mu1`` (outcome predictions under control and treatment) and
``ps`` (propensity), deliberately a little misspecified so that both the
regression and the weighting part of the score matter. Five propensities
are set outside or at the edge of the trimming bounds used in the test.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_causal_bert_score_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(2026122004)
    n = 300
    e1 = rng.normal(size=n)
    e2 = rng.normal(size=n)
    true_ps = 1 / (1 + np.exp(-1.5 * e1))
    t = (rng.uniform(size=n) < true_ps).astype(int)
    y = 1.0 + t + e1 + 0.5 * e2 + rng.normal(size=n)
    mu0 = 1.1 + 0.9 * e1 + 0.4 * e2
    mu1 = 2.0 + 1.1 * e1 + 0.5 * e2
    ps = 1 / (1 + np.exp(-(0.1 + 1.3 * e1)))
    ps[:5] = [0.001, 0.004, 0.995, 0.5, 0.03]
    pd.DataFrame(
        {"y": y, "t": t, "e1": e1, "e2": e2, "mu0": mu0, "mu1": mu1, "ps": ps}
    ).to_csv(HERE / "causal_bert_score.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
