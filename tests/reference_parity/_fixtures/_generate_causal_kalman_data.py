"""Data for tests/reference_parity/test_causal_kalman_parity.py.

Writes two files next to this script, read as the same bytes by StatsPAI
and by R (``_generate_causal_kalman_R.R``):

* ``causal_kalman_stream.csv``: three streams of batch estimates and
  standard errors (``case``, ``t``, ``estimate``, ``se``). ``static`` has
  one true effect and unequal standard errors, ``drift`` a slowly moving
  effect, ``short`` five batches with one very precise batch.
* ``causal_kalman_batches.csv``: twelve batches of raw data (``batch``,
  ``y``, ``d``, ``x``) for the end-to-end pipeline, where each batch
  estimate is the OLS coefficient of ``d`` in ``y ~ d + x``.

Values are rounded to eight decimals before writing, so the decimal text
is what both sides parse.

    python tests/reference_parity/_fixtures/_generate_causal_kalman_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    rng = np.random.default_rng(20261220)
    rows = []
    se = rng.uniform(0.05, 0.4, size=30)
    est = 0.5 + rng.normal(0.0, se)
    rows += [("static", t, est[t], se[t]) for t in range(30)]
    se = rng.uniform(0.08, 0.25, size=40)
    path = 0.2 + np.cumsum(rng.normal(0.0, 0.05, size=40))
    est = path + rng.normal(0.0, se)
    rows += [("drift", t, est[t], se[t]) for t in range(40)]
    se = np.array([0.3, 0.2, 0.004, 0.5, 0.25])
    est = -1.0 + rng.normal(0.0, se)
    rows += [("short", t, est[t], se[t]) for t in range(5)]
    stream = pd.DataFrame(rows, columns=["case", "t", "estimate", "se"])
    stream[["estimate", "se"]] = stream[["estimate", "se"]].round(8)
    stream.to_csv(HERE / "causal_kalman_stream.csv", index=False)

    parts = []
    for b in range(12):
        n = int(rng.integers(60, 200))
        x = rng.normal(size=n)
        d = (rng.random(n) < 0.5).astype(int)
        y = 0.5 * d + 0.2 * x + rng.normal(scale=0.3 + 0.05 * b, size=n)
        parts.append(pd.DataFrame({"batch": b, "y": y, "d": d, "x": x}))
    batches = pd.concat(parts, ignore_index=True)
    batches[["y", "x"]] = batches[["y", "x"]].round(8)
    batches.to_csv(HERE / "causal_kalman_batches.csv", index=False)


if __name__ == "__main__":
    main()
