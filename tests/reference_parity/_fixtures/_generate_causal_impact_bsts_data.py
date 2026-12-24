"""Data of the sp.causal_impact(method="bsts") seed-replication study
(2026-12-22). Three committed series, written once:

    python _generate_causal_impact_bsts_data.py

* ``ll``: no control series (local level only), 80 dates, intervention at 61;
* ``reg2``: two control series, 100 dates, intervention at 71; with an
  intercept the regression has three columns, so CausalImpact's expected model
  size of 3 includes every column with probability 1;
* ``ss6``: six control series (two strong, one weak, three noise), 100 dates,
  intervention at 71; seven columns, so every column (the intercept too) has
  prior inclusion probability 3/7 and the spike-and-slab selection is active.

* ``sea7`` (added 2026-12-24): two control series and a day-of-week pattern
  that drifts (7 seasons of one date), 112 dates, intervention at 85;
* ``sea4d3`` (added 2026-12-24): no control series, 4 seasons of three dates,
  96 dates, intervention at 73.

The effects are modest (one to two posterior standard deviations) so that the
tail-area probability is away from its floor of 1 / (draws + 1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def _ar1(rng, n, phi, sd):
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd / np.sqrt(1.0 - phi**2))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0.0, sd)
    return x


def main() -> None:
    rng = np.random.default_rng(20261222)

    n, t0 = 80, 61
    level = 5.0 + np.cumsum(rng.normal(0.0, 0.15, n))
    y = level + rng.normal(0.0, 0.5, n)
    y[t0 - 1 :] += 0.6
    pd.DataFrame({"t": np.arange(1, n + 1), "y": y}).to_csv(
        HERE / "ci_bsts_ll.csv", index=False, float_format="%.17g"
    )

    n, t0 = 100, 71
    x1 = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    x2 = 10.0 + _ar1(rng, n, 0.7, 1.0)
    y = 1.2 * x1 - 0.8 * x2 + np.cumsum(rng.normal(0.0, 0.05, n))
    y += rng.normal(0.0, 1.0, n)
    y[t0 - 1 :] += 0.8
    pd.DataFrame({"t": np.arange(1, n + 1), "y": y, "x1": x1, "x2": x2}).to_csv(
        HERE / "ci_bsts_reg2.csv", index=False, float_format="%.17g"
    )

    X = np.column_stack([_ar1(rng, n, 0.6, 1.0) for _ in range(6)])
    y = 2.0 + X[:, 0] - 0.7 * X[:, 1] + 0.15 * X[:, 2]
    y += np.cumsum(rng.normal(0.0, 0.05, n)) + rng.normal(0.0, 0.6, n)
    y[t0 - 1 :] += 0.4
    d = pd.DataFrame({"t": np.arange(1, n + 1), "y": y})
    for j in range(6):
        d[f"x{j + 1}"] = X[:, j]
    d.to_csv(HERE / "ci_bsts_ss6.csv", index=False, float_format="%.17g")

    rng = np.random.default_rng(20261224)

    def pattern(start, n, dur, sd):
        last, out = list(start), []
        for t in range(n):
            if t % dur == 0 and t > 0:
                last.append(-sum(last[-(len(start)) :]) + rng.normal(0.0, sd))
            out.append(last[-1])
        return np.array(out)

    n, t0 = 112, 85
    x1, x2 = _ar1(rng, n, 0.6, 1.0), 10.0 + _ar1(rng, n, 0.7, 1.0)
    y = 20.0 + x1 - 0.5 * x2 + np.cumsum(rng.normal(0.0, 0.05, n))
    y += pattern([1.0, 0.6, -0.2, -0.9, 0.4, -1.2], n, 1, 0.3)
    y += rng.normal(0.0, 0.5, n)
    y[t0 - 1 :] += 0.3
    pd.DataFrame({"t": np.arange(1, n + 1), "y": y, "x1": x1, "x2": x2}).to_csv(
        HERE / "ci_bsts_sea7.csv", index=False, float_format="%.17g"
    )

    n, t0 = 96, 73
    y = 5.0 + np.cumsum(rng.normal(0.0, 0.1, n)) + rng.normal(0.0, 0.5, n)
    y += pattern([1.0, -0.8, 0.5], n, 3, 0.3)
    y[t0 - 1 :] += 0.6
    pd.DataFrame({"t": np.arange(1, n + 1), "y": y}).to_csv(
        HERE / "ci_bsts_sea4d3.csv", index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
