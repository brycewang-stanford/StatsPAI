"""Synthetic daily returns of five assets and a benchmark (seed fixed).

Multivariate t(5) shocks with a factor structure and different means, so the
long-only solutions have interior and corner weights. Read by
``_generate_portfolio_R.R`` and by the parity tests.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261214)
    T, n = 260, 5
    load = np.array([0.9, 1.2, 0.5, 0.2, 1.5])
    idio = np.array([0.006, 0.010, 0.007, 0.004, 0.012])
    mean = np.array([0.0006, 0.0009, 0.0004, 0.0002, 0.0011])
    w = np.sqrt(5.0 / rng.chisquare(5, size=T))
    mkt = 0.008 * rng.standard_normal(T) * w
    eps = rng.standard_normal((T, n)) * idio * w[:, None]
    r = mean + mkt[:, None] * load + eps
    out = pd.DataFrame(r, columns=["A", "B", "C", "D", "E"])
    out["bench"] = 0.0005 + mkt + 0.001 * rng.standard_normal(T)
    out.round(8).to_csv(HERE / "portfolio_returns.csv", index=False)


if __name__ == "__main__":
    main()
