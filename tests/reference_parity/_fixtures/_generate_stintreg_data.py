"""Synthetic inspection data for the sp.stintreg fixtures (300 rows).

Weibull durations seen at multiples of a row-specific inspection interval;
a fifth of the rows right-censored, a sixth observed exactly, and events
before the first inspection left-censored (missing lower bound). ``g`` is a
cluster label. Run inside this folder.
"""

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20261214)
    n = 300
    x1 = rng.normal(size=n).round(4)
    x2 = rng.integers(0, 2, n)
    t = np.exp(1 + 0.4 * x1 - 0.5 * x2) * rng.weibull(1.4, n)
    width = rng.uniform(0.5, 2, n)
    visit = np.floor(t / width)
    lo, hi = visit * width, (visit + 1) * width
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "g": np.arange(n) % 30,
            "lo": lo.round(4),
            "hi": hi.round(4),
        }
    )
    df.loc[lo == 0, "lo"] = np.nan
    right = rng.uniform(size=n) < 0.2
    df.loc[right, "lo"] = np.maximum(np.minimum(t, 6)[right], 0.01).round(4)
    df.loc[right, "hi"] = np.nan
    exact = (rng.uniform(size=n) < 0.2) & ~right
    df.loc[exact, "lo"] = np.maximum(t[exact], 0.001).round(4)
    df.loc[exact, "hi"] = df.loc[exact, "lo"]
    df.to_csv("stintreg_data.csv", index=False)


if __name__ == "__main__":
    main()
