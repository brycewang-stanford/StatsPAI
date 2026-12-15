"""Panel for the bias-corrected synthetic control: 18 units, 20 periods,
two covariates, unit 1 treated from period 15."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(31)
    n, t = 18, 20
    z = rng.normal(size=(n, 2))
    z[0] = [0.4, -0.2]
    slopes = np.cumsum(rng.normal(size=(t, 2)) * 0.3, axis=0) + [1.0, -0.5]
    trend = 0.4 * np.arange(t)
    factor = np.cumsum(rng.normal(size=t)) * 0.5
    y = 20 + trend + z @ slopes.T + rng.normal(size=(n, 1)) * factor
    y = y + rng.normal(size=(n, t)) * 0.4
    y[0, 14:] += 2.0
    frame = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(1, n + 1), t),
            "year": np.tile(np.arange(1, t + 1), n),
            "y": y.ravel().round(5),
        }
    )
    for k in (0, 1):
        x = z[:, [k]] + rng.normal(size=(n, t)) * 0.1
        frame[f"x{k + 1}"] = x.ravel().round(5)
    frame.to_csv(Path(__file__).with_name("synth_bias_correct.csv"), index=False)


if __name__ == "__main__":
    main()
