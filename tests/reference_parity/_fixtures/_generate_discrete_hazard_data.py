"""Simulated grouped durations for the sp.discrete_hazard parity test.

``weeks`` / ``exit``: two types of subject with log hazards 2.2 apart;
``gweeks`` / ``gexit``: gamma frailty with variance one. Positive duration
dependence in both. Run inside this folder.
"""

import numpy as np
import pandas as pd

K = 12


def spells(rng, lin, frailty):
    """Grouped durations 1..K with hazard 1 - exp(-v exp(lin) t^0.6)."""
    n = len(lin)
    weeks, ended = np.full(n, K), np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for t in range(1, K + 1):
        h = 1 - np.exp(-np.exp(lin + 0.6 * np.log(t)) * frailty)
        hit = alive & (rng.random(n) < h)
        weeks[hit], ended[hit] = t, 1
        alive &= ~hit
    return weeks, ended


def main():
    rng = np.random.default_rng(20261214)
    n = 500
    x1 = rng.normal(size=n).round(6)
    x2 = (rng.random(n) < 0.4).astype(int)
    lin = -3.0 + 0.7 * x1 - 0.5 * x2
    two = np.where(rng.random(n) < 0.45, np.exp(2.2), 1.0)
    weeks, ended = spells(rng, lin, two)
    gweeks, gended = spells(rng, lin + 1.2, rng.gamma(1.0, 1.0, n))
    pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "x1": x1,
            "x2": x2,
            "weeks": weeks,
            "exit": ended,
            "gweeks": gweeks,
            "gexit": gended,
        }
    ).to_csv("discrete_hazard_sim.csv", index=False)


if __name__ == "__main__":
    main()
