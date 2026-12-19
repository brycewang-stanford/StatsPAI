"""Panels for the 2026-12-20 synthetic-control comparisons.

Run once from this directory::

    python _generate_dec20_synth_data.py

Writes ``dec20_synth_panel.csv`` (one treated unit, eight donors, 24
pre-periods and 8 post-periods) and ``dec20_synth_geo.csv`` (two treated
markets, ten control markets, 30 pre-periods and 10 post-periods) and
``dec20_synth_survival.csv`` (survival curves of one treated arm and six
donor arms over 20 months, treatment after month 12). All three have more
pre-periods than donors and donors in general position, so the
simplex-constrained least-squares weights are unique: the comparisons do
not depend on which optimum a solver picks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def _factor_panel(rng, units, n_time, n_factors=2, noise=0.35):
    t = np.arange(1, n_time + 1)
    f = np.column_stack(
        [np.cumsum(rng.normal(0.2, 0.5, n_time)) for _ in range(n_factors)]
    )
    rows = []
    for u in units:
        lam = rng.uniform(0.2, 1.4, n_factors)
        mu = rng.normal(10.0, 2.0)
        y = mu + f @ lam + 0.05 * t + rng.normal(0.0, noise, n_time)
        rows += [(u, int(tt), float(v)) for tt, v in zip(t, y)]
    return pd.DataFrame(rows, columns=["unit", "time", "y"])


def main():
    rng = np.random.default_rng(20261220)
    panel = _factor_panel(rng, [f"c{j}" for j in range(1, 9)] + ["T"], 32)
    post = (panel["unit"] == "T") & (panel["time"] >= 25)
    panel.loc[post, "y"] += 1.5
    panel.to_csv(HERE / "dec20_synth_panel.csv", index=False, float_format="%.17g")

    rng = np.random.default_rng(20261221)
    geos = [f"g{j:02d}" for j in range(1, 11)] + ["A", "B"]
    geo = _factor_panel(rng, geos, 40, noise=0.5)
    geo["y"] = geo["y"] + 40.0
    post = geo["unit"].isin(["A", "B"]) & (geo["time"] >= 31)
    geo.loc[post, "y"] *= 1.06
    geo = geo.rename(columns={"unit": "geo", "time": "week", "y": "sales"})
    geo.to_csv(HERE / "dec20_synth_geo.csv", index=False, float_format="%.17g")

    rng = np.random.default_rng(20261222)
    months = np.arange(1, 21)
    rows = []
    for u in [f"d{j}" for j in range(1, 7)] + ["trt"]:
        scale, shape = rng.uniform(18.0, 45.0), rng.uniform(0.8, 1.6)
        hazard = (shape / scale) * (months / scale) ** (shape - 1.0)
        hazard = hazard * np.exp(rng.normal(0.0, 0.25, months.size))
        if u == "trt":
            hazard[months > 12] *= 0.5
        surv = np.exp(-np.cumsum(hazard))
        rows += [(u, int(m), float(v), u == "trt") for m, v in zip(months, surv)]
    surv = pd.DataFrame(rows, columns=["arm", "month", "surv", "treated"])
    surv.to_csv(HERE / "dec20_synth_survival.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
