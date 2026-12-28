"""Data for the fits without a constant (``y ~ x - 1``); see the R and Stata
generators ``_generate_noconst_R.R`` and ``_generate_noconst_Stata.do``."""

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261229)
n = 240
d = pd.DataFrame({"id": np.arange(n) // 6, "g": rng.integers(1, 4, n)})
d["x1"] = np.round(rng.normal(1.0, 1.0, n), 3)
d["x2"] = np.round(rng.uniform(0, 3, n), 3)
latent = 0.8 * d.x1 + 0.5 * d.x2 + 0.3 * (d.g == 2) + rng.normal(0, 1.2, n)
d["y"] = np.round(latent, 3)
d["yc"] = d.y.clip(lower=0.0, upper=3.0)
d["lo"] = np.where(d.y < -0.5, np.nan, np.floor(d.y * 2) / 2)
d["hi"] = np.where(d.y > 3.0, np.nan, np.floor(d.y * 2) / 2 + 0.5)
d.loc[d.index % 5 == 0, ["lo", "hi"]] = d.y
t = np.exp(0.5 * d.x1 + 0.3 * d.x2 + 0.6 * np.log(rng.exponential(size=n)))
c = rng.exponential(6.0, n)
d["t"] = np.round(np.minimum(t, c) + 0.001, 4)
d["event"] = (t <= c).astype(int)
out = pathlib.Path(__file__).with_name("noconst_data.csv")
d.to_csv(out, index=False, lineterminator="\n")
