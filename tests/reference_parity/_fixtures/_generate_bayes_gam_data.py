"""Data and P-spline basis of the Stan comparison of ``sp.bayes_gam``."""

import json
from pathlib import Path

import numpy as np

import statspai as sp

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(71)
n = 80
x = rng.uniform(0, 1, n).round(4)
z = rng.normal(size=n).round(4)
y = rng.poisson(np.exp(0.3 + 0.4 * z + np.sin(6 * x)))
b = rng.binomial(1, 1 / (1 + np.exp(-(0.2 + 0.5 * z + 2 * np.sin(6 * x)))))
import pandas as pd  # noqa: E402

d = pd.DataFrame({"x": x, "z": z, "y": y, "b": b})
fit = sp.gam("y ~ z + s(x, k=8)", d, family="poisson", lambda_=1.0)
sm = fit._smooths[0]
out = {
    "x": x.tolist(),
    "z": z.tolist(),
    "y": y.tolist(),
    "b": b.tolist(),
    "basis": sm.term_design(d).tolist(),
    "root": sm.root.tolist(),
}
(HERE / "bayes_gam_data.json").write_text(json.dumps(out), encoding="utf-8")
