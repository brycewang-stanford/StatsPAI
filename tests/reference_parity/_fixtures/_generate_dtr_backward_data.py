"""Write ``dtr_backward.csv``: a three-stage sequential-treatment sample.

Read as the same bytes by ``_generate_dtr_backward_R.R`` (DTRreg,
DynTxRegime) and by ``test_dtr_backward_parity.py``. Values are rounded to
six decimals so the decimal text is short and parses to the same doubles in
R and pandas.

Run once::

    python tests/reference_parity/_fixtures/_generate_dtr_backward_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n = 600


def _expit(v):
    return 1.0 / (1.0 + np.exp(-v))


b0 = rng.normal(size=n)
x1 = 0.5 * b0 + rng.normal(size=n)
a1 = rng.binomial(1, _expit(0.3 * x1 - 0.2 * b0))
x2 = 0.6 * x1 + 0.4 * a1 + rng.normal(size=n)
a2 = rng.binomial(1, _expit(0.2 - 0.4 * x2 + 0.3 * a1))
x3 = 0.5 * x2 - 0.3 * a2 + rng.normal(size=n)
a3 = rng.binomial(1, _expit(-0.1 + 0.5 * x3 - 0.2 * a2))
y = (
    b0
    + x1
    + 0.5 * x2
    + 0.3 * x3
    + a1 * (0.6 + 0.8 * x1)
    + a2 * (0.4 - 0.7 * x2 + 0.3 * a1)
    + a3 * (-0.2 + 0.9 * x3)
    + rng.normal(size=n)
)
df = pd.DataFrame(
    {"b0": b0, "x1": x1, "a1": a1, "x2": x2, "a2": a2, "x3": x3, "a3": a3, "y": y}
).round(6)
df.to_csv(Path(__file__).parent / "dtr_backward.csv", index=False)
