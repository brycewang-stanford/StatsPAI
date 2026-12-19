"""Write ``yatchew_data.csv``, read by Stata, R and the test as the same bytes.

Three outcomes on one running variable with ties (30 exact zeros and doses
rounded to two decimals, so tie-breaking matters):

* ``y_lin``  -- linear in x, homoskedastic (null of order 1 true);
* ``y_quad`` -- quadratic in x with variance rising in x (order 1 false,
  order 2 true);
* ``y_flat`` -- independent of x (null of order 0 true).

Run once: ``python _generate_yatchew_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n = 360
x = np.round(rng.gamma(1.3, 0.5, n), 2)
x[:30] = 0.0
y_lin = 0.4 + 1.5 * x + rng.normal(0.0, 0.5, n)
y_quad = 0.2 + 0.3 * x + 0.9 * x**2 + rng.normal(0.0, 0.3 + 0.4 * x, n)
y_flat = 1.0 + rng.normal(0.0, 0.7, n)
out = pd.DataFrame({"x": x, "y_lin": y_lin, "y_quad": y_quad, "y_flat": y_flat})
out = out.sample(frac=1.0, random_state=7).reset_index(drop=True)
out.to_csv(
    Path(__file__).with_name("yatchew_data.csv"), index=False, float_format="%.17g"
)
