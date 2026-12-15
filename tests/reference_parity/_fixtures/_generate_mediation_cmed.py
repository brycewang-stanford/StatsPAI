"""Synthetic data of the cmed / cmedR comparison (writes mediation_cmed.csv).

Then run, with the Stata package cmed 0.5.1 (github.com/gtwodtke/cmed) on the
ado path given as the argument, and R package cmedR (github.com/xiangzhou09
/causalMedAnalysis, MIT) installed or sourced from CMEDR_R:

    stata-mp -b do _generate_mediation_cmed.do <folder of cmed> <table_6-3.do>
    CMEDR_R=<folder of cmedR/R> Rscript _generate_mediation_cmed.R
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
n = 700
x1 = rng.normal(size=n).round(6)
x2 = (rng.random(n) < 0.4).astype(int)
logit = lambda p: 1 / (1 + np.exp(-p))  # noqa: E731
d = (rng.random(n) < logit(0.3 + 0.5 * x1 - 0.6 * x2)).astype(int)
lb = (rng.random(n) < logit(-0.4 + 0.7 * d + 0.4 * x1)).astype(int)
lo = np.digitize(0.5 * d + 0.5 * x1 - 0.3 * x2 + rng.logistic(size=n), [-0.5, 1.0])
m1 = (rng.random(n) < logit(-0.2 + 0.8 * d + 0.4 * x1 + 0.3 * x2)).astype(int)
m2 = (0.2 + 0.5 * d + 0.4 * m1 + 0.6 * lb + 0.3 * x1 + rng.normal(size=n)).round(6)
y = (
    1
    + 0.4 * d
    + 0.5 * m1
    + 0.6 * m2
    + 0.3 * d * m2
    + 0.5 * lb
    + 0.2 * lo
    + 0.4 * x1
    - 0.3 * x2
    + rng.normal(size=n)
).round(6)
yb = (y > np.median(y)).astype(int)
pd.DataFrame(dict(y=y, yb=yb, d=d, m1=m1, m2=m2, lb=lb, lo=lo, x1=x1, x2=x2)).to_csv(
    Path(__file__).with_name("mediation_cmed.csv"), index=False
)
