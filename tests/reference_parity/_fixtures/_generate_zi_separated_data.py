"""Data for test_zi_separated_parity.py: counts whose inflation part has no
finite estimate. Writes zi_separated_data.csv; run it before the do-file.

Outcomes (regressors x, s, g, a, b, w; cluster id):

y1, y2   s = 1 has no structural zeros, only (too few) sampling zeros;
         y1 Poisson, y2 negative binomial
y3       zero exactly when w >= 1: complete separation by a regressor with
         eleven values
y4       no excess zeros at all
y5       a = 0 and b = 0: always zero; a >= 1: no structural zeros;
         a = 0 and b = 1: zero-inflated (the pattern of the recreation-trips
         data of Cameron and Trivedi, 2013, section 6.4)
y6       g = 1: every count is zero, in the count and not the inflation part
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261226)
n = 900
x = np.round(rng.normal(size=n), 6)
w = np.clip(np.round(2 * rng.normal(size=n)) / 2, -2.5, 2.5)
s = (rng.random(n) < 0.3).astype(int)
g = (rng.random(n) < 0.15).astype(int)
a = rng.choice([0, 1, 2, 3], size=n, p=[0.6, 0.15, 0.15, 0.1])
b = (rng.random(n) < 0.5).astype(int)


def inflated(index, mean, frailty=None):
    zero = rng.random(n) < 1 / (1 + np.exp(-index))
    mean = mean if frailty is None else mean * rng.gamma(1 / frailty, frailty, n)
    return np.where(zero, 0, rng.poisson(mean))


def few_sampling_zeros(y):
    y = y.copy()
    y[np.flatnonzero((s == 1) & (y == 0))[::2]] = 1
    return y


never = np.where(s == 1, -50.0, 0.0)
y1 = few_sampling_zeros(
    inflated(-0.4 + 0.7 * x + never, np.exp(0.6 + 0.4 * x + 0.5 * s))
)
y2 = few_sampling_zeros(
    inflated(-0.4 + 0.7 * x + never, np.exp(0.9 + 0.4 * x + 0.5 * s), 0.6)
)
y3 = np.where(w >= 1, 0, 1 + rng.poisson(np.exp(0.5 + 0.4 * x)))
y4 = rng.poisson(np.exp(0.8 + 0.4 * x))
y4[np.flatnonzero(y4 == 0)[::2]] = 1
index = np.where(a > 0, -50.0, np.where(b == 0, 50.0, 0.3 + 0.8 * x))
y5 = inflated(index, np.exp(0.7 + 0.3 * x + 0.2 * a + 0.3 * b), 0.5)
y5[np.flatnonzero((a > 0) & (y5 == 0))[::2]] = 1
y6 = np.where(g == 1, 0, inflated(-0.5 + 0.6 * x, np.exp(0.7 + 0.4 * x)))

pd.DataFrame(
    dict(y1=y1, y2=y2, y3=y3, y4=y4, y5=y5, y6=y6, x=x, s=s, g=g, a=a, b=b, w=w)
).assign(id=np.arange(n) // 10 + 1).to_csv(
    Path(__file__).with_name("zi_separated_data.csv"), index=False
)
