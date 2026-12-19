"""Synthetic series for test_ts1_*_parity.py (seeded; no real data).

Writes five files next to this script, read as the same bytes by
``_generate_ts1_R.R``, ``_generate_ts1_Stata.do`` and the tests:

* ``ts1_ar2.csv``: ``x``, 200 observations of an AR(2) around 5;
* ``ts1_xy.csv``: ``x`` an AR(1) and ``y`` a noisy copy of it three
  periods later, 230 observations;
* ``ts1_fd.csv``: ``t``, ``y`` an ARFIMA(1, 0.3, 0) around 10 and ``z`` an
  ARFIMA(0, 0.25, 1), 500 observations;
* ``ts1_dur.csv``: ``x``, 1500 durations of a Weibull ACD(1, 1);
* ``ts1_states.csv``: ``t``, ``s`` a state in {-1, 0, 1} drawn from a
  multinomial logit in ``x``, 600 observations.

The first three are rounded to four decimals, so every reader parses the
same doubles. The durations are written with ``repr`` (shortest string
that round-trips).

    python tests/reference_parity/_fixtures/_generate_ts1_data.py
"""

from math import gamma
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

HERE = Path(__file__).parent


def _write(name: str, header: str, rows: list) -> None:
    text = "\n".join([header] + rows) + "\n"
    (HERE / name).write_text(text, encoding="utf-8")


def ar2() -> np.ndarray:
    rng = np.random.default_rng(51205)
    n = 200
    e = rng.normal(size=n + 50)
    x = np.zeros(n + 50)
    for t in range(2, n + 50):
        x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + e[t]
    return np.round(5 + x[50:], 4)


def xy() -> tuple:
    rng = np.random.default_rng(71205)
    n = 230
    e = rng.normal(size=n + 20)
    x = np.zeros(n + 20)
    for t in range(1, n + 20):
        x[t] = 0.6 * x[t - 1] + e[t]
    y = np.zeros(n + 20)
    y[3:] = 0.8 * x[:-3] + 0.5 * rng.normal(size=n + 17)
    return np.round(x[20:], 4), np.round(y[20:], 4)


def fd() -> tuple:
    rng = np.random.default_rng(91205)
    n, burn = 500, 3000

    def frac(d: float, e: np.ndarray) -> np.ndarray:
        j = np.arange(1, e.size)
        psi = np.r_[1.0, np.cumprod((j - 1 + d) / j)]
        return np.convolve(e, psi)[: e.size]

    e = rng.normal(size=n + burn)
    y = lfilter([1.0], [1.0, -0.4], frac(0.3, e))[burn:]
    e2 = rng.normal(size=n + burn)
    z = frac(0.25, lfilter([1.0, 0.3], [1.0], e2))[burn:]
    return np.round(10 + y, 4), np.round(z, 4)


def durations() -> np.ndarray:
    rng = np.random.default_rng(99)
    T = 1500
    k = 0.8
    c = gamma(1 + 1 / k)
    eps = rng.weibull(k, size=T + 200) / c  # mean one
    x = np.zeros(T + 200)
    psi = np.ones(T + 200)
    for t in range(1, T + 200):
        psi[t] = 0.1 + 0.15 * x[t - 1] + 0.75 * psi[t - 1]
        x[t] = psi[t] * eps[t]
    return x[200:]


def states() -> tuple:
    rng = np.random.default_rng(20261220)
    n = 600
    x = np.round(rng.normal(size=n), 4)
    eta = np.column_stack([0.3 + 0.8 * x, np.zeros(n), -0.2 - 0.5 * x])
    p = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
    u = rng.random(n)
    s = (u > p[:, 0]).astype(int) + (u > p[:, 0] + p[:, 1]).astype(int) - 1
    return s, x


if __name__ == "__main__":
    _write("ts1_ar2.csv", "x", [f"{v:.4f}" for v in ar2()])
    x, y = xy()
    _write("ts1_xy.csv", "x,y", [f"{a:.4f},{b:.4f}" for a, b in zip(x, y)])
    y, z = fd()
    _write(
        "ts1_fd.csv",
        "t,y,z",
        [f"{t + 1},{a:.4f},{b:.4f}" for t, (a, b) in enumerate(zip(y, z))],
    )
    _write("ts1_dur.csv", "x", [repr(float(v)) for v in durations()])
    s, x = states()
    _write(
        "ts1_states.csv",
        "t,s,x",
        [f"{t + 1},{a},{b:.4f}" for t, (a, b) in enumerate(zip(s, x))],
    )
