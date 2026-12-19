"""Write the data files of ``test_dec20_ts2_parity.py``.

Run once from the repository root::

    python tests/reference_parity/_fixtures/_generate_dec20_ts2_data.py

Every value is rounded to 8 decimals before it is written, so the decimal
text is short and R, Stata (``import delimited, asdouble``) and pandas
(``float_precision="round_trip"``) all parse it to the same double. The
R and Stata generators (``_generate_dec20_ts2_R.R``,
``_generate_dec20_ts2_Stata.do``) and the test read these bytes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEC = 8


def _write(name: str, frame: pd.DataFrame) -> None:
    frame.round(DEC).to_csv(HERE / name, index=False, lineterminator="\n")


def univariate() -> pd.DataFrame:
    """300 periods: an ARMA(1,1), a positive series, a bilinear series
    and a series whose mean switches between two regimes."""
    n = 300
    rng = np.random.default_rng(2026122001)
    e = rng.normal(size=n)
    arma = np.zeros(n)
    for t in range(1, n):
        arma[t] = 0.6 * arma[t - 1] + e[t] + 0.5 * e[t - 1]

    z = np.zeros(n)
    for t in range(1, n):
        z[t] = 0.6 * z[t - 1] + 0.1 * rng.normal()
    positive = np.exp(3.0 + z)

    eb = rng.standard_normal(n + 50)
    b = np.zeros(n + 50)
    for t in range(2, n + 50):
        b[t] = 0.4 * b[t - 1] - 0.2 * b[t - 2] + 0.35 * b[t - 1] * eb[t - 1] + eb[t]
    bilinear = b[50:]

    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.95 if state[t - 1] == 0 else 0.90
        state[t] = state[t - 1] if rng.uniform() < stay else 1 - state[t - 1]
    msw = np.where(state == 0, -1.0, 2.0) + 0.8 * rng.normal(size=n)

    return pd.DataFrame(
        {
            "t": np.arange(1, n + 1),
            "arma11": arma,
            "positive": positive,
            "bilinear": bilinear,
            "msw": msw,
        }
    )


def forecast_errors() -> pd.DataFrame:
    """120 one-step forecast errors of a nested pair: the small model
    forecasts zero, the large one uses a predictor with an estimated
    slope. ``e2`` is more accurate in the second half only, so the
    rolling statistics move."""
    n = 120
    rng = np.random.default_rng(2026122002)
    x = rng.normal(size=n)
    slope = np.where(np.arange(n) < 60, 0.05, 0.6)
    u = np.zeros(n)
    eps = rng.normal(size=n)
    for t in range(1, n):
        u[t] = 0.3 * u[t - 1] + eps[t]
    y = slope * x + u
    bhat = 0.3 + 0.1 * rng.normal(size=n)
    return pd.DataFrame({"t": np.arange(1, n + 1), "e1": y, "e2": y - bhat * x, "x": x})


def multivariate() -> pd.DataFrame:
    """300 periods of three series with a VAR(1) mean and ARCH(1)
    innovations sharing one volatility factor."""
    n, k = 300, 3
    rng = np.random.default_rng(2026122003)
    A = np.array([[0.4, 0.1, 0.0], [0.0, 0.3, 0.1], [0.1, 0.0, 0.2]])
    L = np.array([[1.0, 0.0, 0.0], [0.4, 1.0, 0.0], [0.2, -0.3, 1.0]])
    r = np.zeros((n + 50, k))
    a_prev = np.zeros(k)
    for t in range(1, n + 50):
        h = 0.5 + 0.4 * float(a_prev @ a_prev) / k
        a = np.sqrt(h) * (L @ rng.normal(size=k))
        r[t] = A @ r[t - 1] + a
        a_prev = a
    out = pd.DataFrame(r[50:], columns=["r1", "r2", "r3"])
    out.insert(0, "t", np.arange(1, n + 1))
    return out


def mixed_frequency() -> tuple[pd.DataFrame, pd.DataFrame]:
    """600 months and 200 quarters. ``y`` is a MIDAS regression on twelve
    monthly lags of ``x`` with exponential Almon weights; ``w`` is a
    quarterly AR(1) that also loads on the months of the quarter; ``y2``
    loads on twelve lags of ``x`` and six lags of ``z``."""
    n, m = 200, 3
    rng = np.random.default_rng(2026122004)
    x = np.zeros(n * m)
    z = np.zeros(n * m)
    for t in range(1, n * m):
        x[t] = 0.6 * x[t - 1] + rng.normal()
        z[t] = 0.3 * z[t - 1] + 0.2 * x[t - 1] + rng.normal()
    i = np.arange(1, 13)
    wgt = np.exp(0.3 * i - 0.05 * i**2)
    wgt = wgt / wgt.sum()
    y = np.zeros(n)
    w = np.zeros(n)
    for q in range(n):
        lagged = np.array(
            [x[q * m + m - 1 - j] if q * m + m - 1 - j >= 0 else 0.0 for j in range(12)]
        )
        y[q] = 1 + 2 * float(lagged @ wgt) + 0.5 * rng.normal()
        prev = w[q - 1] if q else 0.0
        w[q] = 0.5 * prev + 0.4 * z[q * m] - 0.3 * x[q * m + 2] + rng.normal()
    # a second outcome that loads on both monthly series (drawn last, so the
    # other columns do not depend on it)
    j = np.arange(1, 7)
    wz = np.exp(0.2 * j - 0.1 * j**2)
    wz = wz / wz.sum()
    y2 = np.zeros(n)
    noise = rng.normal(size=n)
    for q in range(n):
        lx = np.array(
            [x[q * m + m - 1 - k] if q * m + m - 1 - k >= 0 else 0.0 for k in range(12)]
        )
        lz = np.array(
            [z[q * m + m - 1 - k] if q * m + m - 1 - k >= 0 else 0.0 for k in range(6)]
        )
        y2[q] = 0.5 + 1.2 * float(lx @ wgt) + 0.9 * float(lz @ wz) + 0.5 * noise[q]
    high = pd.DataFrame({"month": np.arange(1, n * m + 1), "x": x, "z": z})
    low = pd.DataFrame({"quarter": np.arange(1, n + 1), "y": y, "w": w, "y2": y2})
    return high, low


def panel() -> pd.DataFrame:
    """80 units, 9 periods: a bivariate VAR(1) with unit effects."""
    rng = np.random.default_rng(2026122005)
    A = np.array([[0.5, 0.1], [0.2, 0.3]])
    rows = []
    for i in range(1, 81):
        mu = rng.normal(size=2)
        y = mu + rng.normal(size=2)
        for _ in range(20):
            y = mu + A @ y + rng.normal(size=2)
        for t in range(1, 10):
            y = mu + A @ y + rng.normal(size=2)
            rows.append((i, 2000 + t, y[0], y[1]))
    return pd.DataFrame(rows, columns=["id", "year", "y1", "y2"])


def global_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four economies, two variables, 120 periods, linked through
    trade-weighted averages of the others (a stationary global VAR)."""
    units = ["AA", "BB", "CC", "DD"]
    rng = np.random.default_rng(2026122006)
    W = np.array(
        [
            [0.0, 0.5, 0.3, 0.2],
            [0.6, 0.0, 0.2, 0.2],
            [0.3, 0.3, 0.0, 0.4],
            [0.25, 0.25, 0.5, 0.0],
        ]
    )
    T = 120
    g = np.zeros((T + 60, 4))
    p = np.zeros((T + 60, 4))
    for t in range(1, T + 60):
        eg = rng.normal(size=4)
        ep = rng.normal(size=4)
        g[t] = 0.4 * g[t - 1] + 0.15 * p[t - 1] + 0.3 * (W @ g[t - 1]) + eg
        p[t] = 0.5 * p[t - 1] - 0.1 * g[t - 1] + 0.2 * (W @ p[t - 1]) + ep + 0.3 * eg
    g, p = g[60:], p[60:]
    long = pd.DataFrame(
        {
            "unit": np.repeat(units, T),
            "period": np.tile(np.arange(1, T + 1), 4),
            "gdp": g.T.ravel(),
            "inf": p.T.ravel(),
        }
    )
    weights = pd.DataFrame(W, columns=units)
    weights.insert(0, "unit", units)
    return long, weights


def main() -> None:
    _write("dec20_ts2_uni.csv", univariate())
    _write("dec20_ts2_errors.csv", forecast_errors())
    _write("dec20_ts2_multi.csv", multivariate())
    high, low = mixed_frequency()
    _write("dec20_ts2_high.csv", high)
    _write("dec20_ts2_low.csv", low)
    _write("dec20_ts2_panel.csv", panel())
    long, weights = global_panel()
    _write("dec20_ts2_global.csv", long)
    _write("dec20_ts2_weights.csv", weights)


if __name__ == "__main__":
    main()
