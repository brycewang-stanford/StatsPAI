"""Simulated inputs behind the ``ts3_closure`` parity fixtures.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_ts3_closure_data.py
    Rscript tests/reference_parity/_fixtures/_generate_ts3_closure_R.R
    (cd tests/reference_parity/_fixtures &&
        stata-mp -b do _generate_ts3_closure_Stata.do)

The first command writes the files every side reads as the same bytes
(``%.17g``):

* ``ts3_closure_ts.csv`` -- 160 periods: ``y`` (an AR(1) with drift,
  rounded to 4 decimals) and ``k = round(y)`` for the runs test; ``walk``
  (a random walk with drift) and ``stat`` (a trend-stationary AR(2)) for
  the unit-root tests; ``u``, ``u2``, ``x`` (a local linear trend with a
  stochastic quarterly seasonal, the same plus ``0.8 x``) for ``ucm``.
* ``ts3_closure_coint.csv`` -- 250 periods of three cointegrated series.
* ``ts3_closure_tvar.csv`` -- 250 periods of a two-regime VAR(2).
* ``ts3_closure_hier.csv`` -- a long table of 6 bottom series by state,
  region and purpose over 12 periods.
* ``ts3_closure_tar_shocks.csv`` -- 700 standard normal draws.
* ``ts3_closure_riccati.json`` -- the matrices of four Riccati problems.

Everything is simulated from fixed seeds: no third-party data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def ts_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    n = 160
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 + 0.85 * y[t - 1] + e[t]
    y = np.round(y, 4)
    walk = 5.0 + np.cumsum(0.1 + rng.normal(size=n))
    v = rng.normal(size=n + 50)
    s = np.zeros(n + 50)
    for t in range(2, n + 50):
        s[t] = 0.6 * s[t - 1] - 0.2 * s[t - 2] + v[t]
    stat = 2.0 + 0.05 * np.arange(n) + s[50:]
    lvl = np.zeros(n)
    slope = np.zeros(n)
    g = np.zeros(n + 3)
    g[:3] = [1.5, -0.5, -2.0]
    for t in range(1, n):
        slope[t] = slope[t - 1] + 0.05 * rng.normal()
        lvl[t] = lvl[t - 1] + slope[t - 1] + 0.4 * rng.normal()
    for t in range(3, n + 3):
        g[t] = -(g[t - 1] + g[t - 2] + g[t - 3]) + 0.3 * rng.normal()
    u = 10 + lvl + g[3:] + 0.5 * rng.normal(size=n)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "t": np.arange(1, n + 1),
            "y": y,
            "k": np.round(y),
            "walk": walk,
            "stat": stat,
            "u": np.round(u, 4),
            "u2": np.round(u + 0.8 * x, 4),
            "x": np.round(x, 4),
        }
    )


def coint_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1220)
    n = 250
    x1 = np.cumsum(rng.normal(size=n))
    x2 = np.cumsum(rng.normal(size=n))
    e = np.zeros(n)
    eps = rng.normal(size=n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + eps[t]
    y = 1.0 + 0.8 * x1 - 0.5 * x2 + e
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def tvar_frame() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    T = 250
    y = np.zeros((T, 2))
    low = (
        np.array([0.3, 0.1]),
        np.array([[0.5, 0.1], [0.2, 0.3]]),
        np.array([[0.1, 0.0], [0.0, 0.1]]),
    )
    high = (
        np.array([-0.4, 0.5]),
        np.array([[-0.3, 0.2], [0.1, 0.6]]),
        np.array([[0.2, 0.1], [0.0, -0.1]]),
    )
    for t in range(2, T):
        c, a1, a2 = low if y[t - 1, 0] <= 0.2 else high
        y[t] = c + a1 @ y[t - 1] + a2 @ y[t - 2] + rng.normal(size=2)
    return pd.DataFrame(y, columns=["y1", "y2"])


def hier_frame() -> pd.DataFrame:
    rng = np.random.default_rng(77)
    rows = []
    # region nests in state; purpose crosses both
    cells = [
        ("A", "A1", "biz"),
        ("A", "A1", "hol"),
        ("A", "A2", "biz"),
        ("A", "A2", "hol"),
        ("B", "B1", "biz"),
        ("B", "B1", "hol"),
    ]
    for i, (state, region, purpose) in enumerate(cells):
        base = 20.0 + 7.0 * i
        for t in range(1, 13):
            rows.append(
                {
                    "all": "Total",
                    "state": state,
                    "region": region,
                    "purpose": purpose,
                    "t": t,
                    "y": base + 0.5 * t + rng.normal(scale=2.0),
                }
            )
    return pd.DataFrame(rows)


def riccati_problems() -> dict:
    rng = np.random.default_rng(5)
    out = {}
    # double integrator, one control
    out["integrator"] = {
        "A": [[1.0, 1.0], [0.0, 1.0]],
        "B": [[0.0], [1.0]],
        "Q": [[1.0, 0.0], [0.0, 1.0]],
        "R": [[1.0]],
    }
    # three states, two controls, an unstable but controllable A
    A = rng.normal(size=(3, 3))
    A = 1.2 * A / np.abs(np.linalg.eigvals(A)).max()
    B = rng.normal(size=(3, 2))
    L = rng.normal(size=(3, 3))
    M = rng.normal(size=(2, 2))
    out["unstable3"] = {
        "A": A.tolist(),
        "B": B.tolist(),
        "Q": (L @ L.T).tolist(),
        "R": (M @ M.T + np.eye(2)).tolist(),
    }
    # the same with a cross weight; [[Q, S], [S', R]] is positive definite
    W = rng.normal(size=(5, 5))
    W = W @ W.T + 0.5 * np.eye(5)
    out["cross3"] = {
        "A": A.tolist(),
        "B": B.tolist(),
        "Q": W[:3, :3].tolist(),
        "R": W[3:, 3:].tolist(),
        "S": W[:3, 3:].tolist(),
    }
    # Kalman steady state: three states (one a unit root), two observables
    F = np.array([[1.0, 0.3, 0.0], [0.0, 0.7, 0.2], [0.0, -0.1, 0.5]])
    G = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]])
    Lq = rng.normal(size=(3, 3))
    Lr = rng.normal(size=(2, 2))
    out["kalman3"] = {
        "F": F.tolist(),
        "G": G.tolist(),
        "Q": (0.3 * Lq @ Lq.T + 0.1 * np.eye(3)).tolist(),
        "R": (0.5 * Lr @ Lr.T + 0.2 * np.eye(2)).tolist(),
    }
    # local level model
    out["kalman_level"] = {
        "F": [[1.0]],
        "G": [[1.0]],
        "Q": [[0.25]],
        "R": [[1.0]],
    }
    return out


def main() -> None:
    fmt = "%.17g"
    ts_frame().to_csv(HERE / "ts3_closure_ts.csv", index=False, float_format=fmt)
    coint_frame().to_csv(HERE / "ts3_closure_coint.csv", index=False, float_format=fmt)
    tvar_frame().to_csv(HERE / "ts3_closure_tvar.csv", index=False, float_format=fmt)
    hier_frame().to_csv(HERE / "ts3_closure_hier.csv", index=False, float_format=fmt)
    shocks = np.random.default_rng(909).normal(size=700)
    pd.DataFrame({"e": shocks}).to_csv(
        HERE / "ts3_closure_tar_shocks.csv", index=False, float_format=fmt
    )
    (HERE / "ts3_closure_riccati.json").write_text(
        json.dumps(riccati_problems(), indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
