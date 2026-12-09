"""Synthetic panels of ``tests/test_b6_panel_fixes.py``.

Each frame is built deterministically and every value is a double that a
``%.17g`` CSV carries exactly, so Stata (``import delimited, asdouble``) reads
the same numbers. ``python tests/_b6_panel_data.py <dir>`` writes the CSVs
the Stata reference runs read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def pcse_panel() -> pd.DataFrame:
    """Six panels of 20 periods; panel 2's residuals trend upward, so its
    ``regress`` AR(1) coefficient exceeds one."""
    rng = np.random.default_rng(20261209)
    rows = []
    for i in range(6):
        e, prev = np.zeros(20), 0.0
        for t in range(20):
            prev = 0.7 * prev + rng.standard_normal()
            e[t] = prev
        if i == 2:
            e = e + 0.08 * 1.3 ** np.arange(20)
        x1 = rng.standard_normal(20) + 0.05 * np.arange(20)
        x2 = rng.standard_normal(20)
        y = 1.0 + 0.5 * x1 - 0.3 * x2 + e
        for t in range(20):
            rows.append(
                (i + 1, t + 1, round(y[t], 6), round(x1[t], 6), round(x2[t], 6))
            )
    return pd.DataFrame(rows, columns=["id", "t", "y", "x1", "x2"])


def xtsum_panel() -> pd.DataFrame:
    """``p`` takes the same float32 value in every panel in a period (like a
    national price), ``z`` is constant within each panel."""
    rng = np.random.default_rng(7)
    n, T = 28, 18
    price = rng.uniform(2.0, 3.6, size=T).astype(np.float32).astype(float)
    z = rng.uniform(0.0, 10.0, size=n).astype(np.float32).astype(float)
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n + 1), T),
            "t": np.tile(np.arange(1, T + 1), n),
            "p": np.tile(price, n),
            "z": np.repeat(z, T),
            "x": np.round(rng.normal(size=n * T), 6),
        }
    )


def cips_panel() -> pd.DataFrame:
    """Residuals that average to zero in every period (a variable minus its
    period mean), so the CADF period means are rounding noise."""
    rng = np.random.default_rng(11)
    n, T = 12, 25
    x = np.zeros((T, n))
    for t in range(1, T):
        x[t] = 0.6 * x[t - 1] + rng.standard_normal(n)
    x = np.round(x, 6)
    e = x - x.mean(axis=1, keepdims=True)
    return (
        pd.DataFrame(
            {
                "id": np.tile(np.arange(1, n + 1), T),
                "t": np.repeat(np.arange(1, T + 1), n),
                "e": e.ravel(),
            }
        )
        .sort_values(["id", "t"], kind="mergesort")
        .reset_index(drop=True)
    )


def am_panel() -> pd.DataFrame:
    """Balanced panel for ``xthtaylor, amacurdy``: age rises by one each
    period and ``agesq`` is stored as a float32 (``age^2 / 100``), so its
    period values are a quadratic in the first period's age up to float32
    rounding."""
    rng = np.random.default_rng(3)
    n, T = 300, 5
    u = rng.normal(size=n)
    age0 = rng.integers(20, 60, size=n)
    rows = []
    white = (rng.uniform(size=n) < 0.8).astype(float)
    deg = ((rng.uniform(size=n) + 0.3 * u) > 0.9).astype(float)
    for i in range(n):
        for t in range(T):
            age = float(age0[i] + t)
            agesq = float(np.float32(age * age / 100.0))
            x1 = round(rng.normal(), 6)
            x2 = round(rng.normal() + 0.5 * u[i], 6)
            yr = 1.0 if t == 2 else 0.0
            y = (
                1.0
                + 0.05 * age
                - 0.04 * agesq
                + 0.3 * x1
                + 0.2 * x2
                + 0.1 * white[i]
                + 0.5 * deg[i]
                + 0.05 * yr
                + u[i]
                + 0.3 * rng.normal()
            )
            rows.append(
                (i + 1, t + 1, round(y, 6), age, agesq, x1, x2, yr, white[i], deg[i])
            )
    return pd.DataFrame(
        rows,
        columns=["id", "t", "y", "age", "agesq", "x1", "x2", "yr3", "white", "deg"],
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, make in [
        ("pcse", pcse_panel),
        ("xtsum", xtsum_panel),
        ("cips", cips_panel),
        ("am", am_panel),
    ]:
        make().to_csv(out / f"b6_panel_{name}.csv", index=False, float_format="%.17g")
