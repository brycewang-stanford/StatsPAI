"""Simulated data behind linear_engine_Stata.csv and panel_hac_R.json.

Run inside this folder: ``python _generate_linear_engine_data.py``, then the
Stata and the R generator. Every value is written to 17 digits, so the three
programs read the same doubles.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def cross_section(n: int = 500) -> pd.DataFrame:
    """Two endogenous regressors, two fixed effects, clusters, two weights."""
    r = np.random.default_rng(11)
    f, t, c = r.integers(0, 40, n), r.integers(0, 9, n), r.integers(0, 30, n)
    u = r.normal(size=n) + 0.3 * r.normal(size=30)[c]
    z1, z2, z3 = r.normal(size=(3, n))
    x1 = r.normal(size=n) + 0.2 * z1
    a, b = r.normal(size=40), r.normal(size=9)
    d = 0.5 * z1 + 0.3 * z2 + 0.2 * z3 + a[f] + 0.4 * b[t] + 0.6 * u
    d = d + r.normal(size=n)
    d2 = 0.1 * z1 + 0.5 * z2 - 0.4 * z3 + 0.3 * a[f] + 0.2 * u + r.normal(size=n)
    y = 1 + 0.7 * d - 0.3 * d2 + 0.5 * x1 + a[f] + b[t] + u * (1 + 0.4 * np.abs(z2))
    out = pd.DataFrame(
        {"y": y, "d": d, "d2": d2, "x1": x1, "z1": z1, "z2": z2, "z3": z3}
    )
    out = out.assign(f=f, t=t, c=c, g=np.arange(n) % 7)
    return out.assign(w=r.uniform(0.2, 4, n), fw=r.integers(1, 4, n))


def small_sample(n: int = 40) -> pd.DataFrame:
    """Forty rows with a rare dummy: far fewer effective df than n - k."""
    r = np.random.default_rng(77)
    x, z = r.normal(size=n), (r.uniform(size=n) > 0.85) * 1
    y = 1 + 0.3 * x + 0.5 * z + r.normal(size=n) * (1 + z)
    return pd.DataFrame(
        {"y": y, "x": x, "z": z, "w": r.uniform(0.1, 4.1, n), "fw": r.integers(1, 4, n)}
    ).assign(w10=lambda d: d.w * 10)


def panel(n_units: int = 12, n_periods: int = 9) -> pd.DataFrame:
    """A short panel with a common shock; ``keep`` marks an unbalanced part."""
    r = np.random.default_rng(4)
    unit = np.repeat(np.arange(1, n_units + 1), n_periods)
    time = np.tile(np.arange(1, n_periods + 1), n_units)
    n = len(unit)
    shock = r.normal(size=n_periods)[time - 1]
    x = r.normal(size=n) + 0.1 * unit
    x2 = r.normal(size=n) + shock
    z, z2 = r.normal(size=(2, n))
    en = 0.8 * z + 0.4 * z2 + x + r.normal(size=n)
    y = 1 + 0.5 * x - 0.2 * x2 + 0.2 * unit + shock + r.normal(size=n)
    keep = (r.uniform(size=n) > 0.12) * 1
    return pd.DataFrame(
        {"id": unit, "t": time, "y": y, "x": x, "x2": x2, "en": en, "z": z, "z2": z2}
    ).assign(w=r.uniform(0.3, 2, n), keep=keep)


if __name__ == "__main__":
    for name, frame in (
        ("linear_engine_data.csv", cross_section()),
        ("linear_engine_hc2_data.csv", small_sample()),
        ("panel_hac_data.csv", panel()),
    ):
        frame.to_csv(HERE / name, index=False, float_format="%.17g")
