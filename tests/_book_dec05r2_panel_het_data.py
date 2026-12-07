"""Simulated panels for the heterogeneous-panel and cross-dependence tests.

The reference numbers in ``tests/test_book_dec05r2_panel_het.py`` and
``tests/reference_parity/test_xtmg_xtrc_parity.py`` /
``test_pcdtest_cips_parity.py`` come from R plm 2.6.7 run on these exact
frames, written with ``df.to_csv(path, index=False, float_format="%.17g")``
(so R reads the same doubles). ``numpy.random.default_rng`` streams are
stable across numpy versions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def het_panel() -> pd.DataFrame:
    """Balanced panel, 12 units x 15 periods, unit-specific slopes and a factor."""
    rng = np.random.default_rng(20261205)
    n, t = 12, 15
    f = rng.normal(size=t)
    g = rng.normal(size=t)
    a = rng.normal(size=n)
    b1 = 1.0 + 0.4 * rng.normal(size=n)
    b2 = -0.5 + 0.2 * rng.normal(size=n)
    lam = 1.0 + 0.5 * rng.normal(size=n)
    gam = rng.normal(size=n)
    ids = np.repeat(np.arange(1, n + 1), t)
    per = np.tile(np.arange(1, t + 1), n)
    i0, t0 = ids - 1, per - 1
    x1 = rng.normal(size=n * t) + gam[i0] * f[t0]
    x2 = rng.normal(size=n * t) + 0.5 * g[t0]
    y = (
        a[i0]
        + b1[i0] * x1
        + b2[i0] * x2
        + lam[i0] * f[t0]
        + 0.3 * g[t0]
        + 0.5 * rng.normal(size=n * t)
    )
    region = np.where(ids <= 4, "a", np.where(ids <= 8, "b", "c"))
    return pd.DataFrame(
        {"id": ids, "t": per, "y": y, "x1": x1, "x2": x2, "region": region}
    )


def het_panel_unbalanced() -> pd.DataFrame:
    """``het_panel`` with units 2, 5, 9 starting late (periods 4, 6, 3)."""
    df = het_panel()
    start = {2: 4, 5: 6, 9: 3}
    keep = np.array(
        [t >= start.get(i, 1) for i, t in zip(df["id"], df["t"])], dtype=bool
    )
    return df[keep].reset_index(drop=True)


def random_walk_panel() -> pd.DataFrame:
    """Balanced panel, 10 units x 25 periods: a common factor plus random walks."""
    rng = np.random.default_rng(7)
    n, t = 10, 25
    f = np.cumsum(rng.normal(size=t))
    lam = 1.0 + 0.5 * rng.normal(size=n)
    walk = np.cumsum(rng.normal(size=(t, n)), axis=0)
    x = walk + 0.5 * rng.normal(size=(t, n)) + f[:, None] * lam[None, :]
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n + 1), t),
            "t": np.tile(np.arange(1, t + 1), n),
            "x": x.T.ravel(),
        }
    )


def ring_weights(n: int) -> np.ndarray:
    """Row-standardised ring contiguity: unit i neighbours i - 1 and i + 1."""
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i - 1) % n] = w[i, (i + 1) % n] = 0.5
    return w


def swamy_panel() -> pd.DataFrame:
    """Balanced panel, 10 units x 30 periods, widely dispersed unit slopes.

    The noise is small next to the slope dispersion, so Swamy's
    ``S - mean(V_i)`` is positive definite and plm's Delta differs from
    Stata ``xtrc``'s.
    """
    rng = np.random.default_rng(11)
    n, t = 10, 30
    a = 2.0 * rng.normal(size=n)
    b = 1.0 + rng.normal(size=n)
    ids = np.repeat(np.arange(1, n + 1), t)
    x = rng.normal(size=n * t)
    y = a[ids - 1] + b[ids - 1] * x + rng.normal(size=n * t)
    return pd.DataFrame(
        {"id": ids, "t": np.tile(np.arange(1, t + 1), n), "y": y, "x": x}
    )
