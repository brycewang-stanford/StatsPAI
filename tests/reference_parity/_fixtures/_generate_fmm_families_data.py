"""Simulated data for ``_generate_fmm_families_Stata.do``.

One CSV, ``fmm_families.csv``: two latent classes (``cls``, share shifted by
``z``) and one outcome per family of ``sp.fmm`` beyond regress / logit /
poisson. Class 1 has the lower mean in every case, so Stata's labels (started
from ``cls``) are StatsPAI's default order.

Run from the repository root: python
tests/reference_parity/_fixtures/_generate_fmm_families_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy import special

OUT = pathlib.Path(__file__).parent / "fmm_families.csv"


def main() -> None:
    rng = np.random.default_rng(20261214)
    n = 1200
    x1, x2, z = (np.round(rng.normal(size=n), 4) for _ in range(3))
    two = rng.uniform(size=n) < special.expit(0.2 + 0.8 * z)
    b1 = 0.3 + 0.5 * x1 - 0.2 * x2
    b2 = 2.0 - 0.3 * x1 + 0.3 * x2
    mu = np.exp(np.where(two, b2, b1))
    shape = np.where(two, 6.0, 2.5)
    yg = rng.gamma(shape, mu / shape)
    yn2 = rng.poisson(mu * rng.gamma(np.where(two, 5.0, 3.0)) / np.where(two, 5.0, 3.0))
    delta = np.where(two, 1.2, 0.5)
    yn1 = rng.poisson(rng.gamma(mu / delta) * delta)
    lat = np.where(two, 3.5 - x1 + 0.5 * x2, -0.4 + x1 + 0.3 * x2) + rng.normal(
        size=n
    ) * np.where(two, 1.1, 0.8)
    yt = np.clip(lat, 0.0, 5.0)
    idx = np.where(two, 1.5 - 1.8 * x1 + 0.6 * x2, -1.5 + 2.2 * x1 - 0.8 * x2)
    lo = idx + rng.logistic(size=n)
    yo = 1 + (lo > -1.5).astype(int) + (lo > 0.8).astype(int) + (lo > 3.0).astype(int)
    pr = idx + rng.normal(size=n)
    yop = 1 + (pr > -0.8).astype(int) + (pr > 1.0).astype(int)
    yp = (idx + rng.normal(size=n) > 0).astype(int)
    ycl = (
        rng.uniform(size=n)
        < -np.expm1(-np.exp(np.where(two, 0.9 - 1.5 * x1, -1.8 + 1.6 * x1)))
    ).astype(int)
    eta_b = np.where(two, -0.5 + 2.0 * x1, 0.5 - 1.5 * x1 + x2)
    eta_c = np.where(two, 2.5 - 1.0 * x2, -1.0 - 0.5 * x1 + 1.5 * x2)
    g = rng.gumbel(size=(n, 3)) + np.column_stack([np.zeros(n), eta_b, eta_c])
    ym = 1 + np.argmax(g, axis=1)
    p = np.where(two, 2.0, 1.2)
    ph = np.where(two, -3.0 - 0.6 * x1 + 0.3 * x2, 0.4 + 0.9 * x1 - 0.2 * x2)
    tw = (-np.log(rng.uniform(size=n)) * np.exp(-ph)) ** (1.0 / p)
    ci = rng.exponential(12.0, size=n)
    te = -np.log(rng.uniform(size=n)) * np.exp(
        -np.where(two, -2.5 - 0.6 * x1, 1.0 + 0.8 * x1)
    )
    tl = np.exp(
        np.where(two, 1.9 - 0.3 * x1, -0.5 + 0.6 * x1)
        + np.where(two, 0.4, 0.8) * rng.normal(size=n)
    )
    u = rng.logistic(size=n)
    tg = np.exp(
        np.where(two, 1.9 - 0.3 * x1, -0.5 + 0.6 * x1) + np.where(two, 0.25, 0.4) * u
    )
    out = {
        "cls": 1 + two.astype(int),
        "x1": x1,
        "x2": x2,
        "z": z,
        "g": np.arange(n) // 12,
        "f": rng.integers(0, 3, size=n),
        "yg": yg,
        "yn2": yn2,
        "yn1": yn1,
        "yt": yt,
        "yo": yo,
        "yop": yop,
        "yp": yp,
        "ycl": ycl,
        "ym": ym,
    }
    for name, t in (("tw", tw), ("te", te), ("tl", tl), ("tg", tg)):
        out[name] = np.maximum(np.minimum(t, ci), 1e-4)
        out["d" + name] = (t <= ci).astype(int)
    df = pd.DataFrame(out)
    for c in ("yg", "yt", "tw", "te", "tl", "tg"):
        df[c] = df[c].round(5)
    df.loc[df["yg"] <= 0, "yg"] = 1e-5
    df.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
