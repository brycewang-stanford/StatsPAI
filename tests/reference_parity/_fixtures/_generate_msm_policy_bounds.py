"""Inputs of ``_generate_msm_policy_bounds.R`` (marginal sensitivity model).

``msm_policy_bounds_binary.csv``: a two-action log with a known logging
probability. ``msm_policy_bounds_multi.csv``: a three-action log with a
stochastic target policy and a heteroskedastic reward.

Run from the repository root:

    python tests/reference_parity/_fixtures/_generate_msm_policy_bounds.py
    DVDS_R=/path/to/DVDS.R Rscript \
        tests/reference_parity/_fixtures/_generate_msm_policy_bounds.R
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def binary() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    n = 400
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    e1 = 1 / (1 + np.exp(-(0.2 + 0.6 * x1 - 0.3 * x2)))
    z = (rng.random(n) < e1).astype(int)
    y = 0.8 * x1 + 0.3 * x2 + 0.5 * z + (1 + 0.3 * np.abs(x1)) * rng.normal(size=n)
    return pd.DataFrame({"Y": y, "Z": z, "x1": x1, "x2": x2, "e": e1})


def multi() -> pd.DataFrame:
    rng = np.random.default_rng(20261221)
    n = 600
    x = rng.normal(size=(n, 2))
    score = x @ np.array([[0.5, -0.3, 0.0], [0.2, 0.4, 0.0]])
    p = np.exp(score) / np.exp(score).sum(axis=1, keepdims=True)
    a = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    want = np.exp(np.column_stack([x[:, 0], x[:, 1], np.full(n, 0.3)]))
    target = want / want.sum(axis=1, keepdims=True)
    r = x[:, 0] - 0.5 * x[:, 1] + a + np.exp(0.4 * x[:, 1]) * rng.normal(size=n)
    rows = np.arange(n)
    return pd.DataFrame(
        {
            "r": r,
            "a": a,
            "x1": x[:, 0],
            "x2": x[:, 1],
            "e": p[rows, a],
            "pi": target[rows, a],
        }
    )


if __name__ == "__main__":
    for name, frame in (("binary", binary()), ("multi", multi())):
        frame.to_csv(
            HERE / f"msm_policy_bounds_{name}.csv", index=False, float_format="%.17g"
        )
