"""Kleibergen K and CLR confidence sets from the Python package ivmodels 0.10.0.

Run in an environment with ivmodels and numpy 2.3.5 (its CLR inversion fails
on numpy 2.5): ``python _generate_k_clr_sets_ivmodels.py out.json``. The
arrays are residualised first, so both packages count no exogenous regressor.
"""

import json
import re
import sys

import numpy as np
from ivmodels.tests import (
    inverse_conditional_likelihood_ratio_test,
    inverse_lagrange_multiplier_test,
)


def design(seed):
    g = np.random.default_rng(seed)
    n, k = 200, 2 + seed % 4
    Z, w, v = g.normal(size=(n, k)), g.normal(size=(n, 1)), g.normal(size=n)
    u = 0.7 * v + g.normal(size=n)
    d = Z @ (np.ones(k) * [0.05, 0.12, 0.25][seed % 3]) + w[:, 0] + v
    y = 0.5 * d + w[:, 0] + u
    W = np.column_stack([np.ones(n), w])
    return [M - W @ np.linalg.lstsq(W, M, rcond=None)[0] for M in (y, d, Z)]


def pieces(region):
    text = str(region.boundaries)
    found = re.findall(r"\((-?[\w.]+), (-?[\w.]+)\)", text)
    return [[str(float(lo)), str(float(hi))] for lo, hi in found]


if __name__ == "__main__":
    out = {}
    for seed in range(12):
        y, d, Z = design(seed)
        for key, invert in (
            ("k", inverse_lagrange_multiplier_test),
            ("clr", inverse_conditional_likelihood_ratio_test),
        ):
            region = invert(
                Z=Z, X=d.reshape(-1, 1), y=y, alpha=0.05, fit_intercept=False
            )
            out[f"{key}_{seed}"] = pieces(region)
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
