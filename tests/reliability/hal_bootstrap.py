"""Coverage of the two intervals of ``sp.hal_tmle`` in a small sample.

Question, fixed before the first run: with 300 rows, how often does the 95%
interval contain the average treatment effect, (a) with the influence-function
standard error, the default, and (b) with ``se_method='bootstrap'``?

Two designs, three standard normal covariates, noise of variance 1:

* ``linear``: propensity ``expit(0.5 x1 + 0.3 x2)``, outcome
  ``1 + d + x1 + 0.5 x2 + e``. Every effect is 1.
* ``curved``: propensity ``expit(0.8 x1 - 0.5 x2)``, outcome
  ``1 + d (1 + 0.5 x1) + sin(2 x1) + 0.5 x2^2 + e``. The average is 1.

Settings of ``hal_tmle``: the defaults, except 20 knots a covariate (the
default 40 takes three times as long). 60 bootstrap resamples a sample: the
noise of a standard error from 60 draws is 9% and averages out over samples;
the percentile limits are the rougher part, so the normal interval with the
bootstrap standard error is reported as well.

Run (about 40 minutes on 4 cores)::

    PYTHONPATH=src python tests/reliability/hal_bootstrap.py --jobs 4

It writes ``hal_bootstrap_results.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

N, N_BOOT, TRUTH = 300, 60, 1.0
OUT = Path(__file__).with_name("hal_bootstrap_results.json")


def draw(design: str, seed: int, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng([20261229, seed])
    x1, x2, x3 = rng.normal(size=(3, n))
    index = 0.5 * x1 + 0.3 * x2 if design == "linear" else 0.8 * x1 - 0.5 * x2
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-index))).astype(int)
    if design == "linear":
        mean = 1 + d + x1 + 0.5 * x2
    else:
        mean = 1 + d * (1 + 0.5 * x1) + np.sin(2 * x1) + 0.5 * x2**2
    y = mean + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "x3": x3})


def one(task):
    design, seed = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.hal_tmle(
            draw(design, seed),
            "y",
            "d",
            ["x1", "x2", "x3"],
            max_anchors_per_col=20,
            se_method="bootstrap",
            n_boot=N_BOOT,
        )
    return [design, r.estimate, r.model_info["se_influence"], r.se, *r.ci]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reps", type=int, default=300)
    args = parser.parse_args()
    tasks = [(d, s) for s in range(args.reps) for d in ("linear", "curved")]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one, tasks, chunksize=4))
    cells = []
    for design in ("linear", "curved"):
        a = np.array([row[1:] for row in rows if row[0] == design])
        est, se_if, se_b, lo, hi = a.T
        hits = {
            "influence": np.abs(est - TRUTH) < 1.959964 * se_if,
            "bootstrap_normal": np.abs(est - TRUTH) < 1.959964 * se_b,
            "bootstrap_percentile": (lo < TRUTH) & (TRUTH < hi),
        }
        se = {
            "influence": se_if,
            "bootstrap_normal": se_b,
            "bootstrap_percentile": se_b,
        }
        cells.append(
            {
                "shape": design,
                "n": N,
                "B": len(est),
                "bias": float(est.mean() - TRUTH),
                "sd_of_estimates": float(est.std(ddof=1)),
                **{
                    k: {
                        "coverage": float(v.mean()),
                        "mc_se": float(np.sqrt(v.mean() * (1 - v.mean()) / len(v))),
                        "mean_se": float(se[k].mean()),
                    }
                    for k, v in hits.items()
                },
            }
        )
    study = {
        "study": "hal_bootstrap",
        "n": N,
        "n_boot": N_BOOT,
        "level": 0.95,
        "statspai_version": sp.__version__,
        "cells": cells,
    }
    OUT.write_text(json.dumps(study, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(cells, indent=1))


if __name__ == "__main__":
    main()
