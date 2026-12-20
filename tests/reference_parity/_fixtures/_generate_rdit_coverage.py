"""Coverage of the ``sp.rdit`` intervals under known errors.

Writes ``rdit_coverage.json``: share of 4,000 samples per cell in which the
nominal 95% interval of ``sp.rdit`` covers the true jump, for
``inference='normal'`` and ``'ar1'``, with the mean of the coverage that the
function itself announces (``model_info['approx_coverage']``). Local linear,
triangular kernel, errors drawn from the named process, true jump 0.

    python tests/reference_parity/_fixtures/_generate_rdit_coverage.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

REPS = 4000
SIZES = (30, 60, 100, 200, 400)
PROCESSES = {
    "independent": (0.0, 0.0),
    "ar1_05": (0.5, 0.0),
    "ar1_08": (0.8, 0.0),
    "ar2_04_03": (0.4, 0.3),
}


def errors(rng, n, phi):
    burn = 100
    z = rng.normal(size=n + burn)
    e = np.zeros(n + burn)
    for t in range(2, n + burn):
        e[t] = phi[0] * e[t - 1] + phi[1] * e[t - 2] + z[t]
    return e[burn:]


def main():
    rng = np.random.default_rng(20261220)
    out = {"reps": REPS, "level": 0.95, "statspai": sp.__version__, "cells": []}
    for n in SIZES:
        time = np.arange(n) - n / 2 + 0.5
        for name, phi in PROCESSES.items():
            hit = {"normal": 0, "ar1": 0}
            length = {"normal": 0.0, "ar1": 0.0}
            announced = 0.0
            for _ in range(REPS):
                df = pd.DataFrame({"t": time, "y": errors(rng, n, phi)})
                for how in hit:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r = sp.rdit(
                            df, y="y", time="t", cutoff=0, h=n / 2, inference=how
                        )
                    hit[how] += r.ci[0] <= 0 <= r.ci[1]
                    length[how] += r.ci[1] - r.ci[0]
                    if how == "normal":
                        announced += r.model_info["approx_coverage"]
            cell = {
                "n": n,
                "process": name,
                "coverage_normal": hit["normal"] / REPS,
                "coverage_ar1": hit["ar1"] / REPS,
                "announced_normal": announced / REPS,
                "length_ratio": length["ar1"] / length["normal"],
            }
            out["cells"].append(cell)
            print(cell, flush=True)
    target = Path(__file__).with_name("rdit_coverage.json")
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
