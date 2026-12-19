"""StatsPAI side of the seed-replication study of ``sp.bayes_rd`` and
``sp.bayes_its`` against Stata ``bayesmh`` (2026-12-20, package bayes1).

Fixed data (``bayes1_data.csv``), twenty well-separated seeds
(``1000 + 100000 k``), NUTS with 2 chains x 1000 draws after 1000 tuning
steps. Writes ``bayes1_seed_py.json``: the posterior mean and standard
deviation of the estimand for every seed. The Stata side is
``_generate_bayes1_seed_Stata.do``.

Needs the ``bayes`` extra (PyMC). On the development machine PyTensor's C
compilation needs a wrapper that drops ``-ld64``:
``PYTENSOR_FLAGS=cxx=<wrapper> python _generate_bayes1_seed_py.py``.
Takes about 20 minutes; run it serially.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd

import statspai as sp

HERE = pathlib.Path(__file__).parent
SEEDS = [1000 + 100000 * k for k in range(20)]
NUTS = dict(draws=1000, tune=1000, chains=2, progressbar=False)

#: the two configurations, mirrored in the Stata do-file
RD = dict(y="y", running="x1", cutoff=0.0, bandwidth=1.5, poly=1)
ITS = dict(y="y", time="t", intervention=35)


def main() -> None:
    d = pd.read_csv(HERE / "bayes1_data.csv", float_precision="round_trip")
    d["t"] = np.arange(len(d), dtype=float)
    out = {
        "statspai": sp.__version__,
        "seeds": SEEDS,
        "nuts": {k: v for k, v in NUTS.items() if k != "progressbar"},
        "rd": [],
        "its": [],
    }
    import pymc

    out["pymc"] = pymc.__version__
    for seed in SEEDS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = {
                "rd": sp.bayes_rd(d, random_state=seed, **RD, **NUTS),
                "its": sp.bayes_its(d, random_state=seed, **ITS, **NUTS),
            }
        for key, r in fits.items():
            out[key].append(
                {
                    "seed": seed,
                    "mean": float(r.posterior_mean),
                    "sd": float(r.posterior_sd),
                }
            )
        print(seed, {k: out[k][-1]["mean"] for k in fits}, flush=True)
    (HERE / "bayes1_seed_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
