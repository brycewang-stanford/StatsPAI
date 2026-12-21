"""Seed-replication study dec22_mixlogit, StatsPAI side (2026-12-22).

    python _generate_dec22_mixlogit_py.py

Protocol, written before the study was run:

* data: dec22_mixlogit.csv (``_generate_dec22_mixlogit_data.py``), 150
  decision makers, 12 occasions, 3 alternatives, random coefficients on
  ``price`` and ``feat``, no constants;
* model and prior, the same on both sides (``bayesm::rhierMnlRwMixture``
  with ``ncomp = 1``, whose defaults these are): b_i ~ N(mu, Sigma),
  mu | Sigma ~ N(0, Sigma / 0.01), Sigma ~ IW(5, 5 I);
* K = 20 runs per side, seeds 1000 + 100000 k, k = 101..120. The run
  lengths were chosen from a pilot of four runs per side on the seeds
  k = 201..204, which are not used in the study: the smallest effective
  sample size of the seven quantities over the pilot runs had to reach 400
  on each side;
* compared, per quantity: the run-level posterior mean and posterior
  standard deviation of mean_price, mean_feat, sd_price, sd_feat,
  corr(price,feat) (the moments of the normal) and of the first decision
  maker's two coefficients (unit0:price, unit0:feat);
* margins: posterior means within 0.1 posterior standard deviations (the
  reference's average), posterior standard deviations within 10 percent
  (log ratio within 0.1 in absolute value);
* decision: two one-sided tests at 5 percent with Welch degrees of freedom,
  the runs of a side being independent replicates. Every quantity has to pass;
* a failure is reported as a failure. Margins and seeds are not touched; a
  fresh study, if any, uses new seeds (k = 301..320) and keeps the record of
  the failed one.

Stata ``bayesmixedlogit`` (Baker, SSC) is not part of the study: its prior is
fixed (flat mean, inverted Wishart with K degrees of freedom and identity
scale in Train's convention) and, as Baker (2014, p. 653) writes the draw of
the covariance, it is conditioned on the sample variance of the units about
their own mean with divisor N - 1, so its posterior is not one that our
conjugate prior can reproduce.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp
from statspai.mcmc.diagnostics import _ess_1d

HERE = Path(__file__).parent
K = 20
FIRST = int(os.environ.get("DEC22_FIRST", "101"))  # 201 for the pilot
RUNS = int(os.environ.get("DEC22_RUNS", str(K)))
OUT = Path(os.environ.get("DEC22_OUT", str(HERE)))
DRAWS = int(os.environ.get("DEC22_DRAWS", "20000"))
BURNIN = int(os.environ.get("DEC22_BURNIN", "5000"))
SEEDS = [1000 + 100000 * k for k in range(FIRST, FIRST + RUNS)]
NAMES = [
    "mean_price",
    "mean_feat",
    "sd_price",
    "sd_feat",
    "corr(price,feat)",
    "unit0:price",
    "unit0:feat",
]


def run(seed):
    d = pd.read_csv(HERE / "dec22_mixlogit.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_mixlogit(
            d,
            "choice",
            "case",
            x_random=["price", "feat"],
            alt="alt",
            panel_id="person",
            components=1,
            prior_mean=0.0,
            mean_precision=0.01,
            scale_prior=(5.0, 5.0 * np.eye(2)),
            draws=DRAWS,
            burnin=BURNIN,
            seed=seed,
        )
    unit = fit.unit_coefficients(what="draws")[:, 0, :]
    m = np.column_stack([fit.draws[NAMES[:5]].to_numpy(), unit])
    return m


def main() -> None:
    mean, sd, ess = [], [], []
    t0 = time.time()
    for s in SEEDS:
        m = run(s)
        mean.append(m.mean(axis=0).tolist())
        sd.append(m.std(axis=0, ddof=1).tolist())
        ess.append([float(_ess_1d(m[:, j])) for j in range(m.shape[1])])
        print(s, round(time.time() - t0, 1), "min ess", round(min(ess[-1])), flush=True)
    out = {
        "versions": {"statspai": sp.__version__},
        "draws": DRAWS,
        "burnin": BURNIN,
        "seeds": SEEDS,
        "names": NAMES,
        "mean": mean,
        "sd": sd,
        "ess": ess,
    }
    (OUT / "dec22_mixlogit_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
