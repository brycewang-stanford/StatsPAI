"""Seed study of ``sp.machado_mata`` on ``dq_wage.csv`` (writes
``nonpar1_mm_seeds.json``).

Machado-Mata is a simulation estimator: each call draws ``n_sim`` pairs
(quantile index, covariate row) and reports sample quantiles of the
simulated outcomes. Its limit as ``n_sim`` grows is the estimator that
integrates the same quantile-regression process exactly, which Stata's
``cdeco, method(qr) nreg(100)`` computes (frozen in
``decomp_qte_Stata.json``). This script records, on the fixed data,

* ``seeds``: 100 runs of ``sp.machado_mata(n_sim=50_000)`` with seeds
  ``1000 + 100_003 k`` (spaced, so no two runs share a stream), at the five
  offset quantiles of the Stata fixture;
* ``sampling_se``: the data-sampling standard error of the three
  quantiles (fitted group 0, fitted group 1, counterfactual) from 100
  stratified bootstrap resamples of ``sp.melly_decompose``, the
  deterministic limit (equal to ``cdeco`` to 1e-10). It sets the scale of
  the equivalence margin; the study plan (margin 0.1 sampling SE, TOST at
  5% with a t critical value) is stated in
  ``test_nonpar1_decomp_parity.py`` and was written before this script was
  first run.

The quantile-regression process is deterministic and is the whole cost of
a call (about 15 s); it is memoised here so that every seed reuses it. The
public function is called unchanged.

    PYTHONPATH=src python tests/reference_parity/_fixtures/_generate_nonpar1_mm_seeds.py
"""

from __future__ import annotations

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
X = ["educ", "exper", "tenure"]
TAUS = [0.10003, 0.25003, 0.50003, 0.75003, 0.90003]
N_SEEDS, N_SIM, N_BOOT = 100, 50_000, 100
KW = dict(y="log_wage", group="female", x=X, tau_grid=TAUS)
COLS = ["q_a", "q_b", "q_cf"]


def _boot(b: int) -> list:
    warnings.simplefilter("ignore")
    import statspai as sp

    wage = pd.read_csv(HERE / "dq_wage.csv")
    rng = np.random.default_rng([20261220, b])
    parts = []
    for g in (0, 1):
        idx = np.flatnonzero(wage["female"].to_numpy() == g)
        parts.append(rng.choice(idx, size=idx.size, replace=True))
    sample = wage.iloc[np.concatenate(parts)].reset_index(drop=True)
    grid = sp.melly_decompose(sample, **KW).quantile_grid
    return grid[COLS].to_numpy().tolist()


def main() -> None:
    warnings.simplefilter("ignore")
    import statspai as sp

    mm = sys.modules["statspai.decomposition.machado_mata"]
    wage = pd.read_csv(HERE / "dq_wage.csv")

    cache: dict = {}
    original = mm._qreg_grid

    def memoised(y, Xm, taus):
        key = (y.tobytes(), Xm.tobytes(), np.asarray(taus).tobytes())
        if key not in cache:
            cache[key] = original(y, Xm, taus)
        return cache[key]

    mm._qreg_grid = memoised
    seeds = [1000 + 100_003 * k for k in range(N_SEEDS)]
    runs = []
    for seed in seeds:
        grid = sp.machado_mata(wage, n_sim=N_SIM, seed=seed, **KW).quantile_grid
        runs.append({c: grid[c].to_numpy().tolist() for c in COLS})
    mm._qreg_grid = original

    with Pool(6) as pool:
        boot = np.array(pool.map(_boot, range(N_BOOT)))  # (B, tau, 3)
    se = boot.std(axis=0, ddof=1)

    out = {
        "taus": TAUS,
        "n_sim": N_SIM,
        "seeds": seeds,
        "runs": runs,
        "sampling_se": {c: se[:, j].tolist() for j, c in enumerate(COLS)},
        "n_boot": N_BOOT,
        "versions": {
            "statspai": sp.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
    }
    (HERE / "nonpar1_mm_seeds.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
