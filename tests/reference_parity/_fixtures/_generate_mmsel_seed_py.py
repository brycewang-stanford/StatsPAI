"""StatsPAI side of the comparison of ``sp.machado_mata`` with Stata
``mmsel``. Plan and margins: ``test_machado_mata_mmsel_equivalence.py``
(written before this script was run). Writes ``mmsel_seed_py.json``.

``mmsel`` uses the 99 percentiles 0.01, ..., 0.99, ``sp.machado_mata`` the
100 midpoints 0.005, ..., 0.995. The public function runs unchanged except
that its grid is replaced by ``mmsel``'s; the quantile-regression process,
which does not depend on the seed, is computed once per sample.

    python tests/reference_parity/_fixtures/_generate_mmsel_seed_py.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
COLS = {"ovgap": "gap", "expgap": "composition", "unexpgap": "structure"}
KW = dict(y="log_wage", group="female", x=["educ", "exper", "tenure"], tau_grid=TAUS)


def main() -> None:
    warnings.simplefilter("ignore")
    mm = sys.modules["statspai.decomposition.machado_mata"]
    melly = sys.modules["statspai.decomposition.melly"]
    process, cache = mm._qreg_grid, {}

    def memoised(y, X, taus):
        key = (y.tobytes(), X.tobytes(), np.asarray(taus).tobytes())
        if key not in cache:
            cache[key] = process(y, X, taus)
        return cache[key]

    def grid(_n_tau_qr):
        return np.arange(1, 100) / 100

    wage = pd.read_csv(HERE / "dq_wage.csv")
    runs = {}
    # the limit of the function's own grid, for the size of the difference
    own = sp.melly_decompose(wage, **KW).quantile_grid
    mm._qreg_grid, mm._tau_process_grid = memoised, grid
    for k in range(1, 101):
        fit = sp.machado_mata(wage, n_sim=50_000, seed=1000 + 100_000 * k, **KW)
        for term, col in COLS.items():
            runs.setdefault(term, []).append(fit.quantile_grid[col].to_numpy())
    cache.clear()

    melly._tau_process_grid = grid
    limit = sp.melly_decompose(wage, **KW).quantile_grid
    rng = np.random.default_rng(20261220)
    rows = [np.flatnonzero(wage["female"].to_numpy() == g) for g in (0, 1)]
    boot: dict = {term: [] for term in COLS}
    for _ in range(100):
        idx = np.concatenate([rng.choice(r, size=r.size, replace=True) for r in rows])
        g = sp.melly_decompose(wage.iloc[idx].reset_index(drop=True), **KW)
        for term, col in COLS.items():
            boot[term].append(g.quantile_grid[col].to_numpy())

    out: dict = {"statspai": sp.__version__, "seeds": 100, "n_sim": 50_000}
    for term, col in COLS.items():
        a = np.array(runs[term])
        out[term] = {
            "mean": a.mean(axis=0).tolist(),
            "sd": a.std(axis=0, ddof=1).tolist(),
            "limit": limit[col].tolist(),
            "limit_own_grid": own[col].tolist(),
            "sampling_se": np.std(boot[term], axis=0, ddof=1).tolist(),
        }
    (HERE / "mmsel_seed_py.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
