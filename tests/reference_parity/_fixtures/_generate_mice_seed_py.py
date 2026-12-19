"""StatsPAI side of the seed-replication study of ``sp.mice`` (see
``_generate_mice_seed_R.R``): the same data, seeds, m = 5, 10 iterations
and analysis model, for ``method="norm"``. Takes several minutes; the
result is frozen in ``mice_seed_py.json`` and
``test_mice_seed_equivalence_parity.py`` re-runs a few seeds to
check that it still reproduces.

    python tests/reference_parity/_fixtures/_generate_mice_seed_py.py
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd

import statspai as sp

HERE = pathlib.Path(__file__).parent
SEEDS = [1000 + 100000 * k for k in range(150)]


def pooled(data: pd.DataFrame, method: str, seed: int):
    """Rubin-pooled OLS coefficients and standard errors of y ~ x1 + x2 + x3."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = sp.mice(data, m=5, max_iter=10, method=method, seed=seed)
    est, var = [], []
    for i in range(5):
        c = imp.complete(i)
        X = np.column_stack([np.ones(len(c)), c["x1"], c["x2"], c["x3"]])
        y = c["y"].to_numpy()
        xtx_inv = np.linalg.inv(X.T @ X)
        b = xtx_inv @ X.T @ y
        s2 = float(np.sum((y - X @ b) ** 2)) / (len(y) - X.shape[1])
        est.append(b)
        var.append(s2 * np.diag(xtx_inv))
    est, var = np.asarray(est), np.asarray(var)
    total = var.mean(axis=0) + (1 + 1 / 5) * est.var(axis=0, ddof=1)
    return est.mean(axis=0), np.sqrt(total)


def main() -> None:
    data = pd.read_csv(HERE / "misc_sens_mi.csv")
    out = {"meta": {"statspai": sp.__version__, "m": 5, "max_iter": 10}, "seeds": SEEDS}
    # method="norm" only: the pmm side (R numbers are in mice_seed_R.json)
    # was not run in the time available
    for method in ("norm",):
        runs = [pooled(data, method, s) for s in SEEDS]
        out[method] = {
            "est": [[float(f"{v:.17g}") for v in r[0]] for r in runs],
            "se": [[float(f"{v:.17g}") for v in r[1]] for r in runs],
        }
    (HERE / "mice_seed_py.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
