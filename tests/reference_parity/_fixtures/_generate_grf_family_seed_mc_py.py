"""Python side of the GRF-family seed-replication study (T3).

Mirror of ``_generate_grf_family_seed_mc_R.R``. The data are fixed
(``grf_family_stat_data.csv``, the first 1,000 rows of each design); each
public forest is refitted under K = 50 well-separated seeds
(``random_state = 1000 + 100000 k``) at its defaults, and each fit records
the statistics compared with ``grf``:

=========================  ============================================
forest                     statistics per fit
=========================  ============================================
``sp.iv_forest``           ACLATE and its standard error
``sp.instrumental_forest`` the same call under grf's name
``sp.multi_arm_forest``    ATE of arms 1 and 2 and their standard errors
``sp.lm_forest``           h1(x), h2(x) at the five test points
``sp.regression_forest``   E[Y | x] at the five test points
``sp.multi_regression_forest``  E[(Y, Y^2) | x] at the five test points
``sp.probability_forest``  P[W = k | x], k = 0, 1, 2, at the test points
``sp.quantile_forest``     q = 0.1, 0.5, 0.9 at the test points
``sp.survival_forest``     S(t | x), t = 0.25, 0.5, 1, at the test points
=========================  ============================================

The five test points are the origin and +-1 on x1 and on x2 (``POINTS``).

Run from the repository root (about 30 CPU-minutes)::

    python tests/reference_parity/_fixtures/_generate_grf_family_seed_mc_py.py 1
"""

from __future__ import annotations

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
K_SEEDS = 50
N_ROWS = 1000
TIMES = (0.25, 0.5, 1.0)
QUANTILES = (0.1, 0.5, 0.9)
POINTS = np.zeros((5, 5))
POINTS[1, 0], POINTS[2, 0], POINTS[3, 1], POINTS[4, 1] = 1.0, -1.0, 1.0, -1.0
KINDS = (
    "iv",
    "instrumental",
    "multiarm",
    "lm",
    "regression",
    "multi_regression",
    "probability",
    "quantile",
    "survival",
)
DESIGN_OF = {
    "iv": "iv",
    "instrumental": "iv",
    "multiarm": "multiarm",
    "lm": "lm",
    "regression": "quantile",
    "multi_regression": "quantile",
    "probability": "multiarm",
    "quantile": "quantile",
    "survival": "survival",
}
_DATA = None


def _design(kind: str) -> pd.DataFrame:
    global _DATA
    if _DATA is None:
        _DATA = pd.read_csv(
            HERE / "grf_family_stat_data.csv", float_precision="round_trip"
        )
    d = _DATA[_DATA.design == DESIGN_OF[kind]]
    return d.iloc[:N_ROWS]


def fit_once(task: tuple) -> tuple:
    import statspai as sp
    from statspai.forest.survival_forest import step_eval

    kind, seed = task
    d = _design(kind)
    X = d[[f"x{j}" for j in range(1, 6)]].to_numpy()
    row: dict = {"seed": seed}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "iv":
            f = sp.iv_forest(
                y=d.Y, treat=d.W, instrument=d.Z, covariates=X, random_state=seed
            )
            row.update(aclate=float(f.late), aclate_se=float(f.se))
        elif kind == "instrumental":
            f = sp.instrumental_forest(
                y=d.Y, treat=d.W, instrument=d.Z, covariates=X, random_state=seed
            )
            row.update(aclate=float(f.late), aclate_se=float(f.se))
        elif kind == "multiarm":
            f = sp.multi_arm_forest(y=d.Y, treat=d.W, covariates=X, random_state=seed)
            row.update(
                ate1=float(f.ate[1]),
                ate2=float(f.ate[2]),
                ate1_se=float(f.ate_se[1]),
                ate2_se=float(f.ate_se[2]),
            )
        elif kind == "lm":
            f = sp.lm_forest(
                y=d.Y,
                regressors=d[["W", "W2"]].to_numpy(),
                covariates=X,
                random_state=seed,
            )
            row["points"] = f.predict(POINTS)["predictions"][:, :, 0].tolist()
        elif kind == "regression":
            f = sp.regression_forest(y=d.Y, covariates=X, random_state=seed)
            row["points"] = f.predict(POINTS).to_numpy().tolist()
        elif kind == "multi_regression":
            f = sp.multi_regression_forest(
                y=np.column_stack([d.Y, d.Y**2]), covariates=X, random_state=seed
            )
            row["points"] = f.predict(POINTS).to_numpy().tolist()
        elif kind == "probability":
            f = sp.probability_forest(y=d.W, covariates=X, random_state=seed)
            row["points"] = f.predict(POINTS).to_numpy().tolist()
        elif kind == "quantile":
            f = sp.quantile_forest(
                y=d.Y, covariates=X, quantiles=QUANTILES, random_state=seed
            )
            row["points"] = f.predict(POINTS).to_numpy().tolist()
        elif kind == "survival":
            f = sp.survival_forest(time=d.Y, event=d.D, covariates=X, random_state=seed)
            curves = f.predict(POINTS).to_numpy()
            row["points"] = step_eval(
                curves, f.failure_times, np.asarray(TIMES)
            ).tolist()
        else:  # pragma: no cover
            raise ValueError(kind)
    return kind, row


def main() -> None:
    import statspai as sp

    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tasks = [(kind, 1000 + 100000 * k) for kind in KINDS for k in range(1, K_SEEDS + 1)]
    out: dict = {kind: [] for kind in KINDS}
    with Pool(procs) as pool:
        for i, (kind, row) in enumerate(pool.imap(fit_once, tasks, chunksize=1)):
            out[kind].append(row)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(tasks)} fits", flush=True)
    out["meta"] = {
        "statspai": sp.__version__,
        "python": sys.version.split()[0],
        "n": N_ROWS,
        "seeds": "1000 + 100000 k, k = 1..50",
        "points": POINTS.tolist(),
        "times": list(TIMES),
        "quantiles": list(QUANTILES),
    }
    (HERE / "grf_family_seed_mc_py.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
