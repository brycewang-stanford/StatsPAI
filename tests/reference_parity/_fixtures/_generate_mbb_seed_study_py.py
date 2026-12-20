"""StatsPAI side of the ``sp.bootstrap_series`` / ``sp.bagged_forecast``
study. Plan, margins and seeds: ``test_bootstrap_series_mbb_equivalence.py``
(written before this script was run). Writes ``mbb_seed_study_py.json``.

    python tests/reference_parity/_fixtures/_generate_mbb_seed_study_py.py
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
K, DRAWS, BAGS, H = 40, 1000, 60, 8


def seeds(n: int) -> list:
    return [1000 + 100_000 * k for k in range(1, n + 1)]


def main() -> None:
    warnings.simplefilter("ignore")
    data = pd.read_csv(HERE / "forecasting_series.csv", float_precision="round_trip")
    out: dict = {
        "versions": {"statspai": sp.__version__, "python": sys.version.split()[0]},
        "design": {"seeds": K, "draws": DRAWS, "bags": BAGS, "horizon": H},
    }

    def series(name: str) -> tuple:
        d = data[data["series"] == name]
        return d["y"].to_numpy(), int(d["period"].iloc[0])

    for name in ("quarterly", "monthly", "trend"):
        y, m = series(name)
        rows = []
        for seed in seeds(K):
            b = sp.bootstrap_series(y, DRAWS + 1, period=m, seed=seed)
            b = b.iloc[:, 1:].to_numpy()
            rows.append(
                np.concatenate(
                    [
                        b.mean(axis=1),
                        np.log(b.std(axis=1, ddof=1)),
                        np.log(np.diff(b, axis=0).std(axis=1, ddof=1)),
                    ]
                )
            )
        rows = np.array(rows)
        out[name] = {
            "mean": rows.mean(axis=0).tolist(),
            "sd": rows.std(axis=0, ddof=1).tolist(),
        }
        print(name, "done", flush=True)

    specs = {
        "bag_trend": ("trend", {}),
        "bag_quarterly": ("quarterly", {"model": "MAM", "damped": False}),
    }
    for key, (name, kw) in specs.items():
        y, m = series(name)
        fits = [
            sp.bagged_forecast(y, "ets", horizon=H, n_boot=100, period=m, seed=s, **kw)
            for s in seeds(BAGS)
        ]
        out[key] = {
            "forecast": [f.forecast["forecast"].tolist() for f in fits],
            "member_sd": [f.members.std(axis=1, ddof=1).tolist() for f in fits],
        }
        print(key, "done", flush=True)
    (HERE / "mbb_seed_study_py.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
