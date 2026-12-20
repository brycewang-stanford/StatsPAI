"""StatsPAI side of Part 3 of ``test_bootstrap_series_mbb_equivalence.py``
(the plan is there, written before this script was run), and the ETS fits on
R's own bootstrap series that explain the outcome of Part 2. Run after
``_generate_mbb_seed_study_R.R`` and before ``_generate_bagging_members_R.R``.

    python tests/reference_parity/_fixtures/_generate_bagging_members_py.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
SEEDS = [1000 + 100_000 * k for k in range(1, 201)]
CASES = {
    "trend_arima": ("trend", "arima", {"order": (1, 1, 0)}),
    "trend_drift": ("trend", "drift", {}),
    "quarterly_snaive": ("quarterly", "snaive", {}),
}


def main() -> None:
    warnings.simplefilter("ignore")
    data = pd.read_csv(HERE / "forecasting_series.csv")
    out: dict = {"statspai": sp.__version__}

    draws = json.loads((HERE / "mbb_seed_study_R.json").read_text(encoding="utf-8"))[
        "quarterly"
    ]["draws"]
    fits = [sp.ets(np.array(y), model="MAM", damped=False, period=4) for y in draws]
    out["ets"] = {
        "params": [
            [float(f.params[k]) for k in ("alpha", "beta", "gamma")] for f in fits
        ],
        "initial_state": [f.initial_state.tolist() for f in fits],
        "loglik": [float(f.log_likelihood) for f in fits],
        "forecast": [f.forecast(8)["forecast"].tolist() for f in fits],
    }
    for key, (name, method, kw) in CASES.items():
        d = data[data["series"] == name]
        y, m = d["y"].to_numpy(), int(d["period"].iloc[0])
        bags = [
            sp.bagged_forecast(y, method, horizon=8, period=m, seed=s, **kw)
            for s in SEEDS
        ]
        out[key] = {
            "forecast": [b.forecast["forecast"].tolist() for b in bags],
            "member_sd": [b.members.std(axis=1, ddof=1).tolist() for b in bags],
        }
        print(key, "done", flush=True)
    (HERE / "bagging_members_py.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
