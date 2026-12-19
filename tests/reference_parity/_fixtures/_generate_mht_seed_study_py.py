"""StatsPAI side of the Romano-Wolf seed-replication study.

Runs ``sp.romano_wolf`` on ``inference_dec20.csv`` under 40 seeds spaced
100,000 apart (1,000 bootstrap replications each), for the two designs of
``_generate_mht_seed_study_Stata.do`` (``rw_iid``: rows resampled, HC1;
``rw_cluster``: groups resampled, cluster-robust), and writes every run to
``mht_seed_study_py.json``. About ten minutes.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_mht_seed_study_py.py
"""

import json
import warnings
from pathlib import Path

import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
OUTCOMES = ["y", "y2", "w"]
SEEDS = [100000 * k + 7 for k in range(1, 41)]
DESIGNS = {
    "rw_iid": dict(x="d"),
    "rw_cluster": dict(x="dc", cluster="g"),
}


def main() -> None:
    data = pd.read_csv(HERE / "inference_dec20.csv", float_precision="round_trip")
    out = {"statspai": sp.__version__, "n_boot": 1000, "seeds": SEEDS}
    for name, kw in DESIGNS.items():
        runs = []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sp.romano_wolf(
                    data, y=OUTCOMES, controls=["x"], n_boot=1000, seed=seed, **kw
                )
            table = res.table.set_index("outcome").loc[OUTCOMES]
            runs.append([float(v) for v in table["p_rw"]])
        out[name] = runs
    (HERE / "mht_seed_study_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
