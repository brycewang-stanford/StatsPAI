"""Python side of the seed-replication study in test_bcf_seed_mc_equivalence.py.

Run::

    python tests/reference_parity/_fixtures/_generate_bcf_seed_mc_py.py

Same data (``bart_causal_data.csv``, true propensity supplied), chain length
(one chain, 1000 burn-in, 1000 kept) and twenty seeds ``1000 + 100000 k``,
``k = 9..28``, as ``_generate_bcf_seed_mc_R.R``.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd

import statspai as sp

HERE = pathlib.Path(__file__).parent


def main() -> None:
    d = pd.read_csv(HERE / "bart_causal_data.csv")
    runs = []
    for k in range(9, 29):
        seed = 1000 + 100000 * k
        r = sp.bcf(
            d,
            "y",
            "z",
            ["x1", "x2", "x3"],
            propensity="pi",
            draws=1000,
            burnin=1000,
            chains=1,
            random_state=seed,
        )
        runs.append(
            {
                "seed": seed,
                "ate_mean": float(r.estimate),
                "ate_sd": float(r.se),
                "cate_mean": r.cate["mean"].tolist(),
            }
        )
        print(seed, r.estimate, r.se, flush=True)
    out = {"versions": {"statspai": sp.__version__}, "runs": runs}
    (HERE / "bcf_seed_mc_py.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
