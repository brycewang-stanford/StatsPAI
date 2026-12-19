"""Python side of the seed-replication study in test_rate_split_seed_mc.py.

Run (before the R script, which reads the split this one writes)::

    python tests/reference_parity/_fixtures/_generate_rate_split_seed_mc_py.py

Data: ``ml_causal_cate.csv`` (n = 1000). ``sp.rate_split(..., n_splits=1,
random_state=7)`` splits the rows in two halves, refits the forest on each,
ranks the held-out rows by the fitting half's predictions and evaluates the
RATE on the held-out half's doubly-robust scores. The split is a function of
``random_state`` only, so it is the same in every run; it is written to
``rate_split_seed_mc_split.csv`` for the R side (R cannot reproduce NumPy's
generator), and checked here against the function's own split.

What varies is the forest seed: 100 seeds ``1000 + 100000 k``, forests of
2000 trees (the default) on both sides.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd

import statspai as sp
from statspai.forest.forest_heterogeneity import _split_keys

HERE = pathlib.Path(__file__).parent
SPLIT_SEED = 7
N_SEEDS = 100


def main() -> None:
    df = pd.read_csv(HERE / "ml_causal_cate.csv")
    X = df[[f"x{j}" for j in range(1, 6)]].to_numpy()
    Y, W = df["y"].to_numpy(), df["w"].to_numpy()
    n = len(df)
    train = np.isin(
        np.arange(n),
        np.random.default_rng(SPLIT_SEED).choice(
            np.arange(n), size=int(round(0.5 * n)), replace=False
        ),
    )
    pd.DataFrame({"train": train.astype(int)}).to_csv(
        HERE / "rate_split_seed_mc_split.csv", index=False
    )
    runs = []
    for k in range(1, N_SEEDS + 1):
        seed = 1000 + 100000 * k
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cf = sp.causal_forest(Y=Y, T=W, X=X, n_estimators=2000, random_state=seed)
            if k == 1:
                in_train, in_eval, _ = _split_keys(cf, None, 0.5, SPLIT_SEED)
                assert np.array_equal(in_train, train)
                assert np.array_equal(in_eval, ~train)
            row = {"seed": seed}
            for target in ("AUTOC", "QINI"):
                r = sp.rate_split(cf, target, n_splits=1, random_state=SPLIT_SEED)
                row[target] = {"estimate": float(r["estimate"]), "se": float(r["se"])}
        runs.append(row)
        print(row, flush=True)
    out = {
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
        "split_seed": SPLIT_SEED,
        "num_trees": 2000,
        "runs": runs,
    }
    (HERE / "rate_split_seed_mc_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
