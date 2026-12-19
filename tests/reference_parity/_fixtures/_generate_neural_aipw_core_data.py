"""Data and frozen nuisance values for ``test_neural_aipw_core_r_parity.py``.

``sp.dragonnet`` and ``sp.gnn_causal`` fit their nuisance functions with a
neural network / a random forest, which no R package reproduces. Their last
step is deterministic: the AIPW scores formed from the fitted outcome
predictions and propensity, their mean and their standard error. This
script runs each estimator once and freezes the nuisance values it
produced next to the data, so that R can apply its own AIPTW to exactly
the same numbers (``_generate_neural_aipw_core_R.R``).

Writes

* ``neural_aipw_core_data.csv``: ``block`` (``dragonnet`` or ``gnn``),
  ``y``, ``d``, ``x1``, ``x2`` and the fitted ``mu0``, ``mu1``, ``e``
  (propensity after the estimator's own clipping);
* ``neural_aipw_core_edges.csv``: the undirected edge list (1-based
  ``i``, ``j``) of the network of the ``gnn`` block. Units 1 and 2 have
  no neighbours.

The frozen nuisances are one training run on the machine that wrote the
file (its torch and scikit-learn versions are recorded in
``neural_aipw_core_data.meta.json``). They are inputs, not claims: the test
never asks a new training run to reproduce them.

Needs ``torch``. Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_neural_aipw_core_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent


def dragonnet_block(rng: np.random.Generator) -> pd.DataFrame:
    n = 400
    x1, x2 = rng.normal(size=(2, n))
    # strong selection on x1, so that some propensities reach the clip
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.5 * x1)))
    y = 1 + x1 + 0.5 * x2 + (1.0 + 0.5 * x2) * d + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    res = sp.dragonnet(
        df, y="y", treat="d", covariates=["x1", "x2"], epochs=120, random_state=7
    )
    info = res.model_info
    df["mu0"], df["mu1"], df["e"] = info["mu0"], info["mu1"], info["propensity"]
    df.insert(0, "block", "dragonnet")
    return df


def gnn_block(rng: np.random.Generator):
    n = 150
    upper = np.triu(rng.random((n, n)) < 0.04, 1)
    upper[:2, :] = False  # units 1 and 2 are isolates
    upper[:, :2] = False
    adjacency = (upper | upper.T).astype(float)
    x1, x2 = rng.normal(size=(2, n))
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.8 * x1)))
    y = 1 + x1 + 0.5 * x2 + d + 0.6 * (adjacency @ x1) / 5 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    res = sp.gnn_causal(
        df,
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        adjacency=adjacency,
        n_trees=100,
        random_state=3,
    )
    df["mu0"], df["mu1"] = res.detail["mu0"], res.detail["mu1"]
    df["e"] = res.detail["propensity"]
    df.insert(0, "block", "gnn")
    i, j = np.nonzero(np.triu(adjacency, 1))
    edges = pd.DataFrame({"i": i + 1, "j": j + 1})
    return df, edges


def main() -> None:
    import sklearn
    import torch

    rng = np.random.default_rng(20261220)
    dragon = dragonnet_block(rng)
    gnn, edges = gnn_block(rng)
    data = pd.concat([dragon, gnn], ignore_index=True)
    data.to_csv(HERE / "neural_aipw_core_data.csv", index=False, float_format="%.17g")
    edges.to_csv(HERE / "neural_aipw_core_edges.csv", index=False)
    meta = {
        "statspai": sp.__version__,
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "n": {"dragonnet": len(dragon), "gnn": len(gnn)},
        "n_edges": len(edges),
        "n_clipped_propensities": int(
            ((dragon["e"] <= 0.01) | (dragon["e"] >= 0.99)).sum()
        ),
    }
    (HERE / "neural_aipw_core_data.meta.json").write_text(
        json.dumps(meta, indent=1) + "\n", encoding="utf-8"
    )
    print(meta)


if __name__ == "__main__":
    main()
