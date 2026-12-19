"""Python side of the seed-replication study in test_dml_sequence_seed_screen.py.

Run::

    python tests/reference_parity/_fixtures/_generate_dml_sequence_seed_mc_py.py

Same data (``dml_sequence.csv``) and the same 30 seeds ``1000 + 100000 k``
as ``_generate_dml_sequence_seed_mc_R.R``. The learners and the number of
folds are those of the single-run comparison in
``test_dml_sequence_parity.py`` (cross-validated lasso for the outcome
regressions, logistic regression for the treatment models, three folds),
fixed before this study was run.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import sklearn
from sklearn.linear_model import LassoCV, LogisticRegression

import statspai as sp

HERE = pathlib.Path(__file__).parent


def main() -> None:
    df = pd.read_csv(HERE / "dml_sequence.csv")
    runs = []
    for k in range(1, 31):
        seed = 1000 + 100000 * k
        r = sp.dml_sequence(
            df,
            "y",
            ["d1", "d2"],
            [["x0", "z0"], ["x1", "z1"]],
            outcome_learner=LassoCV(cv=3),
            treat_learner=LogisticRegression(),
            n_folds=3,
            seed=seed,
        )
        means = r.detail["estimate"].to_numpy()
        runs.append(
            {
                "seed": seed,
                "effect": float(r.estimate),
                "se": float(r.se),
                "mean_treat": float(means[0]),
                "mean_control": float(means[1]),
                "n_trimmed": int(r.model_info["n_trimmed"]),
            }
        )
    out = {
        "versions": {"statspai": sp.__version__, "scikit-learn": sklearn.__version__},
        "runs": runs,
    }
    (HERE / "dml_sequence_seed_mc_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
