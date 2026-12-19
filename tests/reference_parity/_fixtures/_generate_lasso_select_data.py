"""Write the extra data files of test_lasso_select_R_parity.py.

``lasso_select_wide.csv``: 40 rows and 60 predictors (more predictors than
rows, so ``sp.lasso_select`` takes its residual-update solver instead of
the Gram one), four of them with an effect. Rounded to six decimals.

``lasso_select_folds.csv``: the fold of every row that
``sp.lasso_select(..., method="cv", n_folds=K, seed=S)`` uses, for the two
designs of the test. The rule is NumPy's ``default_rng(S).permutation(n)``
cut into K consecutive blocks (the first ``n % K`` blocks one longer);
block ``k`` is fold ``k``. R reads this file for ``cv.glmnet(foldid=)``.

The tall design is ``shrinkage.csv`` (``_generate_shrinkage_data.py``).
Run once: ``python _generate_lasso_select_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def folds(n: int, k: int, seed: int) -> np.ndarray:
    perm = np.random.default_rng(seed).permutation(n)
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    out = np.empty(n, dtype=int)
    start = 0
    for j, size in enumerate(sizes):
        out[perm[start : start + size]] = j + 1
        start += size
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(20261221)
    n, p = 40, 60
    x = rng.normal(size=(n, p)) * rng.uniform(0.5, 3.0, size=p)
    y = 1.0 + 1.2 * x[:, 0] - 0.8 * x[:, 7] + 0.5 * x[:, 20] + 0.4 * x[:, 41]
    y = y + rng.normal(size=n)
    wide = pd.DataFrame(x, columns=[f"w{j}" for j in range(1, p + 1)]).round(6)
    wide.insert(0, "y", np.round(y, 6))
    wide.to_csv(HERE / "lasso_select_wide.csv", index=False, lineterminator="\n")

    rows = []
    for design, n_rows, k, seed in (("tall", 120, 6, 42), ("wide", 40, 5, 7)):
        f = folds(n_rows, k, seed)
        rows += [(design, i + 1, int(f[i])) for i in range(n_rows)]
    pd.DataFrame(rows, columns=["design", "row", "fold"]).to_csv(
        HERE / "lasso_select_folds.csv", index=False, lineterminator="\n"
    )
