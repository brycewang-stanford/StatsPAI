"""``sp.random_forest`` without randomness against R ``randomForest``.

A random forest is random twice over: the rows drawn for each tree and the
predictors tried at each split. With one tree grown on all rows without
replacement and every predictor tried, nothing is drawn, and the forest is
the unique regression tree of the data. ``randomForest`` 4.7-1.2 on the same
CSV (``_fixtures/_generate_random_forest_core_R.R``) gives the reference:
fitted values, predictions at new points and the node-purity importance
(``IncNodePurity``, the decrease of the residual sum of squares summed over
the splits on a variable, which is the ``impurity`` column here).

The forests with randomness are compared with ``randomForest`` only as a
screen over R seeds (``test_ml_r_parity.py``).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_DIR = pathlib.Path(__file__).parent / "_fixtures"
X = ["a", "b", "c"]
NEW = pd.DataFrame({"a": [0.2, 0.5, 0.8], "b": [-1.0, 0.0, 1.0], "c": [0.5, 1, 2]})


@pytest.fixture(scope="module")
def ref():
    return json.loads((_DIR / "random_forest_core_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("nodesize", [5, 20, 50])
def test_deterministic_forest_is_randomforests_tree(ref, nodesize):
    data = pd.read_csv(_DIR / "ml_R_data.csv")
    r = ref[f"nodesize_{nodesize}"]
    fit = sp.random_forest(
        data,
        "y",
        X,
        n_trees=1,
        replace=False,
        sample_size=1.0,
        max_features=3,
        min_node=nodesize,
        importance=False,
        seed=0,
    )
    # Leaf means of at most 200 four-decimal numbers. scikit-learn stores the
    # predictors in single precision and R in double: the leaf an observation
    # falls in is the same, the mean differs in the last digits.
    np.testing.assert_allclose(fit.predict(data), r["fitted"], rtol=1e-9)
    np.testing.assert_allclose(fit.predict(NEW), r["new"], rtol=1e-9)
    # Sums of squares over the splits of each variable.
    ours = fit.importance["impurity"]
    np.testing.assert_allclose(
        [ours[v] for v in X], [r["purity"][v] for v in X], rtol=1e-9
    )
