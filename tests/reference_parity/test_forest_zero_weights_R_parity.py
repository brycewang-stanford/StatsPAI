"""Observation weights of zero in the forest family against grf 2.6.1.

grf keeps a row of weight zero: it can be drawn, it counts towards
``min.node.size`` and the ``alpha`` rule, and it adds nothing to a mean. A tree
grown on every row has no random part (see ``test_opt27_forest_R_parity.py``),
so grf and StatsPAI must print the same predictions
(``_fixtures/_generate_forest_zero_weights_R.R``). Until 2026-12 the split
search of StatsPAI divided by the zero weight of a child and stopped.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

from .test_opt27_forest_R_parity import (
    PLAIN,
    SHOWN,
    D,
    X,
    close,
    grown,
    predict,
    size,
    solvable,
)

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "forest_zero_weights_R.json").read_text(encoding="utf-8"))
DATA = D.assign(v0=R["v0"])
assert callable(grown)  # the fixture of the module above

# grf's own answer depends on the seed in the other cases of the file: with
# small leaves it can end in a node without any weight, whose mean is 0 / 0.
CASES = [
    (kind, k)
    for kind, sizes in R["tree"].items()
    for k in range(3)
    if sizes[k]["deterministic"]
]


@pytest.mark.parametrize("kind, k", CASES)
def test_a_full_sample_tree_with_zero_weights_is_the_tree_of_grf(grown, kind, k):
    ref = R["tree"][kind][k]
    bags = {} if kind == "surv" else {"ci_group_size": 1}
    options = dict(PLAIN, weights="v0", min_samples_leaf=size(kind, k), **bags)
    forest = grown(kind, DATA, **options)
    assert int(np.sum(forest.left == -1)) == ref["leaves"] > 1
    p = predict(kind, forest, DATA)
    want = np.array(ref["pred"], dtype=float)
    if kind == "surv":
        close(p[SHOWN[::6]], want)
        return
    ok = np.ones(len(SHOWN), dtype=bool)
    if kind == "lm":  # a leaf with fewer weighted rows than coefficients: 0 / 0
        x = np.ascontiguousarray(DATA[X].to_numpy(float))[SHOWN]
        ok = solvable(kind, forest, x)
    assert ok.sum() >= 30
    close(p[SHOWN][ok], want[ok])


def test_the_fixture_has_zero_weights_and_covers_the_family():
    v0 = np.asarray(R["v0"], dtype=float)
    assert (v0 == 0).sum() == 105 and (v0 >= 0).all()
    assert {kind for kind, _ in CASES} == set(R["tree"])


def test_a_forest_with_zero_weights_has_finite_predictions():
    """Small leaves, where a child without weight used to stop the search."""
    fit = sp.regression_forest(
        DATA, "y", X, weights="v0", n_estimators=50, min_samples_leaf=1, random_state=1
    )
    assert np.isfinite(np.asarray(fit.predictions, dtype=float)).all()
