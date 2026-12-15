"""sp.causal_tree against the authors' R package causalTree on the same CSV
(``_fixtures/_generate_causal_tree_R.R``): the cut points and the sizes of
the leaves, the gain of every split, and the effects in both samples."""

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3"]


@lru_cache(maxsize=1)
def _ref():
    return json.loads((FIX / "causal_tree_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("ours,theirs", [("ct", "CT"), ("fit", "fit")])
@pytest.mark.parametrize("honest", [True, False])
def test_tree_matches_causaltree(ours, theirs, honest):
    data = pd.read_csv(FIX / "causal_tree_R_data.csv")
    ref = _ref()[f"{theirs}_{str(honest).upper()}"]
    options = dict(split_rule=ours, min_leaf=20, max_depth=30, prune="none")
    train = data[data["est"] == 0]
    if honest:
        fit = sp.causal_tree(data, "y", "w", X, est_sample="est", **options)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sp.causal_tree(train, "y", "w", X, honest=False, **options)
    nodes = fit.nodes
    np.testing.assert_allclose(
        np.sort(fit.leaves["effect_train"]), np.sort(ref["train"]), rtol=1e-9
    )
    assert sorted(nodes["variable"].dropna()) == sorted(ref["variable"])
    # causalTree leaves the factor 1/2 of split.alpha in the honest criterion
    gain = nodes.loc[~nodes["leaf"], "penalty"] * len(train) / (2 if honest else 1)
    np.testing.assert_allclose(np.sort(gain), np.sort(ref["gain"]), rtol=1e-8)
    assert float(nodes.loc[2, "rule"].split("<")[1]) == pytest.approx(
        ref["first_cut"], rel=1e-5
    )
    if honest:
        np.testing.assert_allclose(
            np.sort(fit.leaves["effect"]), np.sort(ref["honest"]), rtol=1e-9
        )
        est = data[data["est"] == 1]
        np.testing.assert_allclose(fit.predict(est)[:10], ref["pred"], rtol=1e-9)


def test_first_squared_t_split_matches_causaltree():
    """Deeper down causalTree sometimes takes a cut whose squared t statistic,
    by the formula in its own documentation, is below the largest one (8.74
    against 8.81 in a sample tried), so only the first split is compared;
    the maximisation itself is checked in tests/test_causal_tree.py."""
    data = pd.read_csv(FIX / "causal_tree_R_data.csv")
    ref = _ref()["tstats_TRUE"]
    fit = sp.causal_tree(
        data,
        "y",
        "w",
        X,
        est_sample="est",
        split_rule="tstat",
        min_leaf=20,
        prune="none",
        max_depth=1,
    )
    cut = float(fit.nodes.loc[2, "rule"].split("<")[1])
    assert cut == pytest.approx(ref["first_cut"], rel=1e-5)
    gain = fit.nodes.loc[1, "penalty"] * 400 / 2
    assert gain == pytest.approx(ref["first_gain"], rel=1e-9)
