"""``sp.anm`` against ``causal-learn`` 0.1.4 and ``sp.resit`` against
``lingam`` 1.13.0 (fixture ``anm_resit.json``, ``_generate_anm_resit.py``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsRegressor

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "anm_resit.json").read_text(encoding="utf-8")
)


def test_anm_pvalues_equal_causal_learn():
    """Same Gaussian process, same kernel test. Equal to 1e-8 relative with
    one scikit-learn; 1e-3 leaves room for another version stopping the
    hyperparameter search elsewhere."""
    for case in REF["anm"]:
        d = pd.DataFrame(case["data"], columns=["x", "y"])
        res = sp.anm(d, "x", "y", test="kci")
        assert res.pvalue_forward == pytest.approx(case["forward"], rel=1e-3)
        assert res.pvalue_backward == pytest.approx(case["backward"], rel=1e-3)


def test_resit_orders_and_graphs_equal_lingam():
    """All 12 causal orders, and 11 of 12 graphs. lingam estimates the null
    moments of HSIC without the diagonal of the kernels, so p-values differ
    in the second digit; the one graph that differs has a pruning test next
    to the 5% line."""
    same = 0
    for case in REF["resit"]:
        d = pd.DataFrame(case["data"], columns=REF["columns"])
        res = sp.resit(d, regressor=KNeighborsRegressor(9))
        assert res.order == [REF["columns"][i] for i in case["order"]]
        equal = np.array_equal(res.adjacency.values, np.array(case["adjacency"]))
        same += equal
        if not equal:
            assert np.abs(res.tests["pvalue"] - 0.05).min() < 0.01
    assert same >= 11
