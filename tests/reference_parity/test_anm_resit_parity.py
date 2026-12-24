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
    """Same Gaussian process, same kernel test. The hyperparameter search of
    scikit-learn moves the p-values by 1e-7 between SciPy versions."""
    for case in REF["anm"]:
        d = pd.DataFrame(case["data"], columns=["x", "y"])
        res = sp.anm(d, "x", "y", test="kci")
        assert res.pvalue_forward == pytest.approx(case["forward"], rel=1e-6)
        assert res.pvalue_backward == pytest.approx(case["backward"], rel=1e-6)


def _fit(case, **kwargs):
    d = pd.DataFrame(case["data"], columns=REF["columns"])
    return sp.resit(d, regressor=KNeighborsRegressor(9), **kwargs)


@pytest.mark.parametrize("case", REF["resit"])
def test_resit_with_lingams_hsic_equals_lingam(case):
    """Order, graph, and the statistic and p-value of every pruning test."""
    res = _fit(case, hsic_rule="lingam")
    assert res.order == [REF["columns"][i] for i in case["order"]]
    np.testing.assert_array_equal(res.adjacency.values, np.array(case["adjacency"]))
    want = np.array(case["tests"])
    assert len(res.tests) == len(want) == 6
    np.testing.assert_allclose(res.tests["statistic"], want[:, 0], rtol=1e-10)
    np.testing.assert_allclose(res.tests["pvalue"], want[:, 1], rtol=1e-8)


def test_resit_default_gives_lingams_orders():
    """The default is the test of ``sp.hsic_test`` and R's ``dHSIC``. The
    orders are lingam's; one graph differs, on a pruning test next to the
    5% line."""
    same = 0
    for case in REF["resit"]:
        res = _fit(case)
        assert res.order == [REF["columns"][i] for i in case["order"]]
        equal = np.array_equal(res.adjacency.values, np.array(case["adjacency"]))
        same += equal
        if not equal:
            assert np.abs(res.tests["pvalue"] - 0.05).min() < 0.01
    assert same >= len(REF["resit"]) - 1


def test_resit_rejects_an_unknown_hsic_rule():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="hsic_rule"):
        _fit(REF["resit"][0], hsic_rule="gretton")
