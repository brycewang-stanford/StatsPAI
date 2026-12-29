"""``sp.lmtp`` says when a policy leaves the treatments that were observed.

Truth by construction: the outcome is linear in the treatment, so a shift by
``k`` raises the mean by ``k``, and the share outside the range is counted.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    w = rng.normal(size=1500)
    a = 0.5 * w + rng.normal(size=1500)
    b = 0.5 * a + rng.normal(size=1500)
    y = 1 + a + b + 0.5 * w + rng.normal(size=1500)
    return pd.DataFrame({"w": w, "a": a, "b": b, "y": y})


def _fit(data, treatments, shift, baseline=("w",), **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = sp.lmtp(data, "y", treatments, shift, baseline=list(baseline), **kw)
    return res, [w for w in seen if issubclass(w.category, AssumptionWarning)]


def test_a_shift_inside_the_data_is_silent_and_recovers_the_effect(data):
    res, seen = _fit(data, ["b"], 1.0, baseline=("w", "a"))
    assert not seen
    share = res.model_info["diagnostics"]["share_outside_support"]
    assert share == [np.mean(data["b"] + 1.0 > data["b"].max())]
    assert abs(res.model_info["effect"] - 1.0) < 4 * res.model_info["effect_se"] + 0.05


@pytest.mark.parametrize("estimator", ["tmle", "sdr"])
def test_a_shift_out_of_the_data_warns_with_the_share_per_time(data, estimator):
    def policy(v):
        return v + 5.0

    res, seen = _fit(data, ["a", "b"], policy, estimator=estimator)
    want = [float(np.mean(data[c] + 5.0 > data[c].max())) for c in ("a", "b")]
    assert min(want) > 0.5
    assert res.model_info["diagnostics"]["share_outside_support"] == want
    assert len(seen) == 1
    assert "extrapolation" in str(seen[0].message)
    assert seen[0].filename == __file__


def test_a_policy_that_leaves_such_units_alone_has_nothing_outside(data):
    top = data["b"].max()
    res, seen = _fit(data, ["b"], lambda v: np.where(v + 5.0 > top, v, v + 5.0))
    assert not seen
    assert res.model_info["diagnostics"]["share_outside_support"] == [0.0]
