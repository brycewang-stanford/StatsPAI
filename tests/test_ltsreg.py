"""sp.ltsreg: optimality, equivariance, resistance and correction factors."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _data(n=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 1 + 2 * x + rng.normal(size=n)
    y[:3] += 20
    return pd.DataFrame({"y": y, "x": x})


def _best_by_hand(d, h):
    X = np.column_stack([np.ones(len(d)), d["x"]])
    y, best = d["y"].to_numpy(), np.inf
    for s in combinations(range(len(d)), h):
        i = list(s)
        e = y[i] - X[i] @ np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        best = min(best, float(e @ e))
    return best


def test_small_samples_are_solved_exactly():
    d = _data(n=12)
    m = sp.ltsreg("y ~ x", d, h=8, small_sample=False)
    assert m.model_info["objective"] == pytest.approx(_best_by_hand(d, 8), rel=1e-10)


def test_full_coverage_is_least_squares():
    d = _data()
    m = sp.ltsreg("y ~ x", d, coverage=1.0, reweight=False)
    r = sp.regress("y ~ x", data=d)
    np.testing.assert_allclose(m.params[r.params.index], r.params, rtol=1e-10)


def test_regression_scale_and_affine_equivariance():
    d = _data(40)
    a = sp.ltsreg("y ~ x", d)
    b = sp.ltsreg("y ~ x", d.assign(y=-3 * d.y + 5 * d.x + 2, x=d.x))
    assert b.params["x"] == pytest.approx(-3 * a.params["x"] + 5, rel=1e-9)
    c = sp.ltsreg("y ~ x", d.assign(x=10 * d.x + 4))
    assert c.params["x"] == pytest.approx(a.params["x"] / 10, rel=1e-9)
    assert c.std_errors["x"] == pytest.approx(a.std_errors["x"] / 10, rel=1e-8)


def test_moving_an_outlier_further_changes_nothing():
    d = _data(60, seed=2)
    e = d.copy()
    e.loc[:2, "y"] = 1e6
    a, b = sp.ltsreg("y ~ x", d), sp.ltsreg("y ~ x", e)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-9)
    assert (a.model_info["weights"].iloc[:3] == 0).all()


def test_correction_makes_the_scale_unbiased_for_normal_errors():
    """Mean of the corrected raw scale over fresh normal samples is sigma;
    without the factor it is a fifth below."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=25)
    raw, factor = [], None
    for _ in range(150):
        d = pd.DataFrame({"y": 3 * rng.normal(size=25), "x": x})
        if factor is None:
            factor = sp.ltsreg("y ~ x", d).model_info["correction_raw"]
        m = sp.ltsreg("y ~ x", d, small_sample=False, n_resample=100)
        raw.append(m.model_info["raw_scale"])
    assert np.mean(raw) < 0.85 * 3
    assert factor * np.mean(raw) == pytest.approx(3.0, rel=0.08)


def test_robreg_method_lts_is_ltsreg():
    d = _data(30)
    a, b = sp.robreg("y ~ x", d, method="lts"), sp.ltsreg("y ~ x", d)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)


def test_refusals():
    d = _data()
    with pytest.raises(MethodIncompatibility, match="coverage"):
        sp.ltsreg("y ~ x", d, coverage=0.3)
    with pytest.raises(MethodIncompatibility, match="h="):
        sp.ltsreg("y ~ x", d, h=2)
    with pytest.raises(DataInsufficient, match="ltsreg"):
        sp.ltsreg("y ~ x", d.iloc[:3])
    with pytest.raises(Exception, match="scale is zero"):
        sp.ltsreg("y ~ x", d.assign(y=1 + 2 * d.x + (np.arange(16) < 3) * 9.0))
