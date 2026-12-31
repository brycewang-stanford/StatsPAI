"""Fixed-effects fits with a Unix timestamp regressor vs R fixest / Stata.

A regressor whose mean is far above its spread (seconds since 1970 for an
experiment that ran for a minute: mean 1.7e9, sd 5) loses its digits when the
effects are taken out in its own units, because an iterative projection stops
at a fraction of ``max|x|``. ``sp.hdfe_ols`` was off by up to half and
``sp.panel(method='fe')`` refused the regressor or returned a wrong
coefficient, up to 1.69.0. The mean is now subtracted first; the effects absorb it.

References (``_fixtures/fixed_effects_far_regressor_*``): R 4.5.2 with fixest
0.14.0 and Stata 18 ``xtreg, fe`` on the same CSV. Asserted at 1e-6, the
package-wide bar; observed 2e-8 or better.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_NAME = "fixed_effects_far_regressor"
R = json.loads((_FIX / f"{_NAME}_R.json").read_text(encoding="utf-8"))
R.pop("provenance")
XS = ["stamp", "x"]


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(_FIX / f"{_NAME}_data.csv")
    assert d["stamp"].mean() > 1e8 * d["stamp"].std()
    return d


def _numbers(res, names):
    se = getattr(res, "std_errors", None)
    if se is None:
        return np.r_[res.coef()[names], res.se()[names]]
    return np.r_[res.params[names], se[names]]


def _check(res, key, names=XS):
    want = np.r_[R[key]["coef"], R[key]["se"]]
    np.testing.assert_allclose(_numbers(res, names), want, rtol=1e-6)


@pytest.mark.parametrize("fe", ["unit", "unit + wave"])
@pytest.mark.parametrize("entry", ["feols", "hdfe_ols", "panel"])
def test_ols_matches_fixest(data, entry, fe):
    fml = f"y ~ stamp + x | {fe}"
    if entry == "panel":
        method = "fe" if fe == "unit" else "twoway"
        res = sp.panel(data, "y ~ stamp + x", entity="unit", time="wave", method=method)
    elif entry == "feols":
        res = sp.feols(fml, data, vcov="iid")
        _check(sp.feols(fml, data, cluster="unit"), f"ols cluster | {fe}")
        weighted = sp.feols(fml, data, weights="w", vcov="hetero")
        _check(weighted, f"ols weights | {fe}")
    else:
        res = sp.hdfe_ols(fml, data)
    _check(res, f"ols iid | {fe}")


@pytest.mark.parametrize("fe", ["unit", "unit + wave"])
def test_poisson_matches_fixest(data, fe):
    res = sp.fepois(f"count ~ stamp + x | {fe}", data, vcov="iid")
    _check(res, f"poisson iid | {fe}")


@pytest.mark.parametrize("fe", ["unit", "unit + wave"])
def test_varying_slope_on_the_timestamp(data, fe):
    """``unit[stamp]``; fixest itself needs the shorter timestamp here."""
    res = sp.feols(f"y ~ x | {fe.replace('unit', 'unit[stamp]')}", data, vcov="iid")
    _check(res, f"slope {fe}", ["x"])


@pytest.mark.parametrize("vce", ["conventional", "cluster"])
def test_slopes_and_constant_match_xtreg(data, vce):
    """Stata's clustered SE on the raw timestamp is 0.0198, against 0.0114 once
    Stata is given ``stamp - 1.7e9`` and 0.0114 in fixest on either, so the
    clustered slopes are compared with Stata's fit on the shorter timestamp.
    """
    ref = pd.read_csv(_FIX / f"{_NAME}_Stata.csv").set_index(["case", "term"])
    clustered = {"cluster": "entity", "ssc": "stata"} if vce == "cluster" else {}
    res = sp.panel(
        data, "y ~ stamp + x", entity="unit", time="wave", method="fe", **clustered
    )
    origin = "centred" if clustered else "raw"
    want = ref.loc[f"{origin} {vce}"].loc[[f"s_{origin}", "x"]]
    np.testing.assert_allclose(_numbers(res, XS), want.to_numpy().T.ravel(), rtol=1e-6)
    constant, raw = res.model_info["constant"], ref.loc[("raw conventional", "_cons")]
    assert constant["estimate"] == pytest.approx(raw["coef"], rel=1e-6)
    if not clustered:
        assert constant["se"] == pytest.approx(raw["se"], rel=1e-6)


def test_fitted_values_and_effects_keep_the_callers_units(data):
    near = data.assign(stamp=data["stamp"] - 1.7e9)
    far_fit, near_fit = (
        sp.panel(d, "y ~ stamp + x", entity="unit", time="wave", method="fe")
        for d in (data, near)
    )
    moved = 1.7e9 * near_fit.params["stamp"]
    fitted = [np.ravel(f.data_info["fitted_values"]) for f in (far_fit, near_fit)]
    np.testing.assert_allclose(fitted[0] - moved, fitted[1], atol=1e-5)


def test_demean_does_not_depend_on_the_origin(data):
    far = data[["stamp"]].to_numpy()
    fe = data[["unit", "wave"]]
    out = [np.ravel(sp.demean(s, fe)[0]) for s in (far, far - 1.7e9)]
    np.testing.assert_allclose(out[0], out[1], atol=1e-6)


def test_ordinary_designs_are_not_touched():
    """No shift for a column within 1000 sd of zero, a calendar year included."""
    from statspai.core._projection import origin_shift

    rng = np.random.default_rng(0)
    year = rng.integers(1990, 2020, 200).astype(float)
    X = np.column_stack([rng.normal(size=200), year, np.full(200, 1e9)])
    assert origin_shift(X) is None
    shift = origin_shift(np.column_stack([X, 1.7e9 + X[:, 0]]))
    assert shift is not None
    np.testing.assert_array_equal(shift[:3], 0.0)
