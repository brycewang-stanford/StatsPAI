"""Panel estimators without absorbed effects, with a timestamp regressor.

Companion of ``test_fixed_effects_far_regressor_parity.py`` (mean 1.7e9, sd
5) for the fits with a constant: random effects, between, pooled, ML, first
differences, Mundlak / Chamberlain, system GMM, and the tests on the result.
Up to 1.70.0 ``sp.panel`` refused such a regressor or, with ``method='mle'``,
``effect='twoways'`` and ``method='system'``, returned wrong slopes without a
warning.

The model is the same when the timestamp is measured from 1.7e9, except for
the constant, and that is the fit the references hold: on the raw timestamp
Stata 18 and R plm 2.6.7 drop the variable or lose its digits themselves (see
the two generators). Asserted at 1e-6, the package-wide bar.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "panel_far_regressor_R.json").read_text(encoding="utf-8"))
_ROWS = pd.read_csv(_FIX / "panel_far_regressor_Stata.csv", na_values=".")
STATA = {(r.case, r.origin, r.term): (r.coef, r.se) for r in _ROWS.itertuples()}
ORIGIN = 1.7e9


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(_FIX / "fixed_effects_far_regressor_data.csv")
    assert d["stamp"].mean() > 1e8 * d["stamp"].std()
    return d


def _fit(data, method, formula="y ~ stamp + x", **kwargs):
    return sp.panel(data, formula, entity="unit", time="wave", method=method, **kwargs)


def _stata(case, *terms):
    return np.array([STATA[case, "centred", t] for t in terms]).T.ravel()


def _slopes(res):
    xs = ["stamp", "x"]
    return np.r_[res.params[xs], res.std_errors[xs]]


@pytest.mark.parametrize(
    "case, method, options",
    [
        ("pooled", "pooled", {}),
        ("pooled cluster", "pooled", {"cluster": "unit"}),
        ("re", "re", {}),
        ("re cluster", "re", {"cluster": "unit"}),
        ("be", "be", {}),
        ("mle", "mle", {}),
        ("fd", "fd", {"ssc": "stata"}),
    ],
)
def test_slopes_match_stata(data, case, method, options):
    terms = ("s_centred", "x")
    res = _fit(data, method, **options)
    np.testing.assert_allclose(_slopes(res), _stata(case, *terms), rtol=1e-6)


@pytest.mark.parametrize("case", ["pooled", "be"])
def test_constant_is_the_one_of_the_raw_timestamp(data, case):
    """Conventional ``regress`` and ``xtreg, be`` keep enough digits for the
    constant on the raw column, -1.2e8 and -5.0e7."""
    res = _fit(data, case)
    want = STATA[case, "raw", "_cons"]
    got = (res.params["Intercept"], res.std_errors["Intercept"])
    np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("method", ["re", "be", "pooled", "mle", "mundlak"])
def test_only_the_constant_depends_on_the_origin(data, method):
    near = data.assign(stamp=data["stamp"] - ORIGIN)
    far, ref = _fit(data, method), _fit(near, method)
    slopes = [c for c in ref.params.index if c != "Intercept"]
    moved = sum(ref.params[c] for c in slopes if c.endswith("stamp"))
    want = ref.params["Intercept"] - ORIGIN * moved
    np.testing.assert_allclose(far.params["Intercept"], want, rtol=1e-9)
    np.testing.assert_allclose(far.params[slopes], ref.params[slopes], rtol=1e-9)
    np.testing.assert_allclose(far.predict(), ref.predict(), atol=1e-6)
    if method != "mundlak":  # new data would need the unit means
        np.testing.assert_allclose(far.predict(data), ref.predict(near), atol=1e-6)
    pd.testing.assert_frame_equal(far._panel_data[data.columns], data)


def test_components_and_tests_match_stata(data):
    res = _fit(data, "re")
    got = [res.model_info["sigma_u"], res.model_info["sigma_e"]]
    want = [STATA["re", "centred", t][0] for t in ("sigma_u", "sigma_e")]
    np.testing.assert_allclose(got, want, rtol=1e-6)
    want = STATA["mle", "centred", "ll"][0]
    got = _fit(data, "mle").diagnostics["Log-Likelihood"]
    np.testing.assert_allclose(got, want, rtol=1e-9)
    for test, case, term in (
        (res.bp_lm_test(), "xttest0", "lm"),
        (res.f_test_effects(), "fe", "F_u"),
        (res.hausman_test(), "hausman", "chi2"),
    ):
        want = STATA[case, "centred", term][0]
        np.testing.assert_allclose(test["statistic"], want, rtol=1e-6)


@pytest.mark.parametrize("case", sorted(set(R) - {"provenance"}))
def test_variance_components_match_plm(data, case):
    sample, effect, random_method = case.split()
    if sample == "unbalanced":
        data = data.drop(index=range(2, len(data), 11))
    with warnings.catch_warnings():
        # a negative variance component is set to zero with a warning
        warnings.simplefilter("ignore", UserWarning)
        res = _fit(data, "re", random_method=random_method, effect=effect, ssc="none")
    want = np.r_[R[case]["coef"][1:], R[case]["se"][1:]]
    # plm divides the standard errors of an unbalanced two-way fit by sigma_e;
    # test_panel_re_components_parity.py undoes that and compares them
    n = 2 if (sample, effect) == ("unbalanced", "twoways") else 4
    np.testing.assert_allclose(_slopes(res)[:n], want[:n], rtol=1e-6)


def test_system_gmm_matches_xtabond2(data):
    res = sp.panel(
        data,
        "y ~ stamp + x",
        entity="unit",
        time="wave",
        method="system",
        gmm_lags=(2, 4),
        robust="robust",
    )
    want = _stata("system", "s_centred", "x")
    np.testing.assert_allclose(_slopes(res), want, rtol=1e-6)
    near = STATA["system", "centred", "_cons"][0]
    cons = near - ORIGIN * STATA["system", "centred", "s_centred"][0]
    np.testing.assert_allclose(res.params["_cons"], cons, rtol=1e-6)


def test_a_far_predetermined_variable_is_reported(data):
    """Its lagged levels are instruments, so its origin is part of the model
    and cannot be moved for the user."""
    with pytest.warns(AssumptionWarning, match="lagged levels of"):
        sp.xtabond(data, y="y", predetermined=["stamp"], id="unit", time="wave")


@pytest.mark.parametrize("estimator", ["gls", "minimum_distance"])
def test_chamberlain(data, estimator):
    """Two regressors in eight periods need more units than the 40 here."""
    rng = np.random.default_rng(4)
    n, t = 90, 4
    d = pd.DataFrame({"unit": np.repeat(range(n), t), "wave": np.tile(range(t), n)})
    d["stamp"] = np.round(rng.normal(size=n * t) * 5 + d["unit"] % 9)
    d["y"] = 0.2 * d["stamp"] + (d["unit"] % 9) / 3 + rng.normal(size=n * t)
    far = d.assign(stamp=d["stamp"] + ORIGIN)
    a, b = (
        _fit(q, "chamberlain", "y ~ stamp", cre_estimator=estimator) for q in (d, far)
    )
    slopes = [c for c in a.params.index if c != "Intercept"]
    np.testing.assert_allclose(b.params[slopes], a.params[slopes], rtol=1e-8)
    np.testing.assert_allclose(b.std_errors[slopes], a.std_errors[slopes], rtol=1e-8)
    np.testing.assert_allclose(b.predict(far), a.predict(d), atol=1e-6)


def test_the_timestamp_may_also_be_the_time_key(data):
    d = data.assign(stamp=data["wave"] * 86400.0)
    near, far = (
        sp.panel(q, "y ~ stamp + x", entity="unit", time="stamp", method="re")
        for q in (d, d.assign(stamp=d["stamp"] + 1e9))
    )
    np.testing.assert_allclose(_slopes(far), _slopes(near), rtol=1e-8)
    assert far._time == "stamp"
    assert not [c for c in far._panel_data.columns if c.startswith("_key_")]
