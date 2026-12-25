"""Two-way clustered two-step GMM: Stata ``ivreg2, gmm2s cluster(a b)``.

Through 1.63 ``sp.iv(method='gmm', cluster=[a, b])`` clustered the weight
matrix and the variance on the first name alone, so the standard errors were
one-way and changed with the order of the list. ``ivreg2`` uses the
inclusion-exclusion matrix of the moments for both, with the finite-sample
factor of the smaller dimension, and stops when that matrix has no inverse.

Reference: ``_generate_iv_gmm_twoway_Stata.do`` (ivreg2 4.1.12, ivreghdfe).
``ivreg2`` prints the efficient-GMM variance, ``gmm_vcov='efficient'`` here;
with its ``wmatrix()`` option it prints the sandwich, our default.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient

_FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(
    _FIX / "iv_gmm_twoway_Stata.csv", skipinitialspace=True, na_values="."
)
DATA = pd.read_csv(_FIX / "iv_gmm_twoway_data.csv")
MENU = pd.read_csv(_FIX / "vce_menu_data.csv")
OVER, JUST = "y ~ x1 + (d ~ z1 + z2 + z3)", "y ~ x1 + (d ~ z1)"
TWO = ["g", "t"]
EFF = {"gmm_vcov": "efficient"}


def _fit(formula: str = OVER, data: pd.DataFrame = DATA, **kw: Any) -> Any:
    kw = {"cluster": TWO, "method": "gmm", **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.iv(formula, data, **kw)


def _check(fit: Any, key: str) -> None:
    rows = REF[REF["key"] == key].to_dict("records")
    assert rows
    for r in rows:
        term = {"_cons": "Intercept"}.get(r["term"], r["term"])
        np.testing.assert_allclose(fit.params[term], r["b"], rtol=1e-9)
        np.testing.assert_allclose(fit.std_errors[term], r["se"], rtol=1e-9)
        np.testing.assert_allclose(fit.pvalues[term], r["p"], rtol=1e-7)
        ci = np.asarray(fit.conf_int().loc[term], dtype=float)
        np.testing.assert_allclose(ci, [r["lo"], r["hi"]], rtol=1e-8)


@pytest.mark.parametrize(
    "key,kw",
    [
        ("over_small", dict(formula=OVER, **EFF)),
        ("just_small", dict(formula=JUST, **EFF)),
        ("over_nosmall", dict(formula=OVER, small=False, **EFF)),
        ("just_nosmall", dict(formula=JUST, small=False, **EFF)),
        ("over_aw_small", dict(formula=OVER, weights="w", **EFF)),
        ("over_absorb", dict(formula=OVER, absorb="h", **EFF)),
        ("sandwich_small", dict(formula=OVER)),
        ("sandwich_nosmall", dict(formula=OVER, small=False)),
        ("robustw_small", dict(formula=OVER, wmatrix="robust")),
    ],
)
def test_two_way_gmm_is_ivreg2(key: str, kw: dict) -> None:
    fit = _fit(**kw)
    _check(fit, key)
    if key.startswith("over"):
        j = REF.loc[REF["key"] == key, ["j", "jp"]].iloc[0]
        stat = fit.model_info.get("hansen_j") or {}
        got = [
            v
            for k, v in fit.diagnostics.items()
            if "Hansen" in k and ("statistic" in k or "p-value" in k)
        ] or [stat.get("statistic"), stat.get("pvalue")]
        np.testing.assert_allclose(got[:2], j, rtol=1e-8)


def test_the_order_of_the_cluster_variables_does_not_matter() -> None:
    a, b = _fit(), _fit(cluster=TWO[::-1])
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)


def test_iterated_gmm_solves_its_own_two_way_moments() -> None:
    """At the fixed point, X'W S(b)^-1 W'(y - Xb) = 0 with the two-way S."""
    fit = _fit(method="igmm", **EFF)
    X = np.column_stack([np.ones(len(DATA)), DATA[["x1", "d"]]])
    W = np.column_stack([np.ones(len(DATA)), DATA[["x1", "z1", "z2", "z3"]]])
    e = DATA["y"].to_numpy() - X @ fit.params[["Intercept", "x1", "d"]].to_numpy()
    S = sum(
        s * (lambda m: m.T @ m)(pd.DataFrame(W * e[:, None]).groupby(c).sum().values)
        for s, c in (
            (1, DATA["g"].values),
            (1, DATA["t"].values),
            (-1, DATA["g"].values * 100 + DATA["t"].values),
        )
    )
    foc = X.T @ W @ np.linalg.solve(S, W.T @ e)
    se = fit.std_errors[["Intercept", "x1", "d"]].to_numpy()
    assert np.max(np.abs(foc * se)) < 1e-7


def test_a_matrix_that_is_not_positive_definite_is_refused() -> None:
    """ivreg2 exits with r(506) on this design."""
    assert float(REF.loc[REF["key"] == "not_pd_rc", "b"].iloc[0]) == 506
    f, two = "y ~ (d ~ z1 + z2) + x1 + x2 + x3", ["g", "yr"]
    with pytest.raises(DataInsufficient, match="not positive definite"):
        _fit(f, MENU, cluster=two)
    # the hint works: robust weights, two-way variance
    fit = _fit(f, MENU, cluster=two, wmatrix="robust")
    assert np.isfinite(fit.std_errors).all()


def test_exactly_identified_is_two_stage_least_squares() -> None:
    """Any weight gives the IV estimate; the variance is the 2SLS one."""
    f, two = "y ~ (d ~ z1) + x1 + x2 + x3", ["g", "yr"]
    gmm = _fit(f, MENU, cluster=two)
    tsls = _fit(f, MENU, cluster=two, method="2sls")
    np.testing.assert_allclose(gmm.params, tsls.params, rtol=1e-10)
    np.testing.assert_allclose(gmm.std_errors, tsls.std_errors, rtol=1e-9)
