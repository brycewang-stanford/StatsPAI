"""``sp.xtpoisson`` (gamma random effects) vs Stata ``xtpoisson, re`` and R pglm.

References
----------
* ``_fixtures/xtpoisson_re_Stata.json`` from
  ``_generate_xtpoisson_re_Stata.do`` (Stata 18 MP, ``set type double``,
  optimiser run to ``nrtolerance(1e-13)``): plain, ``exposure()``,
  ``offset()`` and the ``irr`` table.
* ``_fixtures/xtpoisson_re_R.json`` from ``_generate_xtpoisson_re_R.R``
  (R 4.5.2, pglm 0.2-4, ``family = poisson, model = "random"``,
  Newton-Raphson to a gradient below 1e-13). pglm reports
  ``sigma = 1 / alpha``, so ``lnalpha = -log(sigma)`` and
  ``se(lnalpha) = se(sigma) / sigma``; it has no exposure or offset.
* Data: ``tests/fixtures/book_dec05r2_multilevel/xtp.csv`` (40 units x 3)
  and ``_fixtures/xtpoisson_re_panel.csv`` (150 units, 2 to 7 rows, two
  regressors, an exposure; ``_generate_xtpoisson_re_data.py``). Both hold
  at most 6 decimals, so every CSV reader parses the same doubles.

Tolerances
----------
The panel likelihood is closed form. The log-likelihood is compared at
1e-12. Estimates at 1e-8: all three sides are optimisers stopped at a
gradient near 1e-13 (observed 8e-11 against Stata, 2e-10 against pglm).
Standard errors at 1e-7: StatsPAI differentiates its analytic score by
central differences, Stata and pglm use analytic Hessians (observed 6e-10).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_BOOK = Path(__file__).resolve().parents[1] / "fixtures" / "book_dec05r2_multilevel"
ST = json.loads((_FIX / "xtpoisson_re_Stata.json").read_text(encoding="utf-8"))
R = json.loads((_FIX / "xtpoisson_re_R.json").read_text(encoding="utf-8"))

B_TOL = 1e-8  # optimiser stopping error on each side (observed 2e-10)
SE_TOL = 1e-7  # central-difference Hessian of the analytic score (6e-10)
LL_TOL = 1e-12  # a closed-form sum evaluated at the maximum


@pytest.fixture(scope="module")
def small() -> pd.DataFrame:
    return pd.read_csv(_BOOK / "xtp.csv")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    d = pd.read_csv(_FIX / "xtpoisson_re_panel.csv")
    return d.assign(lne=np.log(d["e"]))


def _fit(key, small, panel):
    data, x = (small, ["x"]) if key.startswith("small") else (panel, ["x1", "x2"])
    kw = {}
    if key.endswith("exposure"):
        kw["exposure"] = "e"
    if key.endswith("offset"):
        kw["offset"] = "lne"
    return sp.xtpoisson(data, "y", x, "id", **kw)


@pytest.mark.parametrize(
    "key", ["small", "small_exposure", "panel", "panel_exposure", "panel_offset"]
)
def test_xtpoisson_re_matches_stata(small, panel, key):
    ref = ST[key]
    fit = _fit(key, small, panel)
    # e(b): regressors, _cons, /lnalpha -- the order of fit.params
    assert list(fit.params.index)[-2:] == ["_cons", "lnalpha"]
    np.testing.assert_allclose(fit.params.to_numpy(), ref["coef"], rtol=B_TOL)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=SE_TOL)
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], rel=LL_TOL)
    assert fit.model_info["ll_pooled"] == pytest.approx(ref["ll_c"], rel=LL_TOL)
    assert fit.model_info["re_alpha"] == pytest.approx(ref["alpha"], rel=B_TOL)
    # LR test of alpha = 0: 2 (ll - ll_c), a difference of two sums
    lr = fit.diagnostics["lr_test_alpha"]
    assert lr["chi2"] == pytest.approx(ref["chi2_c"], rel=1e-10)
    assert fit.model_info["n_groups"] == ref["N_g"]


def test_exposure_is_the_log_offset(small, panel):
    assert ST["panel_exposure"]["coef"] == ST["panel_offset"]["coef"]
    a = _fit("panel_exposure", small, panel)
    b = _fit("panel_offset", small, panel)
    np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy(), rtol=1e-12)


def test_xtpoisson_irr_table_matches_stata(panel):
    """``xtpoisson ..., re irr``: r(table) rows b, se, z, pvalue, ll, ul."""
    ref = ST["panel_exposure_irr"]
    fit = sp.xtpoisson(panel, "y", ["x1", "x2"], "id", exposure="e", irr=True)
    ci = fit.conf_int().to_numpy()
    np.testing.assert_allclose(fit.params.to_numpy()[:2], ref["b"], rtol=B_TOL)
    np.testing.assert_allclose(fit.std_errors.to_numpy()[:2], ref["se"], rtol=SE_TOL)
    np.testing.assert_allclose(fit.tvalues.to_numpy()[:2], ref["z"], rtol=SE_TOL)
    # p-values near 1e-70: the relative error of z is multiplied by z^2
    np.testing.assert_allclose(fit.pvalues.to_numpy()[:2], ref["pvalue"], rtol=1e-6)
    np.testing.assert_allclose(ci[:2, 0], ref["ll"], rtol=SE_TOL)
    np.testing.assert_allclose(ci[:2, 1], ref["ul"], rtol=SE_TOL)


@pytest.mark.parametrize("key", ["small", "panel"])
def test_xtpoisson_re_matches_pglm(small, panel, key):
    ref = R[key]
    assert ref["gradient_max"] < 1e-10
    fit = _fit(key, small, panel)
    by = dict(zip(ref["names"], zip(ref["coef"], ref["se"])))
    for name in fit.params.index[:-2]:
        assert fit.params[name] == pytest.approx(by[name][0], rel=B_TOL)
        assert fit.std_errors[name] == pytest.approx(by[name][1], rel=SE_TOL)
    assert fit.params["_cons"] == pytest.approx(by["(Intercept)"][0], rel=B_TOL)
    assert fit.std_errors["_cons"] == pytest.approx(by["(Intercept)"][1], rel=SE_TOL)
    sigma, se_sigma = by["sigma"]
    assert fit.params["lnalpha"] == pytest.approx(-np.log(sigma), rel=B_TOL)
    assert fit.std_errors["lnalpha"] == pytest.approx(se_sigma / sigma, rel=SE_TOL)
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], rel=LL_TOL)
