"""``sp.hal_tmle`` against hal9001, LIBLINEAR and ``tmle`` in R.

``sp.hal_tmle`` is a TMLE whose initial fits are L1-penalised regressions
on step functions of each covariate (the main-terms, zero-order highly
adaptive lasso). The R side (``_fixtures/_generate_hal_tmle_R.R``, same CSV)
assembles the same construction from the packages that compute each step:

* outcome regression: ``hal9001::fit_hal`` (0.4.6) with ``max_degree = 1``,
  ``smoothness_orders = 0``, a knot at every observed value, no basis
  reduction and a fixed ``lambda``;
* propensity score: LIBLINEAR's L1 logistic regression through
  ``LiblineaR`` (2.50.2), which also penalises the intercept;
* targeting and variance: ``tmle::tmle`` (2.1.1) given those fits.

What is compared, and at what level:

* The two initial fits, solved to convergence: fitted values against R.
* Treatment-specific means ``EY1`` and ``EY0`` (estimate and standard
  error) from ``sp.hal_tmle`` with the fits solved to convergence.
* The same call at the shipped stopping rules (scikit-learn's defaults):
  the fits stop short of the optimum, and the gap that leaves is recorded.

Not compared: ``lambda_outcome=None`` (cross-validated penalty on random
folds), fewer anchors than distinct values (``max_anchors_per_col`` picks
quantiles, hal9001 a different subset), and the additive effect itself,
for which ``tmle`` uses a two-parameter fluctuation and ``sp.hal_tmle`` its
single clever covariate (both solve the efficient score equation; on these
200 rows the two estimates are 0.14 standard errors apart). The per-arm
parameters use the same fluctuation on both sides, and their difference is
``tmle``'s additive effect.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
COV = ["x1", "x2", "x3"]


@pytest.fixture(scope="module")
def ref():
    return json.loads((_FIX / "hal_tmle_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(_FIX / "hal_tmle_data.csv")


@pytest.fixture()
def converged(monkeypatch):
    """Run the two penalised fits to convergence instead of scikit-learn's
    default stopping rules (the module's four named constants)."""
    import importlib

    mod = importlib.import_module("statspai.tmle.hal_tmle")
    monkeypatch.setattr(mod, "_LASSO_TOL", 1e-13)
    monkeypatch.setattr(mod, "_LASSO_MAX_ITER", 2_000_000)
    monkeypatch.setattr(mod, "_LOGIT_TOL", 1e-11)
    monkeypatch.setattr(mod, "_LOGIT_MAX_ITER", 200_000)


def _fit(data, ref, estimand):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.hal_tmle(
            data,
            y="y",
            treat="d",
            covariates=COV,
            lambda_outcome=ref["lambda"],
            max_anchors_per_col=len(data),  # every observed value is an anchor
            estimand=estimand,
        )


def test_initial_fits_match_hal9001_and_liblinear(ref, data, converged):
    W = data[COV].to_numpy()
    A = data["d"].to_numpy()
    y = data["y"].to_numpy()
    n = len(data)
    scaled = (y - y.min()) / (y.max() - y.min() + 1e-10)  # sp.tmle's rescaling
    assert ref["basis_enumerated"] == 2 + sum(data[c].nunique() for c in COV)
    q = sp.HALRegressor(lambda_=ref["lambda"], max_anchors_per_col=n)
    q.fit(np.column_stack([A, W]), scaled)
    # Two coordinate-descent lassos with more columns than rows: the fitted
    # values are unique, the solvers stop at about 1e-6 (observed 5.8e-7).
    for arm, name in ((1.0, "Q1_scaled"), (0.0, "Q0_scaled")):
        ours = q.predict(np.column_stack([np.full(n, arm), W]))
        np.testing.assert_allclose(ours, ref[name], rtol=0, atol=5e-6)
    g = sp.HALClassifier(C=1.0, max_anchors_per_col=n).fit(W, A)
    # The same LIBLINEAR problem through two interfaces (observed 5e-9).
    np.testing.assert_allclose(g.predict_proba(W)[:, 1], ref["g"], rtol=0, atol=1e-6)


def test_bounds_are_inactive_in_the_fixture(ref):
    """``tmle`` truncates the rescaled outcome fit at 5e-4 and sp.tmle at
    1e-5; both use 0.025 for the propensity. None binds here, so the
    comparison below does not depend on them."""
    q = np.array(ref["Q0_scaled"] + ref["Q1_scaled"])
    assert 5e-4 < q.min() and q.max() < 1 - 5e-4
    assert 0.025 < min(ref["g"]) and max(ref["g"]) < 0.975


def test_hal_tmle_matches_r_tmle_with_converged_fits(ref, data, converged):
    fits = {e: _fit(data, ref, e) for e in ("EY1", "EY0")}
    for name, fit in fits.items():
        # Inherited from the initial fits above; observed 1.4e-8.
        assert fit.estimate == pytest.approx(ref[name]["psi"], rel=1e-6)
        assert fit.se == pytest.approx(ref[name]["se"], rel=1e-6)
        assert fit.ci[0] == pytest.approx(ref[name]["ci"][0], rel=1e-6)
        assert fit.ci[1] == pytest.approx(ref[name]["ci"][1], rel=1e-6)
    # tmle's additive effect is the difference of its two targeted means.
    gap = fits["EY1"].estimate - fits["EY0"].estimate
    assert gap == pytest.approx(ref["ATE"]["psi"], rel=1e-6)


def test_shipped_stopping_rules_leave_a_small_gap(ref, data):
    """At scikit-learn's default tolerances the fits stop early (propensities
    up to 0.024 from the optimum) and the targeted means are off by 5e-5
    and 7e-4 relative, 0.01 standard errors. Where the solvers stop depends
    on the BLAS, so the bound leaves a factor of seven."""
    for name in ("EY1", "EY0"):
        fit = _fit(data, ref, name)
        assert fit.estimate == pytest.approx(ref[name]["psi"], rel=5e-3)
        assert fit.se == pytest.approx(ref[name]["se"], rel=5e-3)
