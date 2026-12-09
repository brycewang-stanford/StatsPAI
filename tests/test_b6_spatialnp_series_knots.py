"""sp.series spline knots vs Stata 18 ``npregress series, spline``.

Reference: ``reference_parity/_fixtures/_generate_b6_series_stata.do`` ->
``b6_series_stata.json`` (Stata 18 MP) on ``b6_series_psid.csv`` (Cameron &
Trivedi, *Microeconometrics Using Stata* 2e, ch. 27: earnings on hours,
188 rows). Stata puts ``K`` knots at its ``_pctile`` percentiles
``100 j / (K + 1)``; ``knots="pctile"`` does the same.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

FX = Path(__file__).parent / "reference_parity" / "_fixtures"


@pytest.fixture(scope="module")
def psid():
    d = pd.read_csv(FX / "b6_series_psid.csv")
    ref = json.loads((FX / "b6_series_stata.json").read_text(encoding="utf-8"))
    return d, ref


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 7])
def test_pctile_knots_match_stata(psid, K):
    d, ref = psid
    r = sp.series("earnings ~ 1", d, "hours", basis="spline", order=K, knots="pctile")
    assert r.model_info["knot_rule"] == "pctile"
    np.testing.assert_allclose(r.model_info["knots"], ref["knots"][str(K)], rtol=1e-12)


def test_three_knot_spline_matches_npregress_series(psid):
    d, ref = psid
    r = sp.series(
        "earnings ~ 1",
        d,
        "hours",
        basis="spline",
        order=3,
        knots="pctile",
        grid=np.array([1000.0, 2000.0, 3000.0]),
    )
    fn = r.model_info["function"]
    assert float(np.mean(r.fitted_values())) == pytest.approx(
        ref["k3_mean_fit"], rel=1e-10
    )
    np.testing.assert_allclose(fn["fit"], ref["k3_margins"], rtol=1e-10)
    # margins' delta method differentiates numerically: SEs agree to ~5e-8
    np.testing.assert_allclose(fn["se"], ref["k3_margins_se"], rtol=1e-6)


def test_cv_criterion_matches_stata_iteration_log(psid):
    """Stata's iteration log is the mean squared LOO error at 1, then 3
    knots; ``cv`` here is the sum."""
    d, ref = psid
    r = sp.series(
        "earnings ~ 1", d, "hours", basis="spline", knots="pctile", orders=[1, 3]
    )
    cv = r.model_info["cv"].set_index("order")["cv"] / len(d)
    np.testing.assert_allclose(cv.loc[[1, 3]], ref["cv_ilog"], rtol=1e-10)
    assert r.model_info["order"] == ref["cv_knots"]


def test_quantile_rule_interpolates(psid):
    """Default 'quantile' = numpy/R type-7 quantiles (1879.5 vs Stata 1879)."""
    d, _ = psid
    r = sp.series("earnings ~ 1", d, "hours", basis="spline", order=3)
    np.testing.assert_allclose(
        r.model_info["knots"], np.quantile(d["hours"], [0.25, 0.5, 0.75]), rtol=1e-12
    )
    assert r.model_info["knot_rule"] == "quantile"


def test_unknown_knot_rule_raises(psid):
    d, _ = psid
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.series("earnings ~ 1", d, "hours", basis="spline", knots="median")


def test_kdensity_cv_bandwidth_is_the_global_minimum_on_its_range():
    """Documented in sp.kdensity: bw_method='lscv' returns the global
    minimiser on [h_silverman / 50, max(4 h_silverman, range)], not the local
    minimum a search started at Silverman's bandwidth stops at."""
    from scipy.optimize import minimize_scalar

    from statspai.nonparametric._bw_cv import density_cv_objective
    from statspai.nonparametric.kdensity import _kernel_fn, _silverman_bw

    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(0, 1, 60), rng.normal(4, 0.3, 25)])
    r = sp.kdensity(
        pd.DataFrame({"x": x}), "x", kernel="epanechnikov", bw_method="lscv"
    )

    def crit(h):
        return density_cv_objective(x, h, "epanechnikov", "lscv", _kernel_fn)

    h0 = _silverman_bw(x)
    hs = np.exp(np.linspace(np.log(h0 / 50), np.log(max(4 * h0, np.ptp(x))), 2000))
    dense_min = min(crit(h) for h in hs)
    best = crit(r.bandwidth)
    assert best <= dense_min + 1e-9 * abs(dense_min)
    local = minimize_scalar(
        lambda s: crit(np.exp(s)),
        bracket=(np.log(h0) - 0.05, np.log(h0)),
        method="brent",
    )
    # the local search from Silverman's bandwidth stops at a worse minimum
    assert local.fun > best + 1e-3 * abs(best)
