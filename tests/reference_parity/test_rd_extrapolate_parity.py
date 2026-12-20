"""``sp.rd_extrapolate(method='ols')`` and ``sp.rd_multi_extrapolate(cutoff_var=)``.

References
----------
* Linear reweighting: R ``lm`` fits with their stacked sandwich, and Stata
  ``suest`` + ``nlcom``. Both treat the covariate profile as estimated.
* Constant-bias extrapolation: ``nprobust::lprobust`` (1.0.0) at the four
  terms of Cattaneo, Keele, Titiunik and Vazquez-Bare (2021, Section 3.2),
  ``covgrid = TRUE`` for the two fits on the same controls; ``anova`` for the
  test of parallel control curves.

Fixtures: ``rd_extrapolate.csv``, ``rd_extrapolate_R.json``,
``rd_extrapolate_Stata.json``.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    IdentificationFailure,
    MethodIncompatibility,
)

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "rd_extrapolate_R.json").read_text(encoding="utf-8"))
STATA = json.loads((FX / "rd_extrapolate_Stata.json").read_text(encoding="utf-8"))
DF = pd.read_csv(FX / "rd_extrapolate.csv", float_precision="round_trip")
# one solve of a well-conditioned 4-column system on each side
RTOL = 1e-10


def _reweight(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.rd_extrapolate(DF, y="w", x="x", covs=["z1", "z2"], **kw)


@pytest.mark.parametrize("degree", [1, 2])
def test_linear_reweighting_matches_r(degree):
    ref = R["reweight"][f"degree{degree}"]
    res = _reweight(eval_points=R["reweight"]["points"], profile_degree=degree)
    np.testing.assert_allclose(res.detail["cate"], ref["cate"], rtol=RTOL)
    np.testing.assert_allclose(res.detail["se"], ref["se"], rtol=RTOL)
    assert res.estimate == pytest.approx(ref["ate"], rel=RTOL)
    assert res.se == pytest.approx(ref["ate_se"], rel=RTOL)


def test_linear_reweighting_matches_stata():
    cells = [STATA[k] for k in sorted(STATA) if k.startswith("nlcom")]
    res = _reweight(eval_points=[c["x"] for c in cells])
    np.testing.assert_allclose(
        res.detail["cate"], [c["cate"] for c in cells], rtol=RTOL
    )
    # nlcom differentiates numerically
    np.testing.assert_allclose(res.detail["se"], [c["se"] for c in cells], rtol=1e-8)


def test_effect_at_covariate_means():
    """It is the coefficient on D of a regression interacted with demeaned Z."""
    res = _reweight(eval_points=[0.2])
    d = DF.assign(
        D=(DF["x"] >= 0).astype(float),
        a=DF["z1"] - DF["z1"].mean(),
        b=DF["z2"] - DF["z2"].mean(),
    )
    reg = sp.regress("w ~ D + a + b + D:a + D:b", data=d)
    assert res.model_info["effect_at_covariate_means"]["estimate"] == pytest.approx(
        float(reg.params["D"]), rel=RTOL
    )


@pytest.mark.parametrize("method", ["ols", "ipw", "doubly_robust"])
def test_known_effect_curve(method):
    """The covariate profile carries the effect 1 + z1 - 0.5 z2 across x."""
    points = np.array([-0.6, 0.0, 0.6])
    truth = 1 + 0.8 * points - 0.5 * (points**2 + 0.3 * points)
    res = _reweight(eval_points=points, profile_degree=2, method=method)
    err = np.abs(res.detail["cate"].to_numpy() - truth)
    # the kernel-smoothed methods oversmooth: their truth is missed by a
    # smoothing bias on top of the sampling error
    slack = 0.0 if method == "ols" else 0.15
    assert np.all(err <= 4 * res.detail["se"].to_numpy() + slack), (err, res.detail)


def test_profile_curvature_is_reported():
    with pytest.warns(AssumptionWarning, match="profile_degree"):
        sp.rd_extrapolate(DF, y="w", x="x", covs=["z1", "z2"], eval_points=[0.1])
    assert _reweight(eval_points=[0.1]).model_info["profile_curvature_pvalue"] < 1e-6


def test_reweighting_collinear_covariate_raises():
    d = DF.assign(z3=DF["z1"] + DF["z2"])
    with pytest.raises(IdentificationFailure):
        sp.rd_extrapolate(d, y="w", x="x", covs=["z1", "z2", "z3"])


# --------------------------------------------------------------- constant bias


@pytest.mark.parametrize("cell", ["fixed_h", "mse"])
def test_constant_bias_matches_nprobust(cell):
    two = R["two_cutoffs"]
    ref = two[cell]
    res = sp.rd_multi_extrapolate(
        DF,
        y="y",
        x="x",
        cutoff_var="cutoff",
        eval_points=two["points"],
        h=ref.get("h"),
    )
    det = res.detail
    np.testing.assert_allclose(det["h_treated"], ref["h_treated"], rtol=1e-9)
    np.testing.assert_allclose(det["h_control"], ref["h_control"], rtol=1e-9)
    rb, us = ref["rb"], ref["us"]
    np.testing.assert_allclose(det["cate_extrapolated"], rb["tau"], rtol=1e-9)
    np.testing.assert_allclose(det["se"], rb["se"], rtol=1e-9)
    np.testing.assert_allclose(det["cate_conventional"], us["tau"], rtol=1e-9)
    np.testing.assert_allclose(det["se_conventional"], us["se"], rtol=1e-9)
    assert res.estimate == pytest.approx(rb["ate"], rel=1e-9)
    assert res.se == pytest.approx(rb["ate_se"], rel=1e-9)
    conv = res.model_info["conventional"]
    assert conv["estimate"] == pytest.approx(us["ate"], rel=1e-9)
    assert conv["se"] == pytest.approx(us["ate_se"], rel=1e-9)
    bias = res.model_info["bias"]
    assert bias["estimate"] == pytest.approx(us["bias"], rel=1e-9)
    assert bias["estimate_robust"] == pytest.approx(rb["bias"], rel=1e-9)
    assert bias["se_robust"] == pytest.approx(rb["bias_se"], rel=1e-9)


def test_parallel_control_curves_matches_anova():
    ref = R["two_cutoffs"]["parallel"]
    test = sp.rd_multi_extrapolate(
        DF, y="y", x="x", cutoff_var="cutoff", h=0.35
    ).model_info["parallel_test"]
    assert test["n_obs"] == ref["n"]
    assert test["f_stat"] == pytest.approx(ref["f"], rel=1e-9)
    assert test["p_value"] == pytest.approx(ref["p"], rel=1e-9)


def test_constant_bias_at_the_cutoff_is_the_rd_effect():
    """At x = l the two fits on the controls of h cancel."""
    low = DF[DF["cutoff"] < 0]
    rd = sp.rdrobust(low, y="y", x="x", c=-0.4, h=0.3)
    res = sp.rd_multi_extrapolate(
        DF, y="y", x="x", cutoff_var="cutoff", eval_points=[-0.4], h=0.3
    )
    assert res.estimate == pytest.approx(rd.estimate, rel=1e-9)
    assert res.se == pytest.approx(rd.se, rel=1e-9)
    assert res.model_info["conventional"]["estimate"] == pytest.approx(
        rd.model_info["conventional"]["estimate"], rel=1e-9
    )


def test_constant_bias_exact_on_linear_curves():
    """Without noise and with linear curves every local fit is exact."""
    d = DF.assign(
        y=2
        + 0.7 * DF["x"]
        + 0.4 * (DF["cutoff"] > 0)
        + (DF["x"] >= DF["cutoff"]) * (1 - 0.5 * DF["x"])
    )
    res = sp.rd_multi_extrapolate(
        d, y="y", x="x", cutoff_var="cutoff", eval_points=[-0.1, 0.4], h=0.5
    )
    np.testing.assert_allclose(
        res.detail["cate_extrapolated"], [1.05, 0.8], rtol=0, atol=1e-10
    )
    assert res.model_info["bias"]["estimate"] == pytest.approx(-0.4, abs=1e-10)


def test_constant_bias_rejects_what_it_cannot_identify():
    kw = dict(y="y", x="x", cutoff_var="cutoff")
    with pytest.raises(MethodIncompatibility, match="identifies effects"):
        sp.rd_multi_extrapolate(DF, eval_points=[0.7], **kw)
    with pytest.raises(MethodIncompatibility, match="no unit has cutoff"):
        sp.rd_multi_extrapolate(DF, cutoffs=[-0.4, 0.3], **kw)
    with pytest.raises(MethodIncompatibility, match="cutoff_var"):
        sp.rd_multi_extrapolate(
            DF, y="y", x="x", cutoffs=[-0.4, 0.5], method="constant_bias"
        )
    with pytest.raises(MethodIncompatibility, match="cutoff_var"):
        sp.rd_multi_extrapolate(DF, method="linear", **kw)


def test_non_parallel_controls_are_reported():
    d = DF.assign(y=DF["y"] + 3 * DF["x"] * (DF["cutoff"] > 0))
    with pytest.warns(AssumptionWarning, match="not parallel"):
        sp.rd_multi_extrapolate(d, y="y", x="x", cutoff_var="cutoff", h=0.35)
