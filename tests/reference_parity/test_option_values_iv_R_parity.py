"""Option values of the rlasso effect family, ``sp.recentered_iv`` and the
weak-instrument sets, against R.

References (``_fixtures/_generate_option_values_iv_R.R``): hdm for
``post=False``, ``I3=`` and the variance of ``sp.rlasso_iv``; ``ivreg`` with
``sandwich::vcovHC`` for HC0-HC3; ``ivmodel`` for the Anderson-Rubin and
conditional likelihood ratio sets without a constant.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_iv_R.json").read_text(encoding="utf-8"))
RTOL = 1e-6


def _csv(name):
    return pd.read_csv(FX / name)


def _x(d, stem):
    names = [c for c in d.columns if c[0] == stem and c[1:].isdigit()]
    return d[names].to_numpy()


def _flags(n, positions):
    out = np.zeros(n, dtype=bool)
    out[np.array(positions) - 1] = True  # R positions
    return out


# --- sp.rlasso_effect(s) ---------------------------------------------------
EFFECT = {
    "partialling_out_post": dict(method="partialling out", post=True),
    "partialling_out_lasso": dict(method="partialling out", post=False),
    "double_selection_post": dict(method="double selection", post=True),
    "double_selection_lasso": dict(method="double selection", post=False),
    "double_selection_I3": dict(method="double selection", I3=(5, 9, 17)),
}


@pytest.mark.parametrize("cell", sorted(EFFECT))
def test_rlasso_effect(cell):
    d, options = _csv("rlasso_effect.csv"), dict(EFFECT[cell])
    X = _x(d, "x")
    if "I3" in options:
        options["I3"] = _flags(X.shape[1], options["I3"])
    fit = sp.rlasso_effect(X, d.y.to_numpy(), d.d.to_numpy(), **options)
    assert fit.alpha == pytest.approx(R["effect"][cell]["alpha"], rel=RTOL)
    assert fit.se == pytest.approx(R["effect"][cell]["se"], rel=RTOL)


@pytest.mark.parametrize("method", ["partialling out", "double selection"])
def test_rlasso_effects_lasso(method):
    d = _csv("rlasso_effect.csv")
    fit = sp.rlasso_effects(
        _x(d, "x"), d.y.to_numpy(), index=[0, 1, 2, 3], method=method, post=False
    )
    ref = R["effects"][method.replace(" ", "_") + "_lasso"]
    fits = list(fit.values())
    np.testing.assert_allclose([f.alpha for f in fits], ref["alpha"], rtol=RTOL)
    np.testing.assert_allclose([f.se for f in fits], ref["se"], rtol=RTOL)


def test_rlassologit_effect_I3():
    d = _csv("hdm_rlassologit_effect_data.csv")
    X = _x(d, "x")
    fit = sp.rlassologit_effect(
        X, d.y.to_numpy(), d.d.to_numpy(), I3=_flags(X.shape[1], (4, 11))
    )
    assert fit.alpha == pytest.approx(R["logit_I3"]["alpha"], rel=RTOL)
    assert fit.se == pytest.approx(R["logit_I3"]["se"], rel=RTOL)


@pytest.mark.parametrize(
    "cell,options",
    [("logit_effects_lasso", dict(post=False)), ("logit_effects_I3", dict(I3=(7, 12)))],
)
def test_rlassologit_effects(cell, options):
    d = _csv("hdm_rlassologit_effect_data.csv")
    X = _x(d, "x")
    if "I3" in options:
        options = dict(I3=_flags(X.shape[1], options["I3"]))
    fits = sp.rlassologit_effects(X, d.y.to_numpy(), index=[0, 1, 2], **options)
    fits = list(fits.values())
    np.testing.assert_allclose([f.alpha for f in fits], R[cell]["alpha"], rtol=RTOL)
    np.testing.assert_allclose([f.se for f in fits], R[cell]["se"], rtol=RTOL)


# --- sp.rlasso_iv ----------------------------------------------------------
IV = {
    "both_post": dict(post=True),
    "both_lasso": dict(post=False),
    "selectX_lasso": dict(select_Z=False, post=False),
    "selectX_classical": dict(select_Z=False, robust=False),
    "selectX_robust": dict(select_Z=False, robust=True),
}


@pytest.mark.parametrize("cell", sorted(IV))
def test_rlasso_iv(cell):
    d, options = _csv("rlasso_iv_synth.csv"), dict(IV[cell])
    Z = _x(d, "z")
    if options.get("select_Z") is False:
        Z = Z[:, :1]
    where = dict(y=d.y.to_numpy(), d=d.d.to_numpy(), z=Z, x=_x(d, "x"))
    fit = sp.rlasso_iv(**where, **options)
    assert fit.coef[0] == pytest.approx(R["iv"][cell]["coef"], rel=RTOL)
    assert fit.se[0] == pytest.approx(R["iv"][cell]["se"], rel=RTOL)
    if "robust" in options:
        word = "robust" if options.pop("robust") else "iid"
        same = sp.rlasso_iv(**where, **options, vce=word)
        assert same.se[0] == fit.se[0]


# --- sp.recentered_iv --------------------------------------------------------
@pytest.mark.parametrize("weights", [None, "w"])
@pytest.mark.parametrize("method", ["recenter", "control"])
@pytest.mark.parametrize("vce", ["nonrobust", "hc0", "hc1", "robust", "hc2", "hc3"])
def test_recentered_iv(weights, method, vce):
    d = _csv("option_values_iv.csv")
    fit = sp.recentered_iv(
        d,
        y="y",
        treat="x",
        exposure="z",
        counterfactual=d[["mu", "mu"]].to_numpy(),
        covariates=["c1"],
        weights=weights,
        method=method,
        vce=vce,
        ri=False,
    )
    ref = R["recentered"][f"{method}_{'weighted' if weights else 'unweighted'}"]
    assert fit.estimate == pytest.approx(ref["coef"], rel=RTOL)
    key = "hc1" if vce == "robust" else vce
    assert fit.se == pytest.approx(ref["se"][key], rel=RTOL)


# --- weak-instrument sets ----------------------------------------------------
@pytest.mark.parametrize("add_const", [True, False])
@pytest.mark.parametrize(
    "function,key", [("anderson_rubin_ci", "ar"), ("conditional_lr_ci", "clr")]
)
def test_weak_iv_sets(function, key, add_const):
    d = _csv("option_values_iv.csv")
    ref = R["weak"][key + ("_const" if add_const else "")]
    grid = np.r_[
        np.linspace(ref[0] - 1e-5, ref[0] + 1e-5, 21),
        np.linspace(ref[0] + 0.01, ref[1] - 0.01, 21),
        np.linspace(ref[1] - 1e-5, ref[1] + 1e-5, 21),
    ]
    out = getattr(sp, function)(
        y="y",
        endog="x",
        instruments=["z", "z2"],
        exog=["c1"],
        data=d,
        beta_grid=grid,
        add_const=add_const,
    )
    assert out.lower == pytest.approx(ref[0], abs=2e-6)
    assert out.upper == pytest.approx(ref[1], abs=2e-6)
