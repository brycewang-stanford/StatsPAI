"""Random-effects variance components against plm, lme4 and Stata.

Fixtures: ``_fixtures/_generate_panel_ec_R.R`` (plm 2.6.7, lme4) and
``_fixtures/_generate_panel_ec_stata.do`` (Stata 18 ``mixed``), both on
``_fixtures/panel_ec_data.csv``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).with_name("_fixtures")
R = json.loads((FIX / "panel_ec_R.json").read_text(encoding="utf-8"))
NAMES = {"Intercept": "(Intercept)", "x1": "x1", "x2": "x2", "w": "w"}


def _sample(name):
    d = pd.read_csv(FIX / "panel_ec_data.csv")
    if name == "unbalanced":
        return d[d.keep == 1]
    if name == "holes":
        return d[d.holes == 1]
    return d


def _fit(name, formula, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sp.panel(
            _sample(name), formula, entity="id", time="t", method="re", **kw
        )


def _sigma2(fit):
    mi = fit.model_info
    out = [mi["sigma_e"] ** 2, mi["sigma_u"] ** 2]
    if "sigma_lambda" in mi:
        out.append(mi["sigma_lambda"] ** 2)
    return np.array(out)


def _stata():
    out = {}
    for line in (
        (FIX / "panel_ec_stata.txt").read_text(encoding="utf-8").splitlines()[1:]
    ):
        *key, value = line.split()
        out[tuple(key)] = float(value)
    return out


@pytest.mark.parametrize("sample", ["balanced", "unbalanced", "holes"])
@pytest.mark.parametrize("effect", ["individual", "twoways"])
@pytest.mark.parametrize("method", ["swar", "walhus", "amemiya", "nerlove"])
def test_components_and_coefficients_match_plm(sample, effect, method):
    ref = R[sample]["re"][f"{effect}_{method}"]
    rhs = "x1 + x2 + w" if method in ("swar", "walhus") else "x1 + x2"
    fit = _fit(sample, f"y ~ {rhs}", random_method=method, effect=effect)
    if method == "nerlove" and effect == "twoways" and sample != "balanced":
        # plm's fixef() of an unbalanced two-way within fit is not the
        # least-squares dummy-variable solution, and its Nerlove components
        # are built on it; only the error variance is comparable.
        assert _sigma2(fit)[0] == pytest.approx(ref["sigma2"][0], rel=1e-9)
        return
    np.testing.assert_allclose(_sigma2(fit), ref["sigma2"], rtol=1e-9)
    for name, value in fit.params.items():
        assert value == pytest.approx(ref["coef"][NAMES[name]], rel=1e-9)
    se = np.array([fit.std_errors[n] for n in fit.params.index])
    ref_se = np.array([ref["se"][NAMES[n]] for n in fit.params.index])
    if effect == "individual" or sample == "balanced":
        np.testing.assert_allclose(se, ref_se, rtol=1e-9)
    else:
        # plm's unbalanced two-way standard errors are sqrt((X'V^-1 X)^-1)
        # divided by sigma_e; undo that and the residual variance of the
        # transformed regression used here to see the same matrix.
        s2 = fit.data_info["residuals"] @ fit.data_info["residuals"]
        s2 /= fit.data_info["df_resid"]
        sigma_e = np.sqrt(ref["sigma2"][0])
        np.testing.assert_allclose(se / np.sqrt(s2), ref_se, rtol=1e-9)
        assert fit.model_info["sigma_e"] == pytest.approx(sigma_e, rel=1e-9)


@pytest.mark.parametrize("sample", ["balanced", "unbalanced", "holes"])
@pytest.mark.parametrize("effect", ["individual", "twoways"])
def test_imle_matches_lme4(sample, effect):
    ref = R[sample]["ml"][f"{effect}_ml"]
    fit = _fit(sample, "y ~ x1 + x2 + w", random_method="imle", effect=effect)
    want = [ref["vcov"]["Residual"], ref["vcov"]["id"]]
    if effect == "twoways":
        want.append(ref["vcov"]["t"])
    # bobyqa stops about 1e-6 (relative) from the maximum in the variances
    np.testing.assert_allclose(_sigma2(fit), want, rtol=1e-5)
    assert fit.model_info["log_likelihood"] >= ref["logLik"] - 1e-9
    assert fit.model_info["log_likelihood"] == pytest.approx(ref["logLik"], abs=1e-8)
    for name, value in fit.params.items():
        assert value == pytest.approx(ref["coef"][NAMES[name]], rel=1e-6)


@pytest.mark.parametrize("sample", ["balanced", "unbalanced"])
def test_two_way_ml_matches_stata_mixed(sample):
    """``mixed`` stops about 2e-6 (relative, variances) from the maximum even
    at tolerance(1e-12): the score at its estimates is not zero, at ours it
    is (asserted first), so the tolerances are its distance, not ours."""
    from statspai.panel._re_iterated import _Profile
    from statspai.panel._re_variants import _split

    st = _stata()
    d = _sample(sample).set_index(["id", "t"])
    prof = _Profile(_split(d["y"], d[["x1", "x2", "w"]].assign(const=1.0)), True)
    fit = _fit(sample, "y ~ x1 + x2 + w", random_method="imle", effect="twoways")
    for name, value in fit.params.items():
        key = "b__cons" if name == "Intercept" else f"b_{name}"
        assert value == pytest.approx(st[(sample, "ml", key)], rel=2e-7)
    want = np.array([st[(sample, "ml", k)] for k in ("s2_e", "s2_u", "s2_t")])
    got = _sigma2(fit)
    at_ours = np.abs(prof.at(got[1:] / got[0])["grad"])
    at_stata = np.abs(prof.at(want[1:] / want[0])["grad"])
    assert at_ours.max() < 1e-9 < at_stata.max()
    np.testing.assert_allclose(got, want, rtol=5e-6)
    assert fit.model_info["log_likelihood"] == pytest.approx(
        st[(sample, "ml", "ll")], abs=1e-9
    )
    # same (X'V^-1 X)^-1; the fit scales it by the residual variance of the
    # transformed regression (n - k) where mixed uses the ML sigma_e^2
    e = np.asarray(fit.data_info["residuals"])
    s2 = float(e @ e) / fit.data_info["df_resid"]
    scale = fit.model_info["sigma_e"] / np.sqrt(s2)
    for name, value in fit.std_errors.items():
        key = "se__cons" if name == "Intercept" else f"se_{name}"
        assert value * scale == pytest.approx(st[(sample, "ml", key)], rel=2e-6)


def test_iterated_swar_is_reml_on_a_balanced_two_way_panel():
    """The fixed point is iterated to 1e-12; ``mixed, reml`` stops about
    2e-6 from it (see the ML test for which side moves)."""
    st = _stata()
    fit = _fit(
        "balanced",
        "y ~ x1 + x2 + w",
        random_method="swar",
        effect="twoways",
        iterate=True,
    )
    want = [st[("balanced", "reml", k)] for k in ("s2_e", "s2_u", "s2_t")]
    np.testing.assert_allclose(_sigma2(fit), want, rtol=5e-6)
    for name, value in fit.params.items():
        key = "b__cons" if name == "Intercept" else f"b_{name}"
        assert value == pytest.approx(st[("balanced", "reml", key)], rel=2e-7)


@pytest.mark.parametrize("method", ["walhus", "amemiya"])
def test_iterated_wallace_hussain_is_ml_on_a_balanced_one_way_panel(method):
    ref = R["balanced"]["ml"]["individual_ml"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = _fit("balanced", "y ~ x1 + x2 + w", random_method=method, iterate=True)
        ml = sp.panel(
            _sample("balanced"),
            "y ~ x1 + x2 + w",
            entity="id",
            time="t",
            method="mle",
        )
    assert fit.model_info["converged"]
    np.testing.assert_allclose(
        _sigma2(fit), [ref["vcov"]["Residual"], ref["vcov"]["id"]], rtol=1e-5
    )
    np.testing.assert_allclose(
        _sigma2(fit),
        [ml.model_info["sigma_e"] ** 2, ml.model_info["sigma_u"] ** 2],
        rtol=1e-6,
    )
