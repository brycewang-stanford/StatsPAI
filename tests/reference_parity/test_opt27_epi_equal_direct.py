"""Options that select a calculation compared elsewhere: the call with the
option must return the numbers of that calculation.

The reference comparisons are named per test. Tolerances are rounding.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"


def _csv(name):
    return pd.read_csv(FX / name, encoding="utf-8")


# ----------------------------------------------------------------- mediation


def _med_data():
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"x": rng.normal(size=220), "z": rng.normal(size=220)})
    d["t"] = (rng.random(220) < 0.5).astype(float)
    d["l"] = 0.3 * d["t"] + rng.normal(size=220)
    d["m"] = 0.4 * d["t"] + 0.3 * d["l"] + 0.2 * d["x"] + rng.normal(size=220)
    d["y"] = 0.3 * d["t"] + 0.5 * d["m"] + 0.2 * d["z"] + rng.normal(size=220)
    return d


def test_mediation_x_are_the_covariates_of_mediate():
    """``mediate(covariates=)`` is compared in ``test_mediation_parity.py``."""
    d, kw = _med_data(), dict(n_boot=30, seed=5)
    a = sp.mediation(d, y="y", d="t", m="m", X=["x", "z"], **kw)
    b = sp.mediate(d, y="y", treat="t", mediator="m", covariates=["x", "z"], **kw)
    pd.testing.assert_frame_equal(a.detail, b.detail)
    none = sp.mediation(d, y="y", d="t", m="m", **kw)
    assert abs(none.estimate - a.estimate) > 1e-6  # the covariates enter


@pytest.mark.parametrize("which", ["mediate", "mediate_interventional"])
def test_wald_p_value_is_normal(which):
    """``2 Phi(-|estimate / se|)`` of the reported estimate and error, the
    rule of the delta method in both reference programs."""
    d = _med_data()
    kw = dict(y="y", treat="t", mediator="m", covariates=["x"], n_boot=40, seed=1)
    if which == "mediate_interventional":
        kw.update(tv_confounders=["l"], n_mc=60)
    a = getattr(sp, which)(d, pvalue_method="wald", **kw)
    b = getattr(sp, which)(d, pvalue_method="bootstrap_sign", **kw)
    want = 2 * stats.norm.sf(np.abs(a.detail["estimate"] / a.detail["se"]))
    np.testing.assert_allclose(a.detail["pvalue"], want, rtol=1e-12)
    np.testing.assert_allclose(a.pvalue, want[0], rtol=1e-12)
    for c in ("estimate", "se", "ci_lower", "ci_upper"):
        np.testing.assert_array_equal(a.detail[c], b.detail[c])


def test_iv_mediate_nonrobust_is_the_default():
    """Compared with Stata ``ivmediate`` in ``test_iv_mediate_stata_parity.py``
    (specifications ``plain``, ``cov`` and ``fe``)."""
    kw = dict(y="y", treat="t", mediator="m", instrument="z", covariates=["w1", "w2"])
    d = _csv("iv_mediate.csv")
    a, b = sp.iv_mediate(d, vce="nonrobust", **kw), sp.iv_mediate(d, **kw)
    pd.testing.assert_frame_equal(a.vcov, b.vcov)
    pd.testing.assert_frame_equal(a.estimates, b.estimates)


# ------------------------------------------------------------------ survival


@pytest.mark.parametrize("function, group", [("mestreg", True), ("survreg", False)])
def test_columns_instead_of_a_formula(function, group):
    """``duration=``, ``event=`` and ``x=`` name what the formula names."""
    d = _csv("survival_models_data.csv")
    kw = dict(group="g") if group else {}
    fit = getattr(sp, function)
    a = fit("t ~ x1 + x2", d, event="e", **kw)
    b = fit(data=d, duration="t", event="e", x=["x1", "x2"], **kw)
    np.testing.assert_array_equal(a.params, b.params)
    np.testing.assert_array_equal(a.std_errors, b.std_errors)


def test_discrete_hazard_columns_instead_of_a_formula():
    d = _csv("survival_models_data.csv").head(150)
    d = d.assign(k=np.minimum(np.ceil(4 * d["t"] / d["t"].median()), 9).astype(int))
    kw = dict(baseline="log", frailty="none")
    a = sp.discrete_hazard("k + e ~ x1 + x2", d, **kw)
    b = sp.discrete_hazard(data=d, duration="k", event="e", x=["x1", "x2"], **kw)
    np.testing.assert_array_equal(a.params, b.params)
    np.testing.assert_array_equal(a.std_errors, b.std_errors)


# -------------------------------------------------------------- epidemiology


@pytest.mark.parametrize("function", ["sensitivity_specificity", "diagnostic_test"])
def test_labels_give_the_table_of_their_counts(function):
    """The counts are compared with epiR and Stata ``diagti`` in
    ``test_survival_epi_R_parity.py``."""
    truth = np.repeat([1, 1, 0, 0], [21, 9, 5, 40])
    pred = np.repeat([1, 0, 1, 0], [21, 9, 5, 40])
    order = np.random.default_rng(0).permutation(truth.size)
    fit = getattr(sp, function)
    want = fit(tp=21, fn=9, fp=5, tn=40)
    assert fit(truth[order], pred[order]) == want
    assert fit(truth[order] == 1, list(pred[order].astype(float))) == want
    with pytest.warns(sp.AssumptionWarning, match="2 pair"):
        gaps = fit([*truth, np.nan, 1], [*pred, 1, None])
    assert gaps == want
    assert fit(truth[:, None], pred[:, None]) == want  # one-column arrays


@pytest.mark.parametrize("weighted", [False, True])
def test_roc_curve_leaves_out_a_missing_score(weighted):
    """It used to be ranked as the highest score, without a message."""
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.4, 0.3, 0.4, np.nan, np.nan, 0.8, 0.85])
    w = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 1.0, 1.0, 2.0])
    k = ~np.isnan(s)
    want = sp.roc_curve(y[k], s[k], weights=w[k] if weighted else None)
    with pytest.warns(sp.AssumptionWarning, match="2 pair"):
        got = sp.roc_curve(y, s, weights=w if weighted else None)
    assert got.auc == want.auc
    np.testing.assert_array_equal(got.thresholds, want.thresholds)
    with pytest.warns(sp.AssumptionWarning, match="1 pair"):
        got = sp.roc_curve([1.0, 0.0, np.nan], [0.9, 0.2, 0.4])
    assert got.auc == 1.0


def test_predicted_probabilities_are_refused():
    """They used to be cut to 0: sensitivity 0 and specificity 1."""
    with pytest.raises(MethodIncompatibility, match="y_pred must be coded 0/1"):
        sp.sensitivity_specificity([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.4])
    with pytest.raises(MethodIncompatibility, match="y_true must be coded 0/1"):
        sp.diagnostic_test([1, 2, 1, 2], [1, 0, 1, 0])
    with pytest.raises(MethodIncompatibility, match="one prediction"):
        sp.sensitivity_specificity([1, 0, 1], [1, 0])
    with pytest.raises(MethodIncompatibility, match="coded 0/1"):
        sp.roc_curve([0.0, 0.6, 1.0], [0.1, 0.2, 0.3])


def test_prevalence_ratio_correction_is_that_of_the_relative_risk():
    """Compared with R in ``test_option_gaps_misc_R_parity.py``."""
    a = sp.prevalence_ratio(7, 23, 0, 30, correction="haldane", alpha=0.1)
    b = sp.relative_risk(7, 23, 0, 30, correction="haldane", alpha=0.1)
    R = json.loads((FX / "option_gaps_misc_R.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose([a.estimate, *a.ci], R["rr_haldane"], rtol=1e-9)
    assert (a.estimate, a.ci, a.p_value) == (b.estimate, b.ci, b.p_value)


# --------------------------------------------- surrogates and target trials


def test_outcome_model_least_squares_by_an_estimator():
    """``model='ols'`` is compared with chained ``lm`` fits in
    ``test_dec20_graph2_parity.py``."""
    rng = np.random.default_rng(8)
    s = rng.normal(size=(500, 2))
    obs = pd.DataFrame({"a": s[:, 0], "b": 0.5 * s[:, 0] + s[:, 1]})
    obs["y"] = obs["b"] + rng.normal(size=500)
    exp = pd.DataFrame({"t": np.arange(300) % 2.0, "a": rng.normal(size=300)})
    exp["b"] = exp["a"] * 0.5 + 0.2 * exp["t"] + rng.normal(size=300)
    kw = dict(treatment="t", surrogates_waves=[["a"], ["b"]], long_term_outcome="y")
    kw.update(n_boot=50, random_state=0)
    a = sp.long_term_from_short(exp, obs, **kw)
    b = sp.long_term_from_short(exp, obs, model=LinearRegression(), **kw)
    np.testing.assert_allclose([a.estimate, a.se], [b.estimate, b.se], rtol=1e-10)


def test_time_zero_filter_is_the_eligibility_rule():
    """The emulation on the filtered rows, whose outcome model is compared in
    ``test_dec20_graph2_parity.py``; the filter takes the place of the
    protocol's own rule."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"x": rng.normal(size=400), "A": np.arange(400) % 2.0})
    d["Y"] = d["A"] + d["x"] + rng.normal(size=400)

    def fit(data, eligibility, **kw):
        plan = sp.target_trial_protocol(
            eligibility=eligibility,
            treatment_strategies=["A", "B"],
            assignment="randomization",
            time_zero="visit",
            followup_end="1y",
            outcome="Y",
        )
        return sp.target_trial_emulate(
            plan, data, outcome_col="Y", treatment_col="A", **kw
        )

    a = fit(d, "x > 5", time_zero_filter=lambda f: f["x"] > 0)
    b = fit(d[d["x"] > 0], None)
    c = fit(d, "x > 0")
    assert a.n_eligible == b.n_eligible == int((d["x"] > 0).sum())
    assert (a.estimate, a.se) == (b.estimate, b.se) == (c.estimate, c.se)
