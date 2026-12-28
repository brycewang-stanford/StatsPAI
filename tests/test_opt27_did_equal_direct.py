"""DiD options that hand a computation on, held to the direct call, and rules
about the input that several estimators share."""

from __future__ import annotations

import json
import pathlib
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).resolve().parent / "reference_parity" / "_fixtures"

pytestmark = pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "opt27_did_panel.csv").dropna(subset=["y", "x1"])


@pytest.fixture(scope="module")
def two(panel):
    """Two periods, a treated group, a subgroup."""
    d = panel[panel["year"].isin([2004, 2009]) & (panel["g"] != 2004)]
    return d.assign(
        treated=(d["g"] > 0).astype(int),
        post=(d["year"] == 2009).astype(int),
        sub=(d["region"] > 1).astype(int),
    )


def _same(a, b):
    assert (a.estimate, a.se, a.pvalue) == (b.estimate, b.se, b.pvalue)


# --- names of the variance --------------------------------------------------
@pytest.mark.parametrize(
    "vce, robust", [("hc1", True), ("robust", True), ("nonrobust", False)]
)
def test_ddd_vce_names(two, vce, robust):
    args = (two, "y", "treated", "post", "sub")
    _same(sp.ddd(*args, vce=vce), sp.ddd(*args, robust=robust))


def test_t_is_the_default_distribution(two, panel):
    """The default is compared with fixest and reghdfe elsewhere."""
    ddd = (two, "y", "treated", "post", "sub")
    _same(sp.ddd(*ddd, cluster="state", crit_dist="t"), sp.ddd(*ddd, cluster="state"))
    pooled = (panel, "y", "id", "year", "g")
    _same(sp.wooldridge_did(*pooled, crit_dist="t"), sp.wooldridge_did(*pooled))
    leads = dict(y="y", treat="g", time="year", id="id", leads=1, lags=2)
    _same(
        sp.design_robust_event_study(panel, crit_dist="t", **leads),
        sp.design_robust_event_study(panel, **leads),
    )


def test_jwdid_predict_mu_is_the_default(panel):
    d = panel.assign(count=np.round(np.exp(panel["y"] / panel["y"].abs().max())))
    kw = dict(ivar="id", tvar="year", gvar="g", method="poisson")
    _same(sp.jwdid(d, "count", predict="mu", **kw), sp.jwdid(d, "count", **kw))


# --- sp.did -----------------------------------------------------------------
def test_did_allow_unbalanced_panel(panel):
    kw = dict(y="y", time="year", treat="g", id="id", method="cs")
    a = sp.did(panel, allow_unbalanced_panel=True, **kw)
    cs = dict(y="y", g="g", t="year", i="id")
    b = sp.callaway_santanna(panel, allow_unbalanced_panel=True, **cs)
    _same(a, b)
    assert a.estimate != sp.callaway_santanna(panel, **cs).estimate


@pytest.mark.parametrize("type", ["simple", "dynamic", "group", "calendar"])
def test_aggte_na_rm_false_refuses_a_missing_cell(panel, type):
    """R: "Missing values found in att_gt() estimates. To remove them, set
    `na.rm = TRUE`." Without a missing cell the option has nothing to do."""
    fit = sp.callaway_santanna(panel, y="y", g="g", t="year", i="id")
    _same(sp.aggte(fit, type=type, na_rm=False), sp.aggte(fit, type=type))
    fit.detail.loc[fit.detail["time"] >= fit.detail["group"], "att"] = np.nan
    with pytest.raises(MethodIncompatibility, match="na_rm=False"):
        sp.aggte(fit, type=type, na_rm=False)


@pytest.mark.parametrize("word", ["classic", "cs", "twfe"])
def test_did_design_is_a_survey_design_not_a_word(two, word):
    """``design=`` takes ``sp.svydesign``; the estimator is ``method=``."""
    with pytest.raises((MethodIncompatibility, TypeError)):
        sp.did(two, y="y", treat="treated", time="post", design=word)


def test_did_2x2_design_and_short_name(two):
    kw = dict(y="y", time="post")
    _same(sp.did_2x2(two, d="treated", **kw), sp.did_2x2(two, treat="treated", **kw))
    with pytest.raises((MethodIncompatibility, TypeError)):
        sp.did_2x2(two, treat="treated", design="bayes", **kw)


# --- overlap weights --------------------------------------------------------
def test_overlap_did_named_learners_are_their_scores(two):
    pytest.importorskip("sklearn")
    from sklearn.ensemble import GradientBoostingClassifier

    whole = two[two.groupby("id")["year"].transform("size") == 2]
    kw = dict(y="y", treat="treated", time="post", covariates=["x1", "xc"], id="id")

    def point(model):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # few draws
            return sp.overlap_weighted_did(
                whole, ps_model=model, se_method="bootstrap", n_boot=20, **kw
            )

    named = {name: point(name) for name in ("gbm", "dl")}
    assert named["gbm"].estimate == pytest.approx(
        point(GradientBoostingClassifier(random_state=0)).estimate, rel=1e-12
    )


def test_overlap_did_sandwich_is_the_default_of_the_logit(two):
    whole = two[two.groupby("id")["year"].transform("size") == 2]
    kw = dict(y="y", treat="treated", time="post", covariates=["x1"], id="id")
    _same(
        sp.overlap_weighted_did(whole, se_method="sandwich", **kw),
        sp.overlap_weighted_did(whole, **kw),
    )


# --- bunching summaries -----------------------------------------------------
@pytest.fixture(scope="module")
def bunching():
    ref = json.loads((FIX / "cdlz_bunching_Stata.json").read_text(encoding="utf-8"))
    spec = ref["specs"]["TWFE"]
    terms = pd.DataFrame(spec["terms"])
    b = pd.Series(spec["b"], index=terms["term"])
    V = pd.DataFrame(spec["V"], index=terms["term"], columns=terms["term"])
    c = spec["constants"]
    scale = dict(
        epop=c["E"],
        below_share=c["B"],
        wage_bill=c["EWB"],
        pct_mw=c["mwpc"],
        mw_level=c["wagemult"],
    )
    return terms, b, V, scale


def test_bunching_from_a_fitted_result(bunching):
    terms, b, V, scale = bunching
    fit = types.SimpleNamespace(params=b, cov_params=lambda: V)
    direct = sp.cdlz_bunching(terms=terms, params=b, covariance=V, **scale)
    given = sp.cdlz_bunching(
        fit, terms=terms, post_years=sorted(terms["year"].unique()), **scale
    )
    pd.testing.assert_frame_equal(
        given.model_info["summary"], direct.model_info["summary"]
    )


def test_bunching_over_chosen_years_and_bin_width(bunching):
    """Average over two of the five years, in bins of half a dollar."""
    terms, b, V, scale = bunching
    years = sorted(terms["year"].unique())[1:3]
    fit = sp.cdlz_bunching(
        terms=terms, params=b, covariance=V, post_years=years, bins_per_unit=2, **scale
    )
    for side, name in (
        (terms["bin"] < 0, "missing_jobs_below"),
        (terms["bin"] >= 0, "excess_jobs_above"),
    ):
        use = terms.loc[terms["year"].isin(years) & side, "term"]
        factor = 2 / len(years) / scale["epop"]
        got = fit.model_info["summary"].loc[name]
        assert got["estimate"] == pytest.approx(factor * b[use].sum(), rel=1e-12)
        want = factor * np.sqrt(V.loc[use, use].to_numpy().sum())
        assert got["se"] == pytest.approx(want, rel=1e-12)


def test_bunching_refuses_a_year_without_coefficients(bunching):
    terms, b, V, scale = bunching
    with pytest.raises(MethodIncompatibility, match="post_years"):
        sp.cdlz_bunching(
            terms=terms, params=b, covariance=V, post_years=[0, 99], **scale
        )


# --- rows of unknown cluster, periods with gaps -----------------------------
CLUSTERED = {
    "etwfe": lambda d: sp.etwfe(d, "y", "id", "year", "g", cluster="state"),
    "jwdid": lambda d: sp.jwdid(
        d, "y", ivar="id", tvar="year", gvar="g", cluster="state", never=True
    ),
    "event_study": lambda d: sp.event_study(
        d.assign(g=d["g"].replace(0, np.nan)), "y", "g", "year", "id", cluster="state"
    ),
    "wooldridge_did": lambda d: sp.wooldridge_did(
        d, "y", "id", "year", "g", cluster="state"
    ),
}


@pytest.mark.parametrize("name", list(CLUSTERED))
def test_a_row_of_unknown_cluster_leaves_the_sample(panel, name):
    """As in fixest and reghdfe."""
    holed = panel.assign(state=panel["state"].astype(float))
    holed.iloc[[4, 90, 401], holed.columns.get_loc("state")] = np.nan
    a, b = (CLUSTERED[name](d) for d in (holed, holed.dropna(subset=["state"])))
    assert (a.estimate, a.se) == (b.estimate, b.se)


GAPPED = {
    "wooldridge_did": lambda d: sp.wooldridge_did(d, "y", "id", "year", "g"),
    "design_robust_event_study": lambda d: sp.design_robust_event_study(
        d, "y", "g", "year", "id", leads=1, lags=2
    ),
    "ddd_heterogeneous": lambda d: sp.ddd_heterogeneous(
        d, "y", unit="id", time="year", cohort="g", subgroup="sub", n_boot=5, seed=1
    ),
    "did_timevarying_covariates": lambda d: sp.did_timevarying_covariates(
        d,
        "y",
        unit="id",
        time="year",
        cohort="g",
        covariates=["x1"],
        vce="analytic",
    ),
    "cgs_continuous_did": lambda d: sp.cgs_continuous_did(
        d, "y", dose="dose", time="year", unit="id", cohort="g", degree=1
    ),
}


@pytest.mark.parametrize("name", list(GAPPED))
def test_periods_two_years_apart_equal_consecutive_periods(panel, name):
    """These take the period before treatment as the base. In the years 2001,
    2003, ... ``g - 1`` is no period: the base is the last one observed."""
    d = panel[(panel["year"] % 2 == 1) & panel["g"].isin([0, 2005, 2007])]
    d = d.assign(
        sub=(d["region"] > 1).astype(int),
        dose=np.where(d["g"] > 0, 0.1 + d["w"], 0.0),
    ).reset_index(drop=True)
    numbered = d.assign(
        year=(d["year"] - 1999) // 2, g=np.where(d["g"] > 0, (d["g"] - 1999) // 2, 0)
    )
    a, b = GAPPED[name](d), GAPPED[name](numbered)
    if name == "cgs_continuous_did":
        np.testing.assert_allclose(a.att_d, b.att_d, rtol=1e-12)
        a, b = ([r.overall_acrt, r.overall_acrt_se] for r in (a, b))
    else:
        a, b = [a.estimate, a.se], [b.estimate, b.se]
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("name", ["ddd_heterogeneous", "did_timevarying_covariates"])
def test_missing_cohort_is_never_treated_when_periods_have_gaps(panel, name):
    """Whatever code never_value= names, on numbered periods as on others."""
    d = panel[(panel["year"] % 2 == 1) & panel["g"].isin([0, 2005, 2007])]
    d = d.assign(sub=(d["region"] > 1).astype(int), g=d["g"].astype(float))
    kw = dict(unit="id", time="year", cohort="g")
    if name == "ddd_heterogeneous":
        kw.update(subgroup="sub", n_boot=5, seed=1)
    else:
        kw.update(covariates=["x1"], vce="analytic")
    run = getattr(sp, name)
    want = run(d, "y", **kw)
    for missing in (np.nan, np.inf, 9999):
        coded = d.assign(g=d["g"].replace(0, missing))
        _same(run(coded, "y", never_value=9999, **kw), want)


def _path_with_missing_status(kind):
    rng = np.random.default_rng(1)
    first = np.repeat(rng.choice([0, 2004, 2006], 80), 8)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(80), 8),
            "t": np.tile(np.arange(2001, 2009), 80),
            "g": first,
        }
    )
    d["d"] = ((d["g"] > 0) & (d["t"] >= d["g"])).astype(float)
    d["y"] = 0.2 * d["t"] + d["d"] + rng.normal(size=len(d))
    some = (d["id"] % 4 == 0) & (d["g"] > 0)
    if kind == "between":  # the period of adoption stays known
        d.loc[some & (d["t"] == d["g"] + 1), "d"] = np.nan
        d.loc[(d["id"] % 5 == 1) & (d["t"] == 2001), "d"] = np.nan
    else:  # 0, missing, 1
        d.loc[some & (d["t"] == d["g"]), "d"] = np.nan
        d["g"] += some.astype(int)
    assert d["d"].isna().sum() > 5
    return d.sample(frac=1, random_state=0)


@pytest.mark.parametrize("kind", ["between", "open"])
@pytest.mark.parametrize("name", ["harvest_did", "did"])
def test_a_missing_treatment_status_is_not_a_treated_one(name, kind):
    """The cohort read off the 0/1 path is the one passed by hand. Until 1.66
    ``harvest_did`` took a missing status for a treated one."""
    d = _path_with_missing_status(kind)

    def fit(**kw):
        if name == "harvest_did":
            return sp.harvest_did(d, unit="id", time="t", outcome="y", **kw)
        return sp.did(d, y="y", time="t", id="id", treat=kw.get("cohort", "d"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = fit(treat="d")
    want = fit(cohort="g")
    assert got.estimate == pytest.approx(want.estimate, rel=1e-12)
    assert got.se == pytest.approx(want.se, rel=1e-12)
    said = [w for w in caught if "may have adopted" in str(w.message)]
    assert len(said) == (kind == "open")


def test_the_workflow_reads_a_missing_status_as_the_path_does():
    from statspai.did._workflow_spec import _cohort_from_indicator

    d = _path_with_missing_status("between")
    cohort, reversals, _ = _cohort_from_indicator(d, id="id", time="t", treat="d")
    # treated, missing, treated used to count as a treatment switched off
    assert reversals == 0
    assert cohort.fillna(0).tolist() == d["g"].tolist()
