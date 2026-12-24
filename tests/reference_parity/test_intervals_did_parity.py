"""p-values and 95% / 90% limits of the difference-in-differences estimators
against what the Stata commands and the R packages print.

``_fixtures/_generate_intervals_did.do`` and ``.R`` run every command on
``did_commands_data.csv``. What they print:

* normal: Stata ``csdid``, ``drdid``, ``jwdid`` + ``estat``,
  ``did_imputation``, ``did2s``, ``did_multiplegt_dyn``; R ``did``,
  ``etwfe::emfx``, ``didimputation``, ``DRDID`` (1.96 rounded);
* t(N - K) of the second stage: R ``did2s``, a ``fixest`` object. It is
  ``sp.gardner_did(crit_dist='t')``; the default is Stata's normal.
* t(G - 1): Stata ``stackedev`` (``reghdfe``), R ``fixest::sunab``.

Before 1.62 the linear ``sp.etwfe`` referred its headline, its cohort rows and
every ``etwfe_emfx`` row to t with the sample size less the number of cohorts,
which neither program uses.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import FIXTURES, check_headline, compare, follows, load, summary_prints

STATA = load("intervals_did_Stata.csv")
R = load("intervals_did_R.csv")


@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(FIXTURES / "did_commands_data.csv")
    d["st"] = d["id"] % 23
    d["wt"] = 1 + (d["id"] % 4) / 2
    d["d"] = ((d["g"] > 0) & (d["year"] >= d["g"])).astype(int)
    d["cnt"] = np.floor(np.exp(d["y"] / 4) * 3)
    d["rel"] = np.where(d["g"] > 0, np.maximum(d["year"] - d["g"], -2) + 10, 0)
    return d


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _row(r):
    lo, hi = ("ci_low", "ci_high") if "ci_low" in r.index else ("ci_lower", "ci_upper")
    est = "att" if "att" in r.index else "estimate"
    return {
        "b": r[est],
        "se": r["se"],
        "p": r["pvalue"],
        "lo95": r[lo],
        "hi95": r[hi],
    }


ID = dict(y="y", g="g", t="year", i="id")


@pytest.mark.parametrize(
    "spec,kw",
    [
        ("csdid_cells", dict(x=["x1", "x2"], estimator="dr")),
        ("csdid_cluster", dict(estimator="dr", clustervars="st")),
        ("csdid_rc", dict(x=["x1"], estimator="reg", panel=False)),
        (
            "csdid_weights",
            dict(
                estimator="dr",
                weights="wt",
                control_group="notyettreated",
                notyet_cutoff="cohort",
            ),
        ),
    ],
)
def test_callaway_santanna_cells_match_csdid(df, spec, kw):
    fit = _quiet(sp.callaway_santanna, df, base_period="varying", **ID, **kw)
    n = 0
    for term, row in STATA[spec].items():
        if term.startswith("wgt"):
            continue
        g = int(term[1:5])
        t0, t1 = (int(v) for v in term.split("t_")[1].split("_"))
        t = t1
        hit = fit.detail[(fit.detail["group"] == g) & (fit.detail["time"] == t)]
        assert len(hit) == 1, term
        n += compare(_row(hit.iloc[0]), row, f"{spec} {term}")
    assert n >= 60
    follows(fit)


@pytest.mark.parametrize("agg", ["simple", "group", "calendar", "event"])
def test_aggte_matches_csdid_estat(df, agg):
    fit = _quiet(
        sp.callaway_santanna,
        df,
        x=["x1", "x2"],
        estimator="dr",
        base_period="varying",
        **ID,
    )
    ours = _quiet(
        sp.aggte, fit, type="dynamic" if agg == "event" else agg, bstrap=False
    )
    ref = STATA[f"csdid_{agg}"]
    head = {"simple": "ATT", "group": "GAverage", "calendar": "CAverage"}.get(
        agg, "Post_avg"
    )
    if agg not in ("group",):  # csdid weights cohorts by cells, did by size
        check_headline(ours, ref[head])
    follows(ours)
    for term, row in ref.items():
        if term == head or agg == "simple" or term == "Pre_avg":
            continue
        if term[0] == "T" and term[1] in "mp":
            key = int(term[2:]) * (-1 if term[1] == "m" else 1)
        else:
            key = int(term[1:])
        col = {"group": "group", "calendar": "time", "event": "relative_time"}[agg]
        hit = ours.detail[ours.detail[col] == key]
        assert len(hit) == 1, (term, list(ours.detail.columns))
        compare(_row(hit.iloc[0]), row, term)


def test_callaway_santanna_matches_r_did(df):
    fit = _quiet(
        sp.callaway_santanna, df, x=["x1"], estimator="dr", base_period="varying", **ID
    )
    for term, row in R["did_cells"].items():
        g, t = (int(v) for v in term.split("_"))
        hit = fit.detail[(fit.detail["group"] == g) & (fit.detail["time"] == t)]
        compare(_row(hit.iloc[0]), row, term)
    ev = _quiet(sp.aggte, fit, type="dynamic", bstrap=False)
    for term, row in R["did_event"].items():
        hit = ev.detail[ev.detail["relative_time"] == int(term)]
        compare(_row(hit.iloc[0]), row, term)


DRDID = [
    ("drdid_dripw", dict(est_method="dr", method="trad")),
    ("drdid_drimp", dict(est_method="dr", method="imp")),
    ("drdid_reg", dict(est_method="reg")),
]


@pytest.mark.parametrize("spec,kw", DRDID)
def test_drdid_matches_stata(df, spec, kw):
    d = df[df["g"].isin([0, 2004]) & df["year"].isin([2003, 2005])].copy()
    d["post"] = (d["year"] == 2005).astype(int)
    fit = _quiet(
        sp.drdid,
        d,
        y="y",
        group="d04",
        time="post",
        id="id",
        covariates=["x1", "x2"],
        **kw,
    )
    row = next(iter(STATA[spec].values()))
    check_headline(fit, row)
    follows(fit)
    if spec != "drdid_reg":
        # DRDID stores est +/- 1.96 se, the critical value rounded
        ref = R["DRDID_" + kw["method"]]["ATT"]
        assert fit.ci[0] == pytest.approx(ref["lo95"], abs=5e-5 * ref["se"])


@pytest.mark.parametrize("never", [False, True])
@pytest.mark.parametrize("kind", ["simple", "group", "calendar", "event"])
def test_etwfe_matches_emfx(df, never, kind):
    kw = {"cgroup": "nevertreated"} if never else {}
    fit = _quiet(sp.etwfe, df, y="y", group="id", time="year", first_treat="g", **kw)
    follows(fit, tables=["event_study"])
    ours = _quiet(sp.etwfe_emfx, fit, type=kind)
    follows(ours)
    ref = R["etwfe_never_" + kind if never else "etwfe_" + kind]
    if kind == "simple":
        check_headline(fit, ref["simple"])
        summary_prints(fit, [ref["simple"]["lo95"], ref["simple"]["hi95"]])
        return
    col = {"group": "cohort", "calendar": "calendar_time", "event": "event_time"}[kind]
    n = 0
    for term, row in ref.items():
        hit = ours.detail[ours.detail[col] == int(term)]
        if len(hit) == 0:  # leads of the never-treated design
            assert never and kind == "event" and int(term) < 0
            continue
        n += compare(_row(hit.iloc[0]), row, term)
    assert n >= 15


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_etwfe_unit_effects_match_jwdid(df, family):
    kw = {"family": "poisson"} if family == "poisson" else {"hettype": "timecohort"}
    y = "cnt" if family == "poisson" else "y"
    if family == "poisson":
        kw["response_se"] = "margins"
    fit = _quiet(
        sp.etwfe, df, y=y, group="id", time="year", first_treat="g", fe="unit", **kw
    )
    follows(fit)
    tag = "jwdid_pois_" if family == "poisson" else "jwdid_"
    check_headline(fit, STATA[tag + "simple"]["simple"])
    ev = _quiet(sp.etwfe_emfx, fit, type="event")
    follows(ev)
    for term, row in STATA[tag + "event"].items():
        k = int(term.split("bn")[0].split(".")[0]) - 5
        hit = ev.detail[ev.detail["relative_time"] == k]
        compare(_row(hit.iloc[0]), row, term)


def test_did_imputation_matches_stata_and_r(df):
    d = df.assign(first=df["g"].where(df["g"] > 0))
    kw = dict(y="y", group="id", time="year", first_treat="first")
    fit = _quiet(sp.did_imputation, d, **kw)
    check_headline(fit, STATA["bjs"]["tau"])
    follows(fit)
    fit = _quiet(sp.did_imputation, d, controls=["xt"], **kw)
    check_headline(fit, STATA["bjs_x"]["tau"])
    fit = _quiet(sp.did_imputation, d, horizon=[0, 1, 2], weights="wt", **kw)
    follows(fit)
    for k in range(3):
        hit = fit.detail[fit.detail["relative_time"] == k].iloc[0]
        compare(_row(hit), STATA["bjs_w"][f"tau{k}"], f"tau{k}")
    fit = _quiet(sp.did_imputation, d, horizon=[0, 1, 2, 3], **kw)
    for k in range(4):
        hit = fit.detail[fit.detail["relative_time"] == k].iloc[0]
        ref = R["didimputation"][str(k)]
        # didimputation's limits use the critical value rounded to 1.96
        crit = (ref["hi95"] - ref["lo95"]) / 2 / ref["se"]
        assert crit == pytest.approx(1.96, abs=1e-9)
        compare(_row(hit), ref, f"tau{k}", skip=("lo95", "hi95"))


def test_sun_abraham_average_limits(df):
    fit = sp.sun_abraham(
        df,
        y="y",
        g="g",
        t="year",
        i="id",
        aggregation="fixest_att",
        share_variance="fixed",
    )
    check_headline(fit, R["sunab_att"]["ATT"])
    follows(fit, df["id"].nunique() - 1)


def test_gardner_did_both_distributions(df):
    kw = dict(y="y", group="id", time="year", first_treat="g")
    fit = sp.gardner_did(df, **kw)
    check_headline(fit, STATA["did2s"]["1.dd"])
    follows(fit)
    weighted = sp.gardner_did(df, weights="wt", **kw)
    check_headline(weighted, STATA["did2s_w"]["1.dd"])
    as_r = sp.gardner_did(df, crit_dist="t", **kw)
    check_headline(as_r, R["did2s"]["ATT"])
    follows(as_r, len(df) - 1)
    assert as_r.se == fit.se

    ev_kw = dict(kw, second_stage=["ib0.rel"])
    stata = sp.gardner_did(df, **ev_kw)
    r = sp.gardner_did(df, crit_dist="t", **ev_kw)
    follows(stata)
    follows(r, len(df) - 6)
    for k in range(8, 14):
        ours = [
            f.detail[f.detail["term"].astype(str).str.startswith(f"{k}.")].iloc[0]
            for f in (stata, r)
        ]
        compare(_row(ours[0]), STATA["did2s_event"][f"{k}.rel"], f"Stata {k}")
        compare(_row(ours[1]), R["did2s_event"][str(k - 10)], f"R {k}")
    own = sp.gardner_did(df, event_study=True, horizon=[0, 1, 2, 3], **kw)
    follows(own)


def test_gardner_stage2_is_the_hand_run_regression(df):
    """``regress ya d, vce(cluster id)`` on the imputed outcome: t(G - 1)."""
    kw = dict(y="y", group="id", time="year", first_treat="g", vce="stage2")
    fit = sp.gardner_did(df, **kw)
    check_headline(fit, STATA["stage2"]["d"])
    follows(fit, df["id"].nunique() - 1)
    follows(sp.gardner_did(df, crit_dist="normal", **kw))


def test_wooldridge_did_matches_reghdfe_and_lincom(df):
    """The saturated regression with ``vce(cluster id)``: t(G - 1); before 1.62
    t(N - K), which ``crit_dist='residual'`` keeps."""
    kw = dict(y="y", group="id", time="year", first_treat="g")
    fit = sp.wooldridge_did(df, **kw)
    check_headline(fit, STATA["wool_overall"]["lincom"])
    follows(fit, df["id"].nunique() - 1)
    for _, row in fit.detail.iterrows():
        ref = STATA[f"wool_{int(row['cohort'])}"]["lincom"]
        compare(_row(row), ref, f"cohort {row['cohort']}")
    old = sp.wooldridge_did(df, crit_dist="residual", **kw)
    assert (old.estimate, old.se) == (fit.estimate, fit.se)
    follows(old, old.model_info["conventions"]["crit_df"])
    assert old.model_info["conventions"]["crit_df"] > 1000
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="crit_dist"):
        sp.wooldridge_did(df, crit_dist="normal", **kw)


def test_gardner_did_refuses_a_t_bootstrap(df):
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.gardner_did(
            df,
            y="y",
            group="id",
            time="year",
            first_treat="g",
            vce="bootstrap",
            crit_dist="t",
        )


@pytest.mark.parametrize("cluster", [None, "st"])
def test_did_multiplegt_dyn_limits(df, cluster):
    """The command prints the limits with seven digits and no p-value."""
    kw = {} if cluster is None else {"cluster": cluster}
    fit = _quiet(
        sp.did_multiplegt_dyn,
        df,
        y="y",
        group="id",
        time="year",
        treatment="d",
        dynamic=1,
        placebo=1,
        aggregation="switchers",
        **kw,
    )
    follows(fit, tables=["event_study"])
    ref = STATA["dcdh_cluster" if cluster else "dcdh"]
    check_headline(fit, ref["Av_tot_eff"])
    rows = fit.model_info["event_study"].set_index("relative_time")
    for name, k in (("Effect_1", 0), ("Effect_2", 1), ("Placebo_1", -1)):
        compare(_row(rows.loc[k]), ref[name], name)
