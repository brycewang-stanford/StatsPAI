"""Options and outputs of the DiD family that earlier parity files left out,
against R (``_generate_parts_m2_did.R`` -> ``parts_m2_did_R.json``) and Stata
(``_generate_parts_m2_did.do`` -> ``parts_m2_did_Stata.csv``).

1e-9 relative unless a line says otherwise.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

HERE = Path(__file__).parent
FIX = HERE / "_fixtures"
R = json.loads((FIX / "parts_m2_did_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(FIX / "parts_m2_did_Stata.csv", skipinitialspace=True)
S = S.set_index("key")["value"]


def rd(path):
    return pd.read_csv(path, float_precision="round_trip")


def close(a, b, rel=1e-9, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), rtol=rel, atol=atol
    )


# ------------------------------------------------- design_robust_event_study
@pytest.mark.parametrize("parity", ["r", "stata"])
@pytest.mark.parametrize("key", list(R["design_robust"]))
def test_design_robust_parity_is_the_default_of_feols(key, parity):
    ref = R["design_robust"][key]
    d = rd(FIX / "design_robust_es_data.csv")
    if ref["sample"] == "unbalanced":
        d = d[d["keep"] == 1]
    cols = dict(y="y", treat="g", time="t", id="id", cluster=ref["cluster"])
    kw = dict(leads=ref["leads"], lags=ref["lags"], **cols)
    fit = sp.design_robust_event_study(d, parity=parity, **kw)
    es = fit.model_info["event_study"]
    # fixest demeans the unbalanced sample iteratively (fixef.tol = 1e-11)
    rel = 1e-8
    close(es["att"], ref["coef"], rel, 1e-10)
    close(es["se"], ref["se"], rel)
    close(es["ci_low"], ref["lo"], rel, 1e-9)
    close(es["ci_high"], ref["hi"], rel, 1e-9)
    avg = ref["avg"]
    close(
        [fit.estimate, fit.se, *fit.ci],
        [avg[k] for k in ("coef", "se", "lo", "hi")],
        rel,
    )
    close(fit.pvalue, avg["p"], 1e-6)
    # The default differs in the factor of the SE only: the critical value is
    # the one feols used (backed out of its limits), t(G - 1).
    df = d[ref["cluster"]].nunique() - 1
    crit = (avg["hi"] - avg["coef"]) / avg["se"]
    plain = sp.design_robust_event_study(d, **kw)
    assert plain.model_info["conventions"]["crit_df"] == df
    close((plain.ci[1] - plain.estimate) / plain.se, crit, rel)
    es = plain.model_info["event_study"]
    close(es["ci_high"] - es["att"], crit * es["se"], rel)
    close(plain.pvalue, 2 * stats.t.sf(abs(plain.estimate / plain.se), df), 1e-9)
    assert plain.se < fit.se
    old = sp.design_robust_event_study(d, crit_dist="normal", **kw)
    assert old.model_info["conventions"]["crit_dist"] == "normal"
    close((old.ci[1] - old.estimate) / old.se, stats.norm.ppf(0.975))
    assert old.se == plain.se
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="contradicts"):
        sp.design_robust_event_study(d, crit_dist="normal", parity=parity, **kw)


# ---------------------------------------------------------------- spatial_did
@pytest.fixture(scope="module")
def spatial():
    return (
        rd(FIX / "dec20_spatial_did.csv"),
        rd(FIX / "dec20_spatial_did_W.csv").to_numpy(float),
    )


_SP = dict(y="y", treat="d", unit="unit", time="time")


@pytest.mark.parametrize("parity", ["r", "stata"])
@pytest.mark.parametrize(
    "key, kw",
    [
        ("unit", {}),
        ("region", {"covariates": ["x"], "cluster": "region"}),
        ("robust", {"se_type": "robust"}),
    ],
)
def test_spatial_did_parity_is_the_default_of_feols(spatial, key, kw, parity):
    d, W = spatial
    ref = R["spatial_did"][key]
    fit = sp.spatial_did(d, W=W, parity=parity, **_SP, **kw)
    t = fit.coefficients
    for ours, theirs in {
        "coef": "coef",
        "se": "se",
        "pvalue": "p",
        "ci_lower": "lo",
        "ci_upper": "hi",
    }.items():
        close(t[ours], ref[theirs], 1e-8 if ours == "pvalue" else 1e-9)
    tot = ref["total"]
    close(
        [fit.total_effect, fit.se_total, fit.pvalue_total, *fit.ci_total],
        [tot[k] for k in ("coef", "se", "p", "lo", "hi")],
        1e-8,
    )
    tidy = fit.tidy().iloc[:3]
    close(tidy["conf_low"], ref["lo"][:2] + [tot["lo"]])
    # Without parity= the SE differs by its factor; the critical value is that
    # of feols, at this level and at others.
    plain = sp.spatial_did(d, W=W, **_SP, **kw)
    crit = (tot["hi"] - tot["coef"]) / tot["se"]
    close((plain.ci_total[1] - plain.total_effect) / plain.se_total, crit, 1e-8)
    c = plain.coefficients
    close(c["ci_upper"] - c["coef"], crit * c["se"], 1e-8)
    df = fit.crit_df
    assert (plain.crit_dist, plain.crit_df) == ("t", df)
    close(c["pvalue"], 2 * stats.t.sf(abs(c["coef"] / c["se"]), df))
    t90 = plain.tidy(conf_level=0.90).iloc[0]
    close(t90["conf_high"], c["coef"][0] + stats.t.ppf(0.95, df) * c["se"][0])
    old = sp.spatial_did(d, W=W, crit_dist="normal", **_SP, **kw)
    o = old.coefficients
    close(o["ci_upper"] - o["coef"], stats.norm.ppf(0.975) * o["se"])
    close(o["se"], c["se"])


def test_spatial_did_event_study_matches_feols(spatial):
    d, W = spatial
    ref = R["spatial_did"]["event"]
    fit = sp.spatial_did(d, W=W, event_study=True, parity="r", **_SP)
    es = fit.detail["event_study"]
    assert es["relative_time"].tolist() == [k for k in ref["k"] for _ in "dw"]
    for ours, theirs in {
        "estimate": "coef",
        "se": "se",
        "pvalue": "p",
        "ci_lower": "lo",
        "ci_upper": "hi",
    }.items():
        close(es[ours], ref[theirs], 1e-8)
    pre = fit.detail["pretrend_test"]
    close(
        [pre["direct"]["statistic"], pre["spillover"]["statistic"]],
        [ref["chi_direct"], ref["chi_spill"]],
        1e-8,
    )
    assert pre["direct"]["df"] == 3
    # The default counts the slopes only in the factor, as before.
    plain = sp.spatial_did(d, W=W, event_study=True, **_SP).detail["event_study"]
    close(
        (plain["ci_upper"] - plain["estimate"]) / plain["se"],
        (es["ci_upper"] - es["estimate"]) / es["se"],
    )
    n, k, t = len(d), len(es), d["time"].nunique()
    close(plain["se"], es["se"] * np.sqrt((n - k - t) / (n - k)))


def test_spatial_did_residual_moran_matches_spdep(spatial):
    d, W = spatial
    fit = sp.spatial_did(d, W=W, **_SP)
    close(
        fit.diagnostics["mean_residual_moran_i"],
        np.mean(R["spatial_did"]["moran_by_period"]),
    )


def test_spatial_did_does_not_depend_on_the_unit_of_the_outcome(spatial):
    """The within transformation stopped at an absolute 1e-10 through 1.61."""
    d, W = spatial
    keep = d[(d["unit"] * 5 + d["time"] * 3) % 7 != 0]
    a = sp.spatial_did(keep, W=W, **_SP)
    b = sp.spatial_did(keep.assign(y=keep["y"] * 1e-9), W=W, **_SP)
    close(b.direct_effect * 1e9, a.direct_effect)
    close(b.se_direct * 1e9, a.se_direct)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="Conley"):
        sp.spatial_did(
            d,
            W=W,
            parity="r",
            se_type="conley",
            coords=("lat", "lon"),
            conley_cutoff=100.0,
            **_SP,
        )


# ---------------------------------------------------------------- harvest_did
def test_harvest_precision_headline_from_did_influence_functions():
    """``weighting='precision'``: 1 / SE^2 weights held fixed, within a horizon
    and across horizons, applied to ``did::att_gt``'s cells and ``inffunc``."""
    ref = R["harvest_composed"]
    fit = sp.harvest_did(
        rd(FIX / "did_synth_misc_harvest.csv"),
        unit="id",
        time="t",
        outcome="y",
        cohort="g",
        horizons=range(-5, 6),
    )
    es = fit.model_info["event_study"]
    assert es["relative_time"].tolist() == ref["k"]
    close(es["att"], ref["att"])
    close(es["se"], ref["se"])
    close(list(fit.model_info["aggregate_horizon_weights"].values()), ref["weights"])
    close([fit.estimate, fit.se], [ref["overall"], ref["overall_se"]])
    close(fit.model_info["pretrend_test"]["statistic"], ref["pre_chi2"])


# ------------------------------------ influence_functions, aggte_from_influence
def _cs(key):
    d = rd(FIX / "cs_parity_mpdta.csv")
    kw = dict(y="lemp", g="first_treat", t="year", i="countyreal")
    kw.update(control_group="nevertreated", base_period="varying")
    if "cov" in key:
        kw["x"] = ["lpop"]
    kw["estimator"] = {"cov_reg": "reg", "cov_ipw": "ipw"}.get(key, "dr")
    if key.startswith("rc"):
        kw["panel"] = False
    if key == "rc_cov":
        # R's influence function; the default is the paper's
        kw["variance_convention"] = "reference"
    if key == "cluster":
        kw["clustervars"] = "state"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.callaway_santanna(d, **kw)


@pytest.mark.parametrize("key", list(R["influence"]))
def test_influence_functions_and_aggregates_with_options(key):
    ref = R["influence"][key]
    # did fits the propensity by parglm, which stops at a relative change of
    # 1e-8 in the deviance; the odds enter the IPW estimator directly.
    rel, tiny = (1e-7, 1e-6) if key == "cov_ipw" else (1e-9, 1e-10)
    rif = sp.influence_functions(_cs(key))
    wide = rif.pivot(index="unit", columns=["group", "time"], values="influence")
    cells = list(zip(ref["group"], ref["time"]))
    psi = wide[cells].to_numpy()
    assert len(psi) == ref["n"]
    att = rif.drop_duplicates(["group", "time"]).set_index(["group", "time"])["att"]
    close(att.loc[cells], ref["att"], rel)
    # R's rows carry no unit labels: the cross products and a sorted column
    close(psi.T @ psi / len(psi), ref["cross"], rel, tiny)
    close(np.sort(psi[:, -1]), ref["sorted_last"], rel, tiny)
    for name, kind, kw in (
        ("simple", "simple", {}),
        ("dynamic", "dynamic", {}),
        ("balance1", "dynamic", {"balance_e": 1}),
        ("group_agg", "group", {}),
        ("calendar", "calendar", {}),
    ):
        out = sp.aggte_from_influence(rif, type=kind, bstrap=False, cband=False, **kw)
        want = ref[name]
        close([out.estimate, out.se], [want["overall"], want["overall_se"]], rel)
        if kind != "simple":
            close(out.detail["att"], want["att"], rel)
            close(out.detail["se"], want["se"], rel)


# ------------------------------------------------------------- pretrends_test
@pytest.mark.parametrize("key", list(R["pretrends"]))
def test_pretrends_wald_on_the_cs_event_study(key):
    ref = R["pretrends"][key]
    d = rd(FIX / "cs_parity_mpdta.csv")
    kw = dict(y="lemp", g="first_treat", t="year", i="countyreal")
    if key == "mp_universal":
        cs = sp.callaway_santanna(d, base_period="universal", **kw)
    else:
        cs = sp.callaway_santanna(d, x=["lpop"], base_period="varying", **kw)
    es = sp.aggte(cs, type="dynamic", bstrap=False, cband=False)
    window = (-2, -1) if key == "mp_window" else None
    out = sp.pretrends_test(es, window=window)
    assert out["type"] == "wald" and out["df"] == ref["df"]
    assert list(out["pre_periods"]) == ref["e"]
    close([out["statistic"], out["pvalue"]], [ref["stat"], ref["p"]])


# -------------------------------------------------------- twfe_decomposition
def test_twfe_decomposition_without_a_never_treated_group():
    ref = R["bacon"]
    d = _castle()
    fit = sp.twfe_decomposition(d, "l_homicide", "sid", "year", "gvar")
    want = ref["fit"]
    close(
        [fit.estimate, fit.se, *fit.ci], [want[k] for k in ("coef", "se", "lo", "hi")]
    )
    close(fit.pvalue, want["p"])
    rows = pd.DataFrame(ref["rows"])
    ours = fit.detail.rename(
        columns={"treated_cohort": "treated", "control_cohort": "untreated"}
    )
    assert len(ours) == len(rows)
    merged = ours.merge(rows, on=["treated", "untreated"], suffixes=("", "_R"))
    assert len(merged) == len(rows)
    close(merged["estimate"], merged["estimate_R"])
    close(merged["weight"], merged["weight_R"])
    assert fit.model_info["n_negative_weights_dcdh"] == ref["dcdh"]["n_minus"]


def _castle():
    root = HERE.parents[1] / "src" / "statspai" / "datasets" / "data"
    d = rd(root / "castle_2013.csv")
    d["gvar"] = d["effyear"].fillna(0)
    return d[d["gvar"] > 0]


# ------------------------------------------------------------ twowayfeweights
@pytest.mark.parametrize("key, kw", [("plain", {}), ("controls", {"controls": ["x"]})])
def test_twowayfeweights_first_difference_matches_r(key, kw):
    ref = R["fdtr"][key]
    d = rd(FIX / "dcdh_textbook_data.csv")
    w = sp.twowayfeweights(
        d, "dy", "g", "year", "dd", type="fdTR", treat_level="d", **kw
    )
    info = w.model_info
    assert [info["n_positive"], info["n_negative"]] == [ref["nr_plus"], ref["nr_minus"]]
    close(
        [w.estimate, info["sum_positive"], info["sum_negative"]],
        [ref["beta"], ref["sum_plus"], ref["sum_minus"]],
    )
    close(
        [info["sigma_fe"], info["sigma_fe_2"]],
        [ref["sensibility"], ref["sensibility2"]],
    )
    cells = pd.DataFrame(ref["weights"]).rename(columns={"G": "group", "T": "time"})
    both = w.detail.merge(cells, on=["group", "time"], suffixes=("", "_R"))
    assert len(both) == len(w.detail)
    close(both["weight"], both["weight_R"], 1e-8, 1e-12)


# -------------------------------------------------- cohort_anchored_event_study
def test_cohort_anchored_event_study_averages_cohort_fit():
    """``CohortHonestDiD::cohort_fit(estimator = "cs_nt")`` returns one
    coefficient per cohort and event time; ``coordinate_info`` names them. Their
    averages with cohort-size weights are the event-time estimates."""
    ref = R["cohort_anchored"]
    d = rd(FIX / "design_robust_es_data.csv")
    fit = sp.cohort_anchored_event_study(
        d[d["id"] <= 48], y="y", treat="g", time="t", id="id", leads=7, lags=6, n_boot=2
    )
    cells = pd.DataFrame({k: ref[k] for k in ("cohort", "event_time", "beta")})
    cells["n"] = cells["cohort"].astype(str).map(ref["sizes"]).astype(float)
    cells["nb"] = cells["n"] * cells["beta"]
    g = cells.groupby("event_time")[["n", "nb"]].sum()
    es = fit.model_info["event_study"].set_index("rel_time")["att"]
    assert set(es.index) == set(g.index)
    close(es.loc[g.index], g["nb"] / g["n"])


# --------------------------------------------------- cluster_staggered_rollout
@pytest.mark.parametrize("key", ["uneven", "holes"])
def test_cluster_rollout_with_uneven_years_and_holes_matches_did(key):
    """Observed years 2000, 2001, 2003, 2004, 2007, ...; one cohort starts in
    2005, which nobody is observed in. The base period is the last observed one
    before the start, in ``did`` as here. With missing cluster-periods ``did``
    runs with ``allow_unbalanced_panel=TRUE``."""
    ref = R["rollout"]
    d = rd(FIX / "cluster_staggered_data.csv")
    years = np.array(ref["cal"])
    order = np.sort(d["time"].unique())
    d["year"] = years[np.searchsorted(order, d["time"])]
    first = np.sort(d.loc[d["first_treat"] > 0, "first_treat"].unique())
    d["start"] = d["first_treat"].map({0: 0, first[0]: 2005, first[1]: 2008})
    if key == "holes":
        d = d[(d["cluster"] * 7 + (d["time"].rank(method="dense")) * 3) % 11 != 0]
    fit = sp.cluster_staggered_rollout(
        d, "y", "cluster", "year", "start", leads=4, lags=4
    )
    cells = pd.DataFrame(ref[key])
    start = np.searchsorted(years, cells["group"])
    cells["rel_time"] = np.searchsorted(years, cells["time"]) - start
    want = cells.groupby("rel_time")["att"].mean()
    es = fit.event_study.set_index("rel_time")["att"]
    close(es, want.loc[es.index])


# -------------------------------------------------------- cate_pretrend_test
def test_cate_pretrend_with_clusters_of_several_units():
    ref = R["cate_pretrend"]
    d = rd(FIX / "fe_forest_ops.csv")
    kw = dict(data=d, y="y", d="d", x=["x1", "x2"], id="unit", time="time")
    kw.update(fe="twoway", n_estimators=8, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forest = sp.causal_forest(clusters=(d["unit"] % 23).to_numpy(), **kw)
        # clusters that split a unit are refused when the forest is fitted
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="nest units"):
            sp.causal_forest(clusters=(d["time"] % 3).to_numpy(), **kw)
    out = sp.cate_pretrend_test(forest, groups=d["grp"].to_numpy(), leads=2)
    names = [("hi", -1), ("hi", -2), ("lo", -1), ("lo", -2)]
    coef = out["coefficients"].loc[names]
    close(coef["coef"], ref["coef"], 1e-8)
    close(coef["se"], ref["se"], 1e-8)
    close(
        [out["joint_zero"]["stat"], out["equal_across_groups"]["stat"]],
        [ref["joint"], ref["equal"]],
        1e-8,
    )
    assert out["n_clusters"] == ref["n_clusters"]


# -------------------------------------------------------------------- did_had
def _had_panel(varying):
    d = rd(HERE.parent / "stata_parity" / "option_parity" / "data_87_did_had.csv")
    if varying:
        d["d"] *= 1 + 0.2 * (d["g"] % 3) * (d["t"] - 4)
        extra = d[d["t"] == 1].copy()
        at5 = d[d["t"] == 5].set_index("g")["y"]
        extra["y"] += 0.3 * extra["g"].map(at5)
        extra["t"] = 0
        d = pd.concat([d, extra], ignore_index=True)
    return d


_HAD = ["estimate", "se", "ci_lower", "ci_upper", "n_groups", "bandwidth", "n_in_bw"]


@pytest.mark.parametrize(
    "key, kw",
    [
        ("tri", {"placebo": 2, "kernel": "triangular"}),
        ("uni", {"placebo": 2, "kernel": "uniform"}),
        ("gau", {"placebo": 2, "kernel": "gaussian"}),
        ("trends", {"placebo": 1, "trends_lin": True}),
        ("dynamic", {"placebo": 2, "dynamic": True}),
        ("long_trends", {"placebo": 2, "trends_lin": True}),
        ("long_dynamic", {"placebo": 2, "dynamic": True}),
        ("long_both", {"placebo": 2, "dynamic": True, "trends_lin": True}),
    ],
)
def test_did_had_kernels_trends_and_cumulative_dose_match_r(key, kw):
    ref = pd.DataFrame(R["did_had"][key]).set_index("ID").sort_index()
    d = _had_panel(key.startswith("long"))
    ours = sp.did_had(d, "y", "g", "t", "d", effects=3, **kw).detail
    ours = ours.set_index("relative_time")[_HAD]
    assert ours.index.tolist() == ref.index.tolist()
    close(ours, ref[["Estimate", "SE", "LB.CI", "UB.CI", "N", "BW", "N.BW"]])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("plain", {}),
        ("dynamic", {"dynamic": True}),
        ("trends", {"trends_lin": True}),
        ("both", {"dynamic": True, "trends_lin": True}),
    ],
)
def test_did_had_with_a_dose_that_changes_matches_stata(key, kw):
    d = _had_panel(True)
    out = sp.did_had(d, "y", "g", "t", "d", effects=3, placebo=2, **kw).detail
    for row in out.itertuples():
        ref = S[[f"had.{key}.{row.relative_time}.{j}" for j in range(1, 8)]]
        close([getattr(row, c) for c in _HAD], ref, 1e-8, 1e-9)


# -------------------------------------------------------------------- xtevent
@pytest.mark.parametrize("key, window", [("omitted", 3), ("w2", 2)])
def test_xtevent_reghdfe_with_clusters_matches_stata(key, window):
    """``xtevent ..., vce(cluster id) reghdfe``, with collinear endpoints
    (window 3) and without. Stata reports an omitted coefficient as 0."""
    d = rd(FIX / "xtevent_omitted.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.xtevent(
            d,
            y="y",
            policy="z",
            panel="id",
            time="t",
            window=window,
            engine="reghdfe",
            cluster="id",
        )
    assert fit.model_info["n_obs"] == S[f"xte.{key}.N"]
    es = fit.model_info["event_study"].set_index("relative_time")
    ks = [k for k in es.index if k != -1]
    tag = [f"_k_eq_{'m' if k < 0 else 'p'}{abs(k)}" for k in ks]
    close(es.loc[ks, "estimate"], S[[f"xte.{key}.b.{t}" for t in tag]])
    close(es.loc[ks, "se"], S[[f"xte.{key}.se.{t}" for t in tag]])


# --------------------------------------------------------- csdid, saverif()
def test_influence_functions_match_the_csdid_saverif_file():
    """The file holds ``ATT(g, t) + psi_i``; csdid lists every cell of the
    varying base period. Every tenth county. Observed 3e-9 absolute, the
    tolerance of csdid's propensity score."""
    d = rd(FIX / "cs_parity_mpdta.csv")
    kw = dict(y="lemp", g="first_treat", t="year", i="countyreal", x=["lpop"])
    rif = sp.influence_functions(sp.callaway_santanna(d, base_period="varying", **kw))
    table = rif.set_index(["group", "time", "unit"])
    ours = table["att"] + table["influence"]
    n = 0
    for key, value in S[S.index.str.startswith("rif.")].items():
        _, cell, unit = key.split(".")
        g, t0, t1 = (int(v) for v in cell.replace("_g", "").split("_"))
        close(ours[(g, max(t0, t1), int(unit))], value, 1e-7, 1e-8)
        n += 1
    assert n == 600
