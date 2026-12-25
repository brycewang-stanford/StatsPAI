"""Everyday options of the DiD / synthetic-control / RD-bandwidth / learner family.

Options of ``sp.drdid``, ``sp.ddd``, ``sp.did_2x2``, ``sp.stacked_did``,
``sp.lp_did``, ``sp.cic``, ``sp.bacon_decomposition``, ``sp.rdbwselect``,
``sp.gsynth``, ``sp.augsynth`` and ``sp.metalearner`` that no earlier fixture
ran, against R 4.5.2 (DRDID 1.3.0, triplediff 0.2.4, fixest 0.14.0,
bacondecomp 0.1.1, rdrobust 4.0.0, gsynth 1.4.0, augsynth 0.2.0, and lm / glm
/ sandwich for the learners) and Stata 18 (lpdid 1.0.2, cic, regress).

References: ``_fixtures/scope_did2_R.json`` and ``_fixtures/scope_did2_Stata.csv``
from ``_generate_scope_did2_R.R`` / ``_generate_scope_did2_Stata.do``.

Where the reference uses another convention the difference is asserted, not
tolerated: DRDID's 1.96,
and the n - 1 in ``triplediff``'s two-period SE.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(drdid=None)

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "scope_did2_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(
    FIX / "scope_did2_Stata.csv", na_values=".", skipinitialspace=True
).set_index(["block", "spec", "term"])
RTOL = 1e-6

pytestmark = pytest.mark.filterwarnings("ignore")


def close(value, rel=RTOL):
    return pytest.approx(value, rel=rel)


@pytest.fixture(scope="module")
def two_period():
    return pd.read_csv(FIX / "scope_did2_two_period.csv")


# --------------------------------------------------------------------------- #
#  sp.drdid: observation weights
# --------------------------------------------------------------------------- #

REFERENCE_VC = dict(variance_convention="reference")
DRDID = {
    "drdid_panel": dict(id="id", method="trad"),
    "drdid_imp_panel": dict(id="id"),
    "std_ipw_did_panel": dict(id="id", est_method="ipw"),
    "ipw_did_panel": dict(id="id", est_method="ipw", normalized=False),
    "reg_did_panel": dict(id="id", est_method="reg"),
    "twfe_did_panel": dict(id="id", est_method="twfe"),
    "drdid_rc": dict(method="trad", **REFERENCE_VC),
    "drdid_imp_rc": {},
    "drdid_rc1": dict(method="trad", locally_efficient=False, **REFERENCE_VC),
    "drdid_imp_rc1": dict(locally_efficient=False),
    "std_ipw_did_rc": dict(est_method="ipw"),
    "ipw_did_rc": dict(est_method="ipw", normalized=False),
    "reg_did_rc": dict(est_method="reg"),
    "twfe_did_rc": dict(est_method="twfe"),
}


@pytest.mark.parametrize("name", DRDID)
@pytest.mark.parametrize("weights", ["none", "w"])
@pytest.mark.parametrize("covariates", ["none", "x"])
def test_drdid_weights_and_no_covariates(two_period, covariates, weights, name):
    ref = R[f"drdid_{covariates}_{weights}"][name]
    kw = dict(DRDID[name])
    if name == "twfe_did_panel" and covariates == "none":
        # DRDID clusters by unit in this one case and uses the row-level
        # variance in every other twfe case.
        kw["cluster"] = "id"
    fit = sp.drdid(
        two_period,
        "y",
        "treat",
        "post",
        ["x1", "x2"] if covariates == "x" else None,
        weights="w" if weights == "w" else None,
        **kw,
    )
    assert fit.estimate == close(ref["att"])
    assert fit.se == close(ref["se"])
    # DRDID's limits are estimate -/+ 1.96 se; ours use the normal quantile.
    if "cluster" not in kw:
        assert fit.ci[0] == close(fit.estimate - stats.norm.ppf(0.975) * fit.se, 1e-10)
        assert ref["lci"] == close(ref["att"] - 1.96 * ref["se"], 1e-9)


@pytest.mark.parametrize("weights, ratio", [("none", 1.6745), ("w", 1.7191)])
def test_drdid_twfe_panel_without_covariates_uses_row_level_variance(
    two_period, weights, ratio
):
    """The convention difference behind ``cluster='id'`` above."""
    ref = R[f"drdid_none_{weights}"]["twfe_did_panel"]
    fit = sp.drdid(
        two_period,
        "y",
        "treat",
        "post",
        id="id",
        est_method="twfe",
        weights=None if weights == "none" else weights,
    )
    assert fit.estimate == close(ref["att"])
    assert fit.se / ref["se"] == pytest.approx(ratio, abs=1e-3)


def test_drdid_repeated_cross_section_drops_rows_without_a_treatment(two_period):
    """A missing treatment counted as a control through 1.61."""
    holed = two_period.astype({"treat": float})
    holed.loc[holed.id % 17 == 0, "treat"] = np.nan
    fit = sp.drdid(holed, "y", "treat", "post", ["x1", "x2"])
    clean = sp.drdid(holed.dropna(), "y", "treat", "post", ["x1", "x2"])
    assert (fit.estimate, fit.se) == (clean.estimate, clean.se)
    assert fit.n_obs == int(holed.treat.notna().sum())


@pytest.mark.parametrize("panel", [True, False])
def test_drdid_omits_a_redundant_covariate(two_period, panel):
    """x3 = 2 x1 raised a linear algebra error through 1.61."""
    frame = two_period.assign(x3=2 * two_period.x1)
    kw = dict(id="id") if panel else {}
    fit = sp.drdid(frame, "y", "treat", "post", ["x1", "x2", "x3"], **kw)
    plain = sp.drdid(frame, "y", "treat", "post", ["x1", "x2"], **kw)
    assert fit.estimate == close(plain.estimate, 1e-9)
    assert fit.se == close(plain.se, 1e-9)


# --------------------------------------------------------------------------- #
#  sp.ddd (and the sp.did_2x2 rows its cleaning step shares)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("key", R["ddd_reg"])
def test_ddd_weights_covariates_and_vce(two_period, key):
    covariates, weights, vce = key.split("_")
    ref = R["ddd_reg"][key]
    fit = sp.ddd(
        two_period,
        "y",
        "treat",
        "post",
        "sub",
        ["x1", "x2"] if covariates == "x" else None,
        weights="w" if weights == "w" else None,
        robust=vce == "hetero",
        cluster="cl" if vce == "cluster" else None,
    )
    assert fit.estimate == close(ref["b"])
    assert fit.se == close(ref["se"])
    # Under cluster= the limits were t(N - K) through 1.61.
    assert fit.pvalue == close(ref["p"])
    assert fit.ci[0] == close(ref["lo"])
    assert fit.ci[1] == close(ref["hi"])


def test_ddd_critical_value_rules(two_period):
    args = (two_period, "y", "treat", "post", "sub")
    fit = sp.ddd(*args, cluster="cl")
    old = sp.ddd(*args, cluster="cl", crit_dist="residual")
    assert (old.estimate, old.se) == (fit.estimate, fit.se)
    t = abs(fit.estimate / fit.se)
    for r, df in ((fit, two_period.cl.nunique() - 1), (old, len(two_period) - 8)):
        assert r.model_info["conventions"]["crit_df"] == df
        assert r.pvalue == close(2 * stats.t.sf(t, df), 1e-10)
        assert r.ci[1] == close(r.estimate + stats.t.ppf(0.975, df) * r.se, 1e-12)
        assert r.detail.pvalue.iloc[-1] == close(r.pvalue, 1e-10)
    by_did = sp.did(
        two_period,
        y="y",
        treat="treat",
        time="post",
        subgroup="sub",
        method="ddd",
        cluster="cl",
        crit_dist="legacy",
    )
    assert by_did.pvalue == old.pvalue
    with pytest.raises(sp.MethodIncompatibility, match="3wfe"):
        sp.ddd(*args, id="id", method="dr", crit_dist="t")
    with pytest.raises(sp.MethodIncompatibility, match="crit_dist"):
        sp.ddd(*args, crit_dist="normal")
    with pytest.raises(sp.MethodIncompatibility, match="single level"):
        sp.ddd(two_period.assign(one=1), *args[1:], cluster="one")


@pytest.mark.parametrize("method", ["dr", "ipw", "reg"])
def test_ddd_two_period_methods_vs_triplediff(two_period, method):
    args = (two_period, "y", "treat", "post", "sub")
    ref = R["triplediff"][f"x_{method}"]
    fit = sp.ddd(*args, ["x1", "x2"], id="id", method=method)
    assert fit.estimate == close(ref["att"])
    # With two periods triplediff divides the variance by n - 1, with more
    # periods by n, as here (test_ddd_triplediff_parity.py).
    n = two_period.id.nunique()
    assert fit.se == close(ref["se"] * math.sqrt((n - 1) / n))
    plain = sp.ddd(*args, id="id", method=method)
    assert plain.estimate == close(R["triplediff"][f"none_{method}"]["att"])
    assert plain.model_info["se_method"] == "bootstrap"  # not comparable


@pytest.mark.parametrize("covariates", ["x", "none"])
@pytest.mark.parametrize("method", ["dr", "ipw", "reg"])
def test_ddd_ssc_gives_triplediff_standard_error(two_period, method, covariates):
    args = (two_period, "y", "treat", "post", "sub")
    x = ["x1", "x2"] if covariates == "x" else None
    ref = R["triplediff"][f"{covariates}_{method}"]
    fit = sp.ddd(*args, x, id="id", method=method, ssc="n-1")
    assert fit.estimate == close(ref["att"])
    assert fit.se == close(ref["se"])
    assert fit.ci == close((ref["lci"], ref["uci"]))
    by_n = sp.ddd(*args, x, id="id", method=method, ssc="n")
    n = two_period.id.nunique()
    assert fit.se == close(by_n.se * math.sqrt(n / (n - 1)), 1e-12)


def test_ddd_ssc_belongs_to_the_influence_function_methods(two_period):
    args = (two_period, "y", "treat", "post", "sub")
    with pytest.raises(sp.MethodIncompatibility, match="ssc"):
        sp.ddd(*args, ssc="n-1")
    with pytest.raises(sp.MethodIncompatibility, match="ssc"):
        sp.ddd(*args, id="id", method="dr", ssc="stata")


def _holed(frame, column, by, out):
    values = frame[column].astype(float).mask(frame.id % by == 0)
    return frame.assign(**{out: values})


@pytest.mark.parametrize(
    "spec, kw",
    [
        ("cluster", dict(treat="treat", cluster="cl")),
        ("missing_treat", dict(treat="treatm")),
        ("missing_cluster", dict(treat="treat", cluster="clm")),
        ("collinear", dict(treat="treat", covariates=["x1", "x3"], weights="w")),
    ],
)
def test_ddd_missing_values_and_redundant_covariates_vs_stata(two_period, spec, kw):
    """Through 1.61 a missing treatment was a control, a row without a
    cluster stayed in the regression and a redundant covariate was charged a
    degree of freedom."""
    d = _holed(two_period, "treat", 17, "treatm")
    d = _holed(d, "cl", 13, "clm").assign(x3=2 * d.x1)
    ref = STATA.loc[("ddd", spec, "ddd")]
    fit = sp.ddd(d, "y", time="post", subgroup="sub", **kw)
    assert fit.estimate == close(ref.b)
    assert fit.se == close(ref.se)
    assert fit.pvalue == close(ref.p)
    assert (fit.ci[0], fit.ci[1]) == (close(ref.lo), close(ref.hi))
    assert fit.n_obs == ref.n


def test_did_2x2_missing_cluster_and_redundant_covariate(two_period):
    d = _holed(two_period, "cl", 13, "clm").assign(x3=2 * two_period.x1)
    ref = STATA.loc[("did2x2", "missing_cluster", "did")]
    fit = sp.did_2x2(d, "y", "treat", "post", cluster="clm")
    assert (fit.estimate, fit.se) == (close(ref.b), close(ref.se))
    assert (fit.pvalue, fit.ci[0]) == (close(ref.p), close(ref.lo))
    assert fit.n_obs == ref.n
    twice = sp.did_2x2(d, "y", "treat", "post", covariates=["x1", "x3"])
    once = sp.did_2x2(d, "y", "treat", "post", covariates=["x1"])
    assert twice.se == close(once.se, 1e-10)


def test_treatment_that_is_on_only_after_the_change_is_refused(two_period):
    """treat = treat x post left the group effect and the interaction the same
    column, and the pseudo-inverse gave each half of the effect."""
    d = two_period.assign(on=two_period.treat * two_period.post)
    with pytest.raises(sp.DataInsufficient, match="not identified"):
        sp.did_2x2(d, "y", "on", "post")


# --------------------------------------------------------------------------- #
#  sp.stacked_did
# --------------------------------------------------------------------------- #

CONTROL = dict(never="nevertreated", units="notyettreated", rows="notyettreated_rows")


@pytest.mark.parametrize("key", R["stacked"])
def test_stacked_did_controls_weights_cluster_vs_fixest(key):
    rule, weights, covariate, cluster = key.split("_")
    ref = R["stacked"][key]
    s = pd.read_csv(FIX / "stacked_did_panel.csv")
    s = s.assign(
        pop=1 + s.id % 7, x=((s.id * 13 + s.year * 7) % 29) / 10, region=s.id % 12
    )
    kw = dict(
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
        window=(-3, 3),
        control_group=CONTROL[rule],
        weights="pop" if weights == "w" else None,
        controls=["x"] if covariate == "x" else None,
        cluster=None if cluster == "id" else cluster,
    )
    event, pooled = sp.stacked_did(s, **kw), sp.stacked_did(s, spec="pooled", **kw)
    assert event.n_obs == ref["n"]
    for fit, want in ((event, ref["att"]), (pooled, ref["pooled"])):
        assert fit.estimate == close(want["b"])
        assert fit.se == close(want["se"])
        assert fit.pvalue == close(want["p"])
        assert fit.ci[0] == close(want["lo"])
    table = event.model_info["event_study"].set_index("relative_time")
    for h, want in zip([-3, -2, 0, 1, 2, 3], ref["event"]):
        assert table.loc[h, "att"] == close(want["b"])
        assert table.loc[h, "se"] == close(want["se"])


# --------------------------------------------------------------------------- #
#  sp.lp_did
# --------------------------------------------------------------------------- #

LPDID = {
    "absorbing": dict(treatment="entered"),
    "never": dict(treatment="entered", clean_controls="never_treated"),
    "weights": dict(treatment="entered", weights="w"),
    "cluster": dict(treatment="entered", cluster="st"),
    "stab4_x_cluster": dict(
        treatment="d", nonabsorbing=4, controls=["x"], cluster="st"
    ),
    "first": dict(treatment="d", first_treatment=True),
    "rw": dict(treatment="entered", reweight=True),
    "rw_x": dict(treatment="entered", reweight=True, controls=["x"]),
    "rw_x_cluster": dict(
        treatment="entered", reweight=True, controls=["x"], cluster="st"
    ),
}


def _lpdid_panel():
    p = pd.read_csv(FIX / "lp_did_nonabsorbing_panel.csv")
    p = p.sort_values(["unit", "time"])
    p["entered"] = p.groupby("unit").d.cummax()
    p["w"] = 1 + (p.unit * 5 + p.time * 3) % 7 / 2
    p["x"] = ((p.unit * 7) % 11) / 11 + p.time * (p.unit % 3) / 30
    return p


@pytest.mark.parametrize("spec", LPDID)
def test_lp_did_controls_weights_cluster_vs_lpdid(spec):
    fit = sp.lp_did(
        _lpdid_panel(), "y", "unit", "time", horizons=(-4, 6), **LPDID[spec]
    )
    table = fit.model_info["event_study"].set_index("relative_time")
    refs = STATA.loc[("lpdid", spec)]
    assert len(refs) == 12
    for term, ref in refs.iterrows():
        if term.startswith("pooled_"):
            row = fit.model_info["pooled"][term[len("pooled_") :]]
            estimate = row["estimate"]
        else:
            row = table.loc[int(term.replace("pre", "-").replace("tau", ""))]
            estimate = row["att"]
        # lpdid rounds its rw period weights, which shows in a lead near zero
        # (test_lp_did_reweight_stata.py::test_lpdid_without_its_weights_gives_
        # our_number), so there the unit is the standard error.
        tol = 1e-6 * ref.se if spec == "rw" else 0.0
        assert estimate == pytest.approx(ref.b, rel=RTOL, abs=tol)
        assert row["se"] == close(ref.se)
        assert row["n_obs"] == ref.n
        # t(G - 1) with the clusters of that horizon's sample, and normal
        # after regression adjustment (rw with covariates), as lpdid.
        # lpdid stores its p-values rounded to four decimals.
        assert row["pvalue"] == pytest.approx(ref.p, abs=5.1e-5)
        assert row["ci_lower"] == pytest.approx(ref.lo, rel=RTOL, abs=tol)
        assert row["ci_upper"] == pytest.approx(ref.hi, rel=RTOL, abs=tol)
    crit = fit.model_info["conventions"]["crit_dist"]
    assert crit == ("normal" if spec.startswith("rw_x") else "t")


def test_lp_did_critical_value_rules():
    p = _lpdid_panel()
    args = dict(y="y", unit="unit", time="time", treatment="entered", cluster="st")
    fit = sp.lp_did(p, **args)
    old = sp.lp_did(p, **args, crit_dist="normal")
    assert (old.estimate, old.se) == (fit.estimate, fit.se)
    assert fit.model_info["conventions"]["crit_df"] == p.st.nunique() - 1
    assert old.pvalue == close(2 * stats.norm.sf(abs(fit.estimate / fit.se)), 1e-10)
    post = old.model_info["pooled"]["post"]
    half = stats.norm.ppf(0.975) * post["se"]
    assert post["ci_upper"] == close(post["estimate"] + half, 1e-12)
    adjusted = dict(args, controls=["x"], reweight=True)
    asked = sp.lp_did(p, **adjusted, crit_dist="t")
    assert asked.ci[1] == close(asked.estimate + stats.t.ppf(0.975, 39) * asked.se)
    with pytest.raises(sp.MethodIncompatibility, match="n_boot"):
        sp.lp_did(p, **args, crit_dist="t", n_boot=99)
    with pytest.raises(sp.MethodIncompatibility, match="crit_dist"):
        sp.lp_did(p, **args, crit_dist="residual")


# --------------------------------------------------------------------------- #
#  sp.cic
# --------------------------------------------------------------------------- #

CIC = dict(none=None, linear=["x1", "x2"], factor=["x1", "C(cl)"])
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


@pytest.mark.parametrize("spec", CIC)
def test_cic_covariates_vs_stata(two_period, spec):
    """Factor covariates left the cell means of their effects in the adjusted
    outcome through 1.61: the 10% QTE was 0.4330, Stata 0.4484."""
    ref = STATA.loc[("cic", spec)].b
    ref = ref[ref.index.str.startswith("discrete_ci")].to_numpy()
    fit = sp.cic(
        two_period,
        "y",
        "treat",
        "post",
        quantiles=QUANTILES,
        covariates=CIC[spec],
        n_boot=2,
    )
    assert fit.estimate == close(ref[0])
    np.testing.assert_allclose(fit.model_info["qte"].qte, ref[1:], rtol=RTOL)


@pytest.mark.parametrize("spec", ["none", "linear"])
def test_cic_bootstrap_se_screen_vs_stata(two_period, spec):
    """Screen, not a parity row: the seed means of the bootstrap SE (eight
    seeds of 1,000 draws a side, seed SD 1.3% to 3.3%) differ by up to 3.3%."""
    terms = STATA.loc["cicboot"].reset_index()
    terms = terms[terms.term.str.startswith("discrete_ci")]
    ref = np.mean(
        [terms[terms.spec == f"{spec}_{q}"].se.to_numpy() for q in range(8)], axis=0
    )
    ours = []
    for q in range(8):
        fit = sp.cic(
            two_period,
            "y",
            "treat",
            "post",
            quantiles=QUANTILES,
            covariates=CIC[spec],
            n_boot=1000,
            seed=1000 + 100000 * q,
        )
        ours.append([fit.se, *fit.model_info["qte"].se])
    np.testing.assert_allclose(np.mean(ours, axis=0) / ref, 1.0, atol=0.05)


# --------------------------------------------------------------------------- #
#  sp.bacon_decomposition
# --------------------------------------------------------------------------- #


def test_bacon_drop_units_with_always_treated_vs_bacondecomp():
    b = pd.read_csv(FIX / "scope_did2_bacon.csv")
    fit = sp.bacon_decomposition(b, "y", "d", "t", "id", balance="drop_units")
    assert sorted(fit["dropped_units"]) == [7, 11]
    assert fit["beta_twfe"] == close(R["bacon"]["twfe"])
    ref = pd.DataFrame(R["bacon"]["rows"])
    ours = fit["decomposition"].copy()
    ours["untreated"] = [99999.0 if v == "Never" else float(v) for v in ours.control]
    both = ref.merge(ours, on=["treated", "untreated"], suffixes=("_r", "_p"))
    assert len(both) == len(ref) == len(ours) == 12
    assert (both.type_r == both.type_p).all()
    np.testing.assert_allclose(both.estimate_p, both.estimate_r, rtol=RTOL)
    np.testing.assert_allclose(both.weight_p, both.weight_r, rtol=RTOL)


# --------------------------------------------------------------------------- #
#  sp.rdbwselect
# --------------------------------------------------------------------------- #

RDBW = {
    f"{name}_{kernel}": dict(kernel=kernel, **kw)
    for kernel in ("triangular", "epanechnikov", "uniform")
    for name, kw in {
        "covs_cluster": dict(covs=["z"], cluster="g"),
        "p2_covs": dict(covs=["z"], p=2),
        "p0fuzzy": dict(fuzzy="d"),
    }.items()
}
RDBW.update({f"vce_{v}": dict(vce=v) for v in ("hc0", "hc1", "hc2", "hc3")})
RDBW.update({f"cl_{v}": dict(vce=v, cluster="g") for v in ("cr1", "cr2", "cr3")})
RDBW.update(
    fuzzy_covs_cluster=dict(fuzzy="d", covs=["z"], cluster="g"),
    deriv1=dict(deriv=1, p=2),
    deriv1_fuzzy=dict(deriv=1, p=2, fuzzy="d"),
    cluster_missing=dict(cluster="gmiss"),
    mass_adjust_covs=dict(x="xm", covs=["z"]),
    mass_off_cluster=dict(x="xm", cluster="g", masspoints="off"),
    regul0=dict(scaleregul=0),
    nnmatch5=dict(nnmatch=5),
    q3=dict(q=3),
)
SIDES = ["h_left", "h_right", "b_left", "b_right"]


def test_rdbwselect_cases_match_the_fixture():
    assert set(RDBW) == set(R["rdbw"])


@pytest.mark.parametrize("case", RDBW)
def test_rdbwselect_all_ten_selectors_vs_rdrobust(case):
    """``cluster_missing``: rows without a cluster formed a cluster of their
    own through 1.61 (h 0.187205, R 0.182985)."""
    rd = pd.read_csv(FIX / "scope_did2_rd.csv")
    ref = pd.DataFrame(R["rdbw"][case]["bws"], index=R["rdbw"][case]["sel"])
    assert len(ref) == 10
    out = sp.rdbwselect(rd, "y", all=True, **{"x": "x", **RDBW[case]})
    ours = out.set_index("method").loc[ref.index, SIDES]
    np.testing.assert_allclose(ours, ref, rtol=RTOL)


def test_rdbwselect_missing_string_cluster():
    """None in a text cluster column raised a TypeError through 1.61."""
    rd = pd.read_csv(FIX / "scope_did2_rd.csv")
    rd["name"] = [None if np.isnan(v) else f"c{int(v)}" for v in rd.gmiss]
    a = sp.rdbwselect(rd, "y", "x", cluster="name")
    b = sp.rdbwselect(rd, "y", "x", cluster="gmiss")
    np.testing.assert_allclose(a[SIDES], b[SIDES], rtol=1e-10)


# --------------------------------------------------------------------------- #
#  sp.gsynth, sp.augsynth (point estimates: the packages' SEs are random)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("r", range(4))
def test_gsynth_fixed_factor_number_without_covariates(r):
    g = pd.read_csv(FIX / "yuksel_aydede_gsynth.csv")
    ids = g.loc[g.D == 1, "id"].unique()
    many = sp.gsynth(
        g, "Y", "id", "time", treat="D_stag", n_factors=r, inference="none"
    )
    assert many.estimate == close(R["gsynth"]["stag_nocov"][r]["att_avg"])
    one = sp.gsynth(
        g[~g.id.isin(ids[1:])],
        "Y",
        "id",
        "time",
        ids[0],
        21,
        n_factors=r,
        placebo=False,
    )
    assert one.estimate == close(R["gsynth"]["one_nocov"][r]["att_avg"])
    for fit in (many, one):
        assert fit.model_info["n_factors_source"] == "user"


AUG = {
    "one_ridge": {},
    "one_ridge_fixed": dict(ridge_lambda=0.5),
    "one_none": dict(progfunc="none"),
    "one_none_fe": dict(progfunc="none", fixedeff=True),
    "two_ridge_fe": dict(fixedeff=True),
    "one_cov_fe": dict(fixedeff=True, covariates=["x1", "x2"]),
    "one_cov": dict(covariates=["x1", "x2"]),
}


@pytest.mark.parametrize("case", AUG)
def test_augsynth_fixed_effects_covariates_and_ridge(case):
    a = pd.read_csv(FIX / "synth_family_asc.csv")
    two = case.startswith("two")
    fit = sp.augsynth(
        a if two else a[a.unit != 2],
        "y",
        "unit",
        "time",
        [1, 2] if two else 1,
        14,
        placebo=False,
        **AUG[case],
    )
    assert fit.estimate == close(R["augsynth"][case]["att"])


# --------------------------------------------------------------------------- #
#  sp.metalearner: linear nuisances, given and default folds
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def learner_data():
    return pd.read_csv(FIX / "scope_did2_learner.csv")


def _models(binary):
    from sklearn.linear_model import LinearRegression

    from statspai.core._sklearn_compat import logistic_regression

    return dict(
        covariates=["x1", "x2", "x3"],
        outcome_model=LinearRegression(),
        cate_model=LinearRegression(),
        propensity_model=(
            logistic_regression(C=np.inf, tol=1e-12, max_iter=5000)
            if binary
            else LinearRegression()
        ),
    )


@pytest.mark.parametrize("folds", ["given", "default"])
@pytest.mark.parametrize("cluster", [None, "g"])
@pytest.mark.parametrize("weights", [None, "w"])
@pytest.mark.parametrize("learner", ["s", "t", "x", "r", "dr", "r_continuous"])
def test_metalearner_linear_nuisances_vs_composed_r(
    learner_data, learner, weights, cluster, folds
):
    """The default partition is over whole clusters with ``cluster=`` (R block
    on ``fold``) and over rows without (``fold_row``)."""
    m, ref = learner_data, R["meta_learner"]
    binary = learner != "r_continuous"
    by_row = folds == "default" and cluster is None
    want = ref[
        ("ate" if binary else "plr")
        + ("_w" if weights else "")
        + ("_row" if by_row else "")
    ]
    fit = sp.metalearner(
        m,
        "y" if binary else "yc",
        "d" if binary else "a",
        learner=learner[:1] if learner != "dr" else "dr",
        weights=weights,
        cluster=cluster,
        fold_indices=m.fold.to_numpy() if folds == "given" else None,
        **_models(binary),
    )
    assert fit.estimate == close(want["b"])
    assert fit.se == close(want["se_cl" if cluster else "se"])
    if not by_row:
        # the effect function: on the folds of the R block, unweighted
        np.testing.assert_allclose(
            fit.model_info["cate"], ref["cate"][learner], atol=1e-7
        )


def test_xlearner_vs_composed_r(learner_data):
    """``sp.xlearner`` is the X-learner of ``sp.metalearner``."""
    ref = R["meta_learner"]
    models = _models(True)
    fit = sp.xlearner(
        learner_data,
        "y",
        "d",
        models.pop("covariates"),
        fold_indices=learner_data.fold.to_numpy(),
        **models,
    )
    assert fit.estimate == close(ref["ate"]["b"])
    assert fit.se == close(ref["ate"]["se"])
    np.testing.assert_allclose(fit.model_info["cate"], ref["cate"]["x"], atol=1e-7)


def test_metalearner_records_its_nuisance_learners(learner_data):
    from sklearn.linear_model import LogisticRegression

    models = _models(True)
    fit = sp.metalearner(learner_data, "y", "d", learner="t", **models)
    used = fit.model_info["nuisance_learners"]
    assert used == dict(outcome="linear", propensity="logit", cate="linear")
    # scikit-learn's own default is penalized: not the logit fit compared
    models["propensity_model"] = LogisticRegression()
    fit = sp.metalearner(learner_data, "y", "d", learner="t", **models)
    assert fit.model_info["nuisance_learners"]["propensity"] == "LogisticRegression"
