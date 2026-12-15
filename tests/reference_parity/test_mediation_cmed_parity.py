"""Mediation estimators against Stata ``cmed`` and R ``cmedR``.

Same CSV bytes (``_fixtures/mediation_cmed.csv``, synthetic). Stata 18 with
cmed 0.5.1 wrote ``mediation_cmed_stata.csv``; R 4.5.2 with cmedR 0.1.1 wrote
``mediation_cmed_r.csv``; the generators are beside them. The authors'
do-file for table 6.3 supplied the multiply robust interventional means.
Only point estimates are compared: both packages bootstrap their errors.

Tolerance. Least-squares estimators agree to 1e-9. Estimators with a logit
agree to about 5e-8, the size of Stata's and R's own stopping rules, so the
bound is 2e-7.
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
C = ["x1", "x2"]
CENS = (0.01, 0.99)
TWO = ["m1", "m2"]
STATA = {
    "ATE": ("TE", "total", "OE"),
    "OE": ("OE",),
    "NDE": ("NDE",),
    "NIE": ("NIE",),
    "MNDE": ("NDE",),
    "MNIE": ("NIE",),
    "PSE_DY": ("direct",),
    "PSE_DM2Y": ("via_M2",),
    "PSE_DM1Y": ("via_M1",),
    "IDE": ("IDE",),
    "IIE": ("IIE",),
    "CDE": ("CDE",),
    "D->Y": ("direct",),
    "D->M2->Y": ("via_M2",),
    "D->M1~>Y": ("via_M1",),
}


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "mediation_cmed.csv")


def _ref(name):
    t = pd.read_csv(FIX / name, skipinitialspace=True)
    return {c: dict(zip(g["effect"], g["estimate"])) for c, g in t.groupby("case")}


REF = _ref("mediation_cmed_stata.csv")
REF_R = _ref("mediation_cmed_r.csv")

ALL = dict(treat_by_covariates=True, mediator_by_covariates=True)
# cmed centres the covariates, so effects are read at their means
LINEAR = {
    "lin_nat": ("m2", {}),
    "lin_joint": (TWO, {}),
    "lin_paths": (TWO, dict(effect="paths", interaction=False)),
    "lin_paths_x": (TWO, dict(effect="paths", at="means", **ALL)),
    "lin_nat_x": ("m2", dict(at="means", **ALL)),
    "lin_cde": ("m2", dict(effect="cde", m=1)),
    "rwr_nat": ("m2", dict(post_confounders=["lo"])),
    "rwr_x": (
        "m2",
        dict(
            post_confounders=["lo", "lb"],
            confounder_models={"lb": "logit"},
            mediator_by_confounders=True,
            at="means",
            **ALL,
        ),
    ),
    "rwr_cde": ("m2", dict(effect="cde", post_confounders=["lo"], m=1)),
}
IPW = {
    "ipw_nat": ("m1", {}),
    "ipw_joint": (TWO, {}),
    "ipw_paths": (TWO, dict(effect="paths")),
    "ipw_cdeb": ("m1", dict(effect="cde", m=1)),
    "ipw_cdec": (
        "m2",
        dict(
            effect="cde",
            m=0.5,
            post_confounders=["lb", "lo"],
            treat_by_confounders=True,
            treat_by_covariates=True,
        ),
    ),
    "ipw_int": ("m2", dict(post_confounders=["lb"])),
    "ipw_into": ("m1", dict(post_confounders=["lo"])),
}
MR = {
    "mr_nat": ("m2", {}),
    "mr_joint_x": (TWO, ALL),
    "mr_paths": (TWO, dict(effect="paths")),
    "mr_rmpw": ("m1", dict(density="mediator")),
}


def _close(result, ref, tol):
    got = result.model_info["effects"]
    for name, value in ref.items():
        key = next(k for k in STATA[name] if k in got)
        assert got[key] == pytest.approx(value, rel=tol), name


@pytest.mark.parametrize("case", LINEAR)
def test_linear_models_match_cmed(df, case):
    med, kw = LINEAR[case]
    r = sp.mediate_linear(df, "y", "d", med, C, **kw)
    # rwr_x residualizes lb by a logit: Stata's convergence rule shows at 1e-9
    _close(r, REF[case], 1e-8 if case == "rwr_x" else 1e-9)


@pytest.mark.parametrize("censor", [None, CENS], ids=["none", "cens"])
@pytest.mark.parametrize("case", IPW)
def test_weighting_matches_cmed(df, case, censor):
    med, kw = IPW[case]
    r = sp.mediate_ipw(df, "y", "d", med, C, censor=censor, n_boot=2, **kw)
    _close(r, REF[f"{case}_{'cens' if censor else 'none'}"], 2e-7)


@pytest.mark.parametrize("censor", [None, CENS], ids=["none", "cens"])
@pytest.mark.parametrize("case", MR)
def test_multiply_robust_matches_cmed(df, case, censor):
    med, kw = MR[case]
    r = sp.mediate_mr(df, "y", "d", med, C, censor=censor, **kw)
    _close(r, REF[f"{case}_{'cens' if censor else 'none'}"], 2e-7)


def test_interventional_score_matches_the_books_program(df):
    r = sp.mediate_mr(df, "y", "d", "m2", C, post_confounders=["lb"], censor=CENS)
    means = r.model_info["po_means"]
    ref = REF["mr_int"]
    assert means["y11"] == pytest.approx(ref["psi11"], rel=2e-7)
    assert means["y10"] == pytest.approx(ref["psi01"], rel=2e-7)
    assert means["y00"] == pytest.approx(ref["psi00"], rel=2e-7)


def test_r_package_with_its_default_censoring(df):
    """cmedR censors at 1/99 with R's type-7 quantiles."""
    k = dict(censor=CENS, censor_quantile="linear")

    ipw = sp.mediate_ipw(df, "y", "d", TWO, C, n_boot=2, **k)
    _close(ipw, REF_R["ipwmed"], 2e-7)
    ipw = sp.mediate_ipw(df, "y", "d", TWO, C, effect="paths", n_boot=2, **k)
    _close(ipw, REF_R["ipwpath"], 2e-7)
    mr = sp.mediate_mr(df, "y", "d", "m2", C, **k)
    _close(mr, REF_R["mrmed"], 2e-7)
    mr = sp.mediate_mr(df, "y", "d", TWO, C, effect="paths", **k)
    _close(mr, REF_R["mrpath"], 2e-7)


# --------------------------------------------------- covariate interactions


def test_four_way_components_with_covariate_interactions(df):
    """cmed's natural and controlled effects at the covariate means."""
    r = sp.four_way_decomposition(df, "y", "d", "m2", C, m0=1, **ALL)
    nat, cde = REF["lin_nat_x"], REF["lin_cde_x"]
    assert r.cde == pytest.approx(cde["CDE"], rel=1e-9)
    assert r.cde + r.int_ref == pytest.approx(nat["NDE"], rel=1e-9)
    assert r.pie + r.int_med == pytest.approx(nat["NIE"], rel=1e-9)
    assert r.total_effect == pytest.approx(nat["ATE"], rel=1e-9)


def test_mediate_paths_with_covariate_interactions(df):
    """``cmed impute, paths cxd cxm`` (linear and logit outcome)."""
    r = sp.mediate_paths(df, "y", "d", TWO, C, n_boot=0, **ALL)
    t = r.model_info["type1"]
    ref = REF["imp_paths_x"]
    for name, key in (
        ("PSE_DY", "direct"),
        ("PSE_DM2Y", "via_M2"),
        ("PSE_DM1Y", "via_M1"),
    ):
        assert t[key] == pytest.approx(ref[name], rel=1e-9)
    r = sp.mediate_paths(
        df, "yb", "d", TWO, C, n_boot=0, outcome_model="logistic", **ALL
    )
    for name, key in (
        ("PSE_DY", "direct"),
        ("PSE_DM2Y", "via_M2"),
        ("PSE_DM1Y", "via_M1"),
    ):
        assert r.model_info["type1"][key] == pytest.approx(
            REF["imp_paths_logit"][name], rel=2e-7
        )


def test_interventional_options(df):
    """``cmed linear y m2 lo d`` is the exact mean of the linear models;
    ``cmed simulate`` with a logit confounder approaches it."""
    r = sp.mediate_interventional(
        df, "y", "d", "m2", C, ["lo"], interaction=True, n_boot=2
    )
    ref = REF["rwr_nat"]
    assert r.model_info["iie"] == pytest.approx(ref["IIE"], rel=1e-9)
    assert r.model_info["ide"] == pytest.approx(ref["IDE"], rel=1e-9)
    r = sp.mediate_interventional(
        df,
        "y",
        "d",
        "m2",
        C,
        ["lb"],
        interaction=True,
        confounder_models={"lb": "logit"},
        n_boot=2,
    )
    sim = REF["sim_int"]
    # cmed simulate draws the mediator 3000 times per row for each mean: its
    # own Monte Carlo error is about 0.002
    assert r.model_info["iie"] == pytest.approx(sim["IIE"], abs=0.006)
    assert r.model_info["ide"] == pytest.approx(sim["IDE"], abs=0.006)
    assert r.model_info["total_effect"] == pytest.approx(sim["OE"], abs=0.006)
