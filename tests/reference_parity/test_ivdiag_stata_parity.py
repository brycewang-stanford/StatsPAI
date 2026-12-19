"""sp.c_statistic / sp.iv_redundancy / sp.pagan_hall / sp.cumby_huizinga
against the ivreg2 family in Stata, on frozen fixtures.

Reference. Stata 18 MP with ``ivreg2`` (``orthog()``, ``redundant()``),
``ivhettest``, ``actest`` and ``ivactest`` of Baum, Schaffer and Stillman.
``_fixtures/_generate_ivdiag_Stata.do`` wrote ``_fixtures/ivdiag_Stata.csv``
(one number per row at ``%24.17g``; the ``version_*`` rows carry the first
line of each ado-file). No Stata runs at test time.

Data. ``_fixtures/ivdiag_syn.csv`` (200 time-ordered rows, AR(1) and
heteroskedastic errors, one invalid instrument, 40 clusters) and
``_fixtures/ivdiag_lutkepohl.csv`` (West German income and investment),
both written by ``_fixtures/_generate_ivdiag_data.py`` and read by the two
sides as the same bytes.

Tolerance. Every statistic and p-value is a closed-form function of the
same residuals and projections on both sides, so the budget is the strict
one: 1e-9 relative (observed at most 2e-12 on the statistics). The
exceptions are stated at the case.

Conventions the numbers depend on.

* ``sp.iv(..., small=False)`` is ivreg2's default (no small-sample factor);
  the C statistic, the redundancy LM and the residual tests do not depend
  on it after 2SLS, the GMM weight matrix does.
* ``actest`` builds the Cumby-Huizinga statistic from the efficient-GMM
  influence function: ``d_weight='efficient'``. ``ivactest`` uses the 2SLS
  one, which is this function's default. The two coincide under i.i.d.
  errors with ``q = 0``.
* ``actest, lags(a b)`` tests lags ``a..b`` under an MA(``a - 1``) null:
  ``q = a - 1``, ``s = b - a + 1``.
* ``ivreg2 ..., robust bw(L + 1)`` is ``robust='hac', hac_lags=L``.
* ``actest 2.0.16`` aborts with r(3301) when the largest lag is 1 and
  ``robust`` is on; that statistic is the first row of ``r(results)`` of
  the ``lags(2) robust`` call (see the generator).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
TOL = 1e-9  # closed forms of the same projections; observed <= 2e-12

F1 = "y ~ x1 + x2 + (d1 ~ z1 + z2 + z3 + z4)"
F2 = "y ~ x1 + x2 + (d1 + d2 ~ z1 + z2 + z3 + z4)"
FL = "investment ~ (income ~ L1_income + L2_income)"
EFF = {"d_weight": "efficient"}


@pytest.fixture(scope="module")
def ref():
    tab = pd.read_csv(FIX / "ivdiag_Stata.csv", float_precision="round_trip")
    num = tab[~tab["key"].str.startswith("version_")]
    return dict(zip(num["key"], num["value"].astype(float)))


@pytest.fixture(scope="module")
def syn():
    return pd.read_csv(FIX / "ivdiag_syn.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def lut():
    d = pd.read_csv(FIX / "ivdiag_lutkepohl.csv", float_precision="round_trip")
    d["L1_income"] = d["income"].shift(1)
    d["L2_income"] = d["income"].shift(2)
    return d.dropna().reset_index(drop=True)


def _iv(formula, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.iv(formula, data=data, **kw)


def _close(got, want, tol=TOL):
    assert got == pytest.approx(want, rel=tol, abs=0)


def test_fixture_records_the_reference_versions():
    tab = pd.read_csv(FIX / "ivdiag_Stata.csv")
    ver = tab[tab["key"].str.startswith("version_")].set_index("key")["text"]
    assert ver["version_ivreg2"].startswith("*! ivreg2 4.1.12")
    assert ver["version_ivhettest"].startswith("*! ivhettest 1.2.1")
    assert ver["version_actest"].startswith("*! actest 2.0.16")
    assert ver["version_ivactest"].startswith("*! ivactest 1.0.6")


# ----------------------------------------------------------------------
#  C statistic: ivreg2, orthog()
# ----------------------------------------------------------------------

C_CASES = [
    # key stub, formula, fit options, orthog
    ("c_f1_iid_z4", F1, {}, "z4"),
    ("c_f1_rob_z4", F1, {"robust": "hc1"}, "z4"),
    ("c_f1_cl_z4z3", F1, {"cluster": "g"}, ["z4", "z3"]),
    # an included exogenous regressor, treated as endogenous in the
    # restricted equation
    ("c_f1_iid_x1", F1, {}, "x1"),
    # the restricted equation is exactly identified: C = J of the full one
    ("c_f2_iid_z4x1", F2, {}, ["z4", "x1"]),
    ("c_f2_rob_z4x1", F2, {"robust": "hc1"}, ["z4", "x1"]),
    # two-step GMM, robust weight matrix
    ("c_gmm_rob_z4", F1, {"method": "gmm", "robust": "hc1", "small": False}, "z4"),
    (
        "c_gmm_rob_z3z4",
        F1,
        {"method": "gmm", "robust": "hc1", "small": False},
        ["z3", "z4"],
    ),
]


@pytest.mark.parametrize("stub, formula, kw, orthog", C_CASES)
def test_c_statistic_matches_ivreg2_orthog(ref, syn, stub, formula, kw, orthog):
    out = sp.c_statistic(_iv(formula, syn, **kw), orthog, data=syn)
    _close(out["statistic"], ref[f"{stub}_stat"])
    _close(out["pvalue"], ref[f"{stub}_p"])
    if f"{stub}_jfull" in ref:
        _close(out["j_full"], ref[f"{stub}_jfull"])
    if f"{stub}_df" in ref:
        assert out["df"] == ref[f"{stub}_df"]


def test_c_statistic_absorbed_and_homoskedastic_gmm(ref, syn):
    # ivreg2 y x1 i.g (d1 = z1 z2 z3 z4), orthog(z4) robust
    fe = _iv("y ~ x1 + (d1 ~ z1 + z2 + z3 + z4)", syn, absorb="g", robust="hc1")
    out = sp.c_statistic(fe, "z4")
    _close(out["statistic"], ref["c_fe_rob_z4_stat"])
    _close(out["pvalue"], ref["c_fe_rob_z4_p"])
    # ivreg2 ..., gmm2s orthog(z4): homoskedastic weight matrix, Sargan C.
    # With that weight matrix two-step GMM is 2SLS, so Stata's own two
    # numbers (c_f1_iid_z4, c_gmm_iid_z4) differ by 2e-14.
    gu = _iv(F1, syn, method="gmm", wmatrix="unadjusted", small=False)
    _close(sp.c_statistic(gu, "z4")["statistic"], ref["c_gmm_iid_z4_stat"])


# ----------------------------------------------------------------------
#  Redundancy: ivreg2, redundant()
# ----------------------------------------------------------------------

RED_CASES = [
    ("red_f1_iid_z3", F1, {}, "z3"),
    ("red_f1_rob_z3", F1, {"robust": "hc1"}, "z3"),
    ("red_f1_cl_z3", F1, {"cluster": "g"}, "z3"),
    ("red_f2_iid_z2z3", F2, {}, ["z2", "z3"]),
    ("red_f2_rob_z2z3", F2, {"robust": "hc1"}, ["z2", "z3"]),
    ("red_f2_cl_z2z3", F2, {"cluster": "g"}, ["z2", "z3"]),
    ("red_gmm_rob_z4", F1, {"method": "gmm", "robust": "hc1", "small": False}, "z4"),
]


@pytest.mark.parametrize("stub, formula, kw, tested", RED_CASES)
def test_iv_redundancy_matches_ivreg2_redundant(ref, syn, stub, formula, kw, tested):
    out = sp.iv_redundancy(_iv(formula, syn, **kw), tested, data=syn)
    _close(out["statistic"], ref[f"{stub}_stat"])
    _close(out["pvalue"], ref[f"{stub}_p"])
    if f"{stub}_df" in ref:
        assert out["df"] == ref[f"{stub}_df"]


# ----------------------------------------------------------------------
#  Pagan-Hall: ivhettest, all
# ----------------------------------------------------------------------

GMM_ROB = {"method": "gmm", "robust": "hc1", "small": False}
PH_CASES = [
    ("ph_f1_iid_ivlev", F1, {}, "ivlev"),
    ("ph_f1_iid_ivsq", F1, {}, "ivsq"),
    ("ph_f1_iid_ivcp", F1, {}, "ivcp"),
    ("ph_f1_iid_fitlev", F1, {}, "fitlev"),
    ("ph_f1_iid_fitsq", F1, {}, "fitsq"),
    # user-chosen indicator variables after a robust fit
    ("ph_f2_rob_z1z2", F2, {"robust": "hc1"}, ["z1", "z2"]),
    # after two-step GMM the test uses the GMM residuals
    ("ph_gmm_f1_rob_ivlev", F1, GMM_ROB, "ivlev"),
    ("ph_gmm_f1_rob_fitsq", F1, GMM_ROB, "fitsq"),
    (
        "ph_gmm_f2_cl_ivsq",
        F2,
        {"method": "gmm", "cluster": "g", "small": False},
        "ivsq",
    ),
    (
        "ph_gmm_f1_hac3_fitlev",
        F1,
        {"method": "gmm", "wmatrix": "hac", "hac_lags": 2, "small": False},
        "fitlev",
    ),
]


@pytest.mark.parametrize("stub, formula, kw, indicators", PH_CASES)
def test_pagan_hall_matches_ivhettest(ref, syn, stub, formula, kw, indicators):
    out = sp.pagan_hall(_iv(formula, syn, **kw), indicators, data=syn)
    assert out["df"] == ref[f"{stub}_df"]
    for ours, theirs in (
        ("statistic", "ph"),
        ("pvalue", "php"),
        ("ph_normal", "phnorm"),
        ("ph_normal_pvalue", "phnormp"),
        ("white_koenker", "wk"),
        ("white_koenker_pvalue", "wkp"),
        ("breusch_pagan", "bp"),
        ("breusch_pagan_pvalue", "bpp"),
    ):
        _close(out[ours], ref[f"{stub}_{theirs}"])


def test_gmm_coefficient_behind_the_residual_tests(ref, syn):
    # The residual tests after GMM are only as good as the GMM fit they
    # read: ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), gmm2s robust -> _b[d1].
    _close(_iv(F1, syn, **GMM_ROB).params["d1"], ref["gmm_f1_rob_b_d1"])


# ----------------------------------------------------------------------
#  Cumby-Huizinga: ivactest and actest
# ----------------------------------------------------------------------


def test_cumby_huizinga_matches_ivactest(ref, syn):
    fit = _iv(F1, syn)
    out = sp.cumby_huizinga(fit, time="t", data=syn)  # ivactest
    _close(out["statistic"], ref["ch_f1_ivactest_s1_chi2"])
    _close(out["pvalue"], ref["ch_f1_ivactest_s1_p"])
    assert out["df"] == ref["ch_f1_ivactest_s1_df"]
    out = sp.cumby_huizinga(fit, s=3)  # ivactest, s(3)
    _close(out["statistic"], ref["ch_f1_ivactest_s3_chi2"])
    _close(out["pvalue"], ref["ch_f1_ivactest_s3_p"])
    assert out["df"] == ref["ch_f1_ivactest_s3_df"]


SYN_2SLS = {}
SYN_HAC = {"robust": "hac", "hac_lags": 3, "small": False}
AC_SYN_CASES = [
    # key stub, formula, fit options, q, s, test options
    ("ch_f1_actest_q1s2_iid", F1, SYN_2SLS, 1, 2, {}),
    ("ch_f1_actest_q0s1_rob", F1, SYN_2SLS, 0, 1, {"vce": "robust"}),
    ("ch_f1_actest_q0s2_rob", F1, SYN_2SLS, 0, 2, {"vce": "robust"}),
    ("ch_f1_actest_q0s3_rob", F1, SYN_2SLS, 0, 3, {"vce": "robust"}),
    ("ch_f1_actest_q1s2_rob", F1, SYN_2SLS, 1, 2, {"vce": "robust"}),
    ("ch_f1_actest_q2s2_rob", F1, SYN_2SLS, 2, 2, {"vce": "robust"}),
    # after a robust fit the test is robust by default
    ("ch_f2rob_actest_q1s3_rob", F2, {"robust": "hc1"}, 1, 3, {}),
    (
        "ch_f1hac_actest_q0s4_rob_parzen5",
        F1,
        SYN_HAC,
        0,
        4,
        {"vce": "robust", "kernel": "parzen", "bw": 5},
    ),
    (
        "ch_f1hac_actest_q0s3_iid_thann2",
        F1,
        SYN_HAC,
        0,
        3,
        {"vce": "iid", "kernel": "tukey-hanning", "bw": 2},
    ),
    ("ch_gmm_f1_q0s3_rob", F1, GMM_ROB, 0, 3, {"vce": "robust"}),
    (
        "ch_gmm_f1_q1s3_rob_bartlett3",
        F1,
        GMM_ROB,
        1,
        3,
        {"vce": "robust", "kernel": "bartlett", "bw": 3},
    ),
]


@pytest.mark.parametrize("stub, formula, fit_kw, q, s, kw", AC_SYN_CASES)
def test_cumby_huizinga_matches_actest_synthetic(
    ref, syn, stub, formula, fit_kw, q, s, kw
):
    out = sp.cumby_huizinga(_iv(formula, syn, **fit_kw), q, s, **EFF, **kw)
    _close(out["statistic"], ref[f"{stub}_chi2"])
    _close(out["pvalue"], ref[f"{stub}_p"])
    assert out["lags"] == list(range(q + 1, q + s + 1))


LUT_HAC = {"vce": "hac", "hac_lags": 4, "small": False}  # ivreg2, robust bw(5)
LUT_GMM = {"method": "gmm", "robust": "hac", "hac_lags": 2, "small": False}
AC_LUT_CASES = [
    ("ch_lut_q0s8_iid", LUT_HAC, 0, 8, {"vce": "iid"}),
    (
        "ch_lut_q0s8_rob_bartlett4",
        LUT_HAC,
        0,
        8,
        {"vce": "robust", "kernel": "bartlett", "bw": 4},
    ),
    (
        "ch_lut_q0s8_iid_bartlett4",
        LUT_HAC,
        0,
        8,
        {"vce": "iid", "kernel": "bartlett", "bw": 4},
    ),
    (
        "ch_lut_q2s4_rob_parzen3",
        LUT_HAC,
        2,
        4,
        {"vce": "robust", "kernel": "parzen", "bw": 3},
    ),
    (
        "ch_lut_q0s4_rob_qs25",
        LUT_HAC,
        0,
        4,
        {"vce": "robust", "kernel": "qs", "bw": 2.5},
    ),
    (
        "ch_lut_q0s4_rob_thann3",
        LUT_HAC,
        0,
        4,
        {"vce": "robust", "kernel": "thann", "bw": 3},
    ),
    (
        "ch_lut_q0s4_rob_bartlett25",
        LUT_HAC,
        0,
        4,
        {"vce": "robust", "kernel": "bartlett", "bw": 2.5},
    ),
    ("ch_lutgmm_q0s4_rob", LUT_GMM, 0, 4, {"vce": "robust"}),
    (
        "ch_lutgmm_q0s4_rob_bartlett3",
        LUT_GMM,
        0,
        4,
        {"vce": "robust", "kernel": "bartlett", "bw": 3},
    ),
    ("ch_lutgmm_q1s3_iid", LUT_GMM, 1, 3, {"vce": "iid"}),
]


@pytest.mark.parametrize("stub, fit_kw, q, s, kw", AC_LUT_CASES)
def test_cumby_huizinga_matches_actest_lutkepohl(ref, lut, stub, fit_kw, q, s, kw):
    out = sp.cumby_huizinga(_iv(FL, lut, **fit_kw), q, s, **EFF, **kw)
    _close(out["statistic"], ref[f"{stub}_chi2"])
    _close(out["pvalue"], ref[f"{stub}_p"])
    assert out["df"] == ref[f"{stub}_df"] == s


def test_cumby_huizinga_indefinite_psi_matches_actest(ref, lut):
    # actest, lags(2 5) bw(2) kernel(truncated): Psi has a negative
    # eigenvalue, which actest replaces by its absolute value.
    out = sp.cumby_huizinga(
        _iv(FL, lut, **LUT_HAC),
        q=1,
        s=4,
        vce="iid",
        kernel="truncated",
        bw=2,
        **EFF,
    )
    assert out["psd_adjusted"] is True
    _close(out["statistic"], ref["ch_lut_q1s4_iid_truncated2_chi2"])
    _close(out["pvalue"], ref["ch_lut_q1s4_iid_truncated2_p"])
