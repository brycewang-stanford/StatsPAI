"""Book problem reports, Dec 2026: psmatch2 / nnmatch / pscore / pstest.

Every reference number comes from Stata 18 MP on the seeded data below,
written to CSV with ``df.to_csv(index=False)`` and read back with
``import delimited``; the command is in the comment next to the number.
Ado versions: psmatch2 4.0.12 (with pstest), nnmatch (SSC), pscore / atts
(Becker-Ichino, SSC); ``teffects`` and ``probit`` are built in.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# psmatch2 / nnmatch / atts work in double precision on the same CSV bytes;
# what is left is floating-point summation order.
TOL = 1e-9


def _sim() -> pd.DataFrame:
    """240 rows; the score has three decimals, so 41 rows share a score."""
    rng = np.random.default_rng(20261208)
    n = 240
    x = rng.normal(size=n)
    z = rng.integers(0, 3, size=n)
    ps = np.round(1 / (1 + np.exp(-(0.3 + 0.9 * x + 0.4 * z))), 3)
    d = (rng.uniform(size=n) < ps).astype(int)
    y = np.round(1 + 2 * d + 1.5 * x + 0.5 * z + rng.normal(size=n), 4)
    return pd.DataFrame(dict(d=d, x=np.round(x, 4), z=z, ps=ps, y=y))


def _sim2() -> pd.DataFrame:
    rng = np.random.default_rng(81208)
    n = 200
    x = np.round(rng.normal(size=n), 3)
    ps = np.round(1 / (1 + np.exp(-(-0.2 + 1.1 * x))), 6)
    d = (rng.uniform(size=n) < ps).astype(int)
    y = np.round(1 + 2 * d + 1.5 * x + rng.normal(size=n), 3)
    return pd.DataFrame(dict(d=d, x=x, ps=ps, y=y))


def _simw() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 300
    x1 = np.round(rng.normal(size=n), 3)
    x2 = rng.integers(0, 4, size=n)
    lin = -0.5 + 0.8 * x1 + 0.3 * x2
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-lin))).astype(int)
    w = np.round(rng.uniform(0.5, 3, size=n), 2)
    y = np.round(1 + 1.5 * d + x1 + 0.5 * x2 + rng.normal(size=n), 3)
    return pd.DataFrame(dict(d=d, x1=x1, x2=x2, w=w, y=y))


def _nn() -> pd.DataFrame:
    """x3 = x1 + x2 exactly among the treated, not among the controls."""
    rng = np.random.default_rng(42)
    n = 90
    x1 = np.round(rng.normal(size=n), 3)
    x2 = np.round(rng.normal(size=n), 3)
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.6 * x1))).astype(int)
    noise = np.round(rng.normal(scale=0.5, size=n), 3)
    x3 = np.where(d == 1, x1 + x2, x1 + x2 + noise)
    y = np.round(1 + d + x1 - 0.5 * x2 + 0.3 * x3 + rng.normal(size=n), 3)
    return pd.DataFrame(dict(y=y, d=d, x1=x1, x2=x2, x3=np.round(x3, 3)))


def _psm(df: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.psmatch2(df, treat="d", pscore="ps", outcome="y", **kw)


# --------------------------------------------------------------------------
# gertler B1 / guo-fraser C2: psmatch2 noreplacement [descending]
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, att, se, n_on",
    [
        # psmatch2 d, pscore(ps) out(y) noreplacement
        (dict(), 2.34776153846154, 0.240317145053607, 78),
        # psmatch2 d, pscore(ps) out(y) noreplacement descending
        (dict(descending=True), 4.7072141025641, 0.238511481602726, 78),
        # psmatch2 d, pscore(ps) out(y) noreplacement caliper(0.01)
        (dict(caliper=0.01), 2.11371228070176, 0.267991134248447, 57),
        # psmatch2 d, pscore(ps) out(y) noreplacement descending caliper(0.02)
        (
            dict(descending=True, caliper=0.02),
            2.410445,
            0.268384097504606,
            60,
        ),
        # psmatch2 d, pscore(ps) out(y) noreplacement common  (= no common)
        (dict(common_support="minmax"), 2.34776153846154, 0.240317145053607, 78),
        # psmatch2 d, pscore(ps) out(y) noreplacement trim(10)  (= no trim)
        (dict(trim=10), 2.34776153846154, 0.240317145053607, 78),
    ],
)
def test_noreplacement_follows_psmatch2_sweep(kw, att, se, n_on):
    r = _psm(_sim(), replace=False, **kw)
    assert r.att == pytest.approx(att, rel=TOL)
    assert r.result.se == pytest.approx(se, rel=TOL)
    assert r.result.model_info["n_treated_on_support"] == n_on
    md = r.matched_data
    used = md.loc[(md._treated == 0) & (md._weight == 1)]
    assert len(used) == n_on  # each control used at most once


def test_noreplacement_descending_sim2():
    # psmatch2 d, pscore(ps) out(y) noreplacement descending
    r = _psm(_sim2(), replace=False, descending=True)
    assert r.att == pytest.approx(3.29905681818182, rel=TOL)
    assert r.result.se == pytest.approx(0.221993042993985, rel=TOL)


def test_descending_needs_noreplacement():
    with pytest.raises(MethodIncompatibility, match="descending"):
        _psm(_sim(), descending=True)


def test_noreplacement_refuses_bootstrap_se():
    with pytest.raises(MethodIncompatibility, match="noreplacement"):
        _psm(_sim(), replace=False, se="bootstrap")


# --------------------------------------------------------------------------
# guo-fraser C2: trim()
# --------------------------------------------------------------------------


def test_trim_support_rows():
    # psmatch2 d, pscore(ps) out(y) trim(5); list if _support==0
    r = _psm(_sim(), trim=5)
    off = np.flatnonzero(r.matched_data._support.to_numpy() == 0) + 1
    assert off.tolist() == [14, 51, 126, 150, 162, 219, 235]
    assert r.result.model_info["trim"] == 5
    # trim(0): only zero-density treated go; trim(20): 32 off support
    assert (_psm(_sim(), trim=0).matched_data._support == 0).sum() == 0
    assert (_psm(_sim(), trim=20).matched_data._support == 0).sum() == 32


@pytest.mark.parametrize(
    "level, att, se, n_on",
    [
        # psmatch2 d, pscore(ps) out(y) kernel trim(5)
        (5, 2.41284535123629, 0.301217730214213, 152),
        # psmatch2 d, pscore(ps) out(y) kernel trim(20)
        (20, 2.29189162768044, 0.253687798377075, 130),
    ],
)
def test_trim_kernel(level, att, se, n_on):
    r = _psm(_sim(), method="kernel", trim=level)
    md = r.matched_data
    assert r.att == pytest.approx(att, rel=TOL)
    assert r.result.se == pytest.approx(se, rel=TOL)
    assert int(((md._support == 1) & (md.d == 1)).sum()) == n_on


def test_trim_llr():
    # psmatch2 d, pscore(ps) out(y) llr bw(.01) trim(10)
    r = _psm(_sim2(), method="llr", bwidth=0.01, llr_stata_compat=True, trim=10)
    assert r.att == pytest.approx(2.49697791159357, rel=TOL)
    assert r.result.se == pytest.approx(0.386994881935626, rel=TOL)


@pytest.mark.parametrize("bad", [-1, 100.5, "five"])
def test_trim_out_of_range(bad):
    with pytest.raises(MethodIncompatibility, match="trim"):
        _psm(_sim(), trim=bad)


# --------------------------------------------------------------------------
# guo-fraser A1: llr with an empty control window
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bw, att, n_undefined",
    [
        # psmatch2 d, pscore(ps) out(y) llr bw(.01)
        # count if _treated==1 & _support==1 & _y==.   -> 35
        (0.01, 2.74929382068448, 35),
        # psmatch2 d, pscore(ps) out(y) llr bw(.005)  -> count 41
        (0.005, 2.82504586451267, 41),
    ],
)
def test_llr_undefined_counterfactuals_follow_stata(bw, att, n_undefined):
    r = _psm(_sim2(), method="llr", bwidth=bw, llr_stata_compat=True)
    assert np.isfinite(r.att)
    assert r.att == pytest.approx(att, rel=TOL)
    # psmatch2's SE line for llr: .417808600273603 at both widths
    assert r.result.se == pytest.approx(0.417808600273603, rel=TOL)
    info = r.result.model_info
    assert info["n_treated_undefined_counterfactual"] == n_undefined


# --------------------------------------------------------------------------
# gertler B2: pstest with a missing covariate value
# --------------------------------------------------------------------------


def test_pstest_missing_covariate_value():
    # logit d x1 x2; predict double ps, pr; replace x1 = . in 7
    # psmatch2 d, pscore(ps) out(y); pstest x1 x2, both
    df = _simw()
    fit = sp.logit("d ~ x1 + x2", data=df)
    df["ps"] = np.asarray(fit.fitted_values(), dtype=float)
    df.loc[6, "x1"] = np.nan
    r = _psm(df)
    # psmatch2 di r(att) r(seatt): 1.37206369426752 .233149673983223
    # (the logit fits agree to ~1e-9, not to the last bit)
    assert r.att == pytest.approx(1.37206369426752, rel=1e-7)
    t = r.pstest(["x1", "x2"]).summary_stats
    # per-covariate rows use the rows where that covariate is observed;
    # the probit (pseudo-R2, B, R) uses the complete rows
    ref = {
        "unmatched": dict(
            mean_bias=47.815913730024,
            rubin_b=89.9208406498907,
            ps_r2=0.130185586621872,
            rubin_r=1.16755767865676,
        ),
        "matched": dict(
            mean_bias=3.62174446386233,
            rubin_b=5.90082512750798,
            ps_r2=0.000631706575350166,
            rubin_r=1.14250235324424,
        ),
    }
    for sample, vals in ref.items():
        for key, value in vals.items():
            # probit maximum to Stata's convergence tolerance
            assert t[sample][key] == pytest.approx(value, rel=1e-7), (sample, key)


# --------------------------------------------------------------------------
# guo-fraser B3: nnmatch bias adjustment with a within-arm collinearity
# --------------------------------------------------------------------------


def test_nnmatch_biasadj_drops_within_arm_collinear_variable():
    # teffects nnmatch (y x1 x2) (d), atet nneighbor(2)
    #     biasadj(x1 x2 x3) metric(ivariance)
    # Stata notes x3 "dropped due to collinearity ... at treatment level 1"
    with pytest.warns(UserWarning, match="collinearity"):
        r = sp.match(
            _nn(),
            y="y",
            treat="d",
            covariates=["x1", "x2"],
            method="nnmatch",
            estimand="ATT",
            n_matches=2,
            bias_adjust=["x1", "x2", "x3"],
            metric="ivariance",
        )
    assert r.estimate == pytest.approx(0.780701809605095, rel=TOL)
    assert r.se == pytest.approx(0.226151491611109, rel=TOL)
    omitted = r.model_info["bias_adjust_omitted"]
    assert omitted["collinear_within_arm"] == ["x3"]
    assert r.model_info["bias_adjust"] == ["x1", "x2"]


# --------------------------------------------------------------------------
# guo-fraser C1: nnmatch ATC and sample SE
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "estimand, se_type, est, se",
    [
        # nnmatch y d x1 x2, tc(ate) m(2) bias(bias) robust(2) population
        ("ATE", "population", 0.837078119792149, 0.210286112380189),
        # nnmatch y d x1 x2, tc(ate) m(2) bias(bias) robust(2)
        ("ATE", "sample", 0.837078119792149, 0.203540060591108),
        # ... tc(att) ... population / default
        ("ATT", "population", 0.780701809605095, 0.226151491611109),
        ("ATT", "sample", 0.780701809605095, 0.222300554770777),
        # ... tc(atc) ... population / default
        ("ATC", "population", 0.904454685625456, 0.238582199548133),
        ("ATC", "sample", 0.904454685625456, 0.214801160883812),
    ],
)
def test_nnmatch_atc_and_sample_se(estimand, se_type, est, se):
    # with bias(bias) on x1 x2: the matching variables
    r = sp.match(
        _nn(),
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        method="nnmatch",
        n_matches=2,
        bias_adjust=True,
        vce="robust",
        vce_nn=2,
        metric="ivariance",
        estimand=estimand,
        se_type=se_type,
    )
    assert r.estimate == pytest.approx(est, rel=TOL)
    assert r.se == pytest.approx(se, rel=TOL)
    assert r.model_info["se_type"] == se_type


def test_nnmatch_se_type_rejects_unknown():
    with pytest.raises(Exception, match="se_type"):
        sp.match(
            _nn(),
            y="y",
            treat="d",
            covariates=["x1", "x2"],
            method="nnmatch",
            se_type="conditional",
        )


# --------------------------------------------------------------------------
# murnane D1 / D2: stratification on given blocks; integer block ids
# --------------------------------------------------------------------------


def test_stratify_on_strata_without_covariates():
    # gen blk = z + 1; atts y d, pscore(ps) blockid(blk)
    df = _sim()
    df["blk"] = df.z + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.match(df, y="y", treat="d", method="stratify", strata="blk")
    assert r.estimate == pytest.approx(3.44602364969136, rel=TOL)
    assert r.se == pytest.approx(0.234723811776844, rel=TOL)
    assert r.model_info["pscore_source"] == "none"


def test_pscore_assign_block_is_integer():
    df = _simw()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.pscore(df, "d", ["x1", "x2"], ps_model="probit")
    out = res.assign(df)
    assert str(out["block"].dtype) == "Int64"
    on = out["block"].notna()
    assert set(out.loc[on, "block"].astype(int)) <= set(range(1, 11))


# --------------------------------------------------------------------------
# murnane D3 / D4: common_support values; params / std_errors / nobs
# --------------------------------------------------------------------------


def test_common_support_error_lists_treated():
    with pytest.raises(Exception, match="'treated'"):
        _psm(_sim(), common_support="both")
    assert "'treated'" in sp.psmatch2.__doc__


def test_psmatch2_result_params():
    # psmatch2 d, pscore(ps) out(y): 2.04267045454545 .417808600273603
    r = _psm(_sim2())
    assert r.params["ATT"] == pytest.approx(2.04267045454545, rel=TOL)
    assert r.std_errors["ATT"] == pytest.approx(0.417808600273603, rel=TOL)
    assert r.nobs == 200


# --------------------------------------------------------------------------
# khandker C1 / C4: sampling weights in the score model
# --------------------------------------------------------------------------


def test_pscore_weighted_probit():
    # pscore d x1 x2 [pw=w], pscore(ps) blockid(bl) comsup
    # (probit d x1 x2 [pw=w]: e(b), sqrt(diag(e(V))), e(ll))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.pscore(_simw(), "d", ["x1", "x2"], ps_model="probit", weights="w")
    coef = res.coefficients
    ref_b = {
        "x1": 0.566051453821166,
        "x2": 0.0283107214560598,
        "_cons": 0.0681258965940867,
    }
    ref_se = {
        "x1": 0.110558082864456,
        "x2": 0.0799004468930931,
        "_cons": 0.13846833100355,
    }
    for k in ref_b:
        # both stop at their ML convergence tolerance
        assert coef.loc[k, "coef"] == pytest.approx(ref_b[k], rel=1e-7)
        assert coef.loc[k, "se"] == pytest.approx(ref_se[k], rel=1e-7)
    assert res.loglik == pytest.approx(-331.502946368943, rel=1e-9)
    # block counts (control / treated) printed by pscore
    blocks = res.blocks
    assert blocks["n_control"].tolist() == [7, 56, 55, 20, 5]
    assert blocks["n_treated"].tolist() == [4, 14, 57, 61, 21]


def test_pscore_given_score_and_conflicts():
    df = _simw()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = sp.pscore(df, "d", ["x1", "x2"], ps_model="probit", weights="w")
        df["psw"] = fitted.assign(df)["pscore"]
        given = sp.pscore(df, "d", ["x1", "x2"], pscore="psw")
    assert given.ps_model == "given"
    pd.testing.assert_frame_equal(given.blocks, fitted.blocks)
    with pytest.raises(MethodIncompatibility):
        sp.pscore(df, "d", ["x1", "x2"], pscore="psw", weights="w")


def test_psmatch2_weighted_score():
    # probit d x1 x2 [pw=w]; predict double psw, pr
    # psmatch2 d, pscore(psw) out(y): 1.61745222929936 .22382685960004
    df = _simw()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.psmatch2(
            df,
            treat="d",
            covariates=["x1", "x2"],
            outcome="y",
            weights="w",
            ps_model="probit",
        )
    # the score is a weighted-probit fit (agrees to ~1e-9), so the match
    # set is identical and the ATT agrees to the score's precision
    assert r.att == pytest.approx(1.61745222929936, rel=1e-7)
    assert r.result.se == pytest.approx(0.22382685960004, rel=1e-7)
    assert r.result.model_info["propensity_model"] == "probit (weighted)"
    with pytest.raises(MethodIncompatibility, match="weights"):
        sp.psmatch2(df.assign(p=0.5), treat="d", pscore="p", outcome="y", weights="w")
