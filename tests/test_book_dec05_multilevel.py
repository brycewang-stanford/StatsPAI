"""Book problem reports, 2026-12-05: multilevel and survey items.

Reference numbers come from Stata 18 (``mixed``, ``melogit``,
``meologit``, ``svy:``, ``lrtest``, ``hausman``, ``estat icc``) and R
lme4 2.0.1 on the data built here; the command is next to each number.
The simulated data sets are written to CSV with ``float_format="%.17g"``
before the reference run, so both sides read the same bytes.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceFailure, MethodIncompatibility

FIX = Path(__file__).parent / "fixtures" / "book_dec05_multilevel"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _asian() -> pd.DataFrame:
    """Rabe-Hesketh & Skrondal ``asian`` growth data (198 rows), float32
    values as distributed with the book; ``age2`` rounded to float32 as
    the book's ``gen age2 = age^2`` does."""
    d = pd.read_csv(FIX / "asian.csv")
    f32 = lambda s: s.astype(np.float32).astype(float)  # noqa: E731
    d["age"] = f32(d["age"])
    d["weight"] = f32(d["weight"])
    d["age2"] = f32(d["age"] ** 2)
    d["girl"] = d["girl"].astype(float)
    return d


def _pefr() -> pd.DataFrame:
    """Peak expiratory flow (Wright meter), two occasions on 17 people."""
    wm1 = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477]
    wm1 += [259, 350, 451]
    wm2 = [525, 415, 508, 444, 500, 625, 460, 390, 642, 432, 420, 605, 227, 467]
    wm2 += [268, 370, 443]
    ids = list(range(1, 18))
    return pd.DataFrame(
        {
            "id": ids + ids,
            "occasion": [1] * 17 + [2] * 17,
            "wm": [float(v) for v in wm1 + wm2],
            "occ2": [0.0] * 17 + [1.0] * 17,
        }
    )


def _three_level() -> pd.DataFrame:
    rng = np.random.default_rng(51205)
    rows = []
    for s in range(25):
        us = rng.normal(0, 0.6)
        for c in range(1, rng.integers(2, 5) + 1):
            uc = rng.normal(0, 1.0)
            for _ in range(rng.integers(3, 9)):
                x = rng.normal()
                rows.append((s, c, x, 1.0 + 0.5 * x + us + uc + rng.normal(0, 1.5)))
    return pd.DataFrame(rows, columns=["school", "cls", "x", "y"])


def _glmm() -> pd.DataFrame:
    rng = np.random.default_rng(71205)
    G, m = 80, 6
    g = np.repeat(np.arange(G), m)
    x = rng.normal(size=G * m)
    t = rng.integers(0, 2, G)[g].astype(float)
    u = rng.normal(0, 1.2, G)[g]
    eta = -0.3 + 0.8 * x - 0.6 * t + 0.4 * t * x + u
    yb = (rng.uniform(size=G * m) < 1 / (1 + np.exp(-eta))).astype(float)
    lat = eta + rng.logistic(size=G * m)
    yo = np.digitize(lat, [-1.0, 0.5, 2.0]).astype(float) + 1
    return pd.DataFrame({"g": g, "x": x, "t": t, "tx": t * x, "yb": yb, "yo": yo})


def _boundary() -> pd.DataFrame:
    """Random slope perfectly correlated with the intercept at the ML
    estimate, on a scale (y ~ 500, residual sd 60) where the old stopping
    rule fired 1.5e-3 short of the maximum."""
    rng = np.random.default_rng(0)
    G, m = 60, 15
    g = np.repeat(np.arange(G), m)
    x = rng.normal(size=G * m)
    b = rng.normal(0, 3, G)
    y = 500 + 4.0 * x + b[g] * (1 + 1.0 * x) + rng.normal(0, 60.0, G * m)
    return pd.DataFrame({"g": g, "x": x, "y": y})


def _svysim() -> pd.DataFrame:
    """10 strata x 2 PSUs, raw sampling weights in the thousands; ``w0``
    sets every 17th weight to zero."""
    rng = np.random.default_rng(20261205)
    n = 400
    strata = np.repeat(np.arange(10), 40)
    psu = np.tile(np.repeat([1, 2], 20), 10)
    age = rng.integers(20, 75, n).astype(float)
    female = rng.integers(0, 2, n).astype(float)
    eta = (
        -1.9
        - 1.9 * female
        + 0.037 * age
        + 0.03 * female * age
        + rng.normal(0, 0.3, 10)[strata]
    )
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    w = np.round(rng.uniform(2000, 80000, n))
    w0 = w.copy()
    w0[::17] = 0.0
    inc = 20 + 0.3 * age + rng.normal(0, 5, n)
    return pd.DataFrame(
        {
            "y": y,
            "age": age,
            "female": female,
            "fa": female * age,
            "w": w,
            "w0": w0,
            "strata": strata,
            "psu": psu,
            "inc": inc,
        }
    )


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


# ---------------------------------------------------------------------------
# sp.mixed reaches the maximum (categorical:mitchell:A2, panel:R-H&S:3)
# ---------------------------------------------------------------------------


def test_mixed_asian_unstructured_reaches_stata_maximum():
    # Stata 18: mixed weight girl age age2 || id: age age2, cov(unstructured) mle
    #   e(ll) = -241.016536667117   (sp.mixed 1.47: -241.017975)
    d = _asian()
    r = sp.mixed(
        d,
        "weight",
        ["girl", "age", "age2"],
        "id",
        x_random=["age", "age2"],
        method="ml",
    )
    # Both at the maximum; the gap is the two optimisers' stopping points.
    assert r.log_likelihood == pytest.approx(-241.016536667117, abs=1e-8)
    b = r.fixed_effects
    # Stata e(b): girl -.450186949241 age 7.79008933037 age2 -1.70095443593
    # _cons 3.7032182383; the profile is flat, so 1e-5 relative.
    assert (
        _rel(
            [b["girl"], b["age"], b["age2"], b["_cons"]],
            [-0.450186949241, 7.79008933037, -1.70095443593, 3.7032182383],
        )
        < 1e-5
    )
    assert r._converged


def test_mixed_boundary_maximum_matches_lme4():
    # R lme4 2.0.1: lmer(y ~ x + (1 + x | g), REML = FALSE,
    #   control = lmerControl("bobyqa", optCtrl = list(rhoend = 1e-12)))
    #   logLik = -4982.77903188542, corr = -0.99999982 (singular fit).
    # Stata 18 mixed y x || g: x, cov(un) mle stops at -4982.779031917389.
    d = _boundary()
    r = sp.mixed(d, "y", ["x"], "g", x_random=["x"], method="ml")
    assert r.log_likelihood == pytest.approx(-4982.77903188542, abs=1e-8)
    assert r.log_likelihood >= -4982.779031917389
    assert r.variance_components["corr(_cons,x)"] == pytest.approx(-1.0, abs=1e-6)
    # A singular G: no standard errors for the variance components.
    assert r.variance_components_se == {}


def test_mixed_certified_fit_is_unchanged_by_finish():
    # A well-conditioned random-intercept fit is certified at once: the
    # bounded finish is never entered and no warning is raised.
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(30), 10)
    x = rng.normal(size=300)
    y = 2 + 0.5 * x + rng.normal(0, 1, 30)[g] + rng.normal(0, 0.5, 300)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    with warnings.catch_warnings():
        warnings.simplefilter("error", sp.ConvergenceWarning)
        r = sp.mixed(df, "y", ["x"], "g")
    from statspai.multilevel._lmm_optim import lmm_certified

    assert r._converged
    assert lmm_certified(lambda th: 0.5 * float(th @ th), np.zeros(2))


# ---------------------------------------------------------------------------
# vce='robust' / 'cluster' (panel:R-H&S:M1)
# ---------------------------------------------------------------------------


def test_mixed_vce_robust_matches_stata_asian():
    # Stata 18: mixed weight girl age age2 || id: age age2, cov(un) mle vce(robust)
    # Robust std. err.: girl .1588369 age .2596124 age2 .102113 _cons .1273644
    # e(V): girl .0252291663606, _cons .0162216968666 (diagonal).
    d = _asian()
    r = sp.mixed(
        d,
        "weight",
        ["girl", "age", "age2"],
        "id",
        x_random=["age", "age2"],
        method="ml",
        vce="robust",
    )
    V = r.vcov()
    assert V.loc["girl", "girl"] == pytest.approx(0.0252291663606, rel=1e-6)
    assert V.loc["_cons", "_cons"] == pytest.approx(0.0162216968666, rel=1e-6)
    assert V.loc["age", "age"] == pytest.approx(0.0673986150601, rel=1e-6)
    assert V.loc["age2", "age"] == pytest.approx(-0.0249962491761, rel=1e-6)
    assert r._n_clusters == 68
    # Robust SEs of the variance components (Stata table): var(age)
    # .9592645, var(age2) .1347748, var(Residual) .054798.  1e-4: they are
    # evaluated at each program's stopping point on a flat likelihood.
    se = r.variance_components_se
    assert se["var(age)"] == pytest.approx(0.9592645, rel=1e-4)
    assert se["var(age2)"] == pytest.approx(0.1347748, rel=1e-4)
    assert se["var(Residual)"] == pytest.approx(0.054798, rel=1e-4)
    assert r._lr_test is None  # Stata prints no LR test after vce(robust)


def test_mixed_vce_cluster_coarser_than_group_matches_stata():
    # Stata 18: gen cl = floor(id/3)
    #   mixed weight girl age age2 || id: age, cov(un) mle vce(cluster cl)
    # e(N_clust) = 66; robust SEs girl .199167627531 age .265826194158
    # age2 .103543075407 _cons .130947324877; _diparm var(age) se .1109319,
    # var(_cons) se .1277592, var(Residual) se .04891.
    d = _asian()
    d["cl"] = np.floor(d["id"] / 3)
    r = sp.mixed(
        d,
        "weight",
        ["girl", "age", "age2"],
        "id",
        x_random=["age"],
        method="ml",
        cluster="cl",
    )
    assert r._vce == "cluster" and r._n_clusters == 66
    se = r.std_errors
    assert (
        _rel(
            [se["girl"], se["age"], se["age2"], se["_cons"]],
            [0.199167627531, 0.265826194158, 0.103543075407, 0.130947324877],
        )
        < 1e-6
    )
    vs = r.variance_components_se
    assert vs["var(age)"] == pytest.approx(0.1109319, rel=1e-5)
    assert vs["var(_cons)"] == pytest.approx(0.1277592, rel=1e-5)
    assert vs["var(Residual)"] == pytest.approx(0.04891, rel=1e-4)


def test_mixed_vce_robust_large_mean_outcome_pefr():
    # y around 450: a finite-difference Hessian in beta would be useless.
    # Stata 18: mixed wm occ2 || id:, mle vce(robust); e(V) wm block:
    #   occ2 49.0358996049, _cons 752.647942813, cov -36.3347746574;
    #   var(_cons) robust se 3796.214, var(Residual) 249.0884.
    r = sp.mixed(_pefr(), "wm", ["occ2"], "id", method="ml", vce="robust")
    V = r.vcov()
    assert V.loc["occ2", "occ2"] == pytest.approx(49.0358996049, rel=1e-7)
    assert V.loc["_cons", "_cons"] == pytest.approx(752.647942813, rel=1e-7)
    assert V.loc["_cons", "occ2"] == pytest.approx(-36.3347746574, rel=1e-7)
    assert r.variance_components_se["var(_cons)"] == pytest.approx(3796.214, rel=1e-5)
    assert r.variance_components_se["var(Residual)"] == pytest.approx(
        249.0884, rel=1e-5
    )
    # Stata: lincom _cons + occ2 after vce(robust): se 27.0002646858
    lc = sp.lincom(r, "_cons + occ2")
    assert lc["se"] == pytest.approx(27.0002646858, rel=1e-7)


def test_mixed_vce_refusals():
    d = _pefr()
    with pytest.raises(MethodIncompatibility, match="method='ml'"):
        sp.mixed(d, "wm", ["occ2"], "id", vce="robust")  # REML default
    with pytest.raises(ValueError, match="cluster="):
        sp.mixed(d, "wm", ["occ2"], "id", method="ml", vce="cluster")
    with pytest.raises(ValueError, match="vce must be"):
        sp.mixed(d, "wm", ["occ2"], "id", method="ml", vce="hc1")
    with pytest.raises(MethodIncompatibility, match="nested within"):
        sp.mixed(d, "wm", ["occ2"], "id", method="ml", cluster="occasion")
    t = _three_level()
    # nested levels cluster on the highest one (Stata: vce(robust))
    r = sp.mixed(t, "y", ["x"], ["school", "cls"], method="ml", vce="robust")
    info = r.to_econometric_results().model_info
    assert info["vce"] == "robust" and info["cluster"] == "school"
    assert info["n_clusters"] == t["school"].nunique()


# ---------------------------------------------------------------------------
# Coefficient covariance: lincom / hausman (mitchell:B1, R-H&S:8, M14)
# ---------------------------------------------------------------------------


def test_mixed_vcov_and_lincom_match_stata():
    # Stata 18: mixed wm occ2 || id:, mle ; lincom _cons + occ2
    #   estimate 455.352941176, se 26.4055509101 (z)
    r = sp.mixed(_pefr(), "wm", ["occ2"], "id", method="ml")
    V = r.vcov()
    np.testing.assert_allclose(np.sqrt(np.diag(V)), r.std_errors.values, rtol=1e-12)
    lc = sp.lincom(r, "_cons + occ2")
    assert lc["estimate"] == pytest.approx(455.352941176, rel=1e-10)
    assert lc["se"] == pytest.approx(26.4055509101, rel=1e-6)
    assert lc["distribution"] == "z"
    er = r.to_econometric_results()
    lc2 = sp.lincom(er, "_cons + occ2")
    assert lc2["se"] == pytest.approx(lc["se"], rel=1e-12)
    assert lc2["distribution"] == "z"  # as the mixed fit itself reports


def test_hausman_fe_against_mixed_matches_stata():
    # Stata 18: xtreg weight age age2, fe ; mixed weight age age2 || id:
    # (ML, Stata's default) ; hausman fe ., equations(1:1)
    #   chi2(2) = .876091217, p = .645296351188
    d = _asian()
    fe = sp.panel(d, "weight ~ age + age2", entity="id", time="occ", method="fe")
    m = sp.mixed(d, "weight", ["age", "age2"], "id", method="ml")
    h = sp.hausman(fe, m)
    assert h["df"] == 2
    # 1e-5: the ML variance components are Stata's stopping point.
    assert h["statistic"] == pytest.approx(0.876091217, rel=1e-5)


def test_melogit_lincom_and_meologit_vc_se_match_stata():
    d = _glmm()
    # Stata 18: melogit yb x t tx || g:, intmethod(mcaghermite) intpoints(7)
    #   e(ll) -271.256122567947; lincom x + tx: 1.21865803345 se .200541854349
    e = sp.melogit(d, "yb", ["x", "t", "tx"], "g", nAGQ=7)
    np.testing.assert_allclose(np.diag(e.vcov()), e.std_errors.values**2, rtol=1e-12)
    lc = sp.lincom(e, "x + tx")
    # 1e-4: the two programs stop at different points of a flat likelihood
    # (our log likelihood is the higher one).
    assert e.log_likelihood >= -271.256122567947 - 1e-8
    assert lc["estimate"] == pytest.approx(1.21865803345, rel=1e-4)
    assert lc["se"] == pytest.approx(0.200541854349, rel=1e-4)
    # Stata 18: meologit yo x t tx || g:, intmethod(mcaghermite) intpoints(7)
    #   e(ll) -561.752512153954; var(_cons[g]) .770228127204 se .263618354972
    o = sp.meologit(d, "yo", ["x", "t", "tx"], "g", nAGQ=7)
    assert o.log_likelihood >= -561.752512153954 - 1e-8
    assert o.variance_components["var(_cons)"] == pytest.approx(
        0.770228127204, rel=1e-4
    )
    # 2e-4: the standard error moves with the stopping point.
    assert o.variance_components_se["var(_cons)"] == pytest.approx(
        0.263618354972, rel=2e-4
    )


# ---------------------------------------------------------------------------
# lrtest regress vs mixed (R-H&S:9)
# ---------------------------------------------------------------------------


def test_lrtest_regress_against_mixed_matches_stata():
    d = _pefr()
    ols = sp.regress("wm ~ 1", d)
    # Stata 18: regress wm ; mixed wm || id:, mle
    #   e(ll) -207.713032222511 / -184.578386826239
    #   e(chi2_c) = 46.269290792544, e(p_c) = 5.1533383837531e-12 (chibar2(01))
    #   lrtest ri . (vs mixed wm, mle): chi2(1), p = 1.030667676751e-11
    ml = sp.mixed(d, "wm", [], "id", method="ml")
    r = sp.lrtest(ols, ml)
    assert r.chi2 == pytest.approx(46.269290792544, rel=1e-9)
    assert r.p_value == pytest.approx(5.1533383837531e-12, rel=1e-6)
    assert r.restricted_logL == pytest.approx(-207.713032222511, rel=1e-10)
    assert r.boundary_corrected and r.df == 1
    naive = sp.lrtest(ols, ml, boundary=False)
    assert naive.df == 1
    assert naive.p_value == pytest.approx(1.030667676751e-11, rel=1e-6)
    # REML: against the OLS restricted likelihood, as Stata mixed, reml
    # reports it: e(chi2_c) = 46.960730560240, e(p_c) = 3.6211687452287e-12
    reml = sp.mixed(d, "wm", [], "id")
    rr = sp.lrtest(ols, reml)
    assert rr.chi2 == pytest.approx(46.960730560240, rel=1e-9)
    assert rr.p_value == pytest.approx(3.6211687452287e-12, rel=1e-6)


def test_lrtest_regress_mixed_refusals():
    d = _pefr()
    ml = sp.mixed(d, "wm", [], "id", method="ml")
    with pytest.raises(MethodIncompatibility, match="different fixed"):
        sp.lrtest(sp.regress("wm ~ occ2", d), ml)
    with pytest.raises(MethodIncompatibility, match="must be the full"):
        sp.lrtest(ml, sp.regress("wm ~ 1", d))
    rob = sp.mixed(d, "wm", [], "id", method="ml", vce="robust")
    with pytest.raises(MethodIncompatibility, match="robust"):
        sp.lrtest(sp.regress("wm ~ 1", d), rob)
    with pytest.raises(MethodIncompatibility, match="pseudolikelihood"):
        sp.lrtest(ml, sp.mixed(d, "wm", ["occ2"], "id", method="ml", vce="robust"))


# ---------------------------------------------------------------------------
# Three-level: variance-component SEs and sp.icc (R-H&S:M6)
# ---------------------------------------------------------------------------


def test_three_level_variance_se_and_icc_match_stata():
    # Stata 18: mixed y x || school: || cls:, mle
    #   e(ll) -803.715769284186 (lme4: -803.715769284185)
    #   _diparm: var school .3223383 (.2344501), cls .8553385 (.257223),
    #            residual 2.409898 (.1876371)
    #   estat icc: school .0898485369057 se .0622338867936
    #     ci [.0217302809354, .304937972481];
    #     cls|school .328265467082 se .0572259396838
    t = _three_level()
    m = sp.mixed(t, "y", ["x"], ["school", "cls"], method="ml")
    assert m.log_likelihood == pytest.approx(-803.715769284186, abs=1e-8)
    se = m.variance_components_se
    assert se["var(_cons|school)"] == pytest.approx(0.2344501, rel=1e-5)
    assert se["var(_cons|cls)"] == pytest.approx(0.257223, rel=1e-5)
    assert se["var(Residual)"] == pytest.approx(0.1876371, rel=1e-5)
    a = sp.icc(m)  # default: the outer level
    assert a.estimate == pytest.approx(0.0898485369057, rel=1e-6)
    assert a.se == pytest.approx(0.0622338867936, rel=1e-5)
    assert a.ci_lower == pytest.approx(0.0217302809354, rel=1e-5)
    assert a.ci_upper == pytest.approx(0.304937972481, rel=1e-5)
    b = sp.icc(m, "cls")
    assert b.estimate == pytest.approx(0.328265467082, rel=1e-6)
    assert b.se == pytest.approx(0.0572259396838, rel=1e-5)
    with pytest.raises(KeyError, match="not found"):
        sp.icc(m, "district")


# ---------------------------------------------------------------------------
# Survey: svyglm with raw weights, vcov, zero weights (mitchell:A1/B1, LF:B4)
# ---------------------------------------------------------------------------


def test_svyglm_logit_large_raw_weights_matches_stata():
    # Stata 18: svyset spsu [pweight=w], strata(strata) (spsu = group(strata psu))
    #   svy: logit y age female fa
    #   e(b): age .045072172339 female -2.48528178525 fa .0458391909419
    #         _cons -2.56957609369 ; se .0117140435422 .82326261941
    #         .0164910293215 .510257157386
    #   lincom age + fa: .0909113632809 se .0115599063243 df 10
    d = _svysim()
    des = sp.svydesign(d, weights="w", strata="strata", cluster="psu", nest=True)
    r = sp.svyglm("y ~ age + female + fa", des, family="binomial")
    b = r.params
    assert (
        _rel(
            [b["age"], b["female"], b["fa"], b["Intercept"]],
            [0.045072172339, -2.48528178525, 0.0458391909419, -2.56957609369],
        )
        < 1e-8
    )
    se = r.std_errors
    assert (
        _rel(
            [se["age"], se["female"], se["fa"], se["Intercept"]],
            [0.0117140435422, 0.82326261941, 0.0164910293215, 0.510257157386],
        )
        < 1e-7
    )
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), se.values, rtol=1e-12)
    lc = sp.lincom(r, "age + fa")
    assert lc["se"] == pytest.approx(0.0115599063243, rel=1e-7)
    assert lc["df"] == 10 and lc["distribution"] == "t"


def test_svyglm_irls_is_weight_scale_invariant():
    # Identity: multiplying every sampling weight by a constant changes
    # neither the estimates nor the linearised standard errors.
    d = _svysim()
    d["w_small"] = d["w"] / d["w"].mean()
    big = sp.svyglm(
        "y ~ age + female + fa",
        sp.svydesign(d, weights="w", strata="strata", cluster="psu", nest=True),
        family="binomial",
    )
    small = sp.svyglm(
        "y ~ age + female + fa",
        sp.svydesign(d, weights="w_small", strata="strata", cluster="psu", nest=True),
        family="binomial",
    )
    np.testing.assert_allclose(big.params.values, small.params.values, rtol=1e-9)
    np.testing.assert_allclose(
        big.std_errors.values, small.std_errors.values, rtol=1e-8
    )


def test_svyglm_separation_raises():
    d = pd.DataFrame(
        {"y": [0.0] * 20 + [1.0] * 20, "x": np.r_[np.arange(20), np.arange(20) + 30.0]}
    )
    d["w"] = 5000.0
    des = sp.svydesign(d, weights="w")
    with pytest.raises(ConvergenceFailure, match="separation"):
        sp.svyglm("y ~ x", des, family="binomial")


def test_svy_zero_weights_match_stata():
    # Stata 18: svyset spsu [pweight=w0], strata(strata)   (every 17th w0 = 0)
    #   svy: mean inc age   -> e(N) 400, df 10; b 33.8283022758 47.0258041657
    #     e(V) inc .218112271977, cov .313221457734, age .736618418394
    #   svy: total inc      -> 533892237.606, V 211657905559362
    #   svy: regress inc age female -> b .291153907885 1.12284459993
    #     19.587132013; se .0199724515275 .526784805045 .941794931607
    #   svy: logit y age female fa -> se .013844886372 .863129125307
    #     .0176095665485 .667534851537
    d = _svysim()
    des = sp.svydesign(d, weights="w0", strata="strata", cluster="psu", nest=True)
    m = sp.svymean(["inc", "age"], des)
    assert _rel(m.params.values, [33.8283022758, 47.0258041657]) < 1e-10
    V = m.vcov().to_numpy()
    assert (
        _rel(
            [V[0, 0], V[0, 1], V[1, 1]],
            [0.218112271977, 0.313221457734, 0.736618418394],
        )
        < 1e-9
    )
    assert m.dof == 10
    t = sp.svytotal(["inc"], des)
    assert t.params.iloc[0] == pytest.approx(533892237.606, rel=1e-11)
    assert t.vcov().iloc[0, 0] == pytest.approx(211657905559362, rel=1e-9)
    g = sp.svyglm("inc ~ age + female", des)
    assert (
        _rel(
            g.params[["age", "female", "Intercept"]].values,
            [0.291153907885, 1.12284459993, 19.587132013],
        )
        < 1e-9
    )
    assert (
        _rel(
            g.std_errors[["age", "female", "Intercept"]].values,
            [0.0199724515275, 0.526784805045, 0.941794931607],
        )
        < 1e-8
    )
    gb = sp.svyglm("y ~ age + female + fa", des, family="binomial")
    assert (
        _rel(
            gb.std_errors[["age", "female", "fa", "Intercept"]].values,
            [0.013844886372, 0.863129125307, 0.0176095665485, 0.667534851537],
        )
        < 1e-7
    )


def test_svydesign_weight_validation():
    d = _svysim()
    d.loc[3, "w"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        sp.svydesign(d, weights="w", strata="strata", cluster="psu", nest=True)
    d["w"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        sp.svydesign(d, weights="w")
