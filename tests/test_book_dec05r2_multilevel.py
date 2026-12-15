"""Book problem reports, 2026-12-05 round 2: multilevel items.

Rabe-Hesketh & Skrondal (MLMUS) items: Kenward-Roger degrees of freedom,
residual covariance structures, three-level random slopes, crossed random
effects, nested multi-level GLMMs and adaptive quadrature with several
random effects.  Reference numbers come from Stata 18 (``mixed``,
``melogit``, ``meprobit``, ``meologit``), R lme4 2.0.1 + pbkrtest and
glmmTMB on the same bytes: the fixtures in
``tests/fixtures/book_dec05r2_multilevel`` (Stata ``import delimited ...,
asdouble``) and the simulated data built below, written with
``float_format="%.17g"`` before the reference runs.  Each command is next
to its numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "fixtures" / "book_dec05r2_multilevel"


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _grunfeld() -> pd.DataFrame:
    return pd.read_csv(FIX / "grunfeld.csv")


def _wagepan() -> pd.DataFrame:
    """First 150 panels of Wooldridge's wagepan (MLMUS ch. 7 exercise)."""
    d = pd.read_csv(FIX / "wagepan150.csv")
    d["educt"] = d["educ"] - 12.0
    d["yeart"] = d["year"] - 1980.0
    d["ethnic"] = d["black"] + 2.0 * d["hisp"]
    return d


WAGE_X = ["black", "hisp", "union", "married", "exper", "yeart", "educt"]


def _three_level() -> pd.DataFrame:
    rng = np.random.default_rng(3051205)
    n_s, n_c, n_t = 12, 6, 4
    s = np.repeat(np.arange(1, n_s + 1), n_c * n_t)
    c = np.tile(np.repeat(np.arange(1, n_c + 1), n_t), n_s)
    t = np.tile(np.arange(n_t, dtype=float), n_s * n_c)
    trt = (s % 2).astype(float)
    us = rng.normal(0, 1.0, n_s)[s - 1]
    ust = rng.normal(0, 0.3, n_s)[s - 1]
    L = np.array([[0.8, 0.0], [0.2, 0.4]])
    b = (rng.normal(size=(n_s * n_c, 2)) @ L.T)[(s - 1) * n_c + c - 1]
    y = 1 + 0.5 * trt + 0.4 * t + 0.3 * trt * t + us + ust * t + b[:, 0] + b[:, 1] * t
    y = np.round(y + rng.normal(0, 0.7, s.size), 4)
    return pd.DataFrame(
        {"y": y, "trt": trt, "t": t, "tt": trt * t, "school": s, "child": c}
    )


def _nested_binary() -> pd.DataFrame:
    """40 clusters x 3 sub-groups x 4 rows; ``sub`` ids repeat across
    clusters, so the nesting has to be read from the level order."""
    rng = np.random.default_rng(20261205)
    n_c, n_s, n_o = 40, 3, 4
    c = np.repeat(np.arange(1, n_c + 1), n_s * n_o)
    s = np.tile(np.repeat(np.arange(1, n_s + 1), n_o), n_c)
    x = np.round(rng.normal(size=c.size), 3)
    uc = rng.normal(0, 0.8, n_c)[c - 1]
    us = rng.normal(0, 1.0, n_c * n_s)[(c - 1) * n_s + s - 1]
    eta = -0.4 + 0.9 * x + uc + us
    y = (rng.uniform(size=c.size) < 1 / (1 + np.exp(-eta))).astype(int)
    return pd.DataFrame({"y": y, "x": x, "cl": c, "sub": s})


def _slopes_binary() -> pd.DataFrame:
    rng = np.random.default_rng(51205)
    n_g, n_o = 60, 10
    g = np.repeat(np.arange(1, n_g + 1), n_o)
    x1 = np.round(rng.normal(size=g.size), 3)
    x2 = np.round(rng.uniform(-1, 1, size=g.size), 3)
    L = np.array([[0.9, 0, 0], [0.3, 0.6, 0], [-0.2, 0.1, 0.5]])
    b = (rng.normal(size=(n_g, 3)) @ L.T)[g - 1]
    eta = 0.2 + 0.7 * x1 - 0.5 * x2 + b[:, 0] + b[:, 1] * x1 + b[:, 2] * x2
    y = (rng.uniform(size=g.size) < 1 / (1 + np.exp(-eta))).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g": g})


def _schiz() -> pd.DataFrame:
    """MLMUS ``schiz``; ``recode imps (0/2.4=1) (2.5/4.4=2) (4.5/5.4=3)
    (5.5/7=4), gen(impso)``, ``gen double weeksqrt = sqrt(week)``."""
    d = pd.read_csv(FIX / "schiz.csv")
    d["impso"] = (
        pd.cut(d["imps"], [-np.inf, 2.45, 4.45, 5.45, np.inf], labels=False) + 1
    )
    d["weeksqrt"] = np.sqrt(d["week"])
    d["interact"] = d["weeksqrt"] * d["treatment"]
    return d


# ---------------------------------------------------------------------------
# Kenward-Roger and crossed random effects
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grunfeld_crossed() -> sp.MixedResult:
    return sp.mixed(
        _grunfeld(), "I", ["F", "C"], ["fn", "yr"], crossed=True, dfmethod="kroger"
    )


def test_crossed_reml_loglik_matches_stata(grunfeld_crossed: sp.MixedResult) -> None:
    # Stata: mixed I F C || _all: R.fn || yr:, reml dfmethod(kroger)
    # e(ll) = -1097.8951392431461.  Tolerance: optimiser stopping noise.
    assert _rel(grunfeld_crossed.log_likelihood, -1097.8951392431461) < 1e-10


def test_kenward_roger_df_and_se_match_pbkrtest(
    grunfeld_crossed: sp.MixedResult,
) -> None:
    # R: m <- lmer(I ~ F + C + (1|fn) + (1|yr), REML = TRUE)
    #    pbkrtest::get_Lb_ddf(m, L) and sqrt(diag(vcovAdj(m))).
    # (Stata's e(df) 10.76262 / 104.99529 / 89.89929 comes from an optimum
    # stopped 1e-6 short of lme4's; the likelihood agrees above.)
    # Tolerance 1e-6: lme4's bobyqa optimum, flat in var(yr).
    r = grunfeld_crossed
    df_ref = {"_cons": 10.76263079923, "F": 104.9951200654, "C": 89.90000763011}
    se_ref = {"_cons": 29.73913261204218, "F": 0.01122066733613, "C": 0.01800509594089}
    for k in df_ref:
        assert _rel(float(r.df[k]), df_ref[k]) < 1e-6
        assert _rel(float(r.std_errors[k]), se_ref[k]) < 1e-6


def test_kenward_roger_joint_f_test_matches_krmodcomp(
    grunfeld_crossed: sp.MixedResult,
) -> None:
    # R: KRmodcomp(m, update(m, . ~ . - F - C))
    #    stat 296.2120484673, ddf 97.65259984416, F.scaling 0.9979144368533.
    w = grunfeld_crossed.wald_test(["F", "C"])
    assert w["df_num"] == 2
    assert _rel(w["F"], 296.2120484673) < 1e-6
    assert _rel(w["df_den"], 97.65259984416) < 1e-6
    assert _rel(w["F_scale"], 0.9979144368533) < 1e-8
    assert 0.0 < w["p_value_F"] < 1e-40


def test_kenward_roger_two_level_matches_pbkrtest() -> None:
    # R: lmer(I ~ F + C + (1|fn), REML = TRUE); get_Lb_ddf:
    #    10.7166254885 118.9751621395 193.5869395772.
    # Stata: mixed I F C || fn:, reml dfmethod(kroger): e(ll) -1097.925650068936.
    r = sp.mixed(_grunfeld(), "I", ["F", "C"], "fn", dfmethod="kroger")
    assert _rel(r.log_likelihood, -1097.925650068936) < 1e-10
    ref = {"_cons": 10.7166254885, "F": 118.9751621395, "C": 193.5869395772}
    for k, v in ref.items():
        assert _rel(float(r.df[k]), v) < 1e-6  # lme4 optimum, as above
    # The KR fit runs on the general engine; with dfmethod=None the fast
    # two-level path gives the same REML fit.
    fast = sp.mixed(_grunfeld(), "I", ["F", "C"], "fn")
    assert abs(fast.log_likelihood - r.log_likelihood) < 1e-8
    np.testing.assert_allclose(
        fast.fixed_effects.values, r.fixed_effects.values, rtol=1e-6
    )


def test_three_level_random_slope_kr_matches_stata_and_r() -> None:
    # Stata: mixed y trt t tt || school: || child: t, cov(un) reml
    #        dfmethod(kroger): e(ll) -438.9681126034617,
    #        e(df) trt 10.0215112850583, t and tt 70 (balanced design).
    # R: lmer(y ~ trt + t + tt + (1|school) + (t|school:child), REML = TRUE)
    #    sqrt(diag(vcovAdj(m))) 0.4702958196036 0.6650987264108
    #    0.1018053825008 0.1439745526552; VarCorr 1.18699954975177 (school),
    #    0.48774339423893 / 0.27235238034401 / 0.09417089159574 (child),
    #    residual 0.50381856138337.
    r = sp.mixed(
        _three_level(),
        "y",
        ["trt", "t", "tt"],
        ["school", "child"],
        x_random={"child": ["t"]},
        dfmethod="kroger",
    )
    assert _rel(r.log_likelihood, -438.9681126034617) < 1e-10
    assert _rel(float(r.df["trt"]), 10.0215112850583) < 1e-7
    assert _rel(float(r.df["t"]), 70.0) < 1e-9
    se = [0.4702958196036, 0.6650987264108, 0.1018053825008, 0.1439745526552]
    np.testing.assert_allclose(r.std_errors[["_cons", "trt", "t", "tt"]], se, rtol=1e-6)
    vc = r.variance_components
    # Tolerance 1e-6: lme4's bobyqa optimum.
    assert _rel(vc["var(_cons|school)"], 1.18699954975177) < 1e-6
    assert _rel(vc["var(_cons|child)"], 0.48774339423893) < 1e-6
    assert _rel(vc["var(t|child)"], 0.27235238034401) < 1e-6
    assert _rel(vc["cov(_cons,t|child)"], 0.09417089159574) < 1e-6
    assert _rel(vc["var(Residual)"], 0.50381856138337) < 1e-6


def test_kroger_requires_reml() -> None:
    with pytest.raises(MethodIncompatibility):
        sp.mixed(_grunfeld(), "I", ["F", "C"], "fn", method="ml", dfmethod="kroger")


def test_unknown_dfmethod_refused() -> None:
    with pytest.raises(MethodIncompatibility):
        sp.mixed(_grunfeld(), "I", ["F", "C"], "fn", dfmethod="satterthwaite")


# ---------------------------------------------------------------------------
# Residual covariance structures (ML)
# ---------------------------------------------------------------------------

# Stata: local X "black hisp union married exper yeart educt"; one command
# per case, e(ll), _b[black], _se[black].
_RESID_CASES = [
    # mixed lwage `X' || nr:, noconstant residuals(exchangeable) ml
    (
        "EX",
        dict(noconstant=True, residuals="exchangeable"),
        -642.4367219445604,
        -0.18807440496513,
        0.122715454658105,
    ),
    # mixed lwage `X' || nr:, noconstant residuals(ar 1, t(yeart)) ml
    (
        "AR",
        dict(noconstant=True, residuals="ar1", residuals_time="yeart"),
        -676.3302425759691,
        -0.171955164045834,
        0.0946666682232927,
    ),
    # mixed lwage `X' || nr:, residuals(ar 1, t(yeart)) ml
    (
        "RIAR",
        dict(residuals="ar1", residuals_time="yeart"),
        -630.6421380164190,
        -0.186262079784633,
        0.122062571020025,
    ),
    # mixed lwage `X' || nr: yeart, cov(un) residuals(independent, by(ethnic)) ml
    (
        "RCHET",
        dict(x_random=["yeart"], residuals_by="ethnic"),
        -621.8073981407157,
        -0.172821198958099,
        0.120233793387444,
    ),
    # mixed lwage `X' || nr:, noconstant residuals(unstructured, t(yeart)) ml
    (
        "UN",
        dict(noconstant=True, residuals="unstructured", residuals_time="yeart"),
        -557.8414579268456,
        -0.172414234200797,
        0.115927453517344,
    ),
]


@pytest.mark.parametrize(
    "tag,kw,ll,b,se", _RESID_CASES, ids=[c[0] for c in _RESID_CASES]
)
def test_residual_structures_match_stata(
    tag: str, kw: dict, ll: float, b: float, se: float
) -> None:
    r = sp.mixed(_wagepan(), "lwage", WAGE_X, "nr", method="ml", **kw)
    # Tolerances: both optimisers stop on a gradient criterion.
    assert _rel(r.log_likelihood, ll) < 1e-10
    assert _rel(float(r.fixed_effects["black"]), b) < 1e-6
    assert _rel(float(r.std_errors["black"]), se) < 1e-5


def test_exchangeable_residuals_equal_random_intercept() -> None:
    # Identity: with a non-negative within-panel correlation, an
    # exchangeable residual block is the random-intercept model, so the
    # two maximised likelihoods coincide.
    d = _wagepan()
    ex = sp.mixed(
        d, "lwage", WAGE_X, "nr", method="ml", noconstant=True, residuals="exchangeable"
    )
    ri = sp.mixed(d, "lwage", WAGE_X, "nr", method="ml")
    assert abs(ex.log_likelihood - ri.log_likelihood) < 1e-6


def test_ar1_needs_time_column() -> None:
    with pytest.raises(MethodIncompatibility):
        sp.mixed(_wagepan(), "lwage", WAGE_X, "nr", residuals="ar1")


def test_unknown_residual_structure_refused() -> None:
    with pytest.raises(MethodIncompatibility):
        sp.mixed(_wagepan(), "lwage", WAGE_X, "nr", residuals="toeplitz")


# ---------------------------------------------------------------------------
# Nested multi-level GLMMs (Laplace)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn,ll_stata,tmb",
    [
        # Stata: melogit y x || cl: || sub:, intmethod(laplace)
        #   e(ll) -294.2913028643.
        # glmmTMB(y ~ x + (1|cl/sub), family = binomial):
        #   beta -0.4215768113044 0.7720114691846, SE 0.184026079148
        #   0.130896615025; var(sub) 0.952867881720 (SE 0.454849913100),
        #   var(cl) 0.520386701219 (SE 0.328920791663).
        (
            sp.melogit,
            -294.2913028643,
            (
                [-0.4215768113044, 0.7720114691846],
                [0.184026079148, 0.130896615025],
                0.520386701219,
                0.328920791663,
                0.952867881720,
                0.454849913100,
            ),
        ),
        # Stata: meprobit y x || cl: || sub:, intmethod(laplace)
        #   e(ll) -293.0403028765.  glmmTMB(..., binomial(link = "probit")).
        (
            sp.meprobit,
            -293.0403028765,
            (
                [-0.253680670284, 0.463400782639],
                [0.1115793726515, 0.0754995206563],
                0.188715349530,
                0.121090095511,
                0.386023217513,
                0.168690357794,
            ),
        ),
    ],
    ids=["logit", "probit"],
)
def test_nested_glmm_matches_stata_and_glmmtmb(fn, ll_stata: float, tmb) -> None:
    b, se, v_cl, se_cl, v_sub, se_sub = tmb
    r = fn(_nested_binary(), "y", ["x"], ["cl", "sub"])
    assert _rel(r.log_likelihood, ll_stata) < 1e-10
    # Tolerance 2e-6: glmmTMB's nlminb stops at that distance (its own
    # log-likelihood agrees with ours to 1e-11).  Stata's Laplace standard
    # errors differ by up to 1% (its Hessian convention), so the SEs are
    # checked against glmmTMB, which differentiates the Laplace likelihood.
    np.testing.assert_allclose(r.fixed_effects.values, b, rtol=2e-6)
    np.testing.assert_allclose(r.std_errors.values, se, rtol=2e-6)
    vc, vse = r.variance_components, r.variance_components_se
    assert _rel(vc["var(_cons|cl)"], v_cl) < 2e-6
    assert _rel(vc["var(_cons|sub)"], v_sub) < 2e-6
    assert _rel(vse["var(_cons|cl)"], se_cl) < 2e-5
    assert _rel(vse["var(_cons|sub)"], se_sub) < 2e-5
    assert r._nested_groups == {"cl": 40, "sub": 120}


def test_nested_glmm_quadrature_prediction_and_crossed_refusal() -> None:
    d = _nested_binary()
    # nAGQ > 1 used to be refused here; tests/reference_parity/
    # test_glmm_multilevel_parity.py compares it with Stata's melogit.
    with pytest.raises(MethodIncompatibility):
        sp.melogit(d, "y", ["x"], ["cl", "sub"], nAGQ=3, crossed=True)
    r = sp.melogit(d, "y", ["x"], ["cl", "sub"])
    eta = r.predict(d, include_random=False, type="linear")
    np.testing.assert_allclose(
        eta.values, r.fixed_effects["_cons"] + r.fixed_effects["x"] * d["x"].values
    )
    # With the random effects, a row adds the mode of its cluster and the
    # mode of its subcluster, so the difference is constant within "sub".
    full = r.predict(d, include_random=True, type="linear")
    gap = (full - eta).groupby([d["cl"], d["sub"]])
    assert float((gap.max() - gap.min()).max()) < 1e-10
    assert float(gap.first().std()) > 0.1


# ---------------------------------------------------------------------------
# Adaptive quadrature with several random effects
# ---------------------------------------------------------------------------


def _melogit_aghq_at(beta: np.ndarray, G: np.ndarray, zcols: list, K: int) -> float:
    """The library's K**q rule evaluated at given parameters."""
    from statspai.multilevel._glmm_multi import multi_aghq_loglik
    from statspai.multilevel.glmm import _gh_nodes, _resolve_family

    d = _slopes_binary()
    fam = _resolve_family("binomial")
    y = d["y"].to_numpy(float)
    w = np.ones(len(d))
    X = np.column_stack([np.ones(len(d)), d["x1"], d["x2"]])
    Z = np.column_stack([np.ones(len(d))] + [d[c] for c in zcols])

    def cs(e: np.ndarray):
        mu = fam.inv_link(e)
        return fam.obs_weight(y, mu, w, None), fam.score_eta(y, mu, w, None)

    def lv(e: np.ndarray) -> np.ndarray:
        return fam.log_lik_vec(y[:, None], fam.inv_link(e), w[:, None], None)

    nodes, wts = _gh_nodes(K)
    return multi_aghq_loglik(
        X @ beta,
        Z,
        d["g"].to_numpy() - 1,
        60,
        G,
        cs,
        lv,
        np.zeros((60, Z.shape[1])),
        nodes,
        np.log(wts),
    )


def test_multi_re_quadrature_rule_is_statas() -> None:
    # Stata: melogit y x1 x2 || g: x1, cov(un) intmethod(mcaghermite)
    #   intpoints(5): e(ll) -369.0798075129 at e(b) (x1 .756468982,
    #   x2 -.4063556995, _cons .250097426, var(x1) .7377322955,
    #   var(_cons) 1.141867986, cov .5356834468).
    b2 = np.array([0.250097426, 0.756468982, -0.4063556995])
    G2 = np.array([[1.141867986, 0.5356834468], [0.5356834468, 0.7377322955]])
    assert _rel(_melogit_aghq_at(b2, G2, ["x1"], 5), -369.0798075129) < 1e-10
    # ... || g: x1 x2, cov(un) intmethod(mcaghermite) intpoints(4):
    #   e(ll) -368.0182031594.
    b3 = np.array([0.2432944854, 0.7906319988, -0.4497970852])
    G3 = np.array(
        [
            [1.184160808, 0.5514482239, 0.1361292996],
            [0.5514482239, 0.807165928, -0.1087027995],
            [0.1361292996, -0.1087027995, 0.6229125029],
        ]
    )
    assert _rel(_melogit_aghq_at(b3, G3, ["x1", "x2"], 4), -368.0182031594) < 1e-10


def test_multi_re_quadrature_fit_reaches_statas_likelihood() -> None:
    # Same rule, maximised: the quadrature likelihood at our optimum is at
    # least Stata's (Stata holds the adaptive nodes fixed within each
    # Newton step, so its estimates are a fixed point near, not at, the
    # maximum; the two converge as intpoints grows).
    r = sp.melogit(_slopes_binary(), "y", ["x1", "x2"], "g", x_random=["x1"], nAGQ=5)
    assert r.log_likelihood >= -369.0798075129 - 1e-9
    assert r.log_likelihood - (-369.0798075129) < 1e-3
    # Estimates within the quadrature error of Stata's (5 points).
    np.testing.assert_allclose(
        r.fixed_effects[["_cons", "x1", "x2"]].values,
        [0.250097426, 0.756468982, -0.4063556995],
        rtol=5e-3,
    )


def test_ordinal_multi_re_quadrature_rule_is_statas() -> None:
    # Stata: meologit impso weeksqrt treatment interact || id: weeksqrt,
    #   cov(un) intmethod(mcaghermite) intpoints(5): e(ll)
    #   -1662.9995350169288 at e(b) below.
    from statspai.multilevel._glmm_multi import multi_aghq_loglik
    from statspai.multilevel._ordinal import (
        _gh_nodes,
        _ordinal_observed_weight,
        _ordinal_pieces,
    )

    d = _schiz().sort_values("id", kind="stable")
    y = d["impso"].to_numpy(int)
    X = d[["weeksqrt", "treatment", "interact"]].to_numpy(float)
    Z = np.column_stack([np.ones(len(d)), d["weeksqrt"]])
    gidx = pd.factorize(d["id"])[0]
    beta = np.array([-0.882966101550925, 0.0549107105027399, -1.69578820273602])
    kappa = np.array([-7.32619744936208, -3.42368020236142, -0.816234393525035])
    G = np.array(
        [[7.02771171871553, -1.51500246893229], [-1.51500246893229, 2.01169960420583]]
    )

    def cs(e: np.ndarray):
        return _ordinal_observed_weight(y, e, kappa), _ordinal_pieces(y, e, kappa)[1]

    def lv(e: np.ndarray) -> np.ndarray:
        m = e.shape[1]
        return _ordinal_pieces(np.repeat(y, m), e.ravel(), kappa)[3].reshape(-1, m)

    nodes, wts = _gh_nodes(5)
    J = int(gidx.max()) + 1
    ll = multi_aghq_loglik(
        X @ beta, Z, gidx, J, G, cs, lv, np.zeros((J, 2)), nodes, np.log(wts)
    )
    assert _rel(ll, -1662.9995350169288) < 1e-10


# ---------------------------------------------------------------------------
# Binary and ordinal links
# ---------------------------------------------------------------------------


def test_meoprobit_laplace_matches_clmm() -> None:
    # R: clmm(impso ~ weeksqrt + treatment + interact + (1|id),
    #         link = "probit", nAGQ = 1): logLik -1700.86585494;
    #    thresholds -3.3638402318990 -1.6359058957467 -0.4275638427581;
    #    weeksqrt -0.4601530457667 treatment -0.0526813212847
    #    interact -0.6701302728897; var(id) 1.21020609424.
    # Stata meoprobit ..., intmethod(laplace) stops at e(ll)
    # -1700.8658564469770, 1.5e-6 below.
    r = sp.meoprobit(_schiz(), "impso", ["weeksqrt", "treatment", "interact"], "id")
    assert r.link == "probit"
    assert _rel(r.log_likelihood, -1700.86585494) < 1e-10
    # Tolerance 2e-6 relative / 1e-6 absolute: clmm's optimum (gradTol on
    # its own scale); treatment is near zero, so its error is absolute.
    np.testing.assert_allclose(
        r.fixed_effects.values,
        [-0.4601530457667, -0.0526813212847, -0.6701302728897],
        rtol=2e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        r.thresholds.values,
        [-3.3638402318990, -1.6359058957467, -0.4275638427581],
        rtol=2e-6,
    )
    assert _rel(r.variance_components["var(_cons)"], 1.21020609424) < 2e-6


def test_meglm_link_refused_outside_binomial() -> None:
    d = _nested_binary()
    with pytest.raises(MethodIncompatibility):
        sp.meglm(d, "y", ["x"], "cl", family="poisson", link="probit")
    with pytest.raises(MethodIncompatibility):
        sp.meglm(d, "y", ["x"], "cl", family="binomial", link="cauchit")
    r = sp.meprobit(d, "y", ["x"], "cl")
    with pytest.raises(MethodIncompatibility):
        r.odds_ratios()


# ---------------------------------------------------------------------------
# xtpoisson, re (Cameron-Trivedi B2)
# ---------------------------------------------------------------------------


def test_xtpoisson_refuses_bad_counts() -> None:
    d = pd.read_csv(FIX / "xtp.csv")
    d.loc[0, "y"] = -1
    with pytest.raises(MethodIncompatibility):
        sp.xtpoisson(d, "y", ["x"], "id")
    with pytest.raises(MethodIncompatibility):
        sp.xtpoisson(
            pd.read_csv(FIX / "xtp.csv"), "y", ["x"], "id", offset="e", exposure="e"
        )


def test_xtpoisson_lr_test_is_chibar() -> None:
    # Stata: xtpoisson y x, re -> e(chi2_c) 71.140715403752 (chibar2(01)).
    r = sp.xtpoisson(pd.read_csv(FIX / "xtp.csv"), "y", ["x"], "id")
    lr = r.diagnostics["lr_test_alpha"]
    assert _rel(lr["chi2"], 71.140715403752) < 1e-7
    from scipy import stats

    assert _rel(lr["p"], 0.5 * stats.chi2.sf(71.140715403752, 1)) < 1e-6
