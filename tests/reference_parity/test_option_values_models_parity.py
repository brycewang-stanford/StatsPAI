"""Regression models: option values no earlier comparison used.

References: Stata 18 (``poisson``, ``nbreg``, the extended regressions,
``xtgee``; ``gologit2`` and ``robreg`` from SSC), R stats, mgcv, fixest,
robustbase and interflex, and formulas written out in base R
(``_fixtures/_generate_option_values_models_{Stata.do,R.R}``).
"""

from __future__ import annotations

import json
import pathlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(
    FIX / "option_values_models_Stata.csv", skipinitialspace=True, na_values="."
)
R = json.loads((FIX / "option_values_models_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "option_gaps_ldv.csv")
_wavy = D["yc"] + 2 * np.sin(2 * D["x1"])
D = D.assign(
    gy=np.exp(D["yc"] / 4),
    t=D.groupby("g").cumcount(),
    wavy=_wavy,
    wavy_bin=(_wavy > 1).astype(int),
    wavy_pos=np.exp(_wavy / 4),
    h=D["g"] // 4,
    week=(D.groupby("g").cumcount() + 1) % 7,
    lo2=D["lo"].where(D["sel"] == 1),
    hi2=D["hi"].where(D["sel"] == 1),
    ord2=D["ord"].where(D["sel"] == 1),
)
T = {"tol": 1e-12}


def _check(b, se, ref_b, ref_se, rtol=1e-8):
    b, ref_b, ref_se = (np.asarray(v, float) for v in (b, ref_b, ref_se))
    assert b.shape == ref_b.shape
    scale = np.maximum(np.abs(ref_b), ref_se)
    np.testing.assert_allclose(b / scale, ref_b / scale, rtol=0, atol=rtol)
    np.testing.assert_allclose(np.asarray(se, float), ref_se, rtol=rtol)


def _stata(key: str) -> pd.DataFrame:
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert len(ref) and "ERROR" not in ref.index
    ref = ref.drop(index="ll", errors="ignore")
    return ref[ref["se"] > 0]


# ------------------------------------------------------------------ counts
def test_poisson_outer_product_of_gradients():
    ref = _stata("poisson_opg").rename(index=lambda s: s.split(":")[-1])
    fit = sp.poisson("cnt ~ x1 + x2", D, robust="opg", **T)
    names = ["x1", "x2", "Intercept"]
    _check(fit.params[names], fit.std_errors[names], ref["b"], ref["se"], 1e-8)


@pytest.mark.parametrize("vce", ["oim", "robust", "cluster"])
@pytest.mark.parametrize("dispersion", ["mean", "constant"])
def test_pooled_negative_binomial_panel(dispersion, vce):
    """``xtnbreg(model='pooled')`` is ``nbreg`` on the stacked rows."""
    ref = _stata(f"nb_{dispersion}_{vce}").iloc[:3]
    how = {"cluster": "g"} if vce == "cluster" else {"robust": vce}
    fit = sp.xtnbreg(
        "cnt ~ x1 + x2", D, entity="g", model="pooled", dispersion=dispersion, **how
    )
    names = ["x1", "x2", "Intercept"]
    _check(fit.params[names], fit.std_errors[names], ref["b"], ref["se"], 1e-7)


# ---------------------------------------------------- extended regressions
OUTCOME = {
    "eregress": "yc",
    "eprobit": "bin",
    "eoprobit": "ord",
    "eintreg": "lo + hi",
}


def _stata_name(name: str) -> str:
    """Base levels ``0b.`` and ``0bn.``, factor-by-column terms ``#c.x``."""
    name = re.sub(r"(\d+)bn?\.", r"\1.", name)
    return name.replace("#c.", "#")


def _extended(fit, key, rtol=1e-6):
    ref = _stata(key).rename(index=_stata_name)
    assert set(ref.index) == set(fit.params.index)
    _check(fit.params[ref.index], fit.std_errors[ref.index], ref["b"], ref["se"], rtol)


@pytest.mark.parametrize("vce", ["robust", "cluster"])
@pytest.mark.parametrize("model", list(OUTCOME))
def test_extended_regression_sandwiches(model, vce):
    how = {"vce": "robust"} if vce == "robust" else {"vce": "cluster", "cluster": "g"}
    fit = getattr(sp, model)(
        f"{OUTCOME[model]} ~ x1", D, endogenous="w ~ x1 + z", **T, **how
    )
    _extended(fit, f"{model}_{vce}")


@pytest.mark.parametrize("model", list(OUTCOME))
def test_exogenous_treatment(model):
    fit = getattr(sp, model)(f"{OUTCOME[model]} ~ x1", D, extreat="bin2", **T)
    _extended(fit, f"{model}_extreat")


@pytest.mark.parametrize("model, y", [("eintreg", "lo2 + hi2"), ("eoprobit", "ord2")])
def test_selection(model, y):
    fit = getattr(sp, model)(f"{y} ~ x1", D, select="sel ~ x1 + z", **T)
    _extended(fit, f"{model}_select")


# --------------------------------------------- population-averaged models
GEE = {
    "gamma_log": ("gy", "gamma", "log"),
    "gamma_inverse": ("gy", "gamma", "inverse"),
    "gamma_identity": ("gy", "gamma", "identity"),
    "igaussian_log": ("gy", "inverse_gaussian", "log"),
    "igaussian_power2": ("gy", "inverse_gaussian", "power(-2)"),
    "poisson_sqrt": ("cnt", "poisson", "sqrt"),
    "gaussian_log": ("gy", "gaussian", "log"),
    "gaussian_inverse": ("gy", "gaussian", "inverse"),
    "gaussian_power3": ("gy", "gaussian", "power(0.3)"),
    "binomial_logit": ("bin", "binomial", "logit"),
    "binomial_probit": ("bin", "binomial", "probit"),
    "binomial_cloglog": ("bin", "binomial", "cloglog"),
    "binomial_loglog": ("bin", "binomial", "loglog"),
}


@pytest.mark.parametrize("vce", ["model", "robust"])
@pytest.mark.parametrize("case", list(GEE))
def test_gee_families_and_links(case, vce):
    y, family, link = GEE[case]
    ref = _stata(f"gee_{case}_{'robust' if vce == 'robust' else 'conventional'}")
    # xtgee holds the scale of these two families at one
    known = {"scale": 1.0} if family in ("binomial", "poisson") else {}
    fit = sp.gee(
        f"{y} ~ x1 + x2",
        D,
        id="g",
        family=family,
        link=link,
        corstr="exchangeable",
        vce=vce,
        dof_correction=False,
        ssc="stata",
        **known,
        **T,
    )
    names = ["x1", "x2", "Intercept"]
    # the reference models 1 - y with the complementary log-log link
    sign = -1 if link == "loglog" else 1
    _check(sign * fit.params[names], fit.std_errors[names], ref["b"], ref["se"])


@pytest.mark.parametrize("vce", ["model", "robust"])
def test_gee_cauchy_link(vce):
    ref = R["gee_cauchit"]
    fit = sp.gee(
        "bin ~ x1 + x2",
        D,
        id="g",
        family="binomial",
        link="cauchit",
        corstr="exchangeable",
        vce=vce,
        dof_correction=False,
        **T,
    )
    _check(fit.params, fit.std_errors, ref["b"], ref[vce], 1e-9)


# ------------------------------------------------------- quasi-likelihood
@pytest.mark.parametrize("link", list(R["quasi"]))
def test_custom_family_default_link(link):
    ref = R["quasi"][link]
    share = link in ("cauchit", "cloglog", "probit", "logit", "loglog")
    family = sp.custom_family(
        (lambda m: m * (1 - m)) if share else (lambda m: m),
        bounds=(0, 1 if share else None),
        default_link={"power": "power(0.3)", "1/mu^2": "power(-2)"}.get(link, link),
    )
    fit = sp.glm(
        f"{'prop' if share else 'gy'} ~ x1 + x2",
        D,
        family=family,
        information="expected",
        tol=1e-14,
        maxiter=500,
    )
    _check(fit.params, fit.std_errors, ref["b"], ref["se"])


# -------------------------------------------------------- additive models
@pytest.mark.parametrize("case", list(R["gam"]))
def test_gam_links_and_basis_dimension(case):
    ref = R["gam"][case]
    assert ref["edf"] > 5  # the smooth bends: not the linear limit
    if case == "loglog":
        f, kw = "wavy_bin ~ s(x1, k=8) + x2", dict(family="binomial", link="loglog")
    elif case == "power":
        f, kw = "wavy_pos ~ s(x1, k=8) + x2", dict(family="gamma", link="power(0.3)")
    else:
        f, kw = "wavy ~ s(x1) + x2", dict(k=int(case[1:]))
    fit = sp.gam(f, D, **kw)
    got = [fit.params["x2"], fit.edf, fit.deviance]
    np.testing.assert_allclose(got, [ref["coef"], ref["edf"], ref["dev"]], rtol=1e-8)


# ------------------------------------------------------- least squares
@pytest.mark.parametrize("method", ["aic", "bic"])
def test_smoothed_information_criteria(method):
    ref = R["average"][method.upper()]
    forms = ["yc ~ x1", "yc ~ x1 + x2", "yc ~ x1 + x2 + z", "yc ~ x2 + z"]
    fit = sp.model_average(forms, D, method=method)
    np.testing.assert_allclose(fit.weights, ref["weights"], rtol=1e-10)
    names = list(ref["coef"])
    np.testing.assert_allclose(fit.params[names], list(ref["coef"].values()), rtol=1e-9)


@pytest.mark.parametrize("vce", ["hc2", "hc3"])
def test_leverage_corrections_with_constraints(vce):
    ref = R["constrained"][vce]
    fit = sp.cnsreg("yc ~ x1 + x2 + z", D, "x1 + x2 = 1", vce=vce)
    names = ["x1", "x2", "z", "Intercept"]
    _check(fit.params[names], fit.std_errors[names], ref["b"], ref["se"], 1e-11)


@pytest.mark.parametrize("vce", ["hc2", "hc3"])
def test_leverage_corrections_with_a_threshold(vce):
    """Two regressions in R; intercept and slope above are sums here."""
    ref = R["threshold"]
    fit = sp.threshold("yb ~ x1", D, "z", vce=vce)
    names = ["Intercept", "x1", "above", "above:x1"]
    A = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]])
    V = np.asarray(fit.vcov().loc[names, names], float)
    se = np.sqrt(np.diag(A @ V @ A.T))
    _check(A @ fit.params[names], se, ref["b"], ref[vce], 1e-11)


@pytest.mark.parametrize("coverage", [0.5, 0.75])
def test_least_trimmed_squares_before_reweighting(coverage):
    ref = R["lts"][f"alpha{coverage}"]
    fit = sp.ltsreg(
        "yc ~ x1 + x2",
        D[:60],
        coverage=coverage,
        reweight=False,
        small_sample=False,
        n_resample=5000,
    )
    assert fit.model_info["h"] == ref["h"]
    np.testing.assert_allclose(fit.params, ref["raw"], rtol=1e-10)
    assert fit.model_info["raw_scale"] == pytest.approx(ref["raw_scale"], rel=1e-12)


@pytest.mark.parametrize("method", ["s", "mm"])
def test_breakdown_point(method):
    ref = _stata(f"robreg_{method}25")
    fit = sp.robreg("yc ~ x1 + x2", D, method=method, breakdown=0.25)
    ref = ref.loc[[f"{method.upper()}:{v}" for v in ("x1", "x2", "_cons")]]
    names = ["x1", "x2", "Intercept"]
    _check(fit.params[names], fit.std_errors[names], ref["b"], ref["se"], 1e-7)


@pytest.mark.parametrize("pl", [False, True])
def test_generalised_ordered_logit_clustered(pl):
    ref = _stata("gologit_pl_cluster" if pl else "gologit_cluster")
    fit = sp.gologit(D, "ord", ["x1", "x2"], cluster="g", pl=["x2"] if pl else None)
    b, se = fit.params[ref.index], fit.std_errors[ref.index]
    _check(b, se, ref["b"], ref["se"], 1e-6)


# --------------------------------------------------- binning estimator
IFX = pd.read_csv(FIX / "option_gaps_panel_ifx.csv")
BINS = {
    "nbins2": {"nbins": 2},
    "nbins4": {"nbins": 4},
    "cutoffs": {"cutoffs": [-0.5, 0.25, 1]},
}


def _bins(**kw):
    return sp.interflex(IFX, "y2", "d2", "x", ["z"], treat_type="discrete", **kw)


@pytest.mark.parametrize("case", list(BINS))
def test_interflex_bins(case):
    fit = _bins(**BINS[case])
    got = fit.detail[["x", "me", "se"]].to_numpy(float)
    np.testing.assert_allclose(got, R["interflex"][case]["est"], rtol=1e-11)
    quiet = _bins(wald=False, **BINS[case])
    pd.testing.assert_frame_equal(quiet.detail, fit.detail)
    assert "p_wald" not in quiet.model_info["tests"]


def test_interflex_test_of_linearity():
    ref = R["interflex"]["wald4"]["plain"]
    for law, p in (("chisq", ref[2]), ("F", ref[3])):
        fit = _bins(nbins=4, wald_full_moderate=False, wald_test=law)
        t = fit.model_info["tests"]
        got = [t["wald_stat"], t["df"], t["p_wald"], t["p_lr"]]
        np.testing.assert_allclose(got, [ref[0], ref[1], p, ref[4]], rtol=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason="wald_full_moderate=True adds the covariate terms to the binned model "
    "only (18 restrictions); interflex 1.4.0 has them in both (12). The committed "
    "Track A module 87 records the other test, so the fix waits for a decision.",
)
def test_interflex_test_of_linearity_with_moderated_covariates():
    ref = R["interflex"]["wald4"]["moderated"]
    t = _bins(nbins=4, wald_full_moderate=True).model_info["tests"]
    np.testing.assert_allclose([t["df"], t["p_wald"]], [ref[1], ref[2]], rtol=1e-10)


# ------------------------------------------- small-sample switches (fixest)
@pytest.mark.parametrize("vcov", ["iid", "hetero", "one", "two"])
@pytest.mark.parametrize("model", ["feols", "fepois", "feglm"])
def test_small_sample_switches(model, vcov):
    """All 24 combinations of ``ssc()``, at the default tolerances."""
    how = {"one": {"CRV1": "h"}, "two": {"CRV1": "h+week"}}.get(vcov, vcov)
    cells = {k: v for k, v in R["ssc"][model].items() if k.split()[0] == vcov}
    assert len(cells) == 24
    for key, ref in cells.items():
        _, k_adj, k_fixef, g_adj, g_df = key.split()
        switches = dict(
            k_adj=k_adj == "TRUE", k_fixef=k_fixef, G_adj=g_adj == "TRUE", G_df=g_df
        )
        if model == "feols":
            fit = sp.feols("yc ~ x1 + x2 | g", D, vcov=how, ssc=switches)
        elif model == "fepois":
            fit = sp.fepois("cnt ~ x1 + x2 | g", D, vcov=how, ssc=switches)
        else:
            fit = sp.feglm(
                "bin ~ x1 + x2 | h", D, family="logit", vcov=how, ssc=switches
            )
        np.testing.assert_allclose(
            fit.std_errors[["x1", "x2"]], ref, rtol=1e-6, err_msg=key
        )


@pytest.mark.parametrize(
    "options,cell",
    [
        ({"robust": "hc0"}, "hetero FALSE nonnested FALSE min"),
        ({"vce": "hc0"}, "hetero FALSE nonnested FALSE min"),
        ({"ssc": "none"}, "hetero FALSE nonnested FALSE min"),
        ({"vce": "hc1", "ssc": "fixest"}, "hetero TRUE full TRUE min"),
        ({"ssc": "fixest"}, "hetero TRUE full TRUE min"),
        ({"robust": "nonrobust"}, "iid FALSE nonnested FALSE min"),
        ({"cluster": "h"}, "one FALSE nonnested TRUE min"),
        ({"cluster": ["h", "week"]}, "two FALSE nonnested TRUE min"),
    ],
    ids=str,
)
def test_ppmlhdfe_words_are_fixest_cells(options, cell):
    fit = sp.ppmlhdfe("cnt ~ x1 + x2 | g", D, tol=1e-12, **options)
    ref = R["ssc"]["fepois"][cell]
    np.testing.assert_allclose(fit.std_errors[["x1", "x2"]], ref, rtol=1e-6)


def test_ppmlhdfe_separation_words():
    """Dropping the separated rows moves ``N`` but not the slopes."""
    d = D.assign(cnt=D["cnt"].where(D["g"] > D["g"].min(), 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {
            how: sp.ppmlhdfe("cnt ~ x1 + x2 | g", d, separation=how, tol=1e-12)
            for how in (True, "drop", "warn", False)
        }
    np.testing.assert_array_equal(fits[True].params, fits["drop"].params)
    np.testing.assert_array_equal(fits[True].std_errors, fits["drop"].std_errors)
    gone = int((d["g"] == d["g"].min()).sum())
    assert fits["drop"].model_info["n_separated"] == gone
    np.testing.assert_array_equal(fits["warn"].params, fits[False].params)
    names = ["x1", "x2"]
    np.testing.assert_allclose(
        fits["warn"].params[names], fits["drop"].params[names], rtol=1e-6
    )


@pytest.mark.parametrize("weights_as", ["analytic", "sampling"])
@pytest.mark.parametrize("vce", ["ols", "robust"])
def test_nls_weight_words_on_a_linear_function(weights_as, vce):
    """A linear mean is weighted least squares, which ``sp.regress`` runs
    (checked against Stata ``regress [aw=]`` and ``[pw=]``)."""
    fit = sp.nls("yc ~ {a} + {b=1}*x1", D, weights="pw", weights_as=weights_as, vce=vce)
    ols = "robust" if weights_as == "sampling" else "nonrobust"
    ref = sp.regress(
        "yc ~ x1",
        D,
        weights="pw",
        weights_as=weights_as,
        vce="robust" if vce == "robust" else ols,
    )
    _check(fit.params, fit.std_errors, ref.params, ref.std_errors)


@pytest.mark.parametrize("vcov", ["iid", "hetero", {"CRV1": "g"}])
def test_feols_lean_drops_no_number(vcov):
    lean, full = (
        sp.feols("yc ~ x1 + x2 | h", D, vcov=vcov, lean=v) for v in (True, False)
    )
    _check(lean.params, lean.std_errors, full.params, full.std_errors, 1e-14)


# ------------------------------------------------- reference distribution
SELECT = {"select": "sel", "z": ["x1", "x2", "z"], "method": "mle"}
LIMITED = {
    "tobit": lambda **k: sp.tobit(D, "tob", ["x1", "x2"], ll=0, **k),
    "heckman": lambda **k: sp.heckman(D, "ysel", ["x1", "x2"], **SELECT, **k),
    "ivreg": lambda **k: sp.ivreg("yc ~ x1 + (w ~ z)", D, **k),
}


@pytest.mark.parametrize("model", list(LIMITED))
def test_normal_reference_distribution(model):
    """``crit_dist='normal'`` changes the law, not the estimates."""
    fit, plain = LIMITED[model](crit_dist="normal"), LIMITED[model]()
    np.testing.assert_array_equal(fit.params, plain.params)
    np.testing.assert_array_equal(fit.std_errors, plain.std_errors)
    z = np.abs(fit.params / fit.std_errors)
    tested = np.isfinite(plain.pvalues)  # no test of sigma = 0
    assert tested.sum() >= 3
    np.testing.assert_allclose(
        fit.pvalues[tested], 2 * stats.norm.sf(z)[tested], rtol=1e-10
    )
    low, high = (np.asarray(v, float) for v in np.asarray(fit.conf_int()).T)
    half = stats.norm.ppf(0.975) * np.asarray(fit.std_errors)
    np.testing.assert_allclose((high - low) / 2, half, rtol=1e-10)
