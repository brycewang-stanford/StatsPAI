"""R side of the moment estimators, two-step corrections and nlsur.

Reference: gmm ``gmm``, momentfit ``gmmFit``, systemfit ``systemfit``,
ivreg ``ivreg``; the just-identified estimators stack their moments, solve
them with numDeriv Jacobians and take the sandwich.
``_fixtures/_generate_side_s3_moments.R`` writes ``side_s3_moments_R.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_moments_R.json").read_text(encoding="utf-8"))


def read(name):
    return pd.read_csv(FIX / name)


def close(ours, ref, rtol=1e-6, atol=0.0):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def compare(fit, ref, names, se="se", factor=1.0):
    """The reference may hold nuisance parameters first."""
    k = len(names)
    b, s = np.array(ref["b"], float)[-k:], np.array(ref[se], float)[-k:] * factor
    close(fit.params[names] / s, b / s, rtol=0, atol=1e-6)
    close(fit.std_errors[names], s)


def test_cfregress_matches_stacked_moments():
    d, ref = read("pc_regression_cf.csv"), R["cfregress"]
    names = ["x", "d1", "d2", "_cons", "cf_d1", "cf_d2"]
    kw = dict(exog=["x"], endog={"d1": ["z1", "z2"], "d2": ["z3"]})
    compare(sp.cfregress(d, "y", **kw), ref, names)
    # no G / (G - 1), like the reference
    compare(
        sp.cfregress(d, "y", vce="cluster", cluster="cl", **kw),
        ref,
        names,
        "se_cluster0",
    )


def _two_step(fn, ref, x):
    fit = fn()
    names = [fit.params.index[0], x, "z"]
    compare(fit, ref, names)
    G = ref["G"]
    compare(fn(cluster="g"), ref, names, "se_cluster0", np.sqrt(G / (G - 1)))


@pytest.mark.parametrize(
    "y, family",
    [("count", "poisson"), ("bin", "logit"), ("lin", "gaussian"), ("pos", "gamma")],
)
def test_qvf_matches_stacked_moments(y, family):
    d = read("mismeasured.csv")

    def fn(**kw):
        return sp.qvf(
            f"{y} ~ w1 + z", d, endog="w1", instruments=["w2", "v"], family=family, **kw
        )

    _two_step(fn, R["qvf"][y], "w1")


@pytest.mark.parametrize(
    "y, family", [("count", "poisson"), ("bin", "logit"), ("lin", "gaussian")]
)
def test_rcal_matches_stacked_moments(y, family):
    d = read("mismeasured.csv")

    def fn(**kw):
        ws = {"xt": ["w1", "w2", "w3"]}
        return sp.rcal(f"{y} ~ xt + z", d, measurements=ws, family=family, **kw)

    _two_step(fn, R["rcal"][y], "xt")


def test_pglm_matches_the_estimating_equations():
    d = read("costs.csv")
    names = ["_cons", "x1", "x2", "/lambda", "/theta1", "/theta2"]
    compare(sp.pglm("cost ~ x1 + x2", d), R["pglm"]["plain"], names)
    compare(sp.pglm("cost ~ x1 + x2", d, weights="w"), R["pglm"]["weighted"], names)
    G = R["pglm"]["plain"]["G"]
    clustered = sp.pglm("cost ~ x1 + x2", d, cluster="grp")
    compare(clustered, R["pglm"]["plain"], names, "se_cluster0", np.sqrt(G / (G - 1)))


@pytest.mark.parametrize("errors", ["additive", "multiplicative"])
def test_ivpoisson_matches_gmm(errors):
    """Package gmm minimises the criterion with optim and stops up to 3e-5
    standard errors away; the same two-step and iterated estimators with
    Gauss-Newton steps in R are the reference at 1e-6."""
    d, ref = read("ivpoisson_data.csv"), R["ivpoisson"][errors]
    names = ["w", "x1", "x2", "_cons"]

    def fn(**kw):
        return sp.ivpoisson(
            d, y="y", x=["x1", "x2"], endog="w", instruments=["z1", "z2"],
            errors=errors, **kw,
        )  # fmt: skip

    for key, kw in (
        ("twostep", {}),
        ("igmm", {"method": "igmm"}),
        ("cluster", {"cluster": "clust"}),
    ):
        fit, fine = fn(**kw), ref["fine"][key]
        compare(fit, fine, names)
        close(fit.model_info["j_stat"], fine["J"])
        if key in ref:
            pkg = {k: np.array(ref[key][k]) for k in ("b", "se")}
            assert np.max(np.abs(fit.params[names] - pkg["b"]) / pkg["se"]) < 1e-4
            assert fit.std_errors[names].tolist() == pytest.approx(pkg["se"], rel=1e-5)


EQ = {
    "a": ("y1", ["x1"], ["p"], ["z1", "z2"]),
    "b": ("y2", ["x2", "x1"], ["p"], ["z2", "z3"]),
}


def test_gmm_system_matches_momentfit_and_systemfit():
    d, ref = read("gmm_system_data.csv"), R["gmm_system"]
    names = [f"a:{v}" for v in ("Intercept", "x1", "p")]
    names += [f"b:{v}" for v in ("Intercept", "x2", "x1", "p")]
    # iterated GMM: gmmFit(type = "iter")
    fit = sp.gmm_system(EQ, d, method="iterative", vce="unadjusted", tol=1e-13)
    compare(fit, ref["igmm"], names)
    close(fit.j_stat, ref["igmm"]["J"])
    # two steps, robust weight: gmmFit(type = "twostep") for the estimates
    fit = sp.gmm_system(EQ, d)
    close(fit.params[names], ref["momentfit"]["b"], rtol=1e-8)
    compare(fit, ref["robust"], names)
    close(fit.j_stat, ref["robust"]["J"])
    # homoskedastic weight: systemfit(method3sls = "GMM")
    compare(sp.gmm_system(EQ, d, wmatrix="unadjusted"), ref["iid"], names)
    fit = sp.gmm_system(EQ, d, wmatrix="cluster", cluster="g")
    compare(fit, ref["cluster"], names)
    close(fit.j_stat, ref["cluster"]["J"])


@pytest.mark.parametrize(
    "key, ends, orthog, vce",
    [
        ("iid_z4", "d1", "z4", "iid"),
        ("rob_z4", "d1", "z4", "robust"),
        ("cl_z3z4", "d1", ["z3", "z4"], "cluster"),
        ("iid_x1", "d1", "x1", "iid"),
        ("rob2_z4x1", "d1 + d2", ["z4", "x1"], "robust"),
    ],
)
def test_c_statistic_matches_two_j_statistics(key, ends, orthog, vce):
    d, ref = read("ivdiag_syn.csv"), R["c_statistic"][key]
    fit = sp.iv(f"y ~ x1 + x2 + ({ends} ~ z1 + z2 + z3 + z4)", data=d)
    cluster = "g" if vce == "cluster" else None
    got = sp.c_statistic(fit, orthog, vce=vce, cluster=cluster, data=d)
    keys = ("statistic", "pvalue", "j_full")
    close([got[k] for k in keys], [ref[k] for k in ("C", "p", "J")])
    if "sargan" in ref:  # summary(ivreg)
        close(got["j_full"], ref["sargan"])


SYSTEMS = {
    "exp": (
        ["k1 ~ exp({a: x z _cons})", "k2 ~ exp({b: x _cons})"],
        ["a_x", "a_z", "a_cons", "b_x", "b_cons"],
    ),
    "shared": (["cost ~ {a=1}*exp({c}*x)", "visits ~ {d} + {c}*x"], ["a", "c", "d"]),
}


@pytest.mark.parametrize("method", ["fgnls", "ifgnls"])
@pytest.mark.parametrize("system", ["exp", "shared"])
def test_nlsur_matches_r(system, method):
    d, (formulas, names) = read("latent_models.csv"), SYSTEMS[system]
    ref = R["nlsur"][system][method]
    fit = sp.nlsur(formulas, d, method=method)
    compare(fit, ref, names)
    close(fit.sigma, ref["Sigma"])
    compare(sp.nlsur(formulas, d, method=method, vce="robust"), ref, names, "se_robust")
    # ours, like Stata's, has a further (N - 1) / (N - k) with clusters,
    # N the number of observations times equations
    clustered = sp.nlsur(formulas, d, method=method, cluster="g")
    n, k = len(d), len(names)
    compare(clustered, ref, names, "se_cluster", np.sqrt((n - 1) / (n - k)))
