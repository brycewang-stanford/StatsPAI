"""R side of the limited dependent variable and extended regression models.

Reference: glmx ``hetglm``, crch ``crch``, sampleSelection ``treatReg`` and
``selection``, GJRM ``gjrm``, flexsurv ``flexsurvreg``, and the same
likelihoods written with R's normal and bivariate normal probabilities
(``pbivnorm``, ``mvtnorm`` TVPACK).
``_fixtures/_generate_side_s3_ldv.R`` writes ``side_s3_ldv_R.json``.

``pkg`` holds a package's own numbers. ``ml`` holds the maximum of the
likelihood found by Newton steps, with standard errors from the observed
information, robust (``n / (n - 1)``) and clustered (``G / (G - 1)``):
the packages stop their optimisers up to 3e-3 standard errors early, and
glmx reports expected information. Estimates are compared in standard errors
(1e-6 of one), standard errors at 1e-6 relative, log-likelihoods at 1e-10.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_ldv_R.json").read_text(encoding="utf-8"))


def read(name):
    return pd.read_csv(FIX / name)


def close(ours, ref, rtol=1e-6, atol=0.0):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def compare(fit, ref, names, se="se", scale=1.0):
    """``scale``: our parameter over R's (2 for a log variance)."""
    b, s = np.array(ref["b"]) * scale, np.array(ref[se]) * scale
    close(fit.params[names] / s, b / s, rtol=0, atol=1e-6)
    close(fit.std_errors[names], s)


def loglik(fit):
    if hasattr(fit, "loglik"):
        return fit.loglik
    for box in (fit.diagnostics, fit.model_info):
        for key in ("log_likelihood", "loglik", "ll"):
            if box.get(key) is not None:
                return box[key]
    raise AssertionError("no log-likelihood")


def three_ways(fn, ref, names, cluster, robust=("vce", "robust"), scale=1.0):
    """Observed information, robust and clustered."""
    fit = fn()
    compare(fit, ref, names, scale=scale)
    close(loglik(fit), ref["ll"], rtol=1e-10)
    compare(fn(**{robust[0]: robust[1]}), ref, names, "se_robust", scale)
    compare(fn(cluster=cluster), ref, names, "se_cluster", scale)
    return fit


def test_hetprobit_matches_hetglm():
    d, ref = read("pc_regression_ldv.csv"), R["hetprobit"]
    names = ["Intercept", "x1", "x2", "lnsigma:z"]

    def fn(**kw):
        return sp.hetprobit(d, y="yb", x=["x1", "x2"], het=["z"], **kw)

    fit = three_ways(fn, ref["ml"], names, "g")
    close(loglik(fit), ref["pkg"]["ll"], rtol=1e-10)
    # hetglm's own estimates, where its optimiser stopped
    gap = fit.params[names].to_numpy() - ref["pkg"]["b"]
    assert np.max(np.abs(gap) / ref["pkg"]["se"]) < 1e-4


def test_hetregress_matches_crch():
    """crch models the log standard deviation, we the log variance."""
    d, ref = read("pc_regression_ldv.csv"), R["hetregress"]
    names = ["Intercept", "x1", "x2", "lnsigma2:Intercept", "lnsigma2:z"]
    scale = np.array([1, 1, 1, 2, 2])

    def fn(**kw):
        return sp.hetregress(d, y="y", x=["x1", "x2"], het=["z"], **kw)

    fit = three_ways(fn, ref["ml"], names, "g", scale=scale)
    close(loglik(fit), ref["pkg"]["ll"], rtol=1e-10)
    two, r = fn(method="twostep"), ref["twostep"]
    close(two.params[names], r["b"] + r["g"])
    close(two.std_errors[names], r["se"] + r["gse"])


def test_etregress_matches_treatreg():
    d, ref = read("etregress_data.csv"), R["etregress"]
    sel = ["union:Intercept", "union:father_union", "union:region"]
    out = ["Intercept", "experience", "education", "union"]

    def fn(**kw):
        return sp.etregress(
            d,
            y="wage",
            x=["experience", "education"],
            treatment="union",
            z=["father_union", "region"],
            **kw,
        )

    names = sel + out + ["lnsigma", "athrho"]
    fit = three_ways(fn, ref["ml"], names, "clust", ("robust", "robust"))
    close(loglik(fit), ref["pkg"]["ll"], rtol=1e-10)
    pkg = {k: np.array(ref["pkg"][k]) for k in ("b", "se")}
    close((fit.params[sel + out] - pkg["b"][:7]) / pkg["se"][:7], 0, 0, 1e-5)
    close(fit.std_errors[sel + out], pkg["se"][:7], rtol=1e-5)
    two, r = fn(method="twostep"), ref["twostep"]
    close(two.params[out + ["hazard:lambda"]], r["b"])
    close(two.std_errors[out + ["hazard:lambda"]], r["se"])
    close([two.diagnostics["rho"], two.diagnostics["sigma"]], [r["rho"], r["sigma"]])


_IV = dict(x=["x1", "x2"], endog="w1", instruments=["z1", "z2"])


def _iv_names(y):
    main = [f"{y}:{v}" for v in ("Intercept", "w1", "x1", "x2")]
    return main + [f"w1:{v}" for v in ("Intercept", "x1", "x2", "z1", "z2")]


def test_ivprobit_matches_gjrm():
    d, ref = read("ivprobit_ivtobit_data.csv"), R["ivprobit"]
    names = _iv_names("d") + ["/lnsigma2", "/athrho2_1"]

    def fn(**kw):
        return sp.ivprobit(d, y="d", **_IV, **kw)

    fit = three_ways(fn, ref["ml"], names, "clust")
    close(loglik(fit), ref["pkg"]["ll"], rtol=1e-10)
    pkg = {k: np.array(ref["pkg"][k]) for k in ("b", "se")}
    close((fit.params[names[:9]] - pkg["b"]) / pkg["se"], 0, 0, 1e-5)
    two = fn(method="twostep")
    compare(two, ref["newey"], ["w1", "x1", "x2", "Intercept"])


def test_ivtobit_matches_r_likelihood():
    d, ref = read("ivprobit_ivtobit_data.csv"), R["ivtobit"]
    names = _iv_names("yc") + ["/lnsigma2", "/lnsigma1", "/athrho2_1"]

    def fn(**kw):
        return sp.ivtobit(d, y="yc", **_IV, **kw)

    three_ways(fn, ref["ml"], names, "clust")
    two = fn(method="twostep")
    compare(two, ref["newey"], ["w1", "x1", "x2", "Intercept"])


W = {"endogenous": "w ~ x1 + z1"}
S = {"select": "s ~ x2 + z3"}
T = {"entreat": "t ~ x1 + z2"}
_W = ["w:_cons", "w:x1", "w:z1", "/var(e.w)"]
_T = ["t:_cons", "t:x1", "t:z2"]
_S = ["s:_cons", "s:x2", "s:z3"]


def _x(y, *extra):
    return [f"{y}:{v}" for v in ("_cons", "x1", "x2", *extra)]


def _by(y):
    return [f"{y}:{k}.t{v}" for k in (0, 1) for v in ("", "#x1", "#x2")]


ERM = {
    "reg_endog": (
        "eregress", "ya ~ x1 + x2", W,
        _x("ya", "w") + _W + ["/var(e.ya)", "/corr(e.w,e.ya)"],
    ),
    "reg_entreat": (
        "eregress", "yb ~ x1 + x2", T,
        _by("yb") + _T + ["/var(e.yb)", "/corr(e.t,e.yb)"],
    ),
    "reg_entreat_po": (
        "eregress", "yb ~ x1 + x2", {**T, "povariance": True, "pocorrelation": True},
        _by("yb")
        + _T
        + [f"/{k}#{j}.t" for k in ("var(e.yb)", "corr(e.t,e.yb)") for j in (0, 1)],
    ),
    "reg_select": (
        "eregress", "ysel ~ x1 + x2", S,
        _x("ysel") + _S + ["/var(e.ysel)", "/corr(e.s,e.ysel)"],
    ),
    "pro_endog": (
        "eprobit", "p1 ~ x1 + x2", W, _x("p1", "w") + _W + ["/corr(e.w,e.p1)"],
    ),
    "pro_endog_probit": (
        "eprobit", "p2 ~ x1 + x2",
        {"endogenous": "t ~ x1 + z2", "endogenous_kind": "probit"},
        _x("p2", "t") + _T + ["/corr(e.t,e.p2)"],
    ),
    "pro_select": (
        "eprobit", "p1s ~ x1 + x2", S, _x("p1s") + _S + ["/corr(e.s,e.p1s)"],
    ),
    "opr_endog": (
        "eoprobit", "o1 ~ x1 + x2", W,
        ["o1:x1", "o1:x2", "o1:w"] + _W + ["/o1:cut1", "/o1:cut2", "/corr(e.w,e.o1)"],
    ),
    "opr_entreat": (
        "eoprobit", "o2 ~ x1 + x2", {**T, "interact": False},
        ["o2:x1", "o2:x2", "o2:1.t"] + _T + ["/o2:cut1", "/o2:cut2", "/corr(e.t,e.o2)"],
    ),
    "int_endog": (
        "eintreg", "lo + hi ~ x1 + x2", W,
        _x("lo", "w") + _W + ["/var(e.lo)", "/corr(e.w,e.lo)"],
    ),
    "int_entreat": (
        "eintreg", "lo + hi ~ x1 + x2", T,
        _by("lo") + _T + ["/var(e.lo)", "/corr(e.t,e.lo)"],
    ),
}  # fmt: skip


def _erm(prefix, call):
    d = read("erm.csv")
    for key, (command, formula, options, names) in ERM.items():
        if key.startswith(prefix):
            ref = R["erm"][key]

            def fn(**kw):
                return call(formula, d, **options, **kw)

            fit = three_ways(fn, ref, names, "g")
            if "pkg" in ref:  # sampleSelection or GJRM on the same model
                close(fit.loglik, ref["pkg"]["ll"], rtol=1e-7)


def test_eregress_matches_r():
    _erm("reg", lambda *a, **k: sp.eregress(*a, **k))


def test_eprobit_matches_r():
    _erm("pro", lambda *a, **k: sp.eprobit(*a, **k))


def test_eoprobit_matches_r():
    _erm("opr", lambda *a, **k: sp.eoprobit(*a, **k))


def test_eintreg_matches_r():
    _erm("int", lambda *a, **k: sp.eintreg(*a, **k))


@pytest.mark.parametrize("equations", [2, 3])
def test_mvprobit_matches_r(equations):
    """GJRM for two equations; the trivariate normal probabilities of
    mvtnorm's TVPACK for three."""
    d = read("b7_mvp.csv")
    eqs = ["y1 ~ x", "y2 ~ x + z", "y3 ~ z"][:equations]
    ref = R["mvprobit"]["two" if equations == 2 else "three"]

    def fn(**kw):
        return sp.mvprobit(eqs, d, **kw)

    names = list(fn().params.index)
    if equations == 2:
        assert names[-1] == "atanhrho_21"
    three_ways(fn, ref, names, "g")


@pytest.mark.parametrize("case, scale", [("plain", None), ("scale", "x1")])
def test_gengam_matches_flexsurv(case, scale):
    """flexsurv's Q is our kappa. Its log-likelihood is that of the outcome,
    ours (and streg's) that of its logarithm: they differ by sum(log y)."""
    d, ref = read("costs.csv"), R["gengam"][case]
    names = ["_cons", "x1", "x2", "log(sigma):_cons"]
    names += ["log(sigma):x1"] * (scale is not None) + ["kappa:_cons"]
    fit = sp.gengam("spend ~ x1 + x2", d, scale=scale)
    compare(fit, ref, names)
    jacobian = np.log(d["spend"]).sum()
    close(fit.loglik - jacobian, ref["ll"], rtol=1e-10)
    close(fit.loglik - jacobian, ref["pkg"]["ll"], rtol=1e-9)
    rob = sp.gengam("spend ~ x1 + x2", d, scale=scale, vce="robust")
    compare(rob, ref, names, "se_robust")
    clu = sp.gengam("spend ~ x1 + x2", d, scale=scale, cluster="grp")
    compare(clu, ref, names, "se_cluster")
