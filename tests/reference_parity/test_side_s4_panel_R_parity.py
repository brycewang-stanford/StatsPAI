"""Panel and mixed-model functions vs R.

These functions were compared with Stata only. R side:
``_fixtures/_generate_side_s4_panel.R`` -- ``lme4``, ``survival::clogit``,
``plm``, ``pdynmc``, ``censReg``, ``PanelSelect``, ``xtsum`` and base R.
Tolerance 1e-9 relative unless a line says otherwise; the likelihood models
are compared where the quadrature has converged on both sides.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s4_panel_R.csv", index_col="key")["value"]
PS = pd.read_csv(FIX / "panel_stata_data.csv")
XT = pd.read_csv(FIX / "panel_xt_tools.csv")
BAL = XT[XT["bal"] == 1]


def vec(key):
    n = sum(k.startswith(key + "[") for k in S.index)
    assert n, key
    return S[[f"{key}[{i}]" for i in range(n)]].to_numpy(copy=True)


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


# ------------------------------------------------ random-intercept binaries
def test_mecloglog():
    d = pd.read_csv(FIX / "glmm_multilevel_data.csv")
    r = sp.mecloglog(d, "ybin", ["x", "grp"], "cl", nAGQ=25)
    b, se = vec("cloglog.b"), vec("cloglog.se")
    names = ["Intercept", "x", "grp"]
    close(r.log_likelihood, S["cloglog.ll"])
    close(r.params[names], b[1:], rtol=1e-6)
    close(r.bse[names], se[1:], rtol=1e-6)
    close(np.sqrt(r.variance_components["var(_cons)"]), b[0], rtol=1e-6)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_panel_random_effects(link):
    f = {"logit": sp.panel_logit, "probit": sp.panel_probit}[link]
    r = f(PS, y="ybin", x=["x1", "x2"], id="id", time="t", method="re", n_quadrature=25)
    b, se = vec(f"{link}.b"), vec(f"{link}.se")
    names = ["_cons", "x1", "x2"]
    close(r.model_info["log_likelihood"], S[f"{link}.ll"])
    close(r.params[names], b[1:], rtol=1e-6)
    close(r.std_errors[names], se[1:], rtol=1e-6)
    close([r.model_info["sigma_u"], r.model_info["se_sigma_u"]], [b[0], se[0]], 1e-6)


def test_panel_logit_conditional():
    r = sp.panel_logit(PS, y="ybin", x=["x1", "x2"], id="id", time="t", method="fe")
    close(r.params[["x1", "x2"]], vec("clogit.b"))
    close(r.std_errors[["x1", "x2"]], vec("clogit.se"))
    close(r.model_info["log_likelihood"], S["clogit.ll"])


def test_panel_fgls():
    r = sp.panel_fgls(PS, y="y", x=["x1", "x2"], id="id", time="t")
    names = ["_cons", "x1", "x2"]
    close(r.params[names], vec("fgls.b"))
    close(r.std_errors[names], vec("fgls.se"))


# ---------------------------------------------------------- Hausman-Taylor
def test_xthtaylor():
    names = ["_cons", "x1", "w", "x2", "ti", "zi"]
    kw = dict(id="id", time="t", endog=["x2", "zi"])
    r = sp.xthtaylor("y ~ x1 + w + x2 + ti + zi", BAL, **kw)
    close(r.params[names], vec("ht.b"))
    close(r.std_errors[names], vec("ht.se"))
    # Amemiya-MaCurdy: instruments built by hand in R (deviations, the
    # exogenous x1 and w of every period, ti); plm's inst.method = "am"
    # gives another set (0.8733 instead of 0.8706 on x1)
    r = sp.xthtaylor("y ~ x1 + w + x2 + ti + zi", BAL, method="am", **kw)
    close(r.params[names], vec("am.b"))
    s2 = S["am.rss"] / (len(BAL) - 6)
    close(r.std_errors[names], np.sqrt(s2 * vec("am.diagA")))


def test_xtserial():
    r = sp.xtserial(XT, "y", ["x1", "w"], id="id", time="t")
    close([r["rho"], r["statistic"], r["df"][1], r["pvalue"]], vec("serial"))


def test_xtoverid():
    """phtest(method = "aux") with vcovHC(method = "arellano", type = "HC0"):
    the same statistic without the small-sample factor of the clustered
    variance. Balanced panel, where plm's Swamy-Arora components are ours."""
    args = (BAL, "y", ["x1", "w", "x2"])
    r = sp.xtoverid(*args, id="id", small_sample=False)
    close([r["statistic"], r["df"]], vec("overid"))
    n, g, k = len(BAL), BAL["id"].nunique(), 7
    factor = g / (g - 1) * (n - 1) / (n - k)
    close(sp.xtoverid(*args, id="id")["statistic"] * factor, r["statistic"])
    with pytest.raises(sp.MethodIncompatibility):
        sp.xtoverid(*args, id="id", small_sample="no")


def test_xtsum():
    t = sp.xtsum(XT, ["y", "x1", "ti"], id="id")
    parts = ["overall", "between", "within"]
    for v in ("y", "x1", "ti"):
        # the package prints 12 decimals
        close(t.loc[(v, "overall"), "mean"], S[f"xtsum.{v}.mean"], atol=1e-12)
        for col in ("sd", "min", "max"):
            ours = [t.loc[(v, p), col] for p in parts]
            close(ours, vec(f"xtsum.{v}.{col}"), atol=1e-12)
        close([t.loc[(v, p), "obs"] for p in parts], vec(f"xtsum.{v}.n"), atol=1e-12)


# --------------------------------------------------------------- system GMM
@pytest.mark.parametrize("steps", [1, 2])
def test_xtdpdsys(steps):
    d = pd.read_csv(FIX / "dynpanel_abdata.csv")
    kw = dict(y="n", id="id", time="year", constant=False, twostep=steps == 2)
    # plm::pgmm, transformation = "ld": no constant, the h(3) weight
    r = sp.xtdpdsys(d, h=3, **kw).detail
    tag = {1: "onestep", 2: "twosteps"}[steps]
    close([*r["coefficient"], *r["se"]], vec(f"sys.{tag}.ar1"))
    r = sp.xtdpdsys(d, h=3, endogenous=["w"], **kw).detail
    close([*r["coefficient"], *r["se"]], vec(f"sys.{tag}.endog"))
    # pdynmc with the identity weight: h(1)
    r = sp.xtdpdsys(d, h=1, **kw).detail
    tag = {1: "onestep", 2: "twostep"}[steps]
    close([*r["coefficient"], *r["se"]], vec(f"pdynmc.{tag}"))


# ------------------------------------------------------------ latent models
@pytest.mark.parametrize("key, ul", [("both", 4), ("left", None)])
def test_xttobit(key, ul):
    d = pd.read_csv(FIX / "side_s4_xttobit.csv")
    r = sp.xttobit(d, "y", ["x1", "x2"], "id", ll=0, ul=ul, intpoints=40)
    names = ["Intercept", "x1", "x2", "sigma_u", "sigma_e"]
    b, se = vec(f"tobit.{key}.b"), vec(f"tobit.{key}.se")
    sig = np.r_[1, 1, 1, np.exp(b[3:])]  # censReg estimates log sigma
    b[3:] = np.exp(b[3:])
    close(r.model_info["log_likelihood"], S[f"tobit.{key}.ll"], rtol=1e-9)
    close(r.params[names], b, rtol=1e-6)
    close(r.std_errors[names], se * sig, rtol=1e-6)


def test_xtheckman():
    d = pd.read_csv(FIX / "latent_models.csv")
    r = sp.xtheckman("y ~ x + w", d, select="s ~ x + z", id="id", intpoints=15)
    names = ["s:_cons", "s:x", "s:z", "y:_cons", "y:x", "y:w"]
    names += ["/var(s[id])", "/var(y[id])", "/var(e.y)"]
    names += ["/corr(s[id],y[id])", "/corr(e.s,e.y)"]
    b, se = vec("heckman.b"), vec("heckman.se")
    jac = np.ones(11)
    jac[6:9] = 2 * b[6:9]  # PanelSelect reports standard deviations
    b[6:9] = b[6:9] ** 2
    close(r.loglik, S["heckman.ll"], rtol=1e-9)
    close(r.params[names], b, rtol=1e-6, atol=1e-7)
    close(r.std_errors[names], se * jac, rtol=1e-6)


# -------------------------------------------------- AR(1) disturbances
def test_xtregar():
    d = pd.read_csv(FIX / "side_s4_xtregar.csv")
    kw = dict(y="y", x=["x1", "x2"], id="id", time="t")
    # fixed effects, one-step Durbin-Watson rho, panels without gaps
    r = sp.xtregar(d[d["bal"] == 1], method="fe", twostep=True, **kw)
    ref = vec("ar.fe")
    close(r.model_info["rho_ar"], ref[0])
    close(r.params[["x1", "x2"]], ref[1:3])
    close(r.std_errors[["x1", "x2"]], ref[3:5])
    close(r.model_info["sigma_e"], ref[5])
    # random effects, panels with gaps: exact GLS at the same components
    r = sp.xtregar(d, method="re", **kw)
    comp = [r.model_info[k] for k in ("rho_ar", "sigma_u", "sigma_e")]
    close(comp, vec("ar.re_components"))
    names = ["Intercept", "x1", "x2"]
    b = vec("ar.re")
    close(r.params[names], b[:3])
    # the variance is scaled by the residual variance of the transformed data
    close(r.std_errors[names], b[3:] * np.sqrt(S["ar.re_s2"]))
