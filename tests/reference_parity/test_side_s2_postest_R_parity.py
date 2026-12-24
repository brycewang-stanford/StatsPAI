"""fitstat, listcoef, mchange, countfit, contrast and standardize_coefs vs R.

Their other reference is Stata (SPost13, margins, regress). Generator:
``_fixtures/_generate_side_s2_postest_R.R``: logLik / AIC / BIC,
``DescTools::PseudoR2``, ``pscl`` (pR2, zeroinfl, predprob, vuong),
``ordinal::clm``, ``effectsize`` / ``lm.beta``, ``marginaleffects`` with
Richardson Jacobians, ``emmeans``, ``sandwich``, ``ivreg`` and ``fixest``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = pd.read_csv(FIX / "side_s2_postest_R.csv", index_col="key")["value"]


def r(key):
    """A stored value, or the vector key[1], key[2], ..."""
    if key in R.index:
        return float(R[key])
    out = []
    while f"{key}[{len(out) + 1}]" in R.index:
        out.append(R[f"{key}[{len(out) + 1}]"])
    assert out, key
    return np.array(out)


def close(ours, ref, rtol=1e-8, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def inference(ours, key, rtol, shape=(6, -1)):
    """estimate, se, statistic, p, lower, upper; limits on the SE scale."""
    ref = r(key).reshape(shape)
    got = np.asarray(ours, float).T.reshape(ref.shape)
    close(got[:3], ref[:3], rtol)
    # d log p = z dz
    close((got[3] - ref[3]) / ref[3] / (10 + ref[2] ** 2), 0 * ref[3], atol=rtol)
    close((got[4:] - ref[4:]) / ref[1], 0 * ref[4:], atol=10 * rtol)


@pytest.fixture(scope="module")
def d():
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    d["yt"] = np.maximum(0, 0.3 + 0.8 * d.x - 0.5 * d.z + 0.4 * d.f + (d.y - 1) / 2)
    d["yb"] = (d.y > 0).astype(int)
    d["yo"] = d.y.clip(upper=3)
    return d


@pytest.fixture(scope="module")
def fits(d):
    count = {"data": d, "inflate": ["z", "x"]}
    return {
        "logit": sp.logit("yb ~ x + z + f", data=d),
        "probit": sp.probit("yb ~ x + z + f", data=d),
        "poisson": sp.poisson("y ~ x + C(g)", data=d),
        "ologit": sp.ologit("yo ~ x + z + f", data=d),
        "nbreg": sp.nbreg("y ~ x + z + f", data=d),
        "zip": sp.zip_model("y ~ x + f", **count),
        "zinb": sp.zinb("y ~ x + f", **count),
    }


# --------------------------------------------------------------------- fitstat
@pytest.mark.parametrize("m", ["logit", "probit", "poisson"])
def test_fitstat_pseudo_r2(fits, m):
    f = sp.fitstat(fits[m])
    close(f[["ll", "aic", "bic"]], [r(f"{m}.ll"), r(f"{m}.aic"), r(f"{m}.bic")])
    close(f[["r2_mcfadden", "r2_mcfadden_adj", "r2_ml", "r2_cu"]], r(f"{m}.r2"))
    # pscl::pR2: llh, llhNull, G2, McFadden, r2ML, r2CU
    close(f[["ll", "ll_0", "lr_chi2", "r2_mcfadden", "r2_ml", "r2_cu"]], r(f"{m}.pr2"))
    close(f[["lr_chi2", "lr_df", "lr_pvalue"]], r(f"{m}.lr"))
    if m != "poisson":
        mz, *rest = r(f"{m}.r2x")
        close(f[["r2_efron", "r2_tjur"]], rest)
        # DescTools divides the variance of x'b by n, SPost13 and we by n - 1
        g = sp.fitstat(fits[m], mz_divisor="n")
        close(g["r2_mz"], mz)
        rest = f.index.difference(["r2_mz", "var_ystar"])
        assert f[rest].equals(g[rest]) and f["r2_mz"] > g["r2_mz"]
        with pytest.raises(Exception, match="mz_divisor"):
            sp.fitstat(fits[m], mz_divisor="n-2")


@pytest.mark.parametrize("m", ["ologit", "nbreg", "zip", "zinb"])
def test_fitstat_likelihood(fits, m):
    f = sp.fitstat(fits[m])
    ll = np.atleast_1d(r(f"{m}.ll"))
    close(f[["ll", "ll_0"]][: len(ll)], ll)
    close(f[["aic", "bic"]], [r(f"{m}.aic"), r(f"{m}.bic")])


# -------------------------------------------------------------------- listcoef
@pytest.mark.parametrize("m", ["logit", "probit"])
def test_listcoef(fits, m):
    t = sp.listcoef(fits[m], "std").table.set_index("term").loc[["x", "z", "f"]]
    if m == "logit":  # sp.probit has observed-information SEs, glm expected ones
        close(
            t[["coefficient", "std_error", "statistic", "p_value"]].to_numpy().T,
            r("lc.logit").reshape(4, 3),
        )
    close(t["b_sd_x"], r(f"lc.{m}.bx"))
    close(t["b_sd_y"], r(f"lc.{m}.by"))
    close(t["b_sd_xy"], r(f"lc.{m}.bxy"))
    close(t["sd_x"], r("lc.sdx"))
    e = sp.listcoef(fits[m], "factor").table.set_index("term") if m == "logit" else None
    if e is not None:
        close(e.loc[["x", "z", "f"], "exp_b_sd_x"], r("lc.logit.or"))


def test_listcoef_linear(d):
    t = sp.listcoef(sp.regress("yt ~ x + z + f", data=d), "std").table.set_index("term")
    for key in ("lc.regress.bxy", "lc.regress.bxy2"):
        close(t.loc[["x", "z", "f"], "b_sd_xy"], r(key))


# --------------------------------------------------------------------- mchange
MC = ["estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"]


def test_mchange_logit(fits):
    t = sp.mchange(fits["logit"], amount="all", centered=True).table
    t = t.set_index(["term", "change"])[MC]
    names = {
        "01": "0 to 1",
        "c1": "+1 centered",
        "csd": "+SD centered",
        "range": "Range",
        "me": "Marginal",
    }
    for v in ("x", "z"):
        for key, label in names.items():
            # the slope itself is a finite difference in marginaleffects
            inference(t.loc[(v, label)], f"mc.{v}.{key}", 1e-7)
    inference(t.loc[("f", "1 vs 0")], "mc.f", 1e-7)


def test_mchange_poisson_and_ordered(fits):
    t = sp.mchange(fits["poisson"]).table.set_index(["term", "change"])[MC]
    inference(t.loc[("x", "+1")], "mcp.x1", 1e-7)
    inference(t.loc[("x", "+SD")], "mcp.xsd", 1e-7)
    inference(t.loc[("x", "Marginal")], "mcp.me", 1e-7)
    o = sp.mchange(fits["ologit"]).table.set_index(["term", "change"])[MC]
    inference(o.loc[("x", "+1")], "mco.x1", 1e-7)
    inference(o.loc[("f", "1 vs 0")], "mco.f", 1e-7)


# -------------------------------------------------------------------- countfit
def test_countfit(d):
    out = sp.countfit("y ~ x + f", data=d, inflate=["z", "x"], vuong=True)
    ic = {}
    for m in ("poisson", "nbreg", "zip", "zinb"):
        b = out.probabilities.query("model == @m")
        close(b["observed"], r("cf.obs"))
        close(b["predicted"], r(f"cf.{m}.pred"), 1e-7)
        # the squared difference of two shares doubles their error and more
        close(b["pearson"], r(f"cf.{m}.pearson"), 1e-6, atol=1e-7)
        ic[m] = r(f"cf.{m}.ic")
    t = out.tests.set_index(["model", "versus", "criterion"])["statistic"]
    for (a, b, crit), v in t.items():
        if crit in ("AIC", "BIC"):
            k = {"AIC": 0, "BIC": 1}[crit]
            close(v, ic[a][k] - ic[b][k], 1e-6)
        elif crit == "LR":
            close(v, 2 * (ic[b][2] - ic[a][2]), 1e-6)
    vuong = [t["poisson", "zip", "Vuong"], t["nbreg", "zinb", "Vuong"]]
    close(vuong, r("cf.vuong"), 1e-6)
    close(vuong[0], r("cf.vuong_print"), 1e-6)


# -------------------------------------------------------------------- contrast
E = pd.read_csv(FIX / "r2_postest_data.csv")
CT = ["contrast", "se", "z", "pvalue", "ci_lower", "ci_upper"]


@pytest.mark.parametrize(
    "key, kw, method, reference",
    [
        ("ols.r", {}, "r", None),
        ("ols.ar", {}, "ar", None),
        ("ols.r3", {}, "r", 3),
        ("ols.gw", {}, "gw", None),
        ("robust.r", dict(vce="robust"), "r", None),
        ("inter.r", {}, "r", None),
        ("inter.ar", {}, "ar", None),
        ("logit.r", {}, "r", None),
        ("logit.ar", {}, "ar", None),
        ("logit.gw", {}, "gw", None),
    ],
)
def test_contrast(key, kw, method, reference):
    kind = key.split(".")[0]
    if kind == "logit":
        fit = sp.logit("yb ~ C(g) + x + z", E)
    else:
        rhs = "C(g)*x + z" if kind == "inter" else "C(g) + x + z"
        fit = sp.regress(f"yl ~ {rhs}", E, **kw)
    c = sp.contrast(fit, E, "g", method=method, reference=reference)
    tab = c.rename(columns={"t": "z"})[CT]
    inference(tab, f"ct.{key}", 5e-8 if kind == "logit" else 1e-9)


# ----------------------------------------------------------- standardize_coefs
def test_standardize_coefs():
    v = pd.read_csv(FIX / "ivreport_fx.csv")
    xs = ["x", "w1", "w2", "d"]
    ols = "y ~ x + w1 + w2 + d"
    out = sp.standardize_coefs(sp.regress(ols, data=v))
    close(out.params[xs], r("std.beta"))
    close(out.params[xs], r("std.beta2"))
    out = sp.standardize_coefs(sp.regress(ols, data=v, vce="robust"))
    close(out.params[xs], r("std.robust.b"))
    close(out.std_errors[xs], r("std.robust.se"))
    out = sp.standardize_coefs(sp.regress(ols, data=v, cluster="region"))
    close(out.std_errors[xs], r("std.cluster.se"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = sp.iv("y ~ (x ~ z + z2) + w1 + w2 + d", data=v, cluster="region")
        fe = sp.hdfe_ols(ols + " | fe", data=v, cluster="region")
    out = sp.standardize_coefs(iv)
    close(out.params[xs], r("std.iv.b"))
    close(out.std_errors[xs], r("std.iv.se"))
    out = sp.standardize_coefs(fe, data=v)
    close(out.params[xs], r("std.fe.b"))
    close(out.std_errors[xs], r("std.fe.se"))
