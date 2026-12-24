"""R side of the classical regression tools first compared with Stata.

``_fixtures/_generate_side_s3_classic.R`` runs the R packages named in each
test on committed CSV files and writes ``side_s3_classic_R.json``. Default
tolerance 1e-6 relative; most rows agree to 1e-10.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_classic_R.json").read_text(encoding="utf-8"))


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def read(name):
    return pd.read_csv(FIX / name)


@pytest.fixture(scope="module")
def ldv():
    return read("pc_regression_ldv.csv")


@pytest.fixture(scope="module")
def ts():
    d = read("textbook_ts.csv")
    d["yt"] = 1 + 0.5 * d.x1 + (d.x2 > 0.3) * (1 + d.x1) + 0.5 * d.z1
    kink = 2 * np.maximum(d.x2 - 0.3, 0) - np.minimum(d.x2 - 0.3, 0)
    d["yk"] = 1 + 0.5 * d.x1 + kink + 0.3 * d.z1
    return d


@pytest.mark.parametrize(
    "case, options", [("iterated", {"tol": 1e-13}), ("twostep", {"twostep": True})]
)
def test_prais_matches_r(ts, case, options):
    ref = R["prais"][case]
    fit = sp.prais("y ~ x1 + x2 + d", data=ts, **options)
    close(fit.params, ref["b"])
    close(fit.std_errors, ref["se"])
    close(fit.pvalues, ref["p"])
    close(fit.model_info["rho"], ref["rho"])
    close(fit.diagnostics["Root MSE"], ref["rmse"])
    close(fit.diagnostics["R-squared"], ref["r2"])
    close(fit.diagnostics["F-statistic"], ref["F"])
    dw = [fit.model_info["dw_original"], fit.model_info["dw_transformed"]]
    close(dw, ref["dw"])
    rob = sp.prais("y ~ x1 + x2 + d", data=ts, vce="robust", **options)
    close(rob.std_errors, ref["hc1"])


def _panel(h, s, method):
    f = f"y{s} ~ x1{s} + x2"
    return sp.panel(h, f, entity="id", time="year", method=method)


def _same_test(t, ref, s):
    """In sample b the difference of the covariances is not positive
    definite. phtest reports the absolute value of the negative statistic
    and a p-value for it; we (and Stata) report the statistic as it is."""
    if s == "b":
        assert t["psd_violation"] and np.isnan(t["pvalue"])
        close([-t["statistic"], t["df"]], [ref["chi2"], ref["df"]])
    else:
        close(
            [t["statistic"], t["df"], t["pvalue"]],
            [ref[k] for k in ("chi2", "df", "p")],
        )


@pytest.mark.parametrize("s", ["a", "b"])
@pytest.mark.filterwarnings("ignore:Hausman statistic is negative")
def test_hausman_matches_plm(s):
    ref, h = R["hausman"][s], read("hausman_data.csv")
    fe, re = _panel(h, s, "fe"), _panel(h, s, "re")
    x = [f"x1{s}", "x2"]
    close(fe.params[x], ref["fe"])
    close(re.params[x], ref["re"])
    _same_test(sp.hausman(fe, re), ref, s)


@pytest.mark.parametrize("s", ["a", "b"])
@pytest.mark.filterwarnings("ignore:Hausman statistic is negative")
def test_hausman_test_matches_plm(s):
    ref, h = R["hausman"][s], read("hausman_data.csv")
    x = [f"x1{s}", "x2"]
    t = sp.hausman_test(h, y=f"y{s}", x=x, id="id", time="year")
    _same_test(t, ref, s)


def test_influence_measures_matches_r(ldv):
    ref = R["influence"]
    got = sp.influence_measures(sp.regress("y ~ x1 + x2 + z", data=ldv))
    for col in "leverage rstandard rstudent cooksd dfits covratio stdp stdf".split():
        close(got[col], ref[col], rtol=1e-9, atol=1e-13)
    dfb = got[[f"dfbeta_{v}" for v in ("Intercept", "x1", "x2", "z")]]
    close(dfb, ref["dfbetas"], rtol=1e-9, atol=1e-13)


def test_logit_influence_matches_r_glm(ldv):
    """R's binomial glm on the grouped data has one row per covariate
    pattern; cooks.distance is Pregibon's dbeta over the number of
    coefficients."""
    ref = pd.DataFrame({k: v for k, v in R["logit"].items() if isinstance(v, list)})
    d = ldv.assign(w1=np.round(ldv.x1), w2=(ldv.x2 > 1).astype(int))
    got = sp.logit_influence(sp.logit("yb ~ w1 + w2", data=d))
    assert got["m"].max() > 1
    both = pd.concat([d[["w1", "w2"]], got], axis=1).merge(
        ref, on=["w1", "w2"], suffixes=("", "_r")
    )
    assert len(both) == len(d)
    for col in ("m", "p", "residual", "hat", "rstandard", "deviance"):
        close(both[col], both[col + "_r"])
    close(both["successes"], both["s"])
    close(both["dx2"], both["rstandard_r"] ** 2)
    close(both["dbeta"], both["cook"] * R["logit"]["k"])
    close(both["ddeviance"], both["deviance_r"] ** 2 / (1 - both["hat_r"]))


def test_logit_gof_matches_r(ldv):
    d = ldv.assign(w1=np.round(ldv.x1), w2=(ldv.x2 > 1).astype(int))
    t = sp.logit_gof(sp.logit("yb ~ w1 + w2", data=d))
    close([t["statistic"], t["df"]], [R["logit"]["pearson"], R["logit"]["df"]])
    fit = sp.logit("yb ~ x1 + x2", data=ldv)
    for g in (10, 5):
        t, ref = sp.logit_gof(fit, groups=g), R["hosmer"][f"g{g}"]
        close(
            [t["statistic"], t["df"], t["pvalue"]],
            [ref[k] for k in ("chi2", "df", "p")],
        )
        close([t["statistic"], t["pvalue"]], [ref["chi2_gh"], ref["p_gh"]])
        close(t["table"]["obs_1"], ref["obs1"])
        close(t["table"]["exp_1"], ref["exp1"])


def test_cnsreg_matches_systemfit():
    fit = sp.cnsreg(
        "y ~ x1 + x2 + d", read("textbook_cs.csv"), ["x1 + x2 = 1", "d = 0.5"]
    )
    ref = R["cnsreg"]
    close(fit.params, ref["b"])
    # systemfit's variance of the fixed coefficient is a rounding zero
    close(fit.std_errors, ref["se"])
    close(fit.diagnostics["Root MSE"], ref["rmse"])


@pytest.mark.parametrize(
    "key, window, step, vce",
    [("ols", 36, 1, "nonrobust"), ("hc1", 36, 5, "hc1"), ("hc3", 40, 7, "hc3")],
)
def test_rolling_matches_rollapply(key, window, step, vce):
    d = read("dynamic_modelling.csv")
    got = sp.rolling("stk ~ mkt + x", d, window=window, step=step, vce=vce)
    v = ["Intercept", "mkt", "x"]
    cols = v + [f"se_{c}" for c in v] + ["r2", "rmse"]
    close(got[cols], R["rolling"][key], rtol=1e-8, atol=1e-13)


def test_fracpoly_matches_mfp():
    d, ref = read("pc_regression_fp.csv"), R["fracpoly"]
    for m in (1, 2):
        fit, r = sp.fracpoly("yy ~ x1", d, variable="z", dimension=m), ref[f"m{m}"]
        info = fit.model_info["fp"]
        assert info["powers"] == [p for p in r["powers"] if p is not None]
        names = ["Intercept", "x1"] + [f"z_{i + 1}" for i in range(m)]
        close(fit.params[names], r["b"])
        close(fit.std_errors[names], r["se"])
        table = info["comparison"]["deviance"]
        close(table[f"m = {m}"], r["dev"])
        close(table[["omitted", "linear"]], [ref["omitted"], ref["linear"]])


def test_jive_matches_r():
    """SteinIV::jive.est for the estimates (it bootstraps the standard
    errors); ivreg with the leave-one-out instrument for the errors."""
    d, ref = read("rd_iv_ivw.csv"), R["jive"]
    order = ["Intercept", "d", "x1", "x2"]
    for variant in ("jive1", "jive2"):
        kw = dict(x_endog=["d"], x_exog=["x1", "x2"], z=["z1", "z2", "z3"])
        fit = sp.jive(d, "y", variant=variant, **kw)
        close(fit.params[order], ref[variant]["b"])
        close(fit.std_errors[order], ref[variant]["se"])
        rob = sp.jive(d, "y", variant=variant, robust="robust", **kw)
        close(rob.std_errors[order], ref[variant]["hc0"])
    fit = sp.jive(d, "y", **kw)
    close(fit.params[["Intercept", "x1", "x2", "d"]], ref["steiniv"])


def test_jive_refuses_a_standard_error_it_does_not_compute():
    # any word was answered with the HC0 errors
    d = read("rd_iv_ivw.csv")
    kw = dict(x_endog=["d"], x_exog=["x1"], z=["z1", "z2", "z3"])
    for word in ("hc1", "hc3", "robsut"):
        with pytest.raises(MethodIncompatibility, match="'hc0', 'nonrobust'"):
            sp.jive(d, "y", robust=word, **kw)


def test_threshold_matches_chngpt(ts):
    ref = R["threshold"]["step"]
    for vce, key in (("ols", "se"), ("hc1", "hc1")):
        fit = sp.threshold("yt ~ x1", ts, "x2", regime=[], vce=vce)
        assert fit.model_info["threshold"] == ref["threshold"]
        close(fit.params[["Intercept", "x1", "above"]], ref["chngpt_b"])
        close(fit.std_errors[["Intercept", "x1", "above"]], ref[key])
        close(fit.diagnostics["Residual SS"], ref["rss"])


def test_kink_matches_r(ts):
    """chngptm keeps the kink at a grid value of x2, one step from ours; the
    profiled least squares fit in R is the same estimator without the grid."""
    ref = R["threshold"]["kink"]
    fit = sp.threshold("yk ~ x1", ts, "x2", kink=True, vce="ols")
    names = ["Intercept", "x1", "x2:below", "x2:above", "threshold"]
    close(fit.params[names], ref["b"])
    close(fit.std_errors[names], ref["se"])
    x = np.sort(ts["x2"])
    i = np.searchsorted(x, fit.params["threshold"])
    assert x[i - 1] <= ref["chngpt"] <= x[i]


def test_rreg_matches_robustbase(ldv):
    """MASS::rlm takes the scale from the residuals about zero, Stata's rreg
    and we about their median. robustbase's M-step with the scale of R's
    mad() is our estimator; with the scale about zero the same R code
    returns rlm."""
    ref = R["rreg"]
    fit = sp.rreg(ldv, y="y", x=["x1", "x2"], tol=1e-13)
    names = ["Intercept", "x1", "x2"]
    close(fit.params[names], ref["median"]["b"])
    close(fit.std_errors[names], ref["median"]["se_K1"])
    close(ref["zero"]["b"], ref["rlm"]["b"], rtol=1e-9)
    close(ref["zero"]["se"], ref["rlm"]["se"], rtol=1e-9)
    # the two scales move the estimates by under 0.01 standard errors here
    gap = np.abs(fit.params[names] - ref["rlm"]["b"]) / ref["rlm"]["se"]
    assert gap.max() < 0.01


@pytest.fixture(scope="module")
def basis_data():
    return read("smooth_basis_data.csv")


def test_orthog_matches_r_qr(basis_data):
    got = sp.orthog(basis_data, ["x", "z", "y"])
    close(got, R["basis"]["orthog"], rtol=1e-10, atol=1e-12)


def test_orthpoly_matches_r_poly(basis_data):
    """poly() has columns of unit length, ours have unit variance."""
    got = sp.orthpoly(basis_data, "x", 4)
    close(got, R["basis"]["orthpoly"], rtol=1e-10, atol=1e-11)


def test_mkspline_matches_r(basis_data):
    ref, d = R["basis"], basis_data
    close(sp.mkspline(d, "x", knots=[3, 6]), ref["linear"], atol=1e-13)
    close(sp.mkspline(d, "x", knots=[3, 6], marginal=True), ref["marginal"], atol=1e-13)
    cubic = sp.mkspline(d, "x", knots=[1, 3, 6, 9], cubic=True)
    close(cubic, ref["cubic"], atol=1e-13)
    bs = sp.mkspline(d, "x", knots=[3, 6], bspline=True)
    close(bs, ref["bs"], atol=1e-13)
