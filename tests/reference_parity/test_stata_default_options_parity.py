"""One documented argument gives Stata's number where the defaults differ.

Reference: Stata 18 MP at its own defaults, ``_generate_stata_default_options.do``
on ``stata_default_options_data.csv``. Tolerances: 1e-9 for closed forms,
1e-6 for estimates that both programs find by iteration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parent / "_fixtures"
DATA = pd.read_csv(FIX / "stata_default_options_data.csv")
REF = pd.read_csv(FIX / "stata_default_options.csv").set_index("key")["value"]


def stata(key):
    return float(REF[key])


def close(ours, key, rtol=1e-9):
    np.testing.assert_allclose(float(ours), stata(key), rtol=rtol, err_msg=key)


def estat(result, test, **kw):
    return sp.estat(result, test, print_results=False, **kw)


def panel(**kw):
    return sp.panel(DATA, "y ~ x1 + x2", entity="id", time="t", **kw)


def test_between_estimator_counts():
    fit = panel(method="be")
    assert fit.model_info["n_rows"] == stata("be_N")
    assert fit.model_info["n_groups"] == stata("be_N_g") == fit.nobs
    close(fit.params["x1"], "be_b_x1")
    close(fit.std_errors["x1"], "be_se_x1")


@pytest.mark.parametrize("method", ["fe", "re"])
def test_clustered_xtreg_standard_errors(method):
    fit = panel(method=method, cluster="id", ssc="stata")
    close(fit.std_errors["x1"], f"{method}_se_x1")


@pytest.mark.parametrize("entry", [sp.iv, sp.ivreg])
def test_ivregress_without_small(entry):
    fit = entry("yiv ~ (d ~ z) + x2", data=DATA, small=False)
    close(fit.params["d"], "iv_b_d")
    close(fit.std_errors["d"], "iv_se_d")


def test_xtpoisson_fe():
    fit = sp.fepois("count ~ x1 + x2 | id", DATA, vcov="iid", ssc=sp.ssc("xtpoisson"))
    close(fit.params["x1"], "xtpoisson_b_x1", 1e-6)
    close(fit.std_errors["x1"], "xtpoisson_se_x1", 1e-6)


def test_hettest_and_ovtest_version_stata():
    fit = sp.regress("y ~ x1 + x2", DATA)
    out = estat(fit, "hettest", version="stata")
    close(out["statistic"], "hettest_chi2")
    close(out["pvalue"], "hettest_p", 1e-8)
    close(
        estat(fit, "hettest", version="stata", variables=["x2"])["statistic"],
        "hettest_x2_chi2",
    )
    close(
        estat(fit, "hettest", version="stata", rhs=True)["statistic"],
        "hettest_rhs_chi2",
    )
    out = estat(fit, "reset", version="stata")
    # 1e-5: ovtest builds the powers of the fitted values in single precision
    close(out["statistic"], "ovtest_F", 1e-5)
    assert (out["df1"], out["df2"]) == (stata("ovtest_df"), stata("ovtest_df_r"))
    assert out["statistic"] == estat(fit, "reset", powers=4)["statistic"]


def test_version_stata_elsewhere():
    fit = sp.regress("y ~ x1 + x2", DATA)
    # already Stata's: the same number as the default
    for test in ("white", "bgodfrey", "durbinalt", "archlm"):
        assert (
            estat(fit, test, version="stata")["statistic"]
            == estat(fit, test)["statistic"]
        )
    for test, kw in (("vif", {}), ("reset", {"powers": 5})):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="stata"):
            estat(fit, test, version="stata", **kw)


def test_estat_ic_after_regress():
    out = estat(sp.regress("y ~ x1 + x2", DATA), "ic", version="stata")
    close(out["ll"], "ols_ll")
    close(out["AIC"], "ols_aic")
    close(out["BIC"], "ols_bic")


@pytest.mark.parametrize(
    "family, name, y",
    [("gamma", "gamma", "cost"), ("inverse_gaussian", "igaussian", "igcost")],
)
def test_glm_information_criteria_at_dispersion_one(family, name, y):
    fit = sp.glm(f"{y} ~ x1 + x2", DATA, family=family, link="log")
    out = estat(fit, "ic", version="stata")
    close(out["ll"], f"{name}_ll")
    close(out["AIC"], f"{name}_aic")
    close(out["AIC"] / len(DATA), f"{name}_eaic")  # the header of `glm`
    close(out["BIC"], f"{name}_bic")
    # the default is the likelihood at the estimated dispersion, which is
    # the maximum over the dispersion up to the approximation deviance / n
    assert fit.diagnostics["Log-Likelihood"] > out["ll"]

    weighted = sp.glm(
        f"{y} ~ x1 + x2",
        DATA,
        family=family,
        link="log",
        weights="fw",
        weights_as="frequency",
    )
    out = estat(weighted, "ic", version="stata")
    close(out["ll"], f"{name}_fw_ll")
    close(out["BIC"], f"{name}_fw_bic")

    sampling = sp.glm(
        f"{y} ~ x1 + x2",
        DATA,
        family=family,
        link="log",
        weights="fw",
        weights_as="sampling",
    )
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="dispersion 1"):
        estat(sampling, "ic", version="stata")


def test_sureg_labels():
    fit = sp.sureg({"a": ("y", ["x1", "x2"]), "b": ("yiv", ["d", "x2"])}, DATA)
    table = fit.tidy(stata_names=True).set_index("term")
    assert set(table.index) == set(REF["sureg_names"].split())
    close(table.loc["a:_cons", "estimate"], "sureg_a_cons")
    close(table.loc["b:_cons", "std_error"], "sureg_b_cons_se")
    assert list(fit.tidy()["term"]) == list(fit.params.index)


def test_biprobit_equation_names():
    call = dict(y1="owns", y2="rents", x1=["x1", "x2"], x2=["x2"])
    fit = sp.biprobit(DATA, equation_names="outcome", **call)
    labels = {n.replace("Intercept", "_cons") for n in fit.params.index if n != "rho"}
    assert labels == set(REF["biprobit_names"].split()) - {"/athrho"}
    close(fit.params["owns:x1"], "biprobit_b_owns_x1", 1e-6)
    close(fit.std_errors["rents:x2"], "biprobit_se_rents_x2", 1e-6)
    default = sp.biprobit(DATA, **call)
    assert default.params.index[0] == "eq1:Intercept"
    np.testing.assert_array_equal(default.params, fit.params)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="equation_names"):
        sp.biprobit(DATA, equation_names="y", **call)


def test_survival_robust_factor():
    df = DATA.assign(failed=(DATA["cause"] == 1).astype(int))
    cox = sp.cox(
        data=df,
        duration="time",
        event="failed",
        x=["x1", "x2"],
        robust="robust",
        ssc="stata",
    )
    close(cox.std_errors["x1"], "cox_se_x1", 1e-8)
    crr = sp.finegray(
        df, duration="time", event="cause", x=["x1", "x2"], small_sample=True
    )
    close(crr.std_errors[0], "crr_se_x1", 1e-6)


def test_power_twoproportions_rounding():
    def n(**kw):
        return sp.power_two_proportions(p1=0.05, p2=0.1, power_target=0.9, **kw).n

    assert n(rounding="groups") == stata("power_N")
    assert n(rounding="groups", ratio=2) == stata("power_N_ratio2")
    close(n(rounding="none"), "power_N_fractional", 1e-8)
