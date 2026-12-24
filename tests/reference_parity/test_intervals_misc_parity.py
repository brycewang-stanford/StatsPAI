"""p-values and 95% / 90% limits of the dynamic-panel estimators, of survey
design fits, of RIF regressions and of conditional ARIMA.

``_fixtures/_generate_intervals_misc.do`` and ``.R``. What they print:

* ``xtabond``, ``xtdpdsys``, ``xtabond2``: normal, one-step or two-step,
  conventional or robust; ``xtabond2, small`` is t(G), ``small=True`` here.
* ``svy: regress``, ``svy: logit``, ``svy: stcox``: t with the design degrees
  of freedom, our default for ``design=``. R disagrees: ``svyglm`` subtracts
  the slopes (``sp.svyglm(dof='residual')``) and ``svycoxph`` is normal
  (``sp.cox(crit_dist='normal')``).
* ``rifhdreg``: t(N - K). ``arima, condition``: normal; R ``confint`` of a
  ``stats::arima`` fit is normal too.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._intervals import (
    FIXTURES,
    check_fit,
    check_headline,
    check_rows,
    compare,
    follows,
    load,
)

STATA = load("intervals_misc_Stata.csv")
R = load("intervals_misc_R.csv")


@pytest.fixture(scope="module")
def abdata():
    return pd.read_csv(FIXTURES / "dynpanel_abdata.csv")


@pytest.fixture(scope="module")
def svy():
    d = pd.read_csv(FIXTURES / "survey_causal_data.csv")
    surv = pd.read_csv(FIXTURES / "survey_causal_surv.csv")
    d = pd.concat([d, surv], axis=1)
    return d, sp.svydesign(d, weights="w", strata="stratum", cluster="psu", nest=True)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _check_panel(fit, ref):
    """The headline (first lag) and every coefficient of ``detail``."""
    n = check_headline(fit, ref["L.n"])
    names = {"L.n": "L1.n", "_cons": "_cons"}
    rows = {names[k]: v for k, v in ref.items()}
    return n + check_rows(fit.detail, "variable", rows, estimate="coefficient")


def test_xtabond_limits_with_a_regressor(abdata):
    fit = _quiet(sp.xtabond, abdata, y="n", x=["w"], id="id", time="year", lags=1)
    rows = {"L1.n": STATA["ab_x"]["L.n"], "w": STATA["ab_x"]["w"]}
    check_headline(fit, rows["L1.n"])
    check_rows(fit.detail, "variable", rows, estimate="coefficient")
    follows(fit)


@pytest.mark.parametrize(
    "spec, kw",
    [
        ("ab_onestep", dict(robust=False)),
        ("ab_robust", dict()),
        ("ab_twostep", dict(twostep=True, robust=False)),
        ("ab_two_rob", dict(twostep=True)),
        ("ab2_robust", dict()),
        ("ab2_small", dict(small=True)),
    ],
)
def test_xtabond_limits(abdata, spec, kw):
    fit = _quiet(sp.xtabond, abdata, y="n", id="id", time="year", lags=1, **kw)
    _check_panel(fit, STATA[spec])


@pytest.mark.parametrize(
    "spec, kw",
    [("sys_onestep", dict(robust=False)), ("sys_two_rob", dict(twostep=True))],
)
def test_xtdpdsys_limits(abdata, spec, kw):
    fit = _quiet(sp.xtdpdsys, abdata, y="n", id="id", time="year", lags=1, **kw)
    assert _check_panel(fit, STATA[spec]) >= 24


def test_survey_fits_match_svy(svy):
    d, des = svy
    cons = {"_cons": "Intercept"}
    fit = sp.regress("y ~ d + x1", d, design=des)
    check_fit(fit, STATA["svy_regress"], cons)
    check_fit(sp.svyglm("y ~ d + x1", des), STATA["svy_regress"], cons)
    logit = _quiet(sp.logit, "yb ~ d + x1", d, design=des)
    names = {f"yb:{k}": cons.get(k, k) for k in ("d", "x1", "_cons")}
    check_fit(logit, STATA["svy_logit"], names)


def test_svyglm_residual_dof_is_r(svy):
    fit = sp.svyglm("y ~ d + x1", svy[1], dof="residual")
    check_fit(fit, R["svyglm"], {"(Intercept)": "Intercept"})


def test_cox_design_matches_svy_stcox_and_svycoxph(svy):
    d, des = svy
    kw = dict(data=d, event="status", design=des)
    stata = sp.cox("time ~ d + x1", ties="breslow", **kw)
    check_fit(stata, STATA["svy_stcox"])
    # same coefficients and SEs, R's normal limits
    normal = sp.cox("time ~ d + x1", crit_dist="normal", **kw)
    check_fit(normal, R["svycoxph"])
    default = sp.cox("time ~ d + x1", **kw)
    np.testing.assert_array_equal(default.std_errors, normal.std_errors)
    follows(default, 16)  # 21 PSUs in 5 strata


def test_kaplan_meier_design_limits_are_svykm(svy):
    """``conf_type='log'`` with ``crit_dist='normal'`` is R ``confint`` of a
    ``svykm`` curve, applied to the product-limit curve and its linearised
    variance (``svykm(se = TRUE)`` itself has another curve)."""
    d, des = svy
    kw = dict(duration="time", event="status", design=des)

    def rows(**more):
        tab = sp.kaplan_meier(d, conf_type="log", **kw, **more).survival_table
        return {t: tab[tab["time"] <= float(t)].iloc[-1] for t in ref}

    ref = R["svykm_product_limit"]
    normal95, normal90 = (rows(crit_dist="normal", alpha=a) for a in (0.05, 0.10))
    for t, want in ref.items():
        a, b = normal95[t], normal90[t]
        got = {"b": a["survival"], "se": a["std_err"]}
        got.update(lo95=a["ci_lower"], hi95=a["ci_upper"])
        got.update(lo90=b["ci_lower"], hi90=b["ci_upper"])
        assert compare(got, want, f"svykm {t}", rtol=1e-10) == 6
    # the rule is svykm's own: its curve gives its limits the same way
    for t, want in R["svykm"].items():
        half = stats.norm.ppf(0.975) * want["se"] / want["b"]
        assert want["lo95"] == pytest.approx(want["b"] * np.exp(-half), rel=1e-12)
    # default: the same with t(16), the design degrees of freedom
    for t, row in rows().items():
        half = stats.t.ppf(0.975, 16) * row["std_err"] / row["survival"]
        assert row["ci_upper"] == pytest.approx(row["survival"] * np.exp(half))
    with pytest.raises(sp.MethodIncompatibility, match="survey design"):
        sp.kaplan_meier(d, duration="time", event="status", crit_dist="normal")


def test_cox_crit_dist_needs_a_design(svy):
    with pytest.raises(sp.MethodIncompatibility, match="survey design"):
        sp.cox("time ~ d + x1", data=svy[0], event="status", crit_dist="normal")
    with pytest.raises(sp.MethodIncompatibility, match="crit_dist"):
        sp.cox(
            "time ~ d + x1", data=svy[0], event="status", design=svy[1], crit_dist="z"
        )


@pytest.mark.parametrize(
    "spec, y, kw",
    [
        ("rif_var", "y", dict(statistic="variance")),
        ("rif_gini", "wage", dict(statistic="gini")),
        (
            "rif_q50",
            "y",
            dict(statistic="quantile", tau=0.5, quantile_convention="rifhdreg"),
        ),
    ],
)
def test_rifreg_limits(spec, y, kw):
    data = pd.read_csv(FIXTURES / "scope_dec_data.csv")
    fit = sp.rifreg(f"{y} ~ educ + exper + urban", data, **kw)
    check_fit(fit, STATA[spec], {"_cons": "Intercept"})
    follows(fit, 499)


@pytest.mark.parametrize("vce", ["opg", "oim"])
def test_conditional_arima_limits(vce):
    data = pd.read_csv(FIXTURES / "scope_ts_data.csv")
    kw = dict(data=data, y="a", order=(1, 0, 1))
    names = {"a:_cons": "const", "ARMA:L.ar": "ar.L1", "ARMA:L.ma": "ma.L1"}
    fit = _quiet(sp.arima, method="condition", vce=vce, **kw)
    ref = {k: v for k, v in STATA[f"arima_{vce}"].items() if k in names}
    check_fit(fit, ref, names)
    # R: optim stops 1e-5 standard errors from the maximum, so only the
    # critical value is compared
    css = _quiet(sp.arima, method="css", vce="oim", **kw)
    crit = {(r["hi95"] - r["b"]) / r["se"] for r in R["arima_css"].values()}
    ci = css.conf_int()
    ours = (ci.iloc[:, 1] - css.params) / css.std_errors
    np.testing.assert_allclose(ours, max(crit), rtol=1e-9)
