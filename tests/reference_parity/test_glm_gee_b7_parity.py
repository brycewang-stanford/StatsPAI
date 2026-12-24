"""``sp.glm`` and ``sp.gee`` options against Stata 18 and R 4.5.

HAC kernels, linear constraints, the canonical negative binomial link,
leverage / standardized residuals / Cook's distance, ``sp.estat(, "gof")``,
``xtgee, corr(ar k)`` and the fixed-alpha negative binomial GEE against Stata
(``b7_count_models_stata.csv``); the Tweedie family and user-defined
variance and link functions against R (``b7_glm_tweedie_R.json``). Same bytes
on both sides.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
COEFS = {"x1": "x1", "x2": "x2", "z1": "z1", "Intercept": "_cons"}


@lru_cache(maxsize=None)
def _tables():
    d = pd.read_csv(FIX / "b7_count_data.csv")
    d["fw"] = 1 + (np.arange(1, len(d) + 1) % 3)
    d["c"] = (d.y + 0.5) * (1 + 0.3 * d.z1)
    d["fail"] = 3  # trials m = y + 3
    ref = pd.read_csv(
        FIX / "b7_count_models_stata.csv", skipinitialspace=True, na_values="."
    )
    ref["name"] = ref["name"].str.rpartition(":")[2]
    refs = {k: g.set_index("name")[["b", "se"]] for k, g in ref.groupby("case")}
    gee = pd.read_csv(FIX / "b7_gee_data.csv")
    tw = pd.read_csv(FIX / "b7_glm_tweedie_data.csv")
    r = json.loads((FIX / "b7_glm_tweedie_R.json").read_text(encoding="utf-8"))
    return d, refs, gee, tw, r


def _data():
    return _tables()[0].copy()


def _ref(case):
    return _tables()[1][case]


def _close(fit, case, b_tol=1e-8, se_rtol=1e-8):
    ref = _ref(case)
    for ours in fit.params.index:
        if ours == "lnalpha":
            continue
        row = ref.loc[COEFS[ours]]
        assert abs(fit.params[ours] - row.b) <= b_tol, ours
        if row.se < 1e-7:
            # held at its constraint: no variance (Stata's is rounding noise)
            assert fit.std_errors[ours] < 1e-7, ours
        else:
            assert abs(fit.std_errors[ours] / row.se - 1) <= se_rtol, ours


# -- sp.glm against Stata ----------------------------------------------------


@pytest.mark.parametrize("kernel", ["nwest", "gallant", "anderson"])
def test_hac_kernels(kernel):
    d = _data()
    f = "y ~ x1 + x2"
    opts = dict(data=d, family="poisson", tol=1e-13)
    fit = sp.glm(f, vce=f"hac {kernel} 4", **opts)
    # Bartlett and Parzen agree to 1e-14. The quadratic spectral standard
    # errors differ from Stata's by 6e-9 to 2e-8; the cause was not located (a
    # rounded pi does not reproduce it)
    tol = 3e-8 if kernel == "anderson" else 1e-11
    _close(fit, f"hac_poisson_{kernel}", se_rtol=tol)
    named = {"nwest": "bartlett", "gallant": "parzen", "anderson": "qs"}[kernel]
    same = sp.glm(f, robust="hac", lags=4, hac_kernel=named, **opts)
    np.testing.assert_array_equal(fit.std_errors, same.std_errors)
    fit = sp.glm(
        "c ~ x1 + x2", data=d, family="gamma", link="log", vce=f"hac {kernel} 4"
    )
    _close(fit, f"hac_gamma_{kernel}", se_rtol=2e-8)


def test_linear_constraints():
    d = _data()
    f = "y ~ x1 + x2 + z1"
    one = sp.glm(f, data=d, family="poisson", constraints="x1 = 0.4")
    both = sp.glm(f, data=d, family="poisson", constraints=["x1 + x2 = 0.2"])
    for fit, case in ((one, "cns_one"), (both, "cns_sum")):
        _close(fit, case)
        ref = _ref(case).b
        assert fit.diagnostics["Log-Likelihood"] == pytest.approx(ref["ll"], rel=1e-11)
        assert fit.diagnostics["Deviance"] == pytest.approx(ref["deviance"], rel=1e-11)
        assert fit.data_info["df_resid"] == ref["df"]
    k = dict(data=d, family="poisson", constraints=["x1 + x2 = 0.2"])
    _close(sp.glm(f, vce="robust", **k), "cns_sum_robust")
    _close(sp.glm(f, cluster="id", **k), "cns_sum_cluster")
    fit = sp.glm(
        "c ~ x1 + x2 + z1",
        data=d,
        family="gamma",
        link="log",
        constraints=["x1 = 0.4", "x1 + x2 = 0.2"],
        tol=1e-12,
    )
    _close(fit, "cns_gamma", b_tol=1e-7, se_rtol=1e-7)
    assert fit.diagnostics["Dispersion"] == pytest.approx(
        _ref("cns_gamma").b["phi"], rel=1e-8
    )


def test_canonical_negative_binomial_link():
    d = _data()
    # alpha estimated jointly with the coefficients: SSC cnbreg
    fit = sp.glm("y ~ x1 + x2", data=d, family="negative_binomial", link="nbinomial")
    ref = _ref("nb_canonical")
    for name, stata in (("x1", "x1"), ("x2", "x2")):
        assert abs(fit.params[name] - ref.b[stata]) <= 1e-6
        assert fit.std_errors[name] == pytest.approx(ref.se[stata], rel=1e-6)
    assert fit.diagnostics["Log-Likelihood"] == pytest.approx(ref.b["ll"], abs=1e-7)
    # alpha given: Stata glm, family(nbinomial #) link(nbinomial)
    ref = _ref("nb_canonical_fixed")
    fit = sp.glm(
        "y ~ x1 + x2",
        data=d,
        family="negative_binomial",
        link="nbinomial",
        nb_alpha=ref.b["alpha"],
    )
    _close(fit, "nb_canonical_fixed", b_tol=1e-7, se_rtol=1e-6)
    assert fit.diagnostics["Deviance"] == pytest.approx(ref.b["deviance"], rel=1e-10)


INFLUENCE = {
    1: ("c ~ x1 + x2", dict(weights="fw")),
    2: ("cbind(y, fail) ~ x1 + x2", dict(family="binomial")),
    3: ("y ~ x1 + x2", dict(family="poisson")),
    4: ("c ~ x1 + x2", dict(family="gamma", link="log")),
}


@pytest.mark.parametrize("i", list(INFLUENCE))
def test_influence_matches_predict_after_glm(i):
    formula, opts = INFLUENCE[i]
    fit = sp.glm(formula, data=_data(), tol=1e-13, **opts)
    # the gamma with a log link: Stata's ml leaves the estimates 1e-9 away
    tol = 1e-7 if i == 4 else 1e-9

    def stata(name):
        t = _ref(f"infl{i}_{name}").b
        return t.loc[[str(r) for r in range(1, 21)]].to_numpy()

    table = fit.influence().iloc[:20]
    for ours, theirs in (("hat", "hat"), ("cooksd", "cooksd")):
        np.testing.assert_allclose(table[ours], stata(theirs), rtol=tol)
    for kind in ("pearson", "deviance"):
        for option in (None, "standardized", "studentized", "modified"):
            r = fit.residuals(kind, **({option: True} if option else {}))
            name = kind if option is None else f"{kind}_{option}"
            np.testing.assert_allclose(r[:20], stata(name), rtol=tol, err_msg=name)


def test_poisson_goodness_of_fit():
    d = _data()
    plain = sp.estat(sp.poisson("y ~ x1 + x2", data=d), "gof", print_results=False)
    k = dict(weights="fw", weights_as="frequency", exposure="expo")
    fw = sp.poisson("y ~ x1 + x2", data=d, **k)
    fw_glm = sp.glm("y ~ x1 + x2", data=d, family="poisson", **k)
    for got, case in (
        (plain, "gof"),
        (sp.estat(fw, "gof", print_results=False), "gof_fw"),
        (sp.estat(fw_glm, "gof", print_results=False), "gof_fw"),
    ):
        ref = _ref(case).b
        assert got["df"] == ref["df"]
        assert got["deviance"] == pytest.approx(ref["chi2_d"], rel=1e-10)
        # first order in the coefficients, so to Stata's tolerance only
        assert got["pearson"] == pytest.approx(ref["chi2_p"], rel=1e-7)
    # the statistics printed with the fit count the frequencies too
    assert fw.diagnostics["Deviance"] == pytest.approx(fw_glm.diagnostics["Deviance"])


# -- sp.gee against Stata xtgee ----------------------------------------------

GEE = {
    "ar1": dict(corstr="ar1"),
    "ar2": dict(corstr="ar 2"),
    "ar3": dict(corstr="ar3"),
    "ar2_robust": dict(corstr="ar2", vce="robust"),
    "ar2_nmp": dict(corstr="ar2", dof_correction=True),
    "ar2_poisson": dict(corstr="ar2", family="poisson", exposure="expo", scale=1),
    "nb_ind": dict(
        corstr="independence", family="negative_binomial", nb_alpha=0.6, scale=1
    ),
    "nb1_exch": dict(corstr="exchangeable", family="negative_binomial", scale=1),
    "nb1_ar2": dict(corstr="ar2", family="negative_binomial", scale=1),
}


@pytest.mark.parametrize("sample", ["all", "bal"])
@pytest.mark.parametrize("case", list(GEE))
def test_gee_matches_xtgee(case, sample):
    d = _tables()[2].copy()
    if sample == "bal":
        d = d[d.bal == 1]
    opts = {"vce": "model", "dof_correction": False, "ssc": "stata", **GEE[case]}
    order = case.partition("ar")[2][:1]
    if sample == "all" and order.isdigit() and int(order) > 1:
        # xtgee, corr(ar k) drops the clusters with k rows or fewer; sp.gee
        # keeps them, so give it Stata's sample
        d = d[d.groupby("id").t.transform("size") > int(order)]
    if opts.get("family", "").startswith("neg"):
        opts["link"] = "log"
    y = "yn" if "family" in opts else "yc"
    fit = sp.gee(f"{y} ~ x1 + x2", d, id="id", time="t", tol=1e-12, **opts)
    ref = _ref(f"gee_{sample}_{case}")
    assert fit.data_info["nobs"] == ref.b["N"]
    _close(fit, f"gee_{sample}_{case}", b_tol=1e-9, se_rtol=1e-9)
    R = fit.model_info["working_correlation"]
    lags = [n for n in ref.index if n.startswith("r") and n[1:].isdigit()]
    for n in lags:
        if int(n[1:]) < len(R):
            assert abs(R[0, int(n[1:])] - ref.b[n]) <= 1e-9


def test_gee_negative_binomial_other_alpha():
    # xtgee evaluates the correlation moments of family(nbinomial .6) at
    # 1 / .6, so the two differ in the fourth digit when the correlation is
    # estimated. statsmodels 0.15.0 GEE with NegativeBinomial(alpha=.6) and
    # an exchangeable correlation gives these numbers.
    d = _tables()[2]
    fit = sp.gee(
        "yn ~ x1 + x2",
        d,
        id="id",
        time="t",
        family="negative_binomial",
        link="log",
        corstr="exchangeable",
        nb_alpha=0.6,
        tol=1e-12,
    )
    b = [0.64649479, 0.29400426, -0.16079928]
    se = [0.0520354, 0.0345937, 0.07896115]
    np.testing.assert_allclose(fit.params, b, atol=1e-8)
    np.testing.assert_allclose(fit.std_errors, se, atol=1e-7)
    rho = fit.model_info["working_correlation"][0, 1]
    assert abs(rho - 0.05642054760398135) <= 1e-9


# -- Tweedie and user-defined families against R -----------------------------


def test_tweedie_density():
    from statspai.regression._glm_tweedie import tweedie_log_density

    cases = {k: v for k, v in _tables()[4].items() if k.startswith("density")}
    assert len(cases) == 6
    for v in cases.values():
        d = np.exp(tweedie_log_density(np.array(v["y"]), 1.7, v["phi"][0], v["p"][0]))
        np.testing.assert_allclose(d, v["d"], rtol=1e-11)


def _r_close(fit, case, tol=2e-8):
    ref = _tables()[4][case]
    np.testing.assert_allclose(fit.params, ref["b"], atol=tol)
    np.testing.assert_allclose(fit.std_errors, ref["se"], rtol=tol)
    assert fit.diagnostics["Dispersion"] == pytest.approx(ref["phi"][0], rel=tol)
    assert fit.diagnostics["Deviance"] == pytest.approx(ref["deviance"][0], rel=1e-12)
    assert fit.data_info["df_resid"] == ref["df"][0]


def test_tweedie_at_a_known_power():
    d = _tables()[3].copy()
    d["tw_up"] = d.tw + 0.5
    k = dict(data=d, family="tweedie", information="expected", tol=1e-13)
    f = "tw ~ x1 + x2"
    _r_close(sp.glm(f, tweedie_power=1.5, **k), "tweedie_15")
    _r_close(sp.glm(f, tweedie_power=1.6, weights="wt", **k), "tweedie_16w")
    _r_close(sp.glm(f, tweedie_power=1.3, link="sqrt", **k), "tweedie_id")
    _r_close(sp.glm("tw_up ~ x1 + x2", tweedie_power=3, **k), "tweedie_3")


def test_tweedie_power_by_maximum_likelihood():
    d, r = _tables()[3], _tables()[4]
    fit = sp.glm("tw ~ x1 + x2", data=d, family="tweedie", tol=1e-13)
    # cplm::cpglm maximises over (b, phi, p); its optimiser stops at ~1e-6
    assert fit.model_info["tweedie_power"] == pytest.approx(
        r["cpglm"]["p"][0], abs=1e-6
    )
    np.testing.assert_allclose(fit.params, r["cpglm"]["b"], atol=1e-6)
    # the same maximum found in R over tweedie::dtweedie_series
    assert fit.model_info["tweedie_power"] == pytest.approx(
        r["profile"]["p"][0], abs=1e-6
    )
    assert fit.diagnostics["Log-Likelihood"] == pytest.approx(
        r["profile"]["ll"][0], abs=1e-8
    )
    at = sp.glm("tw ~ x1 + x2", data=d, family="tweedie", tweedie_power=1.5)
    assert at.diagnostics["Log-Likelihood"] == pytest.approx(
        r["profile_15"]["ll"][0], abs=1e-8
    )


def test_user_defined_variance_and_link():
    d = _tables()[3]
    k = dict(data=d, information="expected", tol=1e-13)
    wedderburn = sp.custom_family(
        lambda m: (m * (1 - m)) ** 2, bounds=(0, 1), default_link="logit"
    )
    _r_close(sp.glm("prop ~ x1 + x2", family=wedderburn, **k), "wedderburn")
    linear = sp.custom_family(lambda m: m, bounds=(0, None))
    _r_close(sp.glm("tw ~ x1 + x2", family=linear, link="log", **k), "quasi_mu")
    root = sp.custom_link(lambda m: 3 * np.sqrt(m), lambda e: (e / 3) ** 2)
    _r_close(sp.glm("wt ~ x1 + x2", family="poisson", link=root, **k), "pois_link")


# -- HC2 / HC3 under non-canonical links, R sandwich::vcovHC -----------------


@pytest.mark.parametrize("kind", ["HC2", "HC3"])
@pytest.mark.parametrize(
    "case, formula, opts",
    [
        ("hc_gamma_log", "up ~ x1 + x2", dict(family="gamma", link="log")),
        ("hc_poisson_sqrt", "wt ~ x1 + x2", dict(family="poisson", link="sqrt")),
        ("hc_gaussian_log", "up ~ x1 + x2", dict(family="gaussian", link="log")),
    ],
)
def test_leverage_adjusted_variance(case, formula, opts, kind):
    d = _tables()[3].head(60)
    d = d.assign(up=d["tw"] + 0.5)
    fit = sp.glm(formula, data=d, robust=kind, tol=1e-13, **opts)
    ref = _tables()[4][case]
    np.testing.assert_allclose(fit.params, ref["b"], atol=1e-10)
    np.testing.assert_allclose(fit.std_errors, ref[kind], rtol=1e-10)


@pytest.mark.parametrize("kind", ["HC2", "HC3"])
@pytest.mark.parametrize("link", ["probit", "cloglog"])
@pytest.mark.parametrize(
    "case, weights",
    [
        ("plain", {}),
        ("prior", dict(weights="w", weights_as="sampling")),
        ("frequency", dict(weights="k", weights_as="frequency")),
    ],
)
def test_leverage_adjusted_variance_binary(link, kind, case, weights):
    # the data and the R output of test_binary_hc_parity.py
    d = pd.read_csv(FIX / "marginaleffects_data.csv").head(120)
    d = d.assign(k=[1, 2, 3] * 40)
    ref = json.loads((FIX / "glm_hc_R.json").read_text(encoding="utf-8"))[link][case]
    fit = sp.glm(
        "y ~ x * b + z + C(g)",
        data=d,
        family="binomial",
        link=link,
        robust=kind,
        tol=1e-13,
        **weights,
    )
    own = {"(Intercept)": "Intercept", "g1": "C(g)[T.1]", "g2": "C(g)[T.2]"}
    names = [own.get(n, n) for n in ref["names"]]
    np.testing.assert_allclose(fit.std_errors[names], ref[kind], rtol=1e-9)
