"""Confidence intervals at 90% and 99% against R.

Until December 2026 almost every comparison of an interval with R or Stata was
made at 95%. Here the level argument of about sixty functions is passed, and
the limits are those an R program prints for its own level argument
(``_fixtures/_generate_opt27_level_R.R``; the packages and versions are in the
fixture). The cases cover each kind of interval of the package: t and normal
quantiles, the log, logit and complementary scales, exact binomial, Poisson,
gamma and F limits, score intervals, inverted tests (Anderson-Rubin, CLR, the
M-statistic), bias-corrected thresholds, and design-based and cluster degrees
of freedom.

The data have ties, missing values, clusters of unequal size, weights and
cluster labels that are not consecutive.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_level_R.json").read_text(encoding="utf-8"))

d = pd.read_csv(FX / "opt27_level.csv")
cd = d.dropna().reset_index(drop=True)  # what R's complete.cases() leaves
panel = pd.read_csv(FX / "opt27_level_panel.csv")
rd = pd.read_csv(FX / "opt27_level_rd.csv")
pairs = pd.read_csv(FX / "opt27_level_pairs.csv")
ages = pd.read_csv(FX / "rd_open_discrete.csv")
frd = pd.read_csv(FX / "rd_iv_frd.csv")

YI = [0.12, 0.35, -0.08, 0.41, 0.27, 0.90, 0.18, 0.66, 0.05, 0.31]
SE = [0.10, 0.14, 0.12, 0.20, 0.09, 0.25, 0.07, 0.24, 0.05, 0.16]
MOD = [1, 2, 0, 3, 2, 1, 4, 3, 1, 2]
BX = np.array([11, 15, 9, 21, 18, 13, 25, 8, 16, 12, 19, 14]) / 100
BX2 = np.array([3, -6, 8, 1, 10, -4, 2, 12, 5, -2, 7, 9]) / 100
BY = np.array([5, 13, -4, 11, 16, 1, 10, 12, 2, 3, 17, 5]) / 100
SX = np.tile([0.010, 0.012, 0.015], 4)
SY = np.tile([0.021, 0.018, 0.030, 0.025], 3)
EVENTS, PEOPLE = [12, 30, 55, 41], [1000, 1500, 1800, 700]
LIMITS = ["ci_lower", "ci_upper"]

#: name in the fixture -> function of alpha that returns the same limits
CASES = {}


def case(*names):
    def add(f):
        for name in names:
            CASES[name] = f if len(names) == 1 else (lambda a, n=name: f(a, n))
        return f

    return add


def limits(fit, *rows):
    """``conf_int()`` of a result, optionally some rows of it."""
    table = fit.conf_int() if callable(getattr(fit, "conf_int", None)) else fit.conf_int
    return table.loc[list(rows)] if rows else table


# ------------------------------------------------ classical and epidemiology
@case("bitest")
def _(a):
    return sp.bitest(successes=37, n=120, p=0.4, alpha=a).ci


@case("prtest")
def _(a):
    return sp.prtest(n=[120, 133], proportion=[37 / 120, 61 / 133], alpha=a).ci


@case("sdtest")
def _(a):
    # sp.sdtest gives the ratio of the standard deviations, var.test of the
    # variances
    return np.square(sp.sdtest(d, "y", "d", alpha=a).ci)


@case("ztest")
def _(a):
    return sp.ztest(d, "y", mu=1, sd=1.7, alpha=a).ci


@case("cohen_kappa")
def _(a):
    first = np.searchsorted([0, 1], d["score"], side="right")
    return sp.cohen_kappa(first, np.minimum(d["ord"], 2), alpha=a).ci


@case("roc_curve")
def _(a):
    return sp.roc_curve(d["b"], d["score"], alpha=a).auc_ci


@case("diagnostic_test_wilson", "diagnostic_test_exact")
def _(a, name):
    cells = dict(tp=61, fn=12, fp=9, tn=88, alpha=a, ci_method=name.split("_")[-1])
    out = []
    for f in (sp.diagnostic_test, sp.sensitivity_specificity):
        r = f(**cells)
        out.append([r.sensitivity_ci, r.specificity_ci])
    assert out[0] == out[1]
    return out[0]


@case("two_by_two")
def _(a):
    r = sp.number_needed_to_treat(41, 59, 22, 78, alpha=a)
    return [r.estimate, *r.ci]


@case("direct_standardize")
def _(a):
    weights = [0.3, 0.3, 0.25, 0.15]
    return sp.direct_standardize(EVENTS, PEOPLE, weights, alpha=a).ci


@case("indirect_standardize")
def _(a):
    reference = [20, 45, 80, 60], [5000, 6000, 6500, 2500]
    return sp.indirect_standardize(sum(EVENTS), *reference, PEOPLE, alpha=a).ci


@case("rmst")
def _(a):
    data = d.assign(event=(d["ev"] == 1).astype(int))
    r = sp.rmst(data, "dur", "event", "d", tau=3, alpha=a)
    arms = r.table.set_index("group")[LIMITS].loc[["1", "0"]].to_numpy()
    return np.vstack([arms, r.contrasts[LIMITS].to_numpy()[:2]])


@case("finegray")
def _(a):
    r = sp.finegray(cd, "dur", "ev", ["x1", "x2", "d"], alpha=a)
    return np.exp(limits(r))


@case("cuminc")
def _(a):
    out = []
    for kind in ("linear", "log-log"):
        r = sp.cuminc(d, "dur", "ev", alpha=a, conf_type=kind)
        t = r.cif_table[r.cif_table["cause"] == 1]
        out += [t[t["time"] <= at][LIMITS].iloc[-1] for at in (1, 2, 3)]
    return out


# ------------------------------------------- meta-analysis, Mendelian randomisation
_KINDS = [f"{m}_{h}" for m in ("DL", "REML") for h in ("z", "knha")]


@case(*[f"meta_analysis_{k}" for k in _KINDS])
def _(a, name):
    _, _, method, test = name.split("_")
    return sp.meta_analysis(YI, SE, method=method, hksj=test == "knha", alpha=a).ci


@case(*[f"meta_regression_{k}" for k in _KINDS])
def _(a, name):
    _, _, method, test = name.split("_")
    r = sp.meta_regression(YI, SE, MOD, method=method, hksj=test == "knha", alpha=a)
    return limits(r)


@case("trim_and_fill")
def _(a):
    return sp.trim_and_fill(YI, SE, alpha=a).ci


@case("mr_ivw_fixed_normal", "mr_ivw_random_normal")
def _(a, name):
    r = sp.mr_ivw(BX, BY, SX, SY, alpha=a, model=name.split("_")[2])
    return [r["ci_lower"], r["ci_upper"]]


@case("mr_egger_t")
def _(a):
    r = sp.mr_egger(BX, BY, SX, SY, alpha=a)
    return [r["ci_lower"], r["ci_upper"]]


@case("mr_multivariable")
def _(a):
    snps = pd.DataFrame({"b1": BX, "b2": BX2, "beta_y": BY, "se_y": SY})
    r = sp.mr_multivariable(snps, exposures=["b1", "b2"], alpha=a)
    return r.direct_effect[["ci_low", "ci_high"]]


# ---------------------------------------------------------- linear regression
@case("ancova")
def _(a):
    return limits(sp.ancova(d, "y", "d", ["x1", "x2"], robust="nonrobust", alpha=a))


@case("lm_lin")
def _(a):
    return limits(sp.lm_lin(d, "y", "d", ["x1", "x2"], alpha=a))


@case("lm_lin_cluster")
def _(a):
    where = dict(cluster="g", vce="CR2", alpha=a)
    return limits(sp.lm_lin(d, "y", "d", ["x1", "x2"], **where))


@case("cr2_se")
def _(a):
    return limits(sp.cr2_se(sp.regress("y ~ d + x1 + x2", cd), cd, "g", alpha=a))


@case("hdfe_ols")
def _(a):
    r = sp.hdfe_ols("y ~ d + x1 + x2 | st", cd, cluster="g", alpha=a)
    return r.tidy()[["conf_low", "conf_high"]]


@case("nlcom")
def _(a):
    return sp.nlcom(sp.regress("y ~ d + x1 + x2", cd), "_b[x1]/_b[x2]", alpha=a)["ci"]


@case("marginal_effects")
def _(a):
    fit = sp.logit("b ~ d + x1 + x2", cd)
    average = dict(newdata=cd, conf_level=1 - a)
    first = dict(newdata=cd.head(3), conf_level=1 - a)
    tables = [
        sp.avg_comparisons(fit, variables="d", **average),
        sp.avg_predictions(fit, **average),
        sp.avg_slopes(fit, variables="x1", **average),
        sp.hypotheses(fit, "x1 + x2 = 0", conf_level=1 - a),
        sp.comparisons(fit, variables="d", **first),
        sp.slopes(fit, variables="x1", **first),
    ]
    return np.vstack([t[["conf_low", "conf_high"]] for t in tables])


@case("robreg")
def _(a):
    return limits(
        sp.robreg("y ~ d + x1 + x2", cd, vce="avar1", efficiency=0.95, alpha=a)
    )


@case("conley")
def _(a):
    data = cd.assign(lat=30 + cd["z1"], lon=100 + cd["z2"])
    fit = sp.regress("y ~ d + x1", cd)
    return limits(sp.conley(fit, data, "lat", "lon", 60, alpha=a))


# ------------------------------------------------------- likelihood estimators
@case("probit", "cloglog")
def _(a, name):
    f = getattr(sp, name)
    return limits(f("b ~ d + x1 + x2", d, alpha=a, information="expected"))


@case("ordinal_model")
def _(a):
    r = sp.ordinal_model("ord ~ d + x1 + x2", cd, alpha=a)
    return limits(r, "/cut1", "/cut2", "/cut3", "d", "x1", "x2")


@case("gologit")
def _(a):
    # clm models P(Y <= j), gologit P(Y > j): other sign, ends exchanged
    r = sp.gologit(cd, formula="ord ~ d + x1 + x2", alpha=a)
    rows = [f"{j}:{x}" for x in ("_cons", "d", "x1", "x2") for j in range(3)]
    return -limits(r, *rows).to_numpy()[:, ::-1]


@case("survreg")
def _(a):
    data = d.assign(event=(d["ev"] == 1).astype(int))
    r = sp.survreg("dur + event ~ d + x1 + x2", data, alpha=a)
    return limits(r, "_cons", "d", "x1", "x2")


@case("cox_frailty")
def _(a):
    data = cd.assign(event=(cd["ev"] == 1).astype(int))
    return limits(sp.cox_frailty("dur + event ~ d + x1", data, "g", theta=0.3, alpha=a))


@case("heckman")
def _(a):
    data = cd.assign(ys=cd["y"].where(cd["sel"] == 1))
    r = sp.heckman(
        data,
        "ys",
        ["x1", "d"],
        select="sel",
        z=["z1", "x1"],
        method="mle",
        alpha=a,
    )
    rows = ["select:Intercept", "select:z1", "select:x1", "sigma", "rho"]
    return limits(r, *rows[:3], "d", *rows[3:])


@case("path_analysis")
def _(a):
    model = "e1 ~ a*z1 + x1\n y ~ b*e1 + z1 + x1\n ab := a*b"
    t = sp.path_analysis(model, cd, alpha=a).params
    return t.loc[t["op"].isin(["~", ":="]), LIMITS]


@case("gee")
def _(a):
    return limits(sp.gee("b ~ d + x1 + x2", cd, "g", family="binomial", alpha=a))


@case("svyglm", "svymean", "svytotal")
def _(a, name):
    design = sp.svydesign(cd, weights="w", cluster="g")
    what = "y ~ d + x1" if name == "svyglm" else "y"
    return limits(getattr(sp, name)(what, design, alpha=a))


# ------------------------------------------------------------- inverted tests
@case("anderson_rubin_ci", "anderson_rubin_ci_one", "conditional_lr_ci")
def _(a, name):
    f = getattr(sp, name.replace("_one", ""))
    z = ["z1"] if name.endswith("one") else ["z1", "z2"]
    r = f("y", "e1", z, ["x1", "x2"], data=cd, level=1 - a)
    return [r.lower, r.upper]


@case("rosenbaum_mstat")
def _(a):
    how = dict(gamma=1.2, alternative="two-sided", ci=True, alpha=a)
    r = sp.rosenbaum_mstat(pairs, "y", "treat", "set", **how)
    return r.detail[LIMITS]


@case("rosenbaum_gamma")
def _(a):
    wide = pairs.pivot(index="set", columns="treat", values="y")
    how = dict(gamma_grid=[1, 1.3], estimates=True, alpha=a)
    return sp.rosenbaum_gamma(wide[1], wide[0], **how).detail[LIMITS]


# ------------------------------------------------- event studies and thresholds
@case("callaway_santanna")
def _(a):
    how = dict(x=["x"], base_period="varying", alpha=a)
    fit = sp.callaway_santanna(panel, "y", "first", "t", "i", **how)
    table = sp.aggte(fit, type="dynamic", alpha=a, bstrap=False).detail
    return table[["relative_time", *LIMITS]]


@case("sun_abraham")
def _(a):
    fit = sp.sun_abraham(panel, "y", "first", "t", "i", alpha=a, share_variance=False)
    return fit.model_info["event_study"][["relative_time", *LIMITS]]


@case("etwfe")
def _(a):
    how = dict(cgroup="nevertreated", alpha=a)
    fit = sp.etwfe(panel, "y", "i", "t", "first", **how)
    np.testing.assert_array_equal(limits(sp.etwfe_emfx(fit, alpha=a)), limits(fit))
    return limits(fit)


@case("rdmc")
def _(a):
    fit = sp.rdmc(rd, "y", "x", cutoff_var="cut", alpha=a)
    return [r["ci_robust"] for r in fit.cutoff_results]


@case("rdhte")
def _(a):
    data = rd.assign(centred=rd["x"] - rd["cut"])
    return sp.rdhte(data, "y", "centred", "k", h=0.45, alpha=a).detail[LIMITS]


# ------------------- bias-aware limits, resampling, posteriors, partial identification
@case("rd_discrete_bsd", "rd_discrete_bme")
def _(a, name):
    how = dict(M=0.05, h=5) if name.endswith("bsd") else dict(h=4)
    return sp.rd_discrete(ages, "y", "age", c=18, method=name[-3:], alpha=a, **how).ci


@case("rd_bias_aware_fuzzy")
def _(a):
    # RDHonest's interval; ``ci`` of the result is the Anderson-Rubin type set
    how = dict(M_y=1.0, M_d=0.5, h=0.5, alpha=a)
    fit = sp.rd_bias_aware_fuzzy(frd, "y", "x", "d", **how)
    same = fit.model_info["bias_aware"]["rdhonest"]
    return [same["conf.low"], same["conf.high"]]


@case("wild_cluster_boot")
def _(a):
    # ten clusters: both programs run through all 1,024 sign vectors
    data = cd.assign(cl=((cd["g"] - 1) // 7) % 10)
    fit = sp.regress("y ~ d + x1 + x2", data)
    how = dict(variable="d", n_boot=9999, confidence_set=True, alpha=a)
    out = sp.wild_cluster_boot(fit, data, "cl", **how)
    assert out["enumerated"] and out["n_boot"] == 1024
    return out["ci_inverted"]


@case("sensitivity_rr")
def _(a):
    moments = json.loads((FX / "sensitivity_rr_inputs.json").read_text("utf-8"))
    one = moments[next(k for k in moments if k != "_provenance")]
    out = sp.sensitivity_rr(
        one["betahat"],
        sigma=one["sigma"],
        num_pre_periods=one["npre"],
        l_vec=one["l_vec"],
        Mbar=[0, 0.5, 1],
        honestdid_method="Conditional",
        alpha=a,
    )
    return np.column_stack([out.ci_lower, out.ci_upper])


@case("bayes_conjugate")
def _(a):
    how = dict(level=1 - a)
    fits = [
        sp.bayes_conjugate(37, trials=120, prior=(1, 1), **how),
        sp.bayes_conjugate(138, exposure=50.0, model="poisson", prior=(2, 0.5), **how),
    ]
    return [f.table[["lower", "upper"]].iloc[0] for f in fits]


@case("power")
def _(a):
    return [
        sp.power_two_proportions(n=280, p1=0.3, p2=0.45, alpha=a).power,
        sp.power_case_control(140, 2.0, 0.3, alpha=a).power,
        sp.power_rct(n=300, effect_size=0.4, alpha=a).power,
    ]


# --------------------------------------------------------------------- the test
def numbers(tree):
    if isinstance(tree, dict):
        tree = list(tree.values())
    if isinstance(tree, list):
        return [v for branch in tree for v in numbers(branch)]
    return [float(tree)]


#: part of the fixture that the function reports
SUBSET = {
    "diagnostic_test_wilson": lambda r: [r["sensitivity"], r["specificity"]],
    "diagnostic_test_exact": lambda r: [r["sensitivity"], r["specificity"]],
    "two_by_two": lambda r: r["nnt"],
    "mr_egger_t": lambda r: r["slope"],
    "conditional_lr_ci": lambda r: r["limits"],
    "rosenbaum_mstat": lambda r: r["limits"],
    "rosenbaum_gamma": lambda r: [r["1"]["limits"], r["1.3"]["limits"]],
    "rdmc": lambda r: [r["1"], r["2"], r["3"]],
}


@pytest.mark.parametrize("level", ["90", "99"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_limits(name, level):
    want = numbers(SUBSET.get(name, lambda r: r)(R[name][level]))
    got = np.asarray(CASES[name](1 - int(level) / 100), dtype=float).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-7)


def test_every_case_of_the_fixture_is_compared():
    #: mr_ivw and mr_egger have one distribution each: normal, and t
    other = {"mr_ivw_fixed_t", "mr_ivw_random_t", "mr_egger_normal"}
    assert set(R) - set(CASES) == other | {"versions"}
