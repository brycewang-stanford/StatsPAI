"""Design, bounds, matching, MTE, survival and testing functions vs R.

Their other reference is Stata (or a Python package). Generator:
``_fixtures/_generate_side_s2_classic_R.R`` -- ``gsDesign``, ``rpact``,
``MatchIt``, ``CondIndTests``, ``dml.sensemakr``, the authors' ``leebounds``
scripts, and base R (``lm``, ``glm``, ``t.test``, ``survreg``) with stacked
estimating equations where no command returns the quantity.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp
from tests.dml_oof_helpers import _training_records

FIX = Path(__file__).parent / "_fixtures"
R = pd.read_csv(FIX / "side_s2_classic_R.csv", index_col="key")["value"].astype(float)


def ref(key):
    if key in R.index:
        return np.array([R[key]])
    k = [i for i in R.index if i.startswith(f"{key}[")]
    assert k, key
    return R[k].to_numpy()


def close(ours, want, rtol=1e-9, atol=0.0):
    ours = np.asarray(ours, float).ravel()
    np.testing.assert_allclose(ours, want, rtol=rtol, atol=atol)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ------------------------------------------------------------- group_sequential
GS = {
    "of3": dict(n_looks=3, efficacy="obfleming"),
    "poc4": dict(n_looks=4, power=0.9, efficacy="pocock"),
    "wt5": dict(n_looks=5, power=0.9, efficacy="wtsiatis", efficacy_param=0.25),
    "ldof4": dict(n_looks=4, efficacy="errobfleming"),
    "ldpoc3u": dict(
        information=[0.25, 0.6, 1.0],
        alpha=0.025,
        power=0.9,
        side="upper",
        efficacy="errpocock",
    ),
    "kd3u": dict(n_looks=3, side="upper", efficacy="kdemets", efficacy_param=2),
    "hsd4u": dict(
        n_looks=4, alpha=0.025, side="upper", efficacy="hsdecani", efficacy_param=-4
    ),
}
for _b in ("bind", "nonbind"):
    GS[_b] = dict(
        n_looks=3,
        alpha=0.025,
        power=0.9,
        side="upper",
        efficacy="hsdecani",
        efficacy_param=-4,
        futility="hsdecani",
        futility_param=-2,
        binding=_b == "bind",
    )


@pytest.mark.parametrize("key", GS)
def test_group_sequential(key):
    r = sp.group_sequential(**GS[key])
    b = r.boundaries
    # gsDesign accepts a tolerance of 1e-8 at best for ldof4
    close(b["efficacy_upper"], ref(f"gs.{key}.u"), 5e-7)
    if "futility" in GS[key]:
        close(b["futility_lower"], ref(f"gs.{key}.l"), 1e-7)
    close(r.info_ratio, ref(f"gs.{key}.infl"), 1e-7)
    close([r.expected_info_h0, r.expected_info_h1], ref(f"gs.{key}.en"), 1e-7)
    if key == "of3":  # rpact: its own search stops at 1e-10 of the alpha
        close(b["efficacy_upper"], ref("gs.rpact.crit"), 1e-7)
        close(b["alpha_spent"], ref("gs.rpact.spent"), 3e-7)
        close(r.info_ratio, ref("gs.rpact.infl"), 1e-7)


# --------------------------------------------------------------- optimal_design
@pytest.mark.parametrize(
    "key, mde, sigma, power, alpha, p",
    [
        ("a", 0.2, 1.0, 0.8, 0.05, 0.5),
        ("b", 0.35, 2.1, 0.95, 0.05, 0.5),
        ("c", 0.2, 1.0, 0.8, 0.05, 0.3),
        ("d", 0.5, 1.3, 0.9, 0.01, 2 / 3),
    ],
)
def test_optimal_design(key, mde, sigma, power, alpha, p):
    n = R[f"od.{key}"]  # rpact's fractional total
    kw = dict(sigma=sigma, power=power, alpha=alpha, prop_treat=p)
    r = sp.optimal_design(mde=mde, **kw)
    big = max(p, 1 - p)
    assert r.n_per_arm == int(np.ceil(big * n))
    assert abs(r.n_total - n) < 2 + 1e-9
    # the inverse problem has no rounding: the detectable effect scales with
    # the root of the sample size, so rpact's n must give the effect back
    m = int(round(n))
    r = sp.optimal_design(n=m, **kw)
    close(r.mde * np.sqrt(m / n), mde, 1e-7)


# --------------------------------------------------- attrition_test, balance_check
@pytest.fixture(scope="module")
def attr():
    return pd.read_csv(FIX / "misc_sens_attr.csv")


def test_attrition_test(attr):
    for correct in (True, False):
        r = sp.attrition_test(attr, "treat", "obs", ["age", "inc"], correction=correct)
        want = ref(f"at.chi2.{str(correct).upper()}")
        close([r.diff_test_stat, r.diff_p_value], want)
    t = r.covariate_tests.set_index("variable")
    for v in ("age", "inc"):
        close(t.loc[v, ["coef", "se", "p_value"]], ref(f"at.reg.{v}"))


def test_balance_check(attr):
    for equal in (True, False):
        b = sp.balance_check(attr, "treat", ["b1", "b2", "b3"], equal_var=equal)
        t = b.table.set_index("variable")
        for v in t.index:
            got = t.loc[v, ["mean_treat", "mean_control", "t_stat", "p_value"]]
            close(got, ref(f"ba.{v}.{str(equal).upper()}"))
    close(t["norm_diff"], ref("ba.nd"))
    close([b.omnibus_f, b.omnibus_p], ref("ba.F"))


# ----------------------------------------------------------------------- gpscore
def test_gpscore():
    r = sp.gpscore(
        pd.read_csv(FIX / "gps_hirano_imbens_data.csv"),
        "t",
        ["x1", "x2", "x3"],
        transform="log",
        cutpoints=[1, 2, 3],
        gps_blocks=4,
    )
    close(r.sigma, ref("gps.sigma"))
    close(r.gps, ref("gps.r"), 1e-8)
    for (j, v), row in r.balance.iterrows():
        close(row[["difference", "std_error"]], ref(f"gps.bal.{j}.{v}"), 1e-8)


# --------------------------------------------------------------- discrete_hazard
def test_discrete_hazard():
    r = sp.discrete_hazard(
        "weeks + exit ~ x1 + x2",
        data=pd.read_csv(FIX / "discrete_hazard_sim.csv"),
        baseline="log",
        frailty="none",
    )
    names = {"x1": "x1", "x2": "x2", "log(t)": None, "(Intercept)": None}
    b, se = r.params, r.std_errors
    names["log(t)"] = next(k for k in b.index if "log" in k.lower() or k == "logt")
    names["(Intercept)"] = next(
        k for k in b.index if "cons" in k.lower() or "intercept" in k.lower()
    )
    close([b[v] for v in names.values()], [R[f"dh.b.{k}"] for k in names], 1e-7)
    # numerically differentiated information in R
    close([se[v] for v in names.values()], [R[f"dh.se.{k}"] for k in names], 1e-7)
    close(r.model_info["ll"], ref("dh.ll"), 1e-11)


# -------------------------------------------------------------------- stteffects
@pytest.mark.parametrize("key", ["ra.ATE", "ra.ATET", "ipw.ATE"])
def test_stteffects(key):
    method, estimand = key.split(".")
    x = ["x1", "x2"]
    kw = {"covariates": x}
    if method == "ipw":
        kw = {"treat_covariates": x, "censor_covariates": ["x1"]}
    d = pd.read_csv(FIX / "stteffects_data.csv")
    r = sp.stteffects(d, "time", "event", "a", method=method, estimand=estimand, **kw)
    t = r.detail.set_index("term")
    got = [r.estimate, r.se, *t.loc["POmean0", ["estimate", "se"]]]
    close(got, ref(f"st.{key}"), 1e-7)


# ---------------------------------------------------------------------- psmatch2
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("caliper", [None, 0.02])
def test_psmatch2(k, caliper):
    d = pd.read_csv(FIX / "psmatch2_data.csv")[["x1", "x2", "d", "y"]]
    r = quiet(
        sp.psmatch2,
        d,
        treat="d",
        outcome="y",
        covariates=["x1", "x2"],
        neighbor=k,
        caliper=caliper,
    )
    md = r.matched_data
    close(md["_pscore"], ref("pm.e"), 1e-9)
    w = md.loc[md["d"] == 0, "_weight"].fillna(0)
    n1 = md.loc[md["d"] == 1, "_weight"].notna().sum()
    want = ref(f"pm.{k}.{'cal' if caliper else 'none'}")
    close([r.att, n1, np.sum(w**2), r.se], want, 1e-9)


# ------------------------------------------------------ lee_bounds, selection_bounds
@pytest.mark.parametrize("k", range(1, 9))
def test_lee_bounds(k):
    d = pd.read_csv(FIX / "leebounds_samples.csv")
    d = d[d["sample"] == k]
    kw = dict(y="y", selection="s", trimming="quantile")
    m = sp.lee_bounds(d, treat="d", se_method="analytic", **kw).model_info
    got = [m["lower_bound"], m["upper_bound"]]
    close(got, ref(f"lee.type2.{k}"), 1e-9)
    s = quiet(
        sp.selection_bounds, d, treatment="d", method="unconditional", n_boot=2, **kw
    )
    close([s.lower, s.upper], got, 1e-12)
    # The authors' script takes R's default type-7 quantile as threshold, our
    # default is Stata's _pctile (type 2); nothing else differs.
    m7 = sp.lee_bounds(d, treat="d", se_method="analytic", quantile_type=7, **kw)
    m7 = m7.model_info
    close([m7["lower_bound"], m7["upper_bound"]], ref(f"lee.authors.{k}"), 1e-12)
    s7 = quiet(
        sp.selection_bounds,
        d,
        treatment="d",
        method="unconditional",
        n_boot=2,
        quantile_type=7,
        **kw,
    )
    close([s7.lower, s7.upper], ref(f"lee.authors.{k}"), 1e-12)


def test_lee_quantile_type_is_checked():
    d = pd.read_csv(FIX / "leebounds_samples.csv")
    d = d[d["sample"] == 1]
    kw = dict(y="y", selection="s", n_boot=2)
    with pytest.raises(Exception, match="quantile_type must be 2 or 7"):
        sp.lee_bounds(d, "y", "d", "s", quantile_type=6)
    with pytest.raises(Exception, match="applies to trimming='quantile'"):
        sp.selection_bounds(
            d, treatment="d", quantile_type=7, trimming="leebounds", **kw
        )


@pytest.mark.parametrize("cov", [["x"], ["x", "z"]])
def test_selection_bounds_conditional(cov):
    r = quiet(
        sp.selection_bounds,
        pd.read_csv(FIX / "leebounds_tight.csv"),
        y="y",
        treatment="d",
        selection="s",
        covariates=cov,
        n_boot=2,
    )
    close([r.lower, r.upper], ref(f"lee.cond.{''.join(cov)}"), 1e-9)


# ----------------------------------------------------------------- local_iv, mte
ADJ = np.sqrt(600 / 593)


def test_local_iv():
    d = pd.read_csv(FIX / "local_iv_mte.csv")
    names = ["beta0:_cons", "beta0:x", "beta0:w", "beta1-beta0:_cons", "k:mills"]
    names += ["beta1-beta0:x", "beta1-beta0:w"]
    sign = np.array([1, 1, 1, 1, -1, 1, 1])
    b = ref("liv.b") * sign
    for kw, key in (
        ({}, "stacked"),
        ({"parity": "stata"}, "iid"),
        ({"parity": "stata", "vce": "robust"}, "hc1"),
    ):
        c = sp.local_iv(d, "y", "d", "z", ["x", "w"], **kw).coefficients.loc[names]
        close(c["estimate"], b, 1e-8)
        # the influence-function errors carry the factor n / (n - k)
        adj = ADJ if key == "stacked" else 1.0
        close(c["se"], adj * ref(f"liv.se.{key}"), 1e-7)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_mte(k, link):
    r = sp.mte(
        "y",
        "d",
        ["z1", "z2"],
        data=pd.read_csv(FIX / "mte_mtefe.csv"),
        poly_degree=k,
        propensity_model=link,
        trim=0.0,
    )
    key = f"mte.{k}.{link}"
    close(r.theta1, ref(f"{key}.t1"), 1e-7)
    close(r.theta0, ref(f"{key}.t0"), 1e-7)
    close(r.theta1_se, ref(f"{key}.se1"), 1e-7)
    close(r.theta0_se, ref(f"{key}.se0"), 1e-7)
    close([r.ate, r.ate_se], ref(f"{key}.ate"), 1e-7)
    close(r.att, ref(f"{key}.att"), 1e-7)


# --------------------------------------------------------------- dml_sensitivity
X = ["age", "inc", "educ", "fsize"]


def _sens_checks(r, key):
    for rho2 in (1, 0.25):
        s = sp.dml_sensitivity(r, cf_y=0.04, cf_d=0.03, rho=np.sqrt(rho2), level=0.95)
        close([s.ci_low, s.ci_high], ref(f"sens.{key}.cb{rho2}"), 1e-7)


def test_dml_sensitivity_plr():
    d = pd.DataFrame({v: ref(f"sens.data.{v}") for v in ["y", "d", *X]})
    fold = np.arange(len(d)) % 3
    lm = LinearRegression()
    r = sp.dml(
        d, y="y", treat="d", covariates=X, model_y=lm, model_d=lm, fold_indices=fold
    )
    th, se, _ = ref("sens.plr.fit")
    close([r.estimate, r.se], [th, se])
    _sens_checks(r, "plr")


def test_dml_sensitivity_irm():
    d = pd.DataFrame({v: ref(f"sens.data.{v}") for v in ["y", "d", *X]})
    ids = [str(i) for i in range(len(d))]
    fold = (np.arange(len(d)) % 3)[None, :]
    preds = sp.OOFPredictions.from_arrays(
        ids=ids,
        y=d["y"].to_numpy(),
        d=d["d"].to_numpy(),
        x=d[X].to_numpy(),
        covariate_names=X,
        g0=ref("sens.irm.yhat0")[None, :],
        g1=ref("sens.irm.yhat1")[None, :],
        ps_raw=ref("sens.irm.dhat")[None, :],
        fold_ids=fold,
        training_records=_training_records(ids, d["d"].to_numpy(), fold),
        source={
            "engine": "R dml.sensemakr",
            "recipe": "linear learners",
            "seed": 3,
            "software_versions": {"dml.sensemakr": "0.2.3"},
        },
    )
    r = sp.dml(
        d,
        y="y",
        treat="d",
        covariates=X,
        model="irm",
        model_y=LinearRegression(),
        model_d=LogisticRegression(),
        external_predictions=preds,
        observation_ids=ids,
        n_folds=3,
    )
    close([r.estimate, r.se], ref("sens.irm.fit"), 1e-9)
    _sens_checks(r, "irm")
    s = sp.dml_sensitivity(r, level=0.80)
    close([s.rv_q, s.rv_qa], ref("sens.irm.rv"), 1e-5)


# ---------------------------------------------------------------------- kci_test
@pytest.mark.parametrize("key", range(8))
def test_kci_test(key):
    d = pd.read_csv(FIX / "kernel_ci_data.csv")
    d = d[d["dataset"] == key].drop(columns=["dataset", "e"])
    for args, name, kw in (
        (("a", "b", ["c", "d"]), "cd", {}),
        (("a", "c", ["d"]), "d", {}),
        (("a", "b", ["c"]), "w", {"width": 0.9}),
    ):
        r = sp.kci_test(d, *args, **kw)
        stat, p = ref(f"kci.{key}.{name}")
        close(r.statistic, stat, 1e-9)
        close(r.pvalue, p, 1e-9, 1e-14)
