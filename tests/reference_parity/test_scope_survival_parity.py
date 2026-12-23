"""Option grid of ``sp.cox``, ``sp.kaplan_meier`` and ``sp.survreg`` vs R and Stata.

Every cell compares the estimate, the standard error, the p-value and both
confidence limits, on the same CSV bytes (``scope_surv_data.csv``: tied
times, delayed entry, three strata, 30 clusters, integer and real weights).

References, frozen: ``scope_surv_R.json`` (R survival, ``coxph``,
``survfit``, ``survreg``) by ``_generate_scope_surv_R.R``;
``scope_surv_Stata.csv`` / ``scope_surv_sts_Stata.csv`` (Stata 18
``stcox``, ``streg``, ``sts generate``) by ``_generate_scope_surv_Stata.do``.

Tolerance: 1e-6 relative (T2 gate) for estimates, SEs and limits; p-values
1e-5 relative, because a relative error e in z moves log(p) by about z^2 e
(z reaches 9 here).
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parent / "_fixtures"
RTOL = 1e-6
PTOL = 1e-5
D = pd.read_csv(FIX / "scope_surv_data.csv")
R = json.loads((FIX / "scope_surv_R.json").read_text(encoding="utf-8"))
_S = pd.read_csv(FIX / "scope_surv_Stata.csv")
for _c in ("b", "se", "p", "lo", "hi"):  # Stata's .b (not applicable)
    _S[_c] = pd.to_numeric(_S[_c], errors="coerce")
S = {k: g.set_index("name") for k, g in _S.groupby("case")}
STS = pd.read_csv(FIX / "scope_surv_sts_Stata.csv")
X = ["x1", "x2"]


def _cox(**k):
    return sp.cox(**k)


def _survreg(**k):
    return sp.survreg(**k)


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _check(fit, names, ref, sign=None, alpha=0.05):
    """b / se / p / limits of ``fit`` against a dict of reference arrays."""
    ci = fit.conf_int(alpha)
    lo, hi = ci.iloc[:, 0], ci.iloc[:, 1]
    sign = np.ones(len(names)) if sign is None else np.asarray(sign, dtype=float)
    b, se = fit.params[names].to_numpy() * sign, fit.std_errors[names].to_numpy()
    a1, a2 = lo[names].to_numpy() * sign, hi[names].to_numpy() * sign
    np.testing.assert_allclose(b, ref["b"], rtol=RTOL)
    np.testing.assert_allclose(se, ref["se"], rtol=RTOL)
    # a limit can sit next to zero: absolute slack of 1e-6 standard errors
    np.testing.assert_allclose((np.minimum(a1, a2) - ref["lo"]) / se, 0, atol=RTOL)
    np.testing.assert_allclose((np.maximum(a1, a2) - ref["hi"]) / se, 0, atol=RTOL)
    np.testing.assert_allclose(fit.pvalues[names].to_numpy(), ref["p"], rtol=PTOL)


# -- Cox ---------------------------------------------------------------------

_FORM = {
    "plain": {},
    "strata": {"strata": "st"},
    "entry": {"start": "entry"},
    "entry_strata": {"start": "entry", "strata": "st"},
}


def cox(form="plain", weights="none", vce="model", **kw):
    if weights != "none":
        kw["weights"] = weights
        kw["weights_as"] = "frequency" if weights == "fw" else "sampling"
    if vce == "robust":
        kw["robust"] = "hc0"
    elif vce == "cluster":
        kw["cluster"] = "cl"
    kw.update(_FORM[form])
    return _quiet(_cox, data=D, duration="time", event="event", x=X, **kw)


@pytest.mark.parametrize("case", sorted(k for k in R["cox"] if not k.endswith(".90")))
def test_cox_matches_coxph(case):
    ties, form, weights, vce = case.split(".")
    ssc = {} if vce == "model" else {"ssc": "r"}
    fit = cox(form, weights, vce, ties=ties, **ssc)
    ref = {k: R["cox"][case][k] for k in ("se", "p", "lo", "hi")}
    ref["b"] = R["cox"][case]["coef"]
    _check(fit, X, ref)
    assert fit.diagnostics["Log-likelihood"] == pytest.approx(
        R["cox"][case]["loglik"][-1], rel=1e-10
    )
    # coxph: likelihood-ratio, Wald (reported covariance) and score
    for label, key in (("LR", "lr"), ("Wald", "wald"), ("Score", "score")):
        stat, df, p = R["cox"][case][key]
        assert df == 2
        assert fit.diagnostics[f"{label} chi2"] == pytest.approx(stat, rel=RTOL)
        assert fit.diagnostics[f"{label} chi2 p-value"] == pytest.approx(p, rel=PTOL)


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("cox.")))
def test_cox_matches_stcox(case):
    _, ties, strata, entry, weights, vce = case.split(".")
    form = {
        ("nostrata", "noentry"): "plain",
        ("strata", "noentry"): "strata",
        ("nostrata", "entry"): "entry",
        ("strata", "entry"): "entry_strata",
    }[strata, entry]
    vce = {"oim": "model"}.get(vce, vce)
    ssc = {} if vce == "model" else {"ssc": "stata"}
    fit = cox(form, weights, vce, ties=ties.replace("exactp", "exact"), **ssc)
    _check(fit, X, S[case].loc[X])


def test_cox_ninety_percent_interval():
    fit = cox(alpha=0.10)
    r = R["cox"]["efron.plain.none.model.90"]
    _check(fit, X, {**r, "b": r["coef"]}, alpha=0.10)
    _check(fit, X, S["cox90.efron.nostrata.noentry.none.oim"].loc[X], alpha=0.10)
    # the fit-time level is the default of conf_int
    np.testing.assert_allclose(fit.conf_int().iloc[:, 0], r["lo"], rtol=RTOL)


# -- Kaplan-Meier --------------------------------------------------------------

_KM = {
    "plain": {},
    "group": {"group": "x2"},
    "entry": {"start": "entry"},
    "fw": {"weights": "fw"},
    "pw": {"weights": "pw"},
    "cluster": {"cluster": "cl"},
}


def _check_km(tab, ref, rtol):
    """``ref``: group, time, surv, se, lo, hi, a row for every observed time.

    ``survival_table`` has a row for the failure times only, so it is matched
    on (group, time), and every failure time of the reference must be there.
    """
    tab = tab[tab["time"] > 0]
    if "group" not in tab:
        tab = tab.assign(group=0)
    ref = ref.sort_values(["group", "time"])
    before = ref.groupby("group")["surv"].shift(1).fillna(1.0)
    assert int((ref["surv"] < before - 1e-12).sum()) == len(tab)
    m = tab.merge(ref, on=["group", "time"], how="left", validate="1:1")
    for col, key in (
        ("survival", "surv"),
        ("std_err", "se"),
        ("ci_lower", "lo"),
        ("ci_upper", "hi"),
    ):
        got, want = m[col].to_numpy(dtype=float), m[key].to_numpy(dtype=float)
        # where S(t) = 0 the SE and the limits are undefined (NA in survfit;
        # sts carries the previous row forward)
        ok = m["surv"].to_numpy() > 1e-12
        assert np.isfinite(want[ok]).all()
        np.testing.assert_allclose(got[ok], want[ok], rtol=rtol, err_msg=col)
    # with S(t) = 0 at the end the curve itself is still compared
    np.testing.assert_allclose(m["survival"], m["surv"], rtol=rtol, atol=1e-14)


@pytest.mark.parametrize("case", sorted(R["km"]))
def test_kaplan_meier_matches_survfit(case):
    conf_type, level, what = case.split("|")
    r = dict(R["km"][case])
    strata = r.pop("strata")
    ref = pd.DataFrame(r).astype(float)
    ref["group"] = [int(v[-1]) for v in strata] if strata else 0
    km = sp.kaplan_meier(
        D,
        "time",
        "event",
        conf_type=conf_type,
        alpha=round(1 - float(level), 10),
        **_KM[what],
    )
    _check_km(km.survival_table, ref, 1e-10)


@pytest.mark.parametrize("case", ["plain", "group", "entry", "fw", "plain90"])
def test_kaplan_meier_matches_sts(case):
    kw = _KM["plain" if case == "plain90" else case]
    alpha = 0.10 if case == "plain90" else 0.05
    km = sp.kaplan_meier(D, "time", "event", alpha=alpha, **kw)
    ref = STS[STS["case"] == case].rename(columns={"t": "time"})
    _check_km(km.survival_table, ref, RTOL)


# -- parametric survival ---------------------------------------------------------


@pytest.mark.parametrize("case", sorted(R["survreg"]))
def test_survreg_matches_R(case):
    dist, _ = case.split(".")
    r = R["survreg"][case]
    fit = _quiet(_survreg, data=D, duration="time", event="event", x=X, dist=dist)
    names = ["_cons"] + X
    want = {k: np.array(r[k][:3], dtype=float) for k in ("se", "p", "lo", "hi")}
    want["b"] = np.array(r["coef"][:3])
    _check(fit, names, want)
    if dist != "exponential":
        assert fit.params["log(sigma)"] == pytest.approx(r["coef"][3], rel=RTOL)
        assert fit.std_errors["log(sigma)"] == pytest.approx(r["se"][3], rel=RTOL)
    assert fit.diagnostics["Log-likelihood"] == pytest.approx(r["loglik"][0], rel=1e-10)


#: Stata's ancillary parameters: (our name, sign that maps ours to Stata's)
_ANC = {
    ("weibull", "time"): {"/ln_p": ("log(sigma)", -1)},
    ("weibull", "nohr"): {"/ln_p": ("ln_p", 1)},
    ("exponential", "time"): {},
    ("exponential", "nohr"): {},
    ("lognormal", "time"): {"/lnsigma": ("log(sigma)", 1)},
    ("loglogistic", "time"): {"/lngamma": ("log(sigma)", 1)},
    ("gompertz", "nohr"): {"/gamma": ("gamma", 1)},
    ("ggamma", "time"): {"/lnsigma": ("log(sigma)", 1), "/kappa": ("kappa", 1)},
}


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("streg.")))
def test_survreg_matches_streg(case):
    _, dist, metric, entry, _, vce = case.split(".")
    kw = {}
    if vce != "oim":
        kw.update({"cluster": "cl"} if vce == "cluster" else {"robust": "robust"})
    if entry == "entry":
        kw["start"] = "entry"
    fit = _quiet(
        _survreg,
        data=D,
        duration="time",
        event="event",
        x=X,
        dist=dist,
        metric="aft" if metric == "time" else "ph",
        **kw,
    )
    anc = _ANC[dist, metric]
    names = X + ["_cons"] + [v[0] for v in anc.values()]
    sign = [1, 1, 1] + [v[1] for v in anc.values()]
    ref = S[case].loc[["_t:x1", "_t:x2", "_t:_cons"] + list(anc)]
    _check(fit, names, ref, sign=sign)
    assert fit.model_info["ll_log_time"] == pytest.approx(
        S[case].loc["_ll", "b"], rel=1e-9
    )


def test_declared_frequency_weights_are_duplicated_rows():
    """``weights_as='frequency'`` with ``robust=`` ignored the declaration
    through 1.61.0 and gave the sampling-weight sandwich (0.0625 for x1; Stata
    ``[fw=]`` with ``vce(robust)`` 0.0426)."""
    long = D.loc[D.index.repeat(D["fw"])].reset_index(drop=True)
    kw = dict(duration="time", event="event", x=X, ties="breslow", robust="hc0")
    for extra in ({}, {"ssc": "stata"}, {"tvc": "x2", "ssc": "stata"}):
        a = _quiet(_cox, data=D, weights="fw", weights_as="frequency", **kw, **extra)
        b = _quiet(_cox, data=long, **kw, **extra)
        np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-9)
    # not declared: the row is the unit, as in R coxph(weights=, robust=TRUE)
    c = _quiet(_cox, data=D, weights="fw", **kw)
    d = _quiet(_cox, data=D, weights="fw", weights_as="sampling", **kw)
    np.testing.assert_array_equal(c.std_errors, d.std_errors)
    assert c.std_errors["x1"] > 1.4 * a.std_errors["x1"]
