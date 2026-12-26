"""Stata commands translated from 2026-10-19: ``stcox``, ``stcrreg``,
``eventstudyinteract`` and ``power twomeans | onemean | pairedmeans``.

Reference numbers are Stata 18 MP, ``set type double``, on the data built
below (written with ``%.17g`` and read back with ``import delimited ...,
asdouble``), printed with ``%21.16e``::

    stset time, failure(d)
    stcox x1 x2                         // breslow
    stcox x1 x2, efron
    stcox x1 x2, vce(cluster g)
    stcox x1 x2, strata(st)
    stset time, failure(cause == 1)
    stcrreg x1 x2, compete(cause == 2) tolerance(1e-12) ltolerance(1e-14) ///
        nrtolerance(1e-14)    // Stata's default stops two iterations early

    eventstudyinteract y rel_m7 ... rel_m2 rel_p0 ... rel_p6, cohort(g) ///
        control_cohort(nt) absorb(i.id i.year) vce(cluster id) [covariates(x)]

    power twomeans 0 0.5, sd(1) power(0.8)      // N = 128
    power twomeans 0 0.5, sd(1) n(100)          // power .6968934055333842
    power twomeans 0 0.5, sd(2) n(100) alpha(0.01)   // .0890843265940530
    power twomeans 0 0.5, sd(1) power(0.9) onesided  // N = 140
    power onemean 0 0.5, sd(1) power(0.8)       // N = 34
    power pairedmeans 0 0.5, sddiff(1) power(0.8)    // N = 34

Tolerance 1e-8: above the 15 printed digits and the Newton tolerance of
the partial likelihood, far below any difference between estimators.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

RTOL = 1e-8
FIX = Path(__file__).parent / "reference_parity" / "_fixtures"

COX = {
    "stcox x1 x2": {
        "x1": (4.02681810467657e-01, 8.36005232117656e-02),
        "x2": (-5.65390599113054e-01, 1.60569545553688e-01),
    },
    "stcox x1 x2, efron": {
        "x1": (4.21351972926047e-01, 8.36641208094031e-02),
        "x2": (-5.91105068614476e-01, 1.60561680044026e-01),
    },
    "stcox x1 x2, vce(cluster g)": {
        "x1": (4.02681810467657e-01, 6.79504565287975e-02),
        "x2": (-5.65390599113054e-01, 1.82227325596649e-01),
    },
    "stcox x1 x2, strata(st)": {
        "x1": (4.03083556553255e-01, 8.45581870461380e-02),
        "x2": (-5.52889978073537e-01, 1.60874018694551e-01),
    },
}
CRR = {
    "x1": (3.66087469668843e-01, 1.02985118533208e-01),
    "x2": (-6.64920174127074e-01, 2.09404226759654e-01),
}
ESI = {
    -7: (3.95735794904471e-01, 3.00883682985597e-01),
    -2: (-2.23837721859125e-01, 2.02025512567819e-01),
    0: (2.96299182723924e-01, 1.91666652691033e-01),
    3: (1.56298549138028e00, 2.54210340458480e-01),
    6: (3.29101292088969e00, 3.86457143006649e-01),
}
ESI_COV = {
    -7: (3.78796453308406e-01, 2.75399951694918e-01),
    0: (2.57892208263477e-01, 1.86854191871255e-01),
    6: (3.35469774466387e00, 3.64889684576750e-01),
}
RELS = [f"rel_m{k}" for k in range(7, 1, -1)] + [f"rel_p{k}" for k in range(7)]


@pytest.fixture(scope="module")
def surv():
    r = np.random.default_rng(11)
    n = 300
    x1 = r.normal(size=n)
    x2 = r.binomial(1, 0.4, n)
    g = r.integers(1, 31, n)
    st = r.integers(0, 2, n)
    t = np.ceil(r.exponential(1 / np.exp(0.5 * x1 - 0.4 * x2)) * 10)
    c = np.ceil(r.exponential(1.5, n) * 10)
    time = np.minimum(t, c)
    d = (t <= c).astype(int)
    cause = np.where(d == 1, r.choice([1, 2], n, p=[0.6, 0.4]), 0)
    return pd.DataFrame(dict(time=time, d=d, cause=cause, x1=x1, x2=x2, g=g, st=st))


@pytest.fixture(scope="module")
def esi():
    r = np.random.default_rng(3)
    rows = []
    for i in range(150):
        c = r.choice([0, 4, 6, 8])
        a = r.normal()
        for t in range(1, 11):
            te = (t - c + 1) * 0.5 if (c and t >= c) else 0
            x = r.normal()
            rows.append((i, t, c, x, a + 0.1 * t + 0.3 * x + te + r.normal()))
    d = pd.DataFrame(rows, columns=["id", "year", "cohort", "x", "y"])
    d["nt"] = (d.cohort == 0).astype(int)
    d["g"] = d.cohort.where(d.cohort > 0)
    rel = d.year - d.cohort
    for k in range(-7, 7):
        if k != -1:
            name = f"rel_m{-k}" if k < 0 else f"rel_p{k}"
            d[name] = ((rel == k) & (d.cohort > 0)).astype(int)
    return d


def _quiet(script, data=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.stata(script, data=data)


@pytest.mark.parametrize("command", sorted(COX))
def test_stcox_reproduces_stata(surv, command):
    result = _quiet(f"stset time, failure(d)\n{command}", surv)
    for name, (b, se) in COX[command].items():
        assert np.isclose(result.params[name], b, rtol=RTOL, atol=0)
        assert np.isclose(result.std_errors[name], se, rtol=RTOL, atol=0)


def test_stcox_ties_default_is_written_out():
    out = sp.from_stata("stcox x1 x2")
    assert out["arguments"]["ties"] == "breslow"
    assert sp.from_stata("stcox x1 x2, efron")["arguments"]["ties"] == "efron"


@pytest.mark.parametrize(
    "case, setup, options",
    [
        ("plain", "", ""),
        ("strata", "", " strata(site)"),
        ("entry", " enter(time entry)", ""),
        ("entry_strata", " enter(time entry)", " strata(site)"),
    ],
)
def test_stcox_exactp_reproduces_stata(case, setup, options):
    """Stata 18 numbers of ``_generate_gaps_epi_Stata.do``."""
    data = pd.read_csv(FIX / "gaps_surv.csv")
    ref = pd.read_csv(FIX / "gaps_epi_Stata.csv")
    want = ref[ref["case"] == f"cox_exact_{case}"].set_index("name")["value"]
    fit = _quiet(
        f"stset time, failure(event){setup}\nstcox age ecog arm, exactp nohr{options}",
        data,
    )
    for name in ("age", "ecog", "arm"):
        assert np.isclose(fit.params[name], float(want[f"b_{name}"]), rtol=RTOL, atol=0)
        assert np.isclose(
            fit.std_errors[name], float(want[f"se_{name}"]), rtol=RTOL, atol=0
        )


@pytest.mark.parametrize(
    "options",
    ["exactp efron", "exactp vce(robust)", "exactp vce(cluster g)", "exactp tvc(x2)"]
    + ["exactm exactp", "exactm vce(robust)", "exactm tvc(x2)"],
)
def test_stcox_exactp_is_refused_where_stata_refuses_it(options):
    out = sp.from_stata(f"stcox x1, {options}")
    assert out["ok"] is False and "does not allow exact" in out["error"]


def test_stcox_exactp_is_refused_with_pweights(surv):
    with pytest.raises(Exception, match="exactp with pweights"):
        _quiet(
            "stset time [pw=g], failure(d)\nstcox x1 x2, exactp",
            surv,
        )


def test_stcox_exactm_reproduces_stata():
    """Stata 18 numbers of ``_generate_cox_exactm_Stata.do``."""
    ref = pd.read_csv(FIX / "cox_exactm_Stata.csv")
    want = ref[ref["case"] == "strata"].set_index("name")["value"]
    fit = _quiet(
        "stset time, failure(event)\n" "stcox age ecog arm, exactm nohr strata(site)",
        pd.read_csv(FIX / "gaps_surv.csv"),
    )
    for name in ("age", "ecog", "arm"):
        assert np.isclose(fit.params[name], want[f"b_{name}"], rtol=RTOL, atol=0)
        assert np.isclose(fit.std_errors[name], want[f"se_{name}"], rtol=RTOL, atol=0)


def test_stcox_robust_maps_to_the_stata_small_sample_factor():
    """stcox vce(robust) is the sandwich times N/(N-1): sp.cox(ssc='stata').
    The numbers are pinned against Stata 18 in
    tests/reference_parity/test_survival_weighted_parity.py."""
    out = sp.from_stata("stcox x1 x2, vce(robust)")
    assert out["complete"] is True
    assert out["arguments"]["robust"] == "hc0" and out["arguments"]["ssc"] == "stata"
    out = sp.from_stata("stcox x1 x2, vce(cluster g)")
    assert out["arguments"]["cluster"] == "g" and out["arguments"]["ssc"] == "stata"


def test_stcrreg_reproduces_stata(surv):
    result = _quiet(
        "stset time, failure(cause == 1)\nstcrreg x1 x2, compete(cause == 2)", surv
    )
    for k, name in enumerate(("x1", "x2")):
        b, se = CRR[name]
        assert np.isclose(np.asarray(result.params)[k], b, rtol=RTOL, atol=0)
        assert np.isclose(np.asarray(result.bse)[k], se, rtol=RTOL, atol=0)


def test_event_codes_the_call_would_misread_are_refused(surv):
    other = surv.assign(cause=surv["cause"].where(surv.index >= 5, 3))
    with pytest.raises(Exception, match="codes"):
        _quiet(
            "stset time, failure(cause == 1)\nstcrreg x1 x2, compete(cause == 2)",
            other,
        )
    # stcox on a variable with a competing code: sp.cox reads a 0/1 indicator
    with pytest.raises(Exception, match="codes"):
        _quiet("stset time, failure(cause == 1)\nstcox x1 x2", surv)


def _es(result):
    es = result.model_info["event_study"]
    return {int(t): (b, s) for t, b, s in zip(es.relative_time, es.att, es.se)}


@pytest.mark.parametrize("extra, ref", [("", ESI), (" covariates(x)", ESI_COV)])
def test_eventstudyinteract_reproduces_stata(esi, extra, ref):
    line = (
        f"eventstudyinteract y {' '.join(RELS)}, cohort(g) control_cohort(nt) "
        f"absorb(i.id i.year) vce(cluster id){extra}"
    )
    out = sp.from_stata(line)
    assert out["tool"] == "sun_abraham"
    # a single line cannot show that the varlist is every relative period
    assert out["dropped"] == ["varlist"] and out["complete"] is False
    # eventstudyinteract reports t(G - 1) inference with vce(cluster)
    assert out["arguments"]["parity"] == "stata"
    result = _quiet(line, esi)
    conv = result.model_info["conventions"]
    assert conv["crit_dist"] == "t" and conv["crit_df"] == esi["id"].nunique() - 1
    es = _es(result)
    for k, (b, se) in ref.items():
        assert np.isclose(es[k][0], b, rtol=RTOL, atol=0), k
        assert np.isclose(es[k][1], se, rtol=RTOL, atol=0), k


def test_eventstudyinteract_with_another_varlist_is_refused(esi):
    """Leaving rel_m7 out of the varlist pools it into the reference in
    eventstudyinteract; sp.sun_abraham would estimate it."""
    line = (
        f"eventstudyinteract y {' '.join(RELS[1:])}, cohort(g) "
        "control_cohort(nt) absorb(i.id i.year) vce(cluster id)"
    )
    with pytest.raises(Exception, match="missing"):
        _quiet(line, esi)


@pytest.mark.parametrize(
    "line, n, power",
    [
        ("power twomeans 0 0.5, sd(1) power(0.8)", 128, None),
        ("power twomeans 0 0.5, sd(1) n(100)", 100, 0.6968934055333842),
        ("power twomeans 0 0.5, sd(2) n(100) alpha(0.01)", 100, 0.0890843265940530),
        ("power twomeans 0 0.5, sd(1) power(0.9) onesided", 140, None),
        ("power onemean 0 0.5, sd(1) power(0.8)", 34, None),
        ("power pairedmeans 0 0.5, sddiff(1) power(0.8)", 34, None),
    ],
)
def test_power_reproduces_stata(line, n, power):
    result = _quiet(line)
    assert int(result.n) == n
    if power is not None:
        assert np.isclose(result.power, power, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "line",
    ["power twomeans 0 0.5, sd1(1) sd2(2) n(100)", "power twoproportions 0.1 0.2"],
)
def test_power_designs_outside_the_mapping_are_refused(line):
    assert sp.from_stata(line)["ok"] is False


@pytest.mark.parametrize(
    "command, function",
    [
        ("xtabond2 y L.y x, gmm(L.y)", "xtabond"),
        ("lpirf y x", "local_projections"),
        ("rwolf y1 y2, indepvar(d)", "romano_wolf"),
        ("wyoung y1 y2, cmd(regress OUTCOMEVAR d) familyp(d)", "westfall_young"),
        ("spregress y x, ml dvarlag(W)", "sar"),
    ],
)
def test_guidance_names_an_existing_function(command, function):
    out = sp.from_stata(command)
    assert out["ok"] is False
    assert function in out["statspai_functions"]
    assert callable(getattr(sp, function))


# ---------------------------------------------------------------------------
# leebounds (Tauchmann, SSC) -> sp.lee_bounds(trimming='leebounds')
# Reference numbers: Stata 18 leebounds v1.5 in
# tests/reference_parity/_fixtures/leebounds_missing_stata.json.
# ---------------------------------------------------------------------------

_LEE_FIX = (
    __import__("pathlib").Path(__file__).parent / "reference_parity" / "_fixtures"
)


def test_leebounds_translation_arguments():
    out = sp.from_stata("leebounds y d, sel(s) tig(x1 x2) cie level(90)")
    assert out["ok"] is True and out["tool"] == "lee_bounds"
    assert out["arguments"] == {
        "y": "y",
        "treat": "d",
        "selection": "s",
        "covariates": ["x1", "x2"],
        "se_method": "analytic",
        "trimming": "leebounds",
        "alpha": 0.1,
    }
    boot = sp.from_stata("leebounds y d, select(s) vce(boot, reps(200) nodots)")
    assert boot["arguments"]["se_method"] == "bootstrap"
    assert boot["arguments"]["n_bootstrap"] == 200
    assert (
        sp.from_stata("leebounds y d, vce(bootstrap)")["arguments"]["n_bootstrap"] == 50
    )
    assert "selection" not in sp.from_stata("leebounds y d")["arguments"]


@pytest.mark.parametrize(
    "line",
    [
        "leebounds y d [iw=w], select(s)",
        "leebounds y, select(s)",
        "leebounds y d, vce(jackknife)",
    ],
)
def test_leebounds_untranslatable_lines_are_refused(line):
    assert sp.from_stata(line)["ok"] is False


@pytest.mark.parametrize(
    "line, key",
    [
        ("leebounds y d if sample == 2, cieffect", "2_nosel"),
        (
            "leebounds y d if sample == 3, select(s) tight(x) cieffect level(90)",
            "3_tight90",
        ),
        ("leebounds y2 d if sample == 1, select(s)", "1_ymiss"),
    ],
)
def test_leebounds_runs_like_stata(line, key):
    _check_leebounds_line(line, key, "leebounds_missing")


@pytest.mark.parametrize("k", [3, 4])
def test_weighted_leebounds_runs_like_stata(k):
    # samples 3-4 have an outcome tied with the threshold on both sides; there
    # leebounds' weighted SEs equal ours (test_lee_bounds_weights_Stata_parity.py)
    _check_leebounds_line(
        f"leebounds y d [pw=w] if sample == {k}, select(s) cieffect",
        f"{k}_cie",
        "leebounds_weights",
    )


def _check_leebounds_line(line, key, stem):
    import json
    import warnings

    ref = json.loads((_LEE_FIX / f"{stem}_stata.json").read_text(encoding="utf-8"))[key]
    df = pd.read_csv(_LEE_FIX / f"{stem}.csv", float_precision="round_trip")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.stata(line, data=df)
    mi = res.model_info
    assert mi["lower_bound"] == pytest.approx(ref["lower"], rel=1e-12, abs=1e-12)
    assert mi["upper_bound"] == pytest.approx(ref["upper"], rel=1e-12, abs=1e-12)
    assert mi["se_lower"] == pytest.approx(ref["se_lower"], rel=1e-8)
    assert mi["se_upper"] == pytest.approx(ref["se_upper"], rel=1e-8)
    if "cilower" in ref:
        # Stata's interval matches a critical value on a 0.001 grid (black
        # box), so allow one grid step
        tol = 1.001e-3 * max(mi["se_lower"], mi["se_upper"])
        assert abs(res.ci[0] - ref["cilower"]) <= tol
        assert abs(res.ci[1] - ref["ciupper"]) <= tol


# ---------------------------------------------------------------------------
# med4way (GitHub anddis/med4way) -> sp.four_way_decomposition(vce='ml')
# Reference numbers: Stata 18 med4way 2.3.2 in
# tests/reference_parity/_fixtures/four_way_nonlinear_Stata.json.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line, key",
    [
        (
            "med4way ybb a mb c1 c2, yreg(logistic) mreg(logistic) a0(0) a1(1) "
            "m(0) c(0.5 1) fulloutput",
            "6",
        ),
        (
            "med4way ypc a mc c1 c2, yreg(poi) mreg(lin) a0(-0.5) a1(1.5) m(2) "
            "c(. 0)",
            "8",
        ),
    ],
)
def test_med4way_runs_like_stata(line, key):
    import json

    ref = json.loads(
        (_LEE_FIX / "four_way_nonlinear_Stata.json").read_text(encoding="utf-8")
    )[key]
    df = pd.read_csv(_LEE_FIX / "four_way_nonlinear.csv", float_precision="round_trip")
    res = sp.stata(line, data=df)
    assert res.total_effect == pytest.approx(ref["b"]["tereri"], rel=1e-7)
    assert res.pie == pytest.approx(ref["b"]["ereri_pie"], rel=1e-7)
    assert res.se["cde"] == pytest.approx(ref["se"]["ereri_cde"], rel=1e-6)
    assert res.proportions["mediated"] == pytest.approx(ref["b"]["op_m"], rel=1e-7)


@pytest.mark.parametrize(
    "line",
    [
        "med4way y a m, yreg(negbinomial) mreg(linear) a0(0) a1(1) m(0)",
        "med4way y a m, yreg(linear) mreg(linear) a0(0) a1(1) m(0) bootstrap",
        "med4way y a m x, yreg(linear) mreg(linear) a0(0) a1(1) m(0) c(1 2)",
        "med4way a m, yreg(cox) mreg(linear) a0(0) a1(1) m(0)",
    ],
)
def test_med4way_untranslatable_lines_are_refused(line):
    assert sp.from_stata(line)["ok"] is False
