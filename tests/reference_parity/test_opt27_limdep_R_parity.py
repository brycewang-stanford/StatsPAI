"""Limited dependent variable models against R, and the options that repeat a fit.

``_fixtures/_generate_opt27_limdep_R.R`` ran R 4.5.2 on
``opt27_limdep_data.csv``: ``glmmTMB`` 1.1.14 (exact derivatives) for the
negative binomial with a dispersion equation and the generalised Poisson,
``glm`` for a family given by its variance and deviance,
``arm::standardize`` and ``performance::check_zeroinflation``.

The second half ties an option to a call that is itself compared with R or
Stata: ``y=``/``x=`` for a formula, a synonym for the word it stands for, and
``maxiter``/``tol``, which decide when the search stops and not where.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    IdentificationFailure,
    MethodIncompatibility,
)

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "opt27_limdep_data.csv")
R = json.loads((FIX / "opt27_limdep_R.json").read_text(encoding="utf-8"))
F, L = "x1 + x2 + C(f)", "x1 + x2"
Fit = Callable[..., Any]


def _both(fit: Any) -> np.ndarray:
    return np.array([fit.params, fit.std_errors], dtype=float)


def _same(a: Any, b: Any, rtol: float = 1e-12) -> None:
    np.testing.assert_allclose(_both(a), _both(b), rtol=rtol, atol=0)


# ------------------------------------------------------------------------ R
@pytest.mark.parametrize("weights", ["", "fw_"])
@pytest.mark.parametrize("scale", ["exposure", "offset"])
def test_counts_with_an_ancillary_equation_match_glmmtmb(scale, weights):
    """The maximum of glmmTMB's own objective: its nlminb stops 2e-5 short, and
    the generator finishes with Newton steps on the package's gradient."""
    column = {"exposure": "expo", "offset": "off"}[scale]
    options: Dict[str, Any] = {scale: column}
    if weights:
        options.update(weights="fw", weights_as="frequency")
    ref = R["tmb"][f"gnbreg_{weights}{column}"]
    fit = sp.gnbreg(f"yn ~ {F}", D, lnalpha=["z"], **options)
    k = 5
    # glmmTMB models ln(size) = -ln(alpha)
    sign = np.r_[np.ones(k), -np.ones(2)]
    order = [0, *(list(fit.params.index).index(n) for n in ("x1", "x2"))]
    order += [i for i, n in enumerate(fit.params.index) if n.startswith("C(f)")]
    order += [i for i, n in enumerate(fit.params.index) if n.startswith("lnalpha")]
    assert sorted(order) == list(range(k + 2))
    # 1e-9 of the standard error: the two stopping rules
    b, se = np.array(ref["b"]) * sign, np.array(ref["se"])
    ours = _both(fit)[:, order]
    np.testing.assert_allclose(ours, [b, se], rtol=1e-8)

    ref = R["tmb"][f"gpoisson_{weights}{column}"]
    fit = sp.gpoisson(f"yp ~ {F}", D, **options)
    names = list(fit.params.index)
    order = [names.index(n) for n in ("Intercept", "x1", "x2")]
    order += [i for i, n in enumerate(names) if n.startswith("C(f)")]
    b, se = _both(fit)[:, order]
    np.testing.assert_allclose([b, se], [ref["b"][:k], ref["se"][:k]], rtol=1e-8)
    # Var = phi mu there and mu / (1 - delta)^2 here
    a = fit.params["atanhdelta"]
    delta = np.tanh(a)
    np.testing.assert_allclose(-2 * np.log(1 - delta), ref["b"][k], rtol=1e-8)
    slope = 2 * (1 + delta)
    np.testing.assert_allclose(
        slope * fit.std_errors["atanhdelta"], ref["se"][k], rtol=1e-8
    )


def _family(name: str) -> Any:
    if name == "nb_fixed":  # MASS::negative.binomial(2)
        return sp.custom_family(
            lambda m: m + m**2 / 2,
            deviance=lambda y, m: (
                2
                * (
                    np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0)
                    - (y + 2) * np.log((y + 2) / (m + 2))
                )
            ),
            bounds=(0, None),
        )
    return sp.custom_family(
        lambda m: m**2,
        deviance=lambda y, m: 2 * ((y - m) / m - np.log(y / m)),
        bounds=(0, None),
    )


@pytest.mark.parametrize(
    "case, formula", [("gamma", f"cost ~ {F}"), ("nb_fixed", f"yp ~ {F}")]
)
def test_custom_family_with_its_deviance_matches_glm(case, formula):
    ref = R[case]
    # "expected": R's information matrix; the default is Stata's observed one
    fit = sp.glm(
        formula,
        data=D,
        family=_family(case),
        link="log",
        tol=1e-13,
        information="expected",
    )
    names = list(fit.params.index)
    order = [names.index(n) for n in ("Intercept", "x1", "x2")]
    order += [i for i, n in enumerate(names) if n.startswith("C(f)")]
    ref_table = [list(ref["b"]), list(ref["se"])]
    np.testing.assert_allclose(_both(fit)[:, order], ref_table, rtol=1e-8)
    assert fit.diagnostics["Deviance"] == pytest.approx(ref["deviance"], rel=1e-12)


def test_custom_family_with_a_power_link_matches_glm():
    ref = R["gamma_sqrt"]
    fit = sp.glm(
        f"cost ~ {L}",
        data=D,
        family=sp.custom_family(
            lambda m: m**2, bounds=(0, None), default_link="power(0.5)"
        ),
        tol=1e-13,
        information="expected",
    )
    np.testing.assert_allclose(_both(fit), [ref["b"], ref["se"]], rtol=1e-8)


def test_standardize_leaves_a_binary_input_alone():
    d = D.dropna(subset=["cost", "x1", "x2", "z"])
    out = sp.standardize(d, columns=["x1", "x2", "z"], binary="none")
    np.testing.assert_array_equal(out["x2"], d["x2"])
    fit = sp.regress("cost ~ x1 + x2 + z", out)
    np.testing.assert_allclose(fit.params, R["standardize"]["b"], rtol=1e-11)
    np.testing.assert_allclose(fit.std_errors, R["standardize"]["se"], rtol=1e-11)


@pytest.mark.parametrize("case", list(R["zeros"]))
def test_zero_inflation_verdict_at_a_tolerance(case):
    outcome, tolerance = case.split(" ")
    ref = R["zeros"][case]
    d = D.dropna(subset=["yn", "yz", "x1", "x2"])
    ours = sp.check_zeroinflation(
        sp.poisson(f"{outcome} ~ {L}", d), tolerance=float(tolerance)
    )
    assert ours["observed_zeros"] == ref["observed"]
    assert round(ours["predicted_zeros"]) == ref["predicted"]
    word = {"under": "underfitting zeros", "over": "overfitting zeros", "ok": "ok"}
    assert ours["verdict"] == word[ref["verdict"]]


# ------------------------------------------------ the stopping rule of a search
ALT = D[["x1", "z"]].dropna().iloc[:600].reset_index(drop=True)
ALT["case"], ALT["alt"] = ALT.index // 3, ALT.index % 3
_u = 0.6 * ALT["x1"] - 0.5 * ALT["z"]
_u += np.random.default_rng(3).gumbel(size=len(ALT))
ALT["pick"] = (_u == _u.groupby(ALT["case"]).transform("max")).astype(int)
ALT["rank"] = _u.groupby(ALT["case"]).rank().astype(int)
LATENT = pd.read_csv(FIX / "latent_models.csv")
INTERVAL = D.assign(lo=np.floor(D["yc"]), hi=np.floor(D["yc"]) + 1)
W: Dict[str, Any] = {"endogenous": "w ~ x1 + z"}
GSEM: Dict[str, Any] = {"family": {"yp": "poisson", "bin": "logit"}, "latent": "L"}


def _mtreatreg(d: pd.DataFrame, **k: Any) -> Any:
    return sp.mtreatreg("yn ~ x1", d, mtreat="cat ~ x1 + z", intpoints=3, **k)


def _cme(d: pd.DataFrame, **k: Any) -> Any:
    """Two noisy readings of x1; the noise is a function of the row."""
    d = d.assign(m1=d["x1"] + 0.4 * np.sin(7 * d["row"]))
    d["m2"] = d["x1"] + 0.4 * np.cos(11 * d["row"])
    return sp.cme("yc ~ x + x2", d, measurements={"x": ["m1", "m2"]}, **k)


SEARCH: Dict[str, Fit] = {
    "cpoisson": lambda **k: sp.cpoisson(f"yp ~ {L}", D, ul=5, **k),
    "gnbreg": lambda **k: sp.gnbreg(f"yn ~ {L}", D, lnalpha=["z"], **k),
    "gpoisson": lambda **k: sp.gpoisson(f"yp ~ {L}", D, **k),
    "count_reg": lambda **k: sp.count_reg(f"yn ~ {L}", D, dist="nbp", **k),
    "bivariate_count": lambda **k: sp.bivariate_count("b1 ~ x1", "b2 ~ x2", D, **k),
    "bipoisson": lambda **k: sp.bipoisson("b1 ~ x1", "b2 ~ x2", D, **k),
    "ppmlhdfe": lambda **k: sp.ppmlhdfe(f"yp ~ {L} | f", D, **k),
    "zip_model": lambda **k: sp.zip_model(f"yz ~ {L}", D, inflate=["z"], **k),
    "zinb": lambda **k: sp.zinb(f"yz ~ {L}", D, inflate=["z"], **k),
    "hurdle": lambda **k: sp.hurdle(f"yz ~ {L}", D, **k),
    "gsem": lambda **k: sp.gsem([f"yp ~ {L} + 1*L", "bin ~ z + L"], D, **GSEM, **k),
    "mvprobit": lambda **k: sp.mvprobit([f"bin ~ {L}", "bin2 ~ x1 + z"], D, **k),
    "biprobit": lambda **k: sp.biprobit(
        D[:300], "bin", "bin2", ["x1", "x2"], ["x1", "z"], **k
    ),
    "ordinal_model": lambda **k: sp.ordinal_model(f"ord ~ {L}", D, **k),
    "ologit": lambda **k: sp.ologit(f"ord ~ {L}", D, **k),
    "oprobit": lambda **k: sp.oprobit(f"ord ~ {L}", D, **k),
    "mlogit": lambda **k: sp.mlogit(f"cat ~ {L}", D, **k),
    "slogit": lambda **k: sp.slogit(f"cat ~ {L} + z", D, **k),
    "pglm": lambda **k: sp.pglm(f"cost ~ {L}", D, **k),
    "gengam": lambda **k: sp.gengam(f"cost ~ {L}", D, **k),
    "etregress": lambda **k: sp.etregress(D, "yc", ["x1"], "bin2", ["x1", "z"], **k),
    "xtheckman": lambda **k: sp.xtheckman(
        "y ~ x + w", LATENT, select="s ~ x + z", id="id", intpoints=3, **k
    ),
    "mtreatreg": lambda **k: _mtreatreg(D[:300], **k),
    "eregress": lambda **k: sp.eregress("yc ~ x1", D, **W, **k),
    "eprobit": lambda **k: sp.eprobit("bin ~ x1", D, **W, **k),
    "eoprobit": lambda **k: sp.eoprobit("ord ~ x1", D, **W, **k),
    "eintreg": lambda **k: sp.eintreg("lo + hi ~ x1", INTERVAL, **W, **k),
    "clogit": lambda **k: sp.clogit("pick ~ x1 + z", ALT, group="case", **k),
    "rologit": lambda **k: sp.rologit("rank ~ x1 + z", ALT, group="case", **k),
    "hevlogit": lambda **k: sp.hevlogit(
        "pick ~ x1 + z", ALT, group="case", alt="alt", **k
    ),
    "rreg": lambda **k: sp.rreg(D, "yc", ["x1", "x2"], **k),
    "fmm": lambda maxiter=200, **k: sp.fmm(
        "yc ~ x1", D, 2, seed=1, n_starts=3, max_iter=maxiter, **k
    ),
}
#: rreg's tol is Stata's tolerance(): the weights stop where it says
WITH_TOL = ["zip_model", "zinb", "mvprobit", "etregress", "xtheckman"]
#: the quasi-Newton search takes its own path into the same Newton steps
CLOSE = 1e-7


@pytest.mark.parametrize("model", list(SEARCH))
def test_iteration_limit_does_not_move_the_optimum(model):
    """More room changes nothing; one iteration gives the optimum all the same
    (Newton steps finish the fit) or says that it is not one."""
    full = SEARCH[model]()
    _same(SEARCH[model](maxiter=3000), full, rtol=1e-12)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            short = SEARCH[model](maxiter=1)
        except sp.exceptions.ConvergenceFailure:
            return
    message = " ".join(str(w.message) for w in seen)
    if np.allclose(_both(short), _both(full), rtol=CLOSE, atol=0):
        return
    assert (
        "converge" in message
        or "not an optimum" in message
        or "did not reach an interior maximum" in message
    ), message


@pytest.mark.parametrize("model", WITH_TOL)
def test_tolerance_does_not_move_the_optimum(model):
    # etregress accepts a Newton step only if the log likelihood rises; the
    # last ones are below its rounding, which leaves 3e-7 of the smallest
    # coefficient (5e-8 of its standard error)
    rtol = 1e-6 if model == "etregress" else CLOSE
    _same(SEARCH[model](tol=1e-5), SEARCH[model](tol=1e-12), rtol=rtol)


def test_etregress_says_when_it_did_not_converge():
    """One iteration was reported as an estimate, three standard errors away,
    with ``converged: True``."""
    with pytest.warns(ConvergenceWarning, match="interior maximum"):
        fit = SEARCH["etregress"](maxiter=1)
    assert fit.diagnostics["converged"] is False
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        assert SEARCH["etregress"]().diagnostics["converged"] is True


@pytest.mark.parametrize("steps", [1, 100])
def test_fmm_em_iterations_only_start_newton(steps):
    _same(SEARCH["fmm"](em_iter=steps), SEARCH["fmm"](), rtol=CLOSE)


def test_mvprobit_starting_values_do_not_move_the_optimum():
    full = SEARCH["mvprobit"]()
    start = 0.5 * full.params.to_numpy()
    _same(SEARCH["mvprobit"](start=start), full, rtol=CLOSE)


# --------------------------------------------------------- the same call, renamed
NAMED: Dict[str, Fit] = {
    "cpoisson": lambda **k: sp.cpoisson(data=D, ul=5, **k),
    "gnbreg": lambda **k: sp.gnbreg(data=D, lnalpha=["z"], **k),
    "gpoisson": lambda **k: sp.gpoisson(data=D, **k),
    "qcount": lambda **k: sp.qcount(data=D, reps=10, **k),
    "ordinal_model": lambda **k: sp.ordinal_model(data=D, **k),
    "slogit": lambda **k: sp.slogit(data=D, **k),
    "tpoisson": lambda **k: sp.tpoisson(data=D[D["yp"] > 0], **k),
    "hetprobit": lambda **k: sp.hetprobit(data=D, het="z", **k),
    "gologit": lambda **k: sp.gologit(data=D, **k),
    "hevlogit": lambda **k: sp.hevlogit(data=ALT, group="case", alt="alt", **k),
    "rologit": lambda **k: sp.rologit(data=ALT, group="case", **k),
}
OUTCOME = {
    "ordinal_model": "ord",
    "gologit": "ord",
    "slogit": "cat",
    "hetprobit": "bin",
    "hevlogit": "pick",
    "rologit": "rank",
}


@pytest.mark.parametrize("model", list(NAMED))
def test_column_names_and_formula_are_the_same_call(model):
    y = OUTCOME.get(model, "yp")
    x = ["x1", "z"] if model in ("hevlogit", "rologit") else ["x1", "x2"]
    fit = NAMED[model]
    _same(fit(y=y, x=x), fit(formula=f"{y} ~ {' + '.join(x)}"))


def test_prais_time_orders_the_rows():
    d = D.dropna(subset=["x1"]).sort_values("row")
    mixed = d.sample(frac=1, random_state=1)
    ordered = sp.prais("yc ~ x1", d)
    _same(sp.prais("yc ~ x1", mixed, time="row"), ordered, rtol=1e-11)


def test_liml_manyweak_is_many_weak():
    """The Hansen-Hausman-Newey matrix of ``tests/test_liml_many_weak_se.py``."""
    call: Dict[str, Any] = dict(
        data=D.dropna(subset=["x1", "z", "off"]),
        y="yc",
        x_endog=["bin2"],
        x_exog=["x1", "x2"],
        z=["z", "off"],
    )
    _same(sp.liml(robust="manyweak", **call), sp.liml(robust="many_weak", **call))


def test_ppmlhdfe_hc1_and_one_way_clusters():
    fit: Fit = lambda **k: sp.ppmlhdfe(f"yp ~ {L} | f", D, tol=1e-13, **k)
    _same(fit(robust="hc1"), fit(vce="robust"))
    _same(fit(cluster="firm"), fit(vce="cluster firm"))


def test_count_reg_famoye_with_right_censoring_is_cpoisson():
    """``cpoisson(dist="famoye")`` is the ``count_reg`` fit that
    ``test_option_values_counts_Stata_parity.py::test_right_censored_counts``
    compares with Stata."""
    d = pd.read_csv(FIX / "b7_count_data.csv")[:200]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        a = sp.cpoisson("yf ~ x1 + x2", d, dist="famoye", ul=6)
        b = sp.count_reg("yf ~ x1 + x2", d, dist="famoye", censor=(None, 6))
    _same(a, b)


def test_bivariate_count_words_and_factors():
    fit = SEARCH["bivariate_count"]
    base = fit()
    _same(fit(vce="oim"), base)
    _same(fit(vce="cluster", cluster="firm"), fit(vce="cluster firm"))
    robust = fit(vce="robust").std_errors.to_numpy()  # N / (N - 1)
    n, k = D["x1"].notna().sum(), base.params.size
    hc0 = fit(vce="hc0").std_errors.to_numpy()
    np.testing.assert_allclose(hc0, robust * np.sqrt((n - 1) / n), rtol=1e-12)
    hc1 = fit(vce="hc1").std_errors.to_numpy()
    np.testing.assert_allclose(hc1, robust * np.sqrt((n - 1) / (n - k)), rtol=1e-12)


def test_fmm_class_order_none_only_relabels():
    by_mean = SEARCH["fmm"]()
    as_found = SEARCH["fmm"](class_order="none")
    assert as_found.loglik == pytest.approx(by_mean.loglik, rel=1e-13)
    np.testing.assert_allclose(
        np.sort(as_found.fitted.to_numpy(), axis=1),
        np.sort(by_mean.fitted.to_numpy(), axis=1),
        rtol=1e-6,
    )


def test_fmm_proportional_hazard_metric_is_the_default():
    fit: Fit = lambda **k: sp.fmm(
        "cost ~ x1", D, 2, family="weibull", seed=1, n_starts=2, **k
    )
    _same(fit(metric="ph"), fit())


def test_a_column_is_not_a_variance():
    """``vce="cluster firm"`` names the clusters; the column alone, the method
    ``"ml"`` and a panel model are not variances and are refused."""
    x, options = ["x1", "x2"], {"select": "bin2", "z": ["x1", "x2", "z"]}
    for vce in ("ml", "firm"):
        with pytest.raises(MethodIncompatibility, match="Unknown robust option"):
            sp.heckman(D, "ysel", x, vce=vce, **options)
        with pytest.raises(MethodIncompatibility, match="Unknown robust option"):
            sp.heckprobit(D, "osel", x, vce=vce, **options)
    for model in ("fe", "normal_re", "pooled", "re", "ufe"):
        with pytest.raises(MethodIncompatibility):
            sp.xtnbreg(f"yn ~ {L}", D, entity="pid", robust=model)


def test_gsem_oim_is_the_default():
    _same(SEARCH["gsem"](vce="oim"), SEARCH["gsem"]())


def test_mlogtest_iia_and_the_choice_of_regressors():
    fit = sp.mlogit(f"cat ~ {L} + z", D, base_value=10)
    iia = sp.mlogtest(fit, test="iia", seed=4)
    parts = sp.mlogtest(fit, test=["hausman", "suest", "smhsiao"], seed=4)
    assert list(iia) == list(parts) == ["hausman", "suest", "smhsiao"]
    for name in iia:
        pd.testing.assert_frame_equal(iia[name], parts[name])
    every = sp.mlogtest(fit, test=["wald", "lr"])
    some = sp.mlogtest(fit, test=["wald", "lr"], variables=["z", "x1"])
    for name in ("wald", "lr"):
        table = every[name].set_index("term").loc[["z", "x1"]]
        pd.testing.assert_frame_equal(some[name].set_index("term"), table)


def test_mlogit_hc1_is_robust_with_another_factor():
    robust = sp.mlogit(f"cat ~ {L}", D, robust="robust").std_errors.to_numpy()
    hc1 = sp.mlogit(f"cat ~ {L}", D, robust="HC1").std_errors.to_numpy()
    n, k = D["x1"].notna().sum() - D.loc[D["x1"].notna(), "cat"].isna().sum(), 6
    np.testing.assert_allclose(hc1, robust * np.sqrt((n - 1) / (n - k)), rtol=1e-12)


def test_mixlogit_seed_moves_only_the_random_shift():
    d = pd.read_csv(FIX / "b7_mixed.csv")
    call: Dict[str, Any] = dict(
        y="choice", chid="case", x_fixed=["a"], x_random=["b"], n_draws=30
    )
    fixed = [sp.mixlogit(d, halton_shift=False, halton_seed=s, **call) for s in (1, 2)]
    _same(*fixed)


def test_score_test_alternative_identifier():
    """``alt=`` tells ``score_test`` what ``clogit(alt=)`` did not."""
    d = pd.read_csv(FIX / "b7_choice.csv")
    price = "choice ~ price + time"
    options = dict(group="case", alt_constants=False)
    told = sp.clogit(price, d, alt="alt", **options)
    untold = sp.clogit(price, d, group="case")
    a = sp.score_test(told, heteroskedastic=True)
    b = sp.score_test(untold, d, heteroskedastic=True, alt="alt")
    assert b["statistic"] == pytest.approx(a["statistic"], rel=1e-10)
    assert b["df"] == a["df"]


def test_xtnbreg_weights():
    """Pooled: those of ``nbreg``. The conditional models have none."""
    call: Dict[str, Any] = dict(data=D.dropna(subset=["pw"]), weights="pw")
    pooled = sp.xtnbreg(f"yn ~ {L}", entity="pid", model="pooled", **call)
    _same(pooled, sp.nbreg(f"yn ~ {L}", **call), rtol=1e-12)
    for model in ("fe", "re"):
        with pytest.raises(MethodIncompatibility, match="weights"):
            sp.xtnbreg(f"yn ~ {L}", entity="pid", model=model, **call)


def test_qcount_offset_shifts_the_index():
    """SSC ``qcount`` has neither option. With the same uniform draws an offset
    of 0.3 x1 takes exactly 0.3 from that coefficient."""
    d = D.assign(o=0.3 * D["x1"], e=np.exp(0.3 * D["x1"]))
    base = sp.qcount("yp ~ x1", data=d, reps=20)
    for option in ({"offset": "o"}, {"exposure": "e"}):
        fit = sp.qcount("yp ~ x1", data=d, reps=20, **option)
        np.testing.assert_allclose(
            fit.params, base.params - np.array([0, 0.3]), rtol=1e-9
        )
        np.testing.assert_allclose(fit.std_errors, base.std_errors, rtol=1e-9)


def test_ppmlhdfe_wild_bootstrap_matches_boottest():
    """With 10 clusters 9,999 Rademacher draws are the 1,024 sign vectors, in
    ``boottest`` too. Webb's six points are drawn: 999,999 times in Stata, and
    the two p-values differ by their simulation errors."""
    p = pd.read_csv(FIX / "opt27_limdep_Stata.csv", skipinitialspace=True)
    p = pd.to_numeric(p[p["key"] == "boot"].set_index("coef")["p"])
    call: Dict[str, Any] = dict(cluster="firm", vce="wild", tol=1e-12)
    for reps in (1024, 9999):
        fit = sp.ppmlhdfe("yp ~ x1 + z | f", D, wild_reps=reps, **call)
        assert fit.pvalues["z"] == pytest.approx(p["rademacher"], abs=1e-12)
    reps = 99_999
    fit = sp.ppmlhdfe(
        "yp ~ x1 + z | f", D, wild_reps=reps, wild_weight_type="webb", **call
    )
    noise = np.sqrt(p["webb"] * (1 - p["webb"]) * (1 / reps + 1 / 999_999))
    assert abs(fit.pvalues["z"] - p["webb"]) < 4 * noise


# ------------------------------------------------------------- what was wrong
def _zero(**k: Any) -> Dict[str, Any]:
    return dict(weights="pz", weights_as="sampling", vce="cluster", cluster="firm", **k)


@pytest.mark.parametrize(
    "fit",
    [
        lambda d: sp.fmm("yc ~ x1", d, 2, seed=1, n_starts=2, **_zero()),
        lambda d: sp.bivariate_count("b1 ~ x1", "b2 ~ x2", d, **_zero()),
        lambda d: sp.bipoisson("b1 ~ x1", "b2 ~ x2", d, **_zero()),
        lambda d: sp.gpoisson("yp ~ x1", d, **_zero()),
        lambda d: sp.count_reg("yn ~ x1", d, **_zero()),
        lambda d: _mtreatreg(d, **_zero()),
        lambda d: _cme(d, **_zero()),
    ],
    ids=[
        "fmm",
        "bivariate_count",
        "bipoisson",
        "gpoisson",
        "count_reg",
        "mtreatreg",
        "cme",
    ],
)
def test_rows_of_weight_zero_are_not_counted(fit):
    """Two of the ten clusters have weight zero throughout."""
    d = D.dropna(subset=["pz"])
    with pytest.warns(AssumptionWarning, match="zero"):
        everything = fit(d)
    _same(everything, fit(d[d["pz"] > 0]))


@pytest.mark.parametrize(
    "fit",
    [
        lambda d, **k: sp.fmm("yc ~ x1", d, 2, seed=1, n_starts=1, **k),
        lambda d, **k: sp.pglm("cost ~ x1", d, **k),
        lambda d, **k: sp.gengam("cost ~ x1", d, **k),
        lambda d, **k: _mtreatreg(d, **k),
        lambda d, **k: _cme(d, **k),
        lambda d, **k: sp.gsem(["yp ~ x1 + 1*L", "bin ~ L"], d, **GSEM, **k),
    ],
    ids=["fmm", "pglm", "gengam", "mtreatreg", "cme", "gsem"],
)
def test_frequency_weights_add_up_to_the_sample_size(fit):
    """``n_obs`` was the number of rows, and the BIC used it."""
    d = D[:300].dropna(subset=["fw"])
    people = d.loc[d.index.repeat(d["fw"].astype(int))].reset_index(drop=True)
    a, b = fit(d, weights="fw", weights_as="frequency"), fit(people)
    assert a.n_obs == b.n_obs
    if hasattr(a, "loglik") and a.loglik is not None and "fmm" not in str(type(a)):
        np.testing.assert_allclose(a.bic, b.bic, rtol=1e-10, equal_nan=True)


def test_three_sls_refuses_an_equation_without_enough_instruments():
    """The projection was singular: coefficients near 1e1 with standard errors
    near 1e6. ``instruments=`` is the full list, included regressors too."""
    system = {
        "a": ("yc", ["x1", "x2"], ["bin2"]),
        "b": ("cost", ["x1", "x2"], ["bin2"]),
    }
    with pytest.raises(IdentificationFailure, match="not identified") as info:
        sp.three_sls(system, D, instruments=["z", "off"])
    assert "x1" in info.value.recovery_hint
    assert sp.three_sls(system, D, instruments=["x1", "x2", "z", "off"]).n_obs == 625
