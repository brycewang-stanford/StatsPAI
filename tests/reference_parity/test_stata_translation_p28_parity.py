"""``sp.stata`` runs of the batch-7 translations against frozen Stata 18 numbers.

Each test passes the Stata command line itself to ``sp.stata`` and compares
with numbers Stata 18 MP printed for that line on the same CSV bytes:

* ``reg3 ..., exog() endog() constraints()`` [dfk small 2sls]: the frozen
  ``gmm_system_stata.csv`` (``_generate_gmm_system_stata.do``);
* ``margins, eyex() / dyex() / eydx() at() / expression()`` and
  ``cmclogit`` / ``asclogit`` without ``basealternative()``:
  ``translation_p28_Stata.txt`` (``_generate_translation_p28_Stata.do``);
* ``hetregress``: the numbers of ``test_hetregress_stata_parity.py``;
* ``gnbreg`` / ``gpoisson`` / ``cpoisson`` / ``tnbreg, dispersion(constant)``:
  ``b7_count_models_stata.csv``;
* ``xtscc, lag()``: ``linear_engine_Stata.csv``; ``cointreg``:
  ``cointreg_stata.csv`` (the ado keeps single precision, 2e-7).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make
from .test_count_models_b7_parity import _compare
from .test_count_models_b7_parity import _data as _count_data
from .test_count_models_b7_parity import _ref

FIX = Path(__file__).parent / "_fixtures"


def _stata_txt(name: str) -> dict:
    out = {}
    for line in (FIX / name).read_text(encoding="utf-8").splitlines():
        key, value = line.split()
        out[key] = float(value)
    return out


P28 = _stata_txt("translation_p28_Stata.txt")

# --------------------------------------------------------------------- reg3
SYS = pd.read_csv(FIX / "gmm_system_stata.csv", sep=";", na_values=".")
R3 = pd.read_csv(FIX / "reg3_constraints_data.csv")
DEFINE = """constraint 1 [y1]p = [y2]p
constraint 2 [y1]x1 + [y1]x2 = 1
constraint 3 [y2]x3 = [y1]x1
"""


@pytest.mark.parametrize(
    "options",
    [
        "constraints(1 2)",
        "constraints(1 2) dfk small",
        "constraints(1 3) 2sls",
        "constraints(1 3) 2sls dfk small",
        "constraints(2) 2sls",
    ],
)
def test_reg3_line_equals_stata(options):
    fit = sp.stata(
        DEFINE + f"reg3 (y1 p x1 x2) (y2 p x3), exog(x1 x2 x3 z) endog(p) {options}",
        data=R3,
    )
    ref = SYS[SYS.case == f"reg3 {options}"]
    names = "y1:p y1:x1 y1:x2 y1:Intercept y2:p y2:x3 y2:Intercept".split()
    V = fit.vcov.loc[names, names].to_numpy()
    # same estimator as the direct sp.three_sls parity test: 1e-10
    np.testing.assert_allclose(fit.params[names], ref.b, rtol=1e-10)
    np.testing.assert_allclose(np.diag(V), ref["var"], rtol=1e-10)


def test_reg3_reads_equations_as_stata():
    out = sp.from_stata("reg3 (d: q p x) (s: q p z), endog(p) exog(w)")
    assert out["complete"]
    assert out["arguments"]["equations"] == {
        "d": ("q", ["x"], ["p"]),
        "s": ("q", ["z"], ["p"]),
    }
    # every dependent variable is endogenous; instruments: the rest + exog()
    assert out["arguments"]["instruments"] == ["x", "z", "w"]
    iterated = sp.from_stata("reg3 (y1 x1) (y2 x2), ireg3 iterate(40)")
    assert iterated["arguments"]["method"] == "iterative"
    assert iterated["arguments"]["maxiter"] == 40
    assert sp.from_stata("reg3 (y1 x1), 2sls")["ok"] is False  # one equation
    assert sp.from_stata("reg3 (y1 x1) (y2 i.g)")["ok"] is False
    sure = sp.from_stata("reg3 (y1 x1) (y2 x2), sure")
    assert sure["tool"] == "sureg"


# ------------------------------------------------------------------ margins
B6 = pd.read_csv(FIX / "b6_margins_data.csv")
OLS = "regress ypos c.x##i.h i.g, vce(robust)\n"
LOGIT = "logit yb c.x##i.h i.g\n"


@pytest.mark.parametrize(
    "model, line, key, column",
    [
        (OLS, "margins, eyex(x)", "ols_eyex_x", "ey/ex"),
        (OLS, "margins, dyex(x)", "ols_dyex_x", "dy/ex"),
        (OLS, "margins, eydx(x) at(x=30)", "ols_eydx_at_x", "ey/dx"),
        (LOGIT, "margins, dydx(x) expression(exp(predict(xb)))", "logit_expr_dydx_x",
         "dy/dx"),
        (LOGIT, "margins, eyex(x) atmeans", "logit_eyex_mem_x", "ey/ex"),
    ],
)  # fmt: skip
def test_margins_slopes_and_expression_equal_stata(model, line, key, column):
    out = sp.stata(model + line, data=B6)
    assert len(out) == 1
    # delta method on the same fit; the logit is converged to 1e-13 on both
    np.testing.assert_allclose(out[column].iloc[0], P28[key], rtol=1e-6)
    np.testing.assert_allclose(out["se"].iloc[0], P28[key + "_se"], rtol=1e-6)


def test_margins_expression_average_equals_stata():
    out = sp.stata(LOGIT + "margins, expression(exp(predict(xb)))", data=B6)
    np.testing.assert_allclose(
        out["margin"].iloc[0], P28["logit_expr__cons"], rtol=1e-6
    )
    np.testing.assert_allclose(out["se"].iloc[0], P28["logit_expr__cons_se"], rtol=1e-6)


def test_margins_translation_payloads():
    eyex = sp.from_stata("margins, eyex(x z)")
    assert (
        eyex["python_code"] == "sp.margins(result, variables=['x', 'z'], slope='eyex')"
    )
    expr = sp.from_stata("margins, expression(exp(predict(xb)))")
    assert expr["tool"] == "margins_at"
    assert expr["arguments"] == {"at": {}, "expression": "exp(predict(xb))"}
    assert sp.from_stata("margins, eyex(x) dydx(z)")["ok"] is False


# ------------------------------------------------------- cmclogit / asclogit
def _choice() -> pd.DataFrame:
    c = pd.read_csv(FIX / "ldv_margins_choice.csv")
    chosen = (c.ch * (c.altn > 1)).groupby(c.id).transform("sum")
    return c[(c.altn > 1) & (chosen == 1)]


@pytest.mark.parametrize(
    "program, prefix",
    [
        ("cmset id altn\ncmclogit ch cost time, casevars(inc)", "cmclogit"),
        ("asclogit ch cost time, case(id) alternatives(altn) casevars(inc)",
         "asclogit"),
    ],
)  # fmt: skip
def test_choice_models_default_base_equals_stata(program, prefix):
    """Alternative 3 is chosen most often, 2 is first: Stata 18 uses 2."""
    fit = sp.stata(program, data=_choice())
    pairs = {"cost": "altn_cost", "time": "altn_time", "3:inc": "3_inc",
             "3:_cons": "3__cons", "4:inc": "4_inc", "4:_cons": "4__cons"}  # fmt: skip
    assert set(fit.params.index) == set(pairs)
    for ours, theirs in pairs.items():
        key = f"{prefix}_{theirs}"
        # ML at Stata's tolerance(1e-12): 1e-6 relative
        assert fit.params[ours] == pytest.approx(P28[key], rel=1e-6, abs=1e-9)
        assert fit.std_errors[ours] == pytest.approx(P28[key + "_se"], rel=1e-6)


def test_asclogit_translation_equals_direct_clogit():
    out = sp.from_stata(
        "asclogit ch cost time, case(id) alternatives(altn) casevars(inc) "
        "basealternative(2)"
    )
    assert out["complete"]
    fit = sp.clogit(data=_choice(), **out["arguments"])
    assert fit.params["cost"] == pytest.approx(P28["asclogit_altn_cost"], rel=1e-6)
    cm = sp.from_stata("cmclogit ch cost, casevars(inc)")
    assert cm["complete"] is False  # the cmset line is elsewhere


# --------------------------------------------------------------- hetregress
def test_hetregress_lines_equal_stata():
    ml = sp.stata("hetregress y x1 x2, het(z)", data=make())
    np.testing.assert_allclose(
        ml.params.to_numpy(),
        [0.48677057984979, -0.48508348411286, 0.74860026257264, 1.529150223286,
         0.64915159288113],
        rtol=1e-6,
    )  # fmt: skip
    two = sp.stata("hetregress y x1 x2, het(z) twostep", data=make())
    np.testing.assert_allclose(
        two.params.to_numpy(),
        [0.48571057815117, -0.48364764166743, 0.74713310458143, 1.4966572310108,
         0.67131311487036],
        rtol=1e-8,
    )  # fmt: skip
    assert sp.from_stata("hetregress y x, het(z) twostep vce(robust)")["ok"] is False


# ------------------------------------------------------------- count models
@pytest.mark.parametrize(
    "line, case",
    [
        ("gnbreg yg x1 x2, lnalpha(z1)", "gnbreg"),
        ("gnbreg yg x1 x2, lnalpha(z1) vce(robust)", "gnbreg_robust"),
        ("gpoisson y x1 x2", "gpoisson"),
        ("gpoisson y x1 x2, exposure(expo) vce(robust)", "gpoisson_expo_robust"),
    ],
)
def test_count_lines_equal_stata(line, case):
    _compare(sp.stata(line, data=_count_data()), case)


def test_truncated_and_censored_lines_equal_direct_calls():
    d = _count_data()
    ul = sp.stata("cpoisson y x1 x2, ul(5)", data=d)
    direct = sp.cpoisson("y ~ x1 + x2", data=d, ul=5)
    np.testing.assert_allclose(ul.params, direct.params, rtol=1e-12)
    pos = d[d.y > 0]
    tnb = sp.stata("tnbreg y x1 x2, dispersion(constant)", data=pos)
    direct = sp.tnbreg("y ~ x1 + x2", data=pos, dispersion="constant")
    np.testing.assert_allclose(tnb.params, direct.params, rtol=1e-12)
    _compare(tnb, "tnbreg_constant")


# --------------------------------------------------------------- xtscc
LIN = pd.read_csv(FIX / "linear_engine_Stata.csv", skipinitialspace=True)
LREF = {(r.spec, r.stat, r.term): float(r.value) for r in LIN.itertuples()}


@pytest.mark.parametrize("lag", [1, 3])
def test_xtscc_line_equals_stata(lag):
    panel = pd.read_csv(FIX / "panel_hac_data.csv")
    fit = sp.stata(f"xtset id t\nxtscc y x x2, lag({lag})", data=panel)
    for t in ("x", "x2", "_cons"):
        ours = "Intercept" if t == "_cons" else t
        b, se = LREF[f"xtscc:{lag}", "b", t], LREF[f"xtscc:{lag}", "se", t]
        assert fit.params[ours] == pytest.approx(b, rel=1e-9)
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-9)


# ------------------------------------------------------------ cointreg
CT = pd.read_csv(FIX / "cointreg_stata.csv", sep=";", na_values=".")
CT_DATA = pd.read_csv(FIX / "cointreg_data.csv")
TERM = {"x1": "x1", "x2": "x2", "_cons": "Intercept", "linear": "trend"}


@pytest.mark.parametrize(
    "options",
    [
        "est(fmols) kernel(bartlett) bwidth(5)",
        "est(fmols) kernel(bartlett) bwidth(5) eqtrend(1) nodivn",
        "est(ccr) kernel(bartlett) bwidth(5)",
        "est(fmols) kernel(qs) bmeth(andrews) nodivn",
        "est(dols) dlead(2) dlag(1) kernel(bartlett) bwidth(5)",
    ],
)
def test_cointreg_line_equals_stata(options):
    fit = sp.stata(f"cointreg y x1 x2, {options}", data=CT_DATA)
    ref = CT[CT.case == options]
    names = [TERM[t] for t in ref.term]
    # the ado keeps single precision: 2e-7, as test_cointreg_parity.py
    np.testing.assert_allclose(fit.params[names], ref.b, rtol=2e-7)
    np.testing.assert_allclose(fit.std_errors[names], ref.se, rtol=2e-7)


def test_cointreg_default_bandwidth_is_refused():
    out = sp.from_stata("cointreg y x1 x2")
    assert out["ok"] is False and "bmeth(neweyw)" in out["error"]


# ------------------------------------------- r-class lines through a session
def _session(code: str, data: pd.DataFrame):
    from statspai.agent._translation._stata_run import StataSession
    from statspai.agent._translation._stata_script import split_commands

    session = StataSession(data)
    for line in split_commands(code):
        session.run(line)
    return session


EST = pd.read_csv(FIX / "estopt_stata.csv", sep=";", na_values=".", dtype={"term": str})


def _est(case: str, term: str) -> pd.Series:
    return EST[(EST.case == case) & (EST.term == term)].iloc[0]


def test_spearman_r_p_is_stata_18_beta_pvalue():
    # _generate_estopt_stata.do: spearman y x2 -> r(rho), r(p)
    s = _session("spearman y x2", pd.read_csv(FIX / "estopt_groups.csv"))
    ref = _est("spearman groups", "rho")
    assert s.stored["r"]["rho"] == pytest.approx(ref.b, rel=1e-12)
    assert s.stored["r"]["p"] == pytest.approx(ref.se, rel=1e-9)


@pytest.mark.parametrize(
    "case, options, average",
    [
        ("alpha", "asis item", "cov"),
        ("alpha std", "asis std item", "rho"),
        ("alpha casewise", "asis casewise item", "cov"),
        ("alpha min3", "asis min(3) item", "cov"),
    ],
)
def test_alpha_asis_lines_equal_stata(case, options, average):
    data = pd.read_csv(FIX / "estopt_alpha.csv")
    s = _session(f"reg i1 i2\nalpha i1 i2 i3 i4, {options}", data)
    ref = _est(case, "alpha")
    assert s.stored["r"]["alpha"] == pytest.approx(ref.b, rel=1e-12)
    assert s.stored["r"][average] == pytest.approx(ref.se, rel=1e-12)
    assert s.stored["r"]["k"] == 4
    # alpha is r-class: the regression stays the last estimate
    assert list(s.last.params.index) == ["Intercept", "i2"]


def test_alpha_without_asis_is_refused():
    out = sp.from_stata("alpha i1 i2 i3 i4")
    assert out["ok"] is False and "asis" in out["error"]


@pytest.mark.parametrize(
    "line, case",
    [
        ("poisson y x1 x2", "gof"),
        ("poisson y x1 x2 [fw=fw], exposure(expo)", "gof_fw"),
    ],
)
def test_estat_gof_after_poisson_equals_stata(line, case):
    s = _session(line + "\nestat gof", _count_data())
    r = s.stored["r"]
    assert r["chi2_d"] == pytest.approx(_ref(case).loc["chi2_d"].b, rel=1e-9)
    assert r["chi2_p"] == pytest.approx(_ref(case).loc["chi2_p"].b, rel=1e-9)
    assert r["df"] == _ref(case).loc["df"].b


# ----------------------------------------------------------- xtreg, pa
@pytest.mark.parametrize(
    "line, key",
    [
        ("xtreg y x x2, pa nolog", "xtpa"),
        ("xtreg y x x2, pa corr(ar 1) vce(robust) nolog", "xtpa_ar1"),
    ],
)
def test_xtreg_pa_lines_equal_stata(line, key):
    fit = sp.stata("xtset id t\n" + line, data=pd.read_csv(FIX / "panel_hac_data.csv"))
    for name, term in (("x", "x"), ("x2", "x2"), ("Intercept", "_cons")):
        se = P28[f"{key}_{term}_se"]
        # Stata stops at its default tolerance(1e-6); at tolerance(1e-14) it
        # agrees to 1e-7 (test_w5_causes_parity.py)
        assert abs(fit.params[name] - P28[f"{key}_{term}"]) <= 1e-5 * se, name
        assert fit.std_errors[name] == pytest.approx(se, rel=2e-6), name


# ----------------------------------------------------- stintreg and streg
SI = pd.read_csv(FIX / "stintreg_data.csv")
SV = pd.read_csv(FIX / "survival_models_data.csv")


@pytest.mark.parametrize(
    "line, spec",
    [
        ("stintreg x1 x2, interval(lo hi) distribution(weibull)", "weibull_ph_oim"),
        (
            "stintreg x1 x2, interval(lo hi) distribution(ggamma) vce(robust)",
            "ggamma_aft_robust",
        ),
        (
            "stintreg x1 x2, interval(lo hi) distribution(lognormal) ancillary(x1)",
            "lognormal_aft_anc",
        ),
        (
            "stintreg x1, interval(lo hi) distribution(ggamma) ancillary(x2) "
            "anc2(x2)",
            "ggamma_aft_anc",
        ),
        (
            "stintreg x1 x2, interval(lo hi) distribution(gompertz) vce(cluster g)",
            "gompertz_ph_cluster",
        ),
    ],
)
def test_stintreg_lines_equal_the_stata_pinned_call(line, spec):
    # the direct calls are pinned to Stata 18 in test_stintreg_parity.py
    from .test_stintreg_parity import _fit

    got, want = sp.stata(line, data=SI), _fit(SI, spec)
    assert list(got.params.index) == list(want.params.index)
    np.testing.assert_array_equal(got.params, want.params)
    np.testing.assert_array_equal(got.std_errors, want.std_errors)


@pytest.mark.parametrize(
    "line, spec",
    [
        ("streg x1 x2, distribution(ggamma)", "ggamma_oim"),
        ("streg x1 x2, distribution(ggamma) vce(robust)", "ggamma_robust"),
        ("streg x1, distribution(ggamma) ancillary(x2) anc2(x2)", "ggamma_anc"),
        ("streg x1 x2, distribution(weibull) ancillary(x2)", "weibullph_anc"),
        ("streg x1 x2, distribution(weibull) ancillary(x2) time", "weibull_anc"),
        ("streg x1 x2, distribution(lognormal) ancillary(x1)", "lognormal_anc"),
    ],
)
def test_streg_ggamma_and_ancillary_lines_equal_the_stata_pinned_call(line, spec):
    # the direct calls are pinned to Stata 18 in test_survreg_ggamma_parity.py
    from .test_survreg_ggamma_parity import MODELS

    got = sp.stata("stset t, failure(e)\n" + line, data=SV)
    formula = "t ~ x1" if spec == "ggamma_anc" else "t ~ x1 + x2"
    want = sp.survreg(formula, data=SV, event="e", **MODELS[spec])
    assert list(got.params.index) == list(want.params.index)
    np.testing.assert_array_equal(got.params, want.params)
    np.testing.assert_array_equal(got.std_errors, want.std_errors)


def test_streg_anc2_needs_ggamma():
    out = sp.from_stata("streg x1, distribution(weibull) anc2(x2)")
    assert out["ok"] is False


# ------------------------------------------- translations without a fixture
def test_qcount_and_refusals():
    out = sp.from_stata("qcount y x1 x2, quantile(50) repetition(500)")
    assert out["tool"] == "qcount" and out["arguments"]["quantile"] == 0.5
    assert out["arguments"]["reps"] == 500
    lomo = sp.from_stata("lomodrs y")
    assert lomo["ok"] is False and "rescaled_range_test" in str(lomo)
    assert sp.from_stata("cpoisson y x1")["ok"] is False


@pytest.mark.parametrize(
    "vce, kind",
    [("", "classical"), ("vce(robust)", "robust"), ("vce(cluster g)", "cluster")],
)
def test_ivregress_frequency_weights_line_equals_stata(vce, kind):
    from ..test_book_dec08_infer_misc import _FW_B_D, _FW_SE, _iv_fw_data

    line = f"ivregress 2sls y x1 (d=z) [fw=wt], small {vce}"
    assert "weights_as='frequency'" in sp.from_stata(line)["python_code"]
    fit = sp.stata(line, data=_iv_fw_data())
    assert fit.params["d"] == pytest.approx(_FW_B_D, abs=1e-9)
    se = [fit.std_errors[k] for k in ("d", "x1", "Intercept")]
    np.testing.assert_allclose(se, _FW_SE[kind], atol=1e-9)


@pytest.mark.parametrize(
    "line, case",
    [
        ("xtgee yc x1 x2, corr(ar 2) vce(robust)", "gee_bal_ar2_robust"),
        ("xtgee yc x1 x2, corr(ar 3)", "gee_bal_ar3"),
        ("xtreg yc x1 x2, pa corr(ar 2)", "gee_bal_ar2"),
    ],
)
def test_xtgee_ar_k_lines_equal_stata(line, case):
    # b7_count_models_stata.csv, balanced panels (Stata drops the panels
    # with k rows or fewer under corr(ar k); the translation says so)
    from .test_glm_gee_b7_parity import COEFS
    from .test_glm_gee_b7_parity import _ref as _gee_ref
    from .test_glm_gee_b7_parity import _tables

    d = _tables()[2]
    fit = sp.stata("xtset id t\n" + line, data=d[d.bal == 1])
    ref = _gee_ref(case)
    for name in fit.params.index:
        row = ref.loc[COEFS[name]]
        assert abs(fit.params[name] - row.b) <= 1e-8 * row.se, name
        assert fit.std_errors[name] == pytest.approx(row.se, rel=1e-9), name
    assert "leaves out the panels" in " ".join(sp.from_stata(line)["semantics"])


GLM_CNS = "constraint 1 x1 = 0.4\nconstraint 2 x1 + x2 = 0.2\n"


@pytest.mark.parametrize(
    "line, case",
    [
        ("glm y x1 x2, family(poisson) vce(hac nwest 4)", "hac_poisson_nwest"),
        ("glm y x1 x2, family(poisson) vce(hac gallant 4)", "hac_poisson_gallant"),
        ("glm y x1 x2 z1, family(poisson) constraints(1)", "cns_one"),
        (
            "glm y x1 x2 z1, family(poisson) constraints(2) vce(robust)",
            "cns_sum_robust",
        ),
        (
            "glm y x1 x2 z1, family(poisson) constraints(2) vce(cluster id)",
            "cns_sum_cluster",
        ),
    ],
)
def test_glm_hac_and_constraints_lines_equal_stata(line, case):
    from .test_glm_gee_b7_parity import COEFS, _data
    from .test_glm_gee_b7_parity import _ref as _glm_ref

    fit = sp.stata(GLM_CNS + line, data=_data())
    ref = _glm_ref(case)
    for name in fit.params.index:
        row = ref.loc[COEFS[name]]
        # sp.glm's default stopping rule (the pinned test runs tol=1e-13)
        assert abs(fit.params[name] - row.b) <= 1e-7, name
        if row.se > 1e-7:
            assert fit.std_errors[name] == pytest.approx(row.se, rel=1e-7), name


def test_glm_hac_without_a_lag_is_refused():
    assert sp.from_stata("glm y x1, family(poisson) vce(hac nwest)")["ok"] is False
