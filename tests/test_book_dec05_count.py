"""Book problem reports of 2026-12-05, count / GLM family.

Reference numbers come from Stata 18 and R on the simulated frames in
``tests/_book_dec05_count_data.py`` (written with ``to_csv``; Stata reads
them with ``import delimited, asdouble``). Each test names the command.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility
from statspai.regression._optim_helpers import newton_convergence

from ._book_dec05_count_data import (
    counts,
    fractional,
    gee_panel,
    grouped_binomial,
    nb_panel,
    zero_counts,
)

# Stata ml / R optim stop on a gradient tolerance; ours polish to the exact
# optimum. 1e-6 relative covers both when Stata was run with tight tolerances.
RTOL = 1e-6


# --- categorical:kleiber-zeileis:C3, poisson / nbreg vce(opg) -------------


def test_poisson_opg_matches_stata():
    # Stata: poisson y x1 x2, vce(opg)
    fit = sp.poisson("y ~ x1 + x2", data=counts(), vce="opg")
    np.testing.assert_allclose(
        fit.std_errors[["x1", "x2", "Intercept"]].to_numpy(),
        [0.0328025867968230397, 0.0625030342762531027, 0.0443894933581321788],
        rtol=RTOL,
    )
    assert fit.model_info["robust"] == "opg"


def test_poisson_opg_is_inverse_outer_product_of_scores():
    # identity: V = (S'S)^-1 with s_i = (y_i - mu_i) x_i
    fit = sp.poisson("y ~ x1 + x2", data=counts(), robust="vce(opg)")
    X = np.asarray(fit.data_info["X"])
    S = X * (fit.data_info["y"] - fit.data_info["fitted_values"])[:, None]
    np.testing.assert_allclose(fit.vcov().to_numpy(), np.linalg.inv(S.T @ S))


def test_nbreg_opg_matches_stata():
    # Stata: nbreg y x1 x2, vce(opg) nrtolerance(1e-12) tolerance(1e-12)
    #        ltolerance(1e-14)
    fit = sp.nbreg("y ~ x1 + x2", data=counts(), vce="opg")
    assert fit.std_errors["x1"] == pytest.approx(0.0687956885099125365, rel=1e-8)
    assert fit.model_info["se_lnalpha"] == pytest.approx(0.192063947345313013, rel=1e-8)


def test_opg_refuses_cluster_and_weights():
    d = counts().assign(w=1.0, c=np.arange(300) % 10)
    with pytest.raises(MethodIncompatibility, match="opg"):
        sp.poisson("y ~ x1", data=d, vce="opg", cluster="c")
    with pytest.raises(MethodIncompatibility, match="opg"):
        sp.nbreg("y ~ x1", data=d, vce="opg", weights="w")


# --- categorical:long-freese:B3, nbreg full covariance --------------------


def test_nbreg_full_covariance_has_lnalpha_row():
    # Stata: nbreg y x1 x2, nrtolerance(1e-12) tolerance(1e-12)
    #        ltolerance(1e-14); e(V)[4,4], e(V)[4,1], e(V)[4,3]
    fit = sp.nbreg("y ~ x1 + x2", data=counts())
    V = fit.data_info["var_cov_full"]
    assert V.loc["ln_alpha", "ln_alpha"] == pytest.approx(
        0.0335412909097041398, rel=1e-8
    )
    assert V.loc["ln_alpha", "x1"] == pytest.approx(-0.00013408102186045, rel=1e-7)
    assert V.loc["ln_alpha", "Intercept"] == pytest.approx(
        0.0000835348810501684, rel=1e-7
    )
    # vcov() keeps the coefficient block, which is the top-left of the full one
    np.testing.assert_allclose(fit.vcov().to_numpy(), V.iloc[:3, :3].to_numpy())
    assert np.sqrt(V.loc["ln_alpha", "ln_alpha"]) == pytest.approx(
        fit.model_info["se_lnalpha"]
    )


# --- intro:colonescu:C7, AER dispersiontest -------------------------------


@pytest.mark.parametrize(
    "trafo, stat, est",
    [
        # R: AER::dispersiontest(glm(y ~ x1 + x2, poisson), trafo = NULL / 1 / 2)
        (None, 4.31026724454903, 2.1019799447813),
        (1, 4.31026724454903, 1.1019799447813),
        (2, 4.61954410386177, 0.700594179966809),
    ],
)
def test_dispersiontest_matches_aer(trafo, stat, est):
    fit = sp.poisson("y ~ x1 + x2", data=counts())
    out = sp.dispersiontest(fit, trafo=trafo)
    # R glm stops at epsilon = 1e-14 here; 1e-8 is the rounding of both fits
    assert out["statistic"] == pytest.approx(stat, rel=1e-8)
    assert out["estimate"] == pytest.approx(est, rel=1e-8)


def test_dispersiontest_trafo2_equals_poisson_diagnostic():
    fit = sp.poisson("y ~ x1 + x2", data=counts())
    out = sp.dispersiontest(fit, trafo=2, alternative="two.sided")
    assert out["statistic"] == pytest.approx(
        fit.diagnostics["Overdispersion test (C-T)"]
    )
    # R: dispersiontest(m, trafo = 2, alternative = "two.sided")$p.value
    assert out["pvalue"] == pytest.approx(3.84584128317816e-06, rel=1e-7)


def test_dispersiontest_refuses_non_poisson():
    fit = sp.nbreg("y ~ x1 + x2", data=counts())
    with pytest.raises(MethodIncompatibility, match="Poisson"):
        sp.dispersiontest(fit)
    with pytest.raises(MethodIncompatibility, match="alternative"):
        sp.dispersiontest(sp.poisson("y ~ x1", data=counts()), alternative="up")


# --- categorical:kleiber-zeileis:A1, zinb convergence flag ----------------


def test_zinb_reports_converged_at_polished_optimum():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit = sp.zinb(data=zero_counts(), y="y", x=["x1", "x2"], inflate=["z1"])
    assert fit.model_info["converged"] is True
    # Stata: zinb y x1 x2, inflate(z1) nrtolerance(1e-12) tolerance(1e-12)
    assert fit.params["inflate:z1"] == pytest.approx(0.6766029854310080527, rel=RTOL)
    assert fit.std_errors["inflate:z1"] == pytest.approx(0.155443522648441218, rel=RTOL)
    assert fit.diagnostics["ll"] == pytest.approx(-682.0977324584944199, rel=1e-10)


def test_newton_convergence_rejects_indefinite_hessian():
    S = np.array([[0.1, 0.0], [0.0, 0.2]])
    assert newton_convergence(S, np.diag([-1.0, 1.0])) == (False, float("inf"))
    ok, scaled = newton_convergence(np.zeros((3, 2)), -np.eye(2))
    assert ok and scaled == 0.0


# --- categorical:long-freese:B2, zip / zinb / hurdle covariance + predict --


def test_zinb_vcov_and_predict_match_stata():
    d = zero_counts()
    fit = sp.zinb(data=d, y="y", x=["x1", "x2"], inflate=["z1"])
    V = fit.vcov()
    # Stata: e(V)[6,6], e(V)[6,1] after zinb y x1 x2, inflate(z1)
    assert V.loc["ln_alpha", "ln_alpha"] == pytest.approx(
        0.1544835292123228065, rel=RTOL
    )
    assert V.loc["ln_alpha", "x1"] == pytest.approx(-0.0002900400954004327, rel=1e-5)
    # Stata: predict n / pr(0) / pr, rows 1-3
    new = d.head(3)
    np.testing.assert_allclose(
        fit.predict(new)[[0, 2]],
        [0.5428881196987604962, 0.968634328785222265],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        fit.predict(new, what="pr0")[[0, 2]],
        [0.7539069000805252996, 0.5355599712018583869],
        rtol=RTOL,
    )
    assert fit.predict(new, what="inflate")[1] == pytest.approx(
        0.5636941434573895515, rel=RTOL
    )
    # in-sample predictions are the stored fitted values
    np.testing.assert_allclose(
        fit.predict(), fit.data_info["predicted_overall"], rtol=1e-12
    )


def test_zip_vcov_and_predict_match_stata():
    d = zero_counts()
    fit = sp.zip_model(data=d, y="y", x=["x1", "x2"], inflate=["z1"])
    V = fit.vcov()
    # Stata: zip y x1 x2, inflate(z1) (tight tolerances); e(V)[5,5], e(V)[5,1]
    assert V.loc["inflate:Intercept", "inflate:Intercept"] == pytest.approx(
        0.0123404631890635247, rel=RTOL
    )
    assert V.loc["inflate:Intercept", "x1"] == pytest.approx(
        -0.0008396479390501239, rel=1e-5
    )
    assert fit.predict(d.head(1))[0] == pytest.approx(0.5695610037858666042, rel=RTOL)
    assert fit.predict(d.head(3), what="pr0")[1] == pytest.approx(
        0.6623568989790820094, rel=RTOL
    )


def test_zip_predict_with_factor_on_new_rows():
    d = zero_counts()
    d["g"] = np.where(d["x2"] > 0, "b", "a")
    d.loc[d.index[::3], "g"] = "c"
    fit = sp.zip_model("y ~ x1 + C(g)", data=d, inflate=["z1"])
    # identity: predicting a subset that lacks levels codes the factor as
    # the fit did, so it equals the in-sample prediction of those rows
    rows = d[d["g"] == "c"].head(4)
    pos = d.index.get_indexer(rows.index)
    np.testing.assert_allclose(fit.predict(rows), fit.predict()[pos], rtol=1e-12)
    bad = rows.assign(g="z")
    with pytest.raises(MethodIncompatibility, match="did not see"):
        fit.predict(bad)
    with pytest.raises(MethodIncompatibility, match="what"):
        fit.predict(what="interval")
    # what="confidence" adds delta-method bounds around the same prediction
    band = fit.predict(rows, what="confidence")
    np.testing.assert_allclose(band["yhat"], fit.predict(rows), rtol=1e-12)


# --- categorical:kleiber-zeileis:C4, hurdle zero part regressors ----------


def test_hurdle_bar_formula_matches_pscl():
    d = zero_counts()
    fit = sp.hurdle("y ~ x1 + x2 | z1", data=d)
    # R: pscl::hurdle(y ~ x1 + x2 | z1, dist = "poisson", reltol = 1e-14)
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            -0.332666694658,
            -0.504224347368,
            0.965060314327,
            0.346419064464,
            -0.32701627383,
        ],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [
            0.0933528567758,
            0.101545185041,
            0.0611688339812,
            0.0519287018313,
            0.102603651982,
        ],
        rtol=1e-5,
    )
    assert fit.diagnostics["ll"] == pytest.approx(-695.16738322694, rel=1e-10)
    # R: predict(h, type = "response") / type = "prob" column "0", rows 1-3
    np.testing.assert_allclose(
        fit.predict(d.head(3)),
        [0.599803869297, 0.799897440761, 1.05240342343],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        fit.predict(d.head(3), what="pr0"),
        [0.730911346249, 0.665666341391, 0.4979527704],
        rtol=1e-6,
    )
    assert fit.vcov().shape == (5, 5)


def test_hurdle_zero_list_negbin_matches_pscl():
    fit = sp.hurdle(
        data=zero_counts(), y="y", x=["x1", "x2"], zero=["z1"], count_model="negbin"
    )
    # R: pscl::hurdle(y ~ x1 + x2 | z1, dist = "negbin"); ln_alpha = -log(theta)
    np.testing.assert_allclose(
        fit.params[["count:Intercept", "count:x1", "count:x2", "ln_alpha"]].to_numpy(),
        [0.861779177699, 0.368556467319, -0.373291372032, -1.19154157946],
        rtol=1e-6,
    )
    assert fit.std_errors["count:x2"] == pytest.approx(0.138817223699, rel=1e-5)


def test_hurdle_default_zero_part_unchanged_and_double_spec_refused():
    d = zero_counts()
    a = sp.hurdle(data=d, y="y", x=["x1", "x2"])
    b = sp.hurdle(data=d, y="y", x=["x1", "x2"], zero=["x1", "x2"])
    np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy(), rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="twice"):
        sp.hurdle("y ~ x1 | z1", data=d, zero=["z1"])


# --- panel:croissant-millo:C3, xtnbreg with C() ---------------------------


def test_xtnbreg_fe_formula_factor_matches_stata():
    # Stata: xtnbreg y x i.g, fe i(id)
    fit = sp.xtnbreg("y ~ x + C(g)", data=nb_panel(), entity="id", model="fe")
    np.testing.assert_allclose(
        fit.params[["x", "g[T.1]", "g[T.2]"]].to_numpy(),
        [0.376354842547621582, 0.5068171716666960425, -0.0523811295745837055],
        rtol=1e-5,
    )
    assert fit.std_errors["g[T.1]"] == pytest.approx(0.1575940540551725166, rel=1e-4)


def test_xtnbreg_re_list_factor_matches_stata():
    # Stata: xtnbreg y x i.g, re i(id)
    fit = sp.xtnbreg(data=nb_panel(), y="y", x=["x", "C(g)"], entity="id", model="re")
    assert fit.params["g[T.1]"] == pytest.approx(0.5564131995888962345, rel=1e-5)
    assert fit.std_errors["g[T.2]"] == pytest.approx(0.1702593170560829927, rel=1e-4)


# --- panel:baum:C6, glm cbind() with weights= -----------------------------


def test_glm_cbind_frequency_weights_match_stata():
    # Stata: glm s x [fw=w], family(binomial T)
    fit = sp.glm(
        "cbind(s, f) ~ x", data=grouped_binomial(), family="binomial", weights="w"
    )
    assert fit.params["x"] == pytest.approx(-0.0516465074578324607, rel=RTOL)
    assert fit.std_errors["x"] == pytest.approx(0.0639035106367407679, rel=RTOL)
    assert fit.params["Intercept"] == pytest.approx(-0.442648541314471955, rel=RTOL)
    assert fit.data_info["nobs"] == 82
    assert fit.model_info["n_rows"] == 30


def test_glm_cbind_weights_equal_expanded_rows_and_refuse_robust():
    d = grouped_binomial()
    a = sp.glm("cbind(s, f) ~ x", data=d, family="binomial", weights="w")
    e = d.loc[d.index.repeat(d["w"])]
    b = sp.glm("cbind(s, f) ~ x", data=e, family="binomial")
    np.testing.assert_allclose(a.std_errors.to_numpy(), b.std_errors.to_numpy())
    with pytest.raises(MethodIncompatibility, match="model-based"):
        sp.glm(
            "cbind(s, f) ~ x", data=d, family="binomial", weights="w", robust="robust"
        )


# --- panel:baum:C7, fracreg formula ---------------------------------------


def test_fracreg_formula_and_margins_match_stata():
    d = fractional()
    fit = sp.fracreg(data=d, formula="y ~ x + I(x**2) + C(g)")
    # Stata: fracreg logit y c.x##c.x i.g
    assert fit.params["I(x ** 2)"] == pytest.approx(-0.2639661735506955709, rel=RTOL)
    assert fit.std_errors["I(x ** 2)"] == pytest.approx(0.0190472862762032097, rel=RTOL)
    assert fit.std_errors["C(g)[T.1]"] == pytest.approx(0.0589996400567912235, rel=RTOL)
    # Stata: margins, dydx(x) -- the quadratic moves with x
    me = sp.margins(fit, d, variables=["x"])
    assert me["dy/dx"].iloc[0] == pytest.approx(0.0903882446729382671, rel=RTOL)
    assert me["se"].iloc[0] == pytest.approx(0.0052332912007569113, rel=1e-5)


def test_fracreg_formula_equals_list_interface_and_refuses_both():
    d = fractional().assign(x2=lambda f: f["x"] ** 2)
    a = sp.fracreg(data=d, formula="y ~ x + x2")
    b = sp.fracreg(d, y="y", x=["x", "x2"])
    np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy(), rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="once"):
        sp.fracreg(d, y="y", x=["x"], formula="y ~ x")


# --- panel:rabe-hesketh:1 / cameron-trivedi:C7, gee ssc= ------------------


def test_gee_ssc_stata_matches_xtgee():
    # Stata: xtgee y x, i(id) t(t) corr(ar 1) vce(robust) tol(1e-12)
    fit = sp.gee(
        "y ~ x",
        gee_panel(),
        id="id",
        time="t",
        corstr="ar1",
        dof_correction=False,
        ssc="stata",
        tol=1e-12,
    )
    assert fit.params["x"] == pytest.approx(0.4839596766812158113, rel=1e-9)
    assert fit.std_errors["x"] == pytest.approx(0.0643587082054353915, rel=1e-9)


def test_gee_ssc_factor_identity_and_default_unchanged():
    d = gee_panel()
    kw = dict(id="id", time="t", corstr="exchangeable")
    r = sp.gee("y ~ x", d, **kw)
    s = sp.gee("y ~ x", d, ssc="stata", **kw)
    # identity: Stata's robust variance is R's times G / (G - 1), G = 60
    np.testing.assert_allclose(
        s.std_errors.to_numpy(), r.std_errors.to_numpy() * np.sqrt(60 / 59), rtol=1e-12
    )
    assert r.model_info["ssc"] == "r"
    # QIC / CIC follow geepack's unscaled sandwich whatever ssc is
    assert s.diagnostics["CIC"] == pytest.approx(r.diagnostics["CIC"], rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="ssc"):
        sp.gee("y ~ x", d, ssc="hc1", **kw)


def test_frames_are_numeric():
    # guard: the shared frames carry no text columns the estimators refuse
    for frame in (counts(), zero_counts(), gee_panel(), nb_panel(), fractional()):
        assert all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes)
