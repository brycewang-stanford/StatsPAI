"""RD functions built from ``rdrobust`` fits, against the R packages.

Reference: ``_fixtures/rd_closure_rdrobust_R.json``, written by
``_fixtures/_generate_rd_closure_rdrobust_R.R`` from the committed
``rd_closure.csv`` (R 4.5.2, rdrobust 4.1.3, rddensity 2.6, RDHonest
1.0.1.9000, rdpower 3.0). Both sides read the same bytes.

What is pinned
--------------
* ``sp.rd`` (default method): ``rdrobust(y, x)``.
* ``sp.rdbalance``: ``rdrobust`` on each covariate.
* ``sp.rdplacebo``: ``rdrobust`` at each placebo cutoff, on the side of the
  true cutoff the placebo lies in.
* ``sp.rdbwsensitivity``: ``rdrobust(h = ...)`` on a bandwidth grid.
* ``sp.rdsummary(full=True)``: the estimate, ``rddensity``, the balance and
  bandwidth tables, ``RDHonest``, ``rdpower(data =, tau =)``, the placebo
  table and ``rdbwselect(all = TRUE)``.
* ``sp.rd_compare``: ``rdrobust`` and ``RDHonest`` side by side.
* ``sp.rd_robustness_table``: kernel x selector x order x donut.
* ``sp.rd_external_validity``: the two F tests (``anova`` of nested ``lm``)
  and the covariate overlap statistics.
* ``sp.rd_flex`` with a linear learner: ``rdrobust`` on ``lm`` residuals,
  full-sample and cross-fitted on the same folds.
* ``sp.rd_distributional_design`` and the CDF part of ``sp.rd_distribution``:
  ``rdrobust`` (conventional, fixed ``h``) on ``1{Y <= y_q}``.
* ``sp.rd_multi_extrapolate``: ``rdrobust`` at each cutoff, then ``lm`` of the
  effects on the cutoff. No R or Stata package implements this estimator; the
  chain is evidence for the numbers, not a parity grade (see the ledger).

Tolerances
----------
``RTOL = 1e-6`` wherever the bandwidth is data-driven: StatsPAI's selected
``h`` differs from rdrobust 4.1.3's by 8e-8 relative on these data (the
existing gap of ``sp.rdbwselect``), and every number downstream inherits it
(observed at most 3.5e-7). With a user bandwidth the two agree to 1e-13 and
``RTOL_FIXED_H = 1e-10`` is asserted. A confidence limit is compared on the
scale of its standard error, and a p-value with ``RTOL_P = 2e-5``: both are
functions of z = estimate / se, and near zero (a limit) or in the tail (a
p-value, whose log-derivative is about z) the relative error of the inputs is
multiplied by up to twenty.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "rd_closure_rdrobust_R.json").read_text(encoding="utf-8"))
HC1 = json.loads((FX / "rd_closure_hc1_R.json").read_text(encoding="utf-8"))
HC1_STATA = json.loads((FX / "rd_closure_hc1_Stata.json").read_text(encoding="utf-8"))
DF = pd.read_csv(FX / "rd_closure.csv", float_precision="round_trip")

RTOL = 1e-6
RTOL_FIXED_H = 1e-10
RTOL_P = 2e-5
# rdrobust's three rows: conventional, bias-corrected, robust. StatsPAI's
# headline is the bias-corrected estimate with the robust standard error.
CONV, ROBUST = 0, 2


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _col(fits, field, row=ROBUST):
    return np.array([f[field][row] for f in fits], dtype=float)


def _close_on_se_scale(got, ref, se, rtol):
    """A confidence limit, compared in units of its standard error."""
    err = (np.asarray(got, dtype=float) - np.asarray(ref, dtype=float)) / se
    np.testing.assert_allclose(err, 0.0, rtol=0, atol=rtol)


def _check_table(tab, fits, rtol, lower="ci_lower", upper="ci_upper"):
    """A table of rdrobust headlines against a list of R fits."""
    se = _col(fits, "se")
    np.testing.assert_allclose(tab["estimate"], _col(fits, "coef"), rtol=rtol)
    np.testing.assert_allclose(tab["se"], se, rtol=rtol)
    np.testing.assert_allclose(tab["pvalue"], _col(fits, "pv"), rtol=20 * rtol)
    if lower in tab:
        _close_on_se_scale(tab[lower], _col(fits, "ci_l"), se, rtol)
        _close_on_se_scale(tab[upper], _col(fits, "ci_u"), se, rtol)


def _check_headline(res, ref, rtol=RTOL):
    se = ref["se"][ROBUST]
    assert res.estimate == pytest.approx(ref["coef"][ROBUST], rel=rtol)
    assert res.se == pytest.approx(se, rel=rtol)
    assert res.pvalue == pytest.approx(ref["pv"][ROBUST], rel=20 * rtol)
    assert res.ci[0] == pytest.approx(ref["ci_l"][ROBUST], abs=rtol * se)
    assert res.ci[1] == pytest.approx(ref["ci_u"][ROBUST], abs=rtol * se)


# ------------------------------------------------------------------ sp.rd


def test_rd_default_method_is_rdrobust():
    res = _quiet(sp.rd, DF, y="y", x="x")
    ref = R["main"]
    _check_headline(res, ref)
    conv = res.model_info["conventional"]
    assert conv["estimate"] == pytest.approx(ref["coef"][CONV], rel=RTOL)
    assert conv["se"] == pytest.approx(ref["se"][CONV], rel=RTOL)
    assert res.model_info["bandwidth_h"] == pytest.approx(ref["h"][0], rel=RTOL)
    assert res.model_info["bandwidth_b"] == pytest.approx(ref["b"][0], rel=RTOL)
    assert res.model_info["n_effective_left"] == ref["N_h"][0]
    assert res.model_info["n_effective_right"] == ref["N_h"][1]


# ----------------------------------------------------------- sp.rdbalance

COVS = ["z1", "z2", "z3"]


@pytest.mark.parametrize(
    "key, kwargs, rtol", [("balance", {}, RTOL), ("balance_h", {"h": 0.3}, 1e-10)]
)
def test_rdbalance_is_rdrobust_on_each_covariate(key, kwargs, rtol):
    tab = _quiet(sp.rdbalance, DF, x="x", covs=COVS, **kwargs)
    fits = [R[key][z] for z in COVS]
    assert tab["covariate"].tolist() == COVS
    _check_table(tab, fits, rtol)
    np.testing.assert_allclose(
        tab["z"], _col(fits, "coef") / _col(fits, "se"), rtol=10 * rtol
    )


# ----------------------------------------------------------- sp.rdplacebo


def test_rdplacebo_given_cutoffs():
    ref = R["placebo"]
    tab = _quiet(sp.rdplacebo, DF, y="y", x="x", placebo_cutoffs=ref["cutoffs"])
    fake = tab[~tab["is_true_cutoff"]]
    np.testing.assert_allclose(fake["cutoff"], ref["cutoffs"], rtol=0, atol=0)
    _check_table(fake, ref["fits"], RTOL)
    true = tab[tab["is_true_cutoff"]].iloc[0]
    assert true["estimate"] == pytest.approx(R["main"]["coef"][ROBUST], rel=RTOL)


def test_rdplacebo_automatic_cutoffs():
    """Deciles 10, 30, ..., 90 of the score on each side of the cutoff."""
    ref = R["placebo_auto"]
    tab = _quiet(sp.rdplacebo, DF, y="y", x="x", n_placebo=10)
    fake = tab[~tab["is_true_cutoff"]]
    np.testing.assert_allclose(fake["cutoff"], ref["cutoffs"], rtol=1e-13)
    _check_table(fake, ref["fits"], RTOL)


# ------------------------------------------------------ sp.rdbwsensitivity


def test_rdbwsensitivity_given_grid():
    ref = R["bw_grid"]
    tab = _quiet(sp.rdbwsensitivity, DF, y="y", x="x", bw_grid=ref["h"])
    np.testing.assert_allclose(tab["bandwidth"], ref["h"], rtol=0, atol=0)
    _check_table(tab, ref["fits"], RTOL_FIXED_H)


def test_rdbwsensitivity_automatic_grid():
    """Seven bandwidths from half to twice the MSE-optimal one."""
    ref = R["bw_auto"]
    tab = _quiet(sp.rdbwsensitivity, DF, y="y", x="x", n_grid=7)
    np.testing.assert_allclose(tab["bandwidth"], ref["h"], rtol=RTOL)
    _check_table(tab, ref["fits"], RTOL)


# ------------------------------------------------------------ sp.rdsummary


@pytest.fixture(scope="module")
def summary():
    return _quiet(sp.rdsummary, DF, y="y", x="x", covs=COVS, verbose=False, full=True)


def test_rdsummary_estimate_balance_and_bandwidth_table(summary):
    _check_headline(summary["estimate"], R["main"])
    _check_table(summary["balance"], [R["balance"][z] for z in COVS], RTOL)
    _check_table(summary["bw_sensitivity"], R["bw_auto"]["fits"], RTOL)
    _check_table(
        summary["placebos"][~summary["placebos"]["is_true_cutoff"]],
        R["placebo_auto"]["fits"],
        RTOL,
    )


def test_rdsummary_density_test_is_rddensity(summary):
    dens = summary["density_test"]
    assert dens.estimate == pytest.approx(R["density"]["t_jk"], rel=RTOL)
    assert dens.pvalue == pytest.approx(R["density"]["p_jk"], rel=RTOL)


def test_rdsummary_honest_interval_is_rdhonest(summary):
    hon, ref = summary["honest_ci"], R["honest"]
    assert hon.estimate == pytest.approx(ref["estimate"], rel=RTOL)
    assert hon.se == pytest.approx(ref["std.error"], rel=RTOL)
    assert hon.ci[0] == pytest.approx(ref["conf.low"], abs=RTOL * ref["std.error"])
    assert hon.ci[1] == pytest.approx(ref["conf.high"], abs=RTOL * ref["std.error"])
    assert hon.model_info["bandwidth"] == pytest.approx(ref["bandwidth"], rel=RTOL)
    assert hon.model_info["M"] == pytest.approx(ref["M"], rel=RTOL)


def test_rdsummary_power_is_rdpower_on_the_data(summary):
    """Power of the robust test at the estimated effect.

    Until 2026-12 this section ran the design-stage formula with an outcome
    variance of 1 on each side and reported a power of 1.0 here; rdpower on
    these data gives 0.749.
    """
    pw, ref = summary["power"], R["power"]
    assert pw.tau == pytest.approx(ref["tau"], rel=RTOL)
    assert pw.se == pytest.approx(ref["se_rbc"], rel=RTOL)
    assert pw.power == pytest.approx(ref["power_rbc"], rel=RTOL)


def test_rdsummary_selector_table_is_rdbwselect_all(summary):
    tab, ref = summary["bandwidth_comparison"], R["bwselect_all"]
    assert tab["method"].tolist() == ref["names"]
    for col, key in (
        ("h_left", "h_l"),
        ("h_right", "h_r"),
        ("b_left", "b_l"),
        ("b_right", "b_r"),
    ):
        np.testing.assert_allclose(tab[col], ref[key], rtol=RTOL, err_msg=col)


# ----------------------------------------------------------- sp.rd_compare


def test_rd_compare_rows_are_rdrobust_and_rdhonest():
    tab = _quiet(sp.rd_compare, DF, y="y", x="x", methods=("rdrobust", "honest"))
    assert tab["status"].tolist() == ["ok", "ok"]
    rd, hon = tab.iloc[0], tab.iloc[1]
    main, ref = R["main"], R["honest"]
    assert rd["estimate"] == pytest.approx(main["coef"][ROBUST], rel=RTOL)
    assert rd["se"] == pytest.approx(main["se"][ROBUST], rel=RTOL)
    assert rd["pvalue"] == pytest.approx(main["pv"][ROBUST], rel=RTOL_P)
    assert rd["ci_lower"] == pytest.approx(
        main["ci_l"][ROBUST], abs=RTOL * main["se"][ROBUST]
    )
    assert hon["estimate"] == pytest.approx(ref["estimate"], rel=RTOL)
    assert hon["se"] == pytest.approx(ref["std.error"], rel=RTOL)
    assert hon["ci_upper"] == pytest.approx(
        ref["conf.high"], abs=RTOL * ref["std.error"]
    )
    assert int(rd["n_obs"]) == len(DF)


# --------------------------------------------------- sp.rd_robustness_table


def test_rd_robustness_table_grid():
    """36 cells; a donut of radius r drops the units with |x - c| <= r."""
    ref = R["robustness"]
    tab = _quiet(sp.rd_robustness_table, DF, y="y", x="x", donuts=(0.0, 0.05))
    assert tab["status"].eq("ok").all()
    assert list(zip(tab["kernel"], tab["bwselect"], tab["p"], tab["donut"])) == [
        (q["kernel"], q["bwselect"], q["p"], q["donut"]) for q in ref
    ]
    # The reported bandwidth is the left one when the selector is two-sided.
    h = [v[0] if isinstance(v, tuple) else v for v in tab["h"]]
    b = [v[0] if isinstance(v, tuple) else v for v in tab["b"]]
    np.testing.assert_allclose(h, [q["h"][0] for q in ref], rtol=RTOL)
    np.testing.assert_allclose(b, [q["b"][0] for q in ref], rtol=RTOL)
    for label, row in (("conv", CONV), ("rbc", ROBUST)):
        se = _col(ref, "se", row)
        np.testing.assert_allclose(
            tab[f"estimate_{label}"], _col(ref, "coef", row), rtol=RTOL
        )
        np.testing.assert_allclose(tab[f"se_{label}"], se, rtol=RTOL)
        np.testing.assert_allclose(
            tab[f"pvalue_{label}"], _col(ref, "pv", row), rtol=RTOL_P
        )
        _close_on_se_scale(tab[f"ci_{label}_lo"], _col(ref, "ci_l", row), se, RTOL)
        _close_on_se_scale(tab[f"ci_{label}_hi"], _col(ref, "ci_u", row), se, RTOL)
    # n_left / n_right are the side totals after the donut (R's `N`).
    np.testing.assert_array_equal(tab["n_left"], [q["N"][0] for q in ref])
    np.testing.assert_array_equal(tab["n_right"], [q["N"][1] for q in ref])
    # n_eff_left / n_eff_right are the counts inside h (R's `N_h`).
    np.testing.assert_array_equal(tab["n_eff_left"], [q["N_h"][0] for q in ref])
    np.testing.assert_array_equal(tab["n_eff_right"], [q["N_h"][1] for q in ref])


def test_rd_robustness_table_covariates_and_vce():
    ref = R["robustness_covs"]
    tab = _quiet(
        sp.rd_robustness_table,
        DF,
        y="y",
        x="x",
        kernels=("triangular",),
        bwselects=("mserd",),
        polynomials=(1,),
        covs=["z1", "z2"],
        vce="hc1",
    )
    row = tab.iloc[0]
    assert row["estimate_conv"] == pytest.approx(ref["coef"][CONV], rel=RTOL)
    assert row["se_conv"] == pytest.approx(ref["se"][CONV], rel=RTOL)
    assert row["estimate_rbc"] == pytest.approx(ref["coef"][ROBUST], rel=RTOL)
    assert row["se_rbc"] == pytest.approx(ref["se"][ROBUST], rel=RTOL)


# --------------------------------------------------- sp.rd_external_validity


@pytest.fixture(scope="module")
def external():
    return _quiet(sp.rd_external_validity, DF, y="y", x="x", covs=["z1", "z2"])


def test_rd_external_validity_score_tests(external):
    """F test of the score given the covariates, on each side (anova of lm)."""
    ref = R["external"]
    for side, key in (("control_side", "control"), ("treated_side", "treated")):
        got = external["ci_test"][side]
        assert got["f_stat"] == pytest.approx(ref[key]["f"], rel=1e-10)
        assert got["p_value"] == pytest.approx(ref[key]["p"], rel=1e-8)
    _check_headline(external["local_estimate"], R["main"])


def test_rd_external_validity_overlap(external):
    """Covariates near the cutoff against the whole sample.

    "Near" is the rdrobust bandwidth. Until 2026-12 the function looked the
    bandwidth up under a key rdrobust does not write and used 0.2 standard
    deviations of the score instead (0.115 here, against 0.376).
    """
    ref, got = R["external"], external["overlap"]
    assert got["bandwidth_used"] == pytest.approx(ref["h"], rel=RTOL)
    assert got["n_local"] == ref["n_local"]
    assert got["n_target"] == ref["n_target"]
    for z in ("z1", "z2"):
        g, r = got["covariate_diagnostics"][z], ref["overlap"][z]
        assert g["std_mean_diff"] == pytest.approx(r["smd"], rel=1e-10)
        assert g["local_mean"] == pytest.approx(r["local_mean"], rel=1e-10)
        assert g["target_mean"] == pytest.approx(r["target_mean"], rel=1e-10)
        assert g["ks_statistic"] == pytest.approx(r["ks"], rel=1e-10)
        # SciPy's exact p-value is the tie-free one (R: psmirnov without
        # `z`). ks.test conditions on the values the two samples share and
        # gives r["ks_p_ties"], 6e-4 away on z1.
        assert g["ks_pvalue"] == pytest.approx(r["ks_p"], rel=1e-8)
        assert g["overlap_coefficient"] == pytest.approx(r["overlap"], rel=1e-10)


# ------------------------------------------------------------- sp.rd_flex


@pytest.mark.parametrize(
    "key, kwargs",
    [("full", dict(n_folds=1)), ("crossfit", dict(n_folds=5, random_state=0))],
)
def test_rd_flex_linear_learner(key, kwargs):
    """rdrobust on the outcome minus its linear prediction from W.

    ``n_folds=1`` residualises in the full sample; ``n_folds=5`` cross-fits
    on scikit-learn's ``KFold(5, shuffle=True, random_state=0)``, whose split
    is the ``fold`` column of the data, so R fits the same five regressions.
    The default learner (gradient boosting) has no R counterpart and is not
    compared.
    """
    from sklearn.linear_model import LinearRegression

    res = _quiet(
        sp.rd_flex,
        DF,
        y="y",
        x="x",
        W=COVS,
        sklearn_estimator=LinearRegression(),
        **kwargs,
    )
    _check_headline(res, R["flex"][key])
    flex = res.model_info["flex"]
    assert flex["r2_y"] == pytest.approx(R["flex"][f"r2_{key}"], rel=1e-10)
    assert flex["se_plain"] == pytest.approx(R["main"]["se"][ROBUST], rel=RTOL)


def test_fold_column_is_the_split_rd_flex_draws():
    from sklearn.model_selection import KFold

    fold = np.empty(len(DF), dtype=int)
    splitter = KFold(5, shuffle=True, random_state=0)
    for k, (_, test) in enumerate(splitter.split(DF)):
        fold[test] = k
    np.testing.assert_array_equal(fold, DF["fold"].to_numpy())


# ------------------------- sp.rd_distributional_design / sp.rd_distribution

_DIST = {
    "default": {},
    "h05": dict(bandwidth=0.5),
    "epa": dict(bandwidth=0.4, kernel="epanechnikov"),
}


@pytest.mark.parametrize("key", sorted(_DIST))
def test_rd_distributional_design_is_rdrobust_on_indicators(key):
    """Jump and kink of P(Y <= y_q | X) at the cutoff, y_q a pooled quantile.

    rdrobust's conventional estimate at the same fixed bandwidth, with
    ``deriv = 0`` for the jump and ``p = 1, deriv = 1`` for the kink. The
    function reports no standard error.
    """
    ref = R["dist"][key]
    res = sp.rd_distributional_design(DF, y="y", running="x", **_DIST[key])
    rows = ref["rows"]
    assert res.bandwidth == pytest.approx(ref["h"], rel=1e-12)
    np.testing.assert_allclose(res.rdd_effect, [q["jump"] for q in rows], rtol=1e-10)
    np.testing.assert_allclose(res.rkd_effect, [q["kink"] for q in rows], rtol=1e-10)
    np.testing.assert_allclose(res.rkd_effect, [q["lm_kink"] for q in rows], rtol=1e-10)


@pytest.mark.parametrize("key", sorted(_DIST))
def test_rd_distribution_cdf_effect(key):
    """The CDF jump is rdrobust's; its SE is the HC1 sandwich.

    ``cdf_se`` against ``sandwich::vcovHC(lm(weights = K), "HC1")`` and, at
    the two fixed bandwidths, Stata ``regress [aw = K], vce(robust)``.
    """
    ref = R["dist"][key]
    rows = ref["rows"]
    res = _quiet(sp.rd_distribution, DF, y="y", running="x", n_boot=20, **_DIST[key])
    np.testing.assert_allclose(res.y_at_quantile, [q["y_q"] for q in rows], rtol=1e-12)
    np.testing.assert_allclose(res.cdf_effect, [q["jump"] for q in rows], rtol=1e-10)
    hc = HC1["dist"][key]["rows"]
    np.testing.assert_allclose(res.cdf_effect, [q["jump"] for q in hc], rtol=1e-10)
    np.testing.assert_allclose(res.cdf_se, [q["se_jump"] for q in hc], rtol=1e-10)
    if key != "default":
        st = HC1_STATA["dist_" + key]
        np.testing.assert_allclose(res.cdf_effect, [q["jump"] for q in st], rtol=1e-10)
        np.testing.assert_allclose(res.cdf_se, [q["se_jump"] for q in st], rtol=1e-10)


def test_rd_distribution_qte_screen_against_qte_rd():
    """Screen, not a parity grade.

    QTE.RD 1.2.0 (``rd.qte``, no bias correction, bandwidth 0.5) estimates
    the same quantile effects by local-linear quantile regression; StatsPAI
    inverts the local-linear CDF. They are different smoothers of one
    quantity, so they are asked to agree within two bootstrap standard
    errors (observed: at most 0.6).
    """
    ref = json.loads((FX / "rd_closure_qte_R.json").read_text(encoding="utf-8"))
    res = _quiet(
        sp.rd_distribution,
        DF,
        y="y",
        running="x",
        quantiles=np.array(ref["tau"]),
        bandwidth=ref["bdw"],
        n_boot=200,
        seed=0,
    )
    z = np.abs(res.qte - np.array(ref["qte"])) / res.se
    assert np.all(z < 2.0), z


# ----------------------------------------------------- sp.rd_multi_extrapolate


@pytest.mark.parametrize("method", ["linear", "weighted", "polynomial"])
def test_rd_multi_extrapolate_chain(method):
    """rdrobust at five cutoffs, then a regression of the effects on the cutoff.

    ``linear`` and ``polynomial`` (cubic) are ``lm(tau ~ poly(c))``,
    ``weighted`` adds weights 1 / se^2; predictions and their standard errors
    are ``predict(se.fit = TRUE)``. The headline is the mean prediction over
    the grid and its SE the same linear combination of the coefficients
    (until 2026-12 the SE averaged the pointwise variances and divided by the
    number of grid points, so it shrank as the grid was refined).
    """
    ref = R["multi"]
    res = _quiet(
        sp.rd_multi_extrapolate,
        DF,
        y="y",
        x="x",
        cutoffs=ref["cutoffs"],
        eval_points=ref["eval"],
        method=method,
    )
    cut = res.model_info["cutoff_estimates"]
    np.testing.assert_allclose(cut["estimate"], ref["tau"], rtol=RTOL)
    np.testing.assert_allclose(cut["se"], ref["se"], rtol=RTOL)
    fit = ref[method]
    scale = float(np.max(np.abs(ref["tau"])))
    # Coefficients and predictions pass through zero: compare on the scale
    # of the effects being fitted.
    np.testing.assert_allclose(
        res.model_info["coefficients"], fit["coef"], rtol=0, atol=10 * RTOL * scale
    )
    np.testing.assert_allclose(
        res.detail["cate_extrapolated"], fit["pred"], rtol=0, atol=RTOL * scale
    )
    np.testing.assert_allclose(res.detail["se"], fit["se"], rtol=RTOL)
    assert res.estimate == pytest.approx(fit["ate"], abs=RTOL * scale)
    assert res.se == pytest.approx(fit["ate_se"], rel=RTOL)
    het = res.model_info["heterogeneity_test"]
    assert het["wald_statistic"] == pytest.approx(ref["wald"], rel=RTOL)
    assert het["df"] == ref["wald_df"]
    assert het["p_value"] == pytest.approx(ref["wald_p"], rel=RTOL_P)
