"""Options of several estimators against Stata 18 and R, on one small panel.

Data and references: ``_fixtures/_generate_parts_m1_misc_data.py``,
``_generate_parts_m1_misc.do`` and ``_generate_parts_m1_misc.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "parts_m1_misc.csv")


@pytest.fixture(scope="module")
def stata():
    path = FIX / "parts_m1_misc_Stata.csv"
    t = pd.read_csv(path, na_values=".", skipinitialspace=True)
    return dict(zip(t["key"], t["value"]))


@pytest.fixture(scope="module")
def ref():
    text = (FIX / "parts_m1_misc_R.json").read_text(encoding="utf-8")
    return json.loads(text)


def close(value, reference, rel=1e-9):
    assert value == pytest.approx(reference, rel=rel, abs=1e-12)


# --- Wald tests of homoskedasticity ------------------------------------------


@pytest.mark.parametrize(
    "key, het, vce",
    [
        ("hetprobit1", ["x2"], {}),
        ("hetprobit2", ["x1", "x2"], {}),
        ("hetprobitr", ["x1", "x2"], {"vce": "robust"}),
    ],
)
def test_hetprobit_wald_test_matches_stata(data, stata, key, het, vce):
    fit = sp.hetprobit(data, "ybin", ["x1", "x2"], het, **vce)
    test = fit.model_info["het_test_wald"]
    assert test["df"] == len(het)
    close(test["chi2"], stata[f"{key}.chi2"])
    close(test["p_value"], stata[f"{key}.p"])


@pytest.mark.parametrize("key, vce", [("hetregress", {}), ("hetregressr", "robust")])
def test_hetregress_wald_test_matches_stata(data, stata, key, vce):
    kw = {"vce": vce} if vce else {}
    fit = sp.hetregress(data, "y", ["x1", "x2"], ["x1", "x2"], **kw)
    test = fit.model_info["het_test_wald"]
    close(test["chi2"], stata[f"{key}.chi2"])
    close(test["p_value"], stata[f"{key}.p"])


# --- regression ----------------------------------------------------------------


def test_rreg_with_rows_dropped_by_the_screen_matches_stata(data, stata):
    fit = sp.rreg(data, "yout", ["xout", "x2"])
    assert stata["rreg.dropped"] == 4
    assert fit.data_info["n_obs"] == stata["rreg.N"] == len(data) - 4
    for ours, name in (("xout", "xout"), ("x2", "x2"), ("Intercept", "_cons")):
        close(fit.params[ours], stata[f"rreg.b.{name}"])
        close(fit.std_errors[ours], stata[f"rreg.se.{name}"])


def test_fracpoly_shift_of_a_nonpositive_variable_matches_stata(data, stata):
    fit = sp.fracpoly("yfp ~ x2", data, "xneg", scale=True)
    fp = fit.model_info["fp"]
    assert data["xneg"].min() < 0
    close(fp["scale_a"], stata["fp.shift"])
    close(fp["scale_b"], stata["fp.scale"])
    assert fp["powers"] == [stata["fp.p1"], stata["fp.p2"]]
    for row, dev in enumerate(fp["comparison"]["deviance"], start=1):
        close(dev, stata[f"fp.dev{row}"])
    for ours, name in (("xneg_1",) * 2, ("xneg_2",) * 2, ("x2", "x2")):
        close(fit.params[ours], stata[f"fp.b.{name}"])
        close(fit.std_errors[ours], stata[f"fp.se.{name}"])


def test_mle_with_a_supplied_gradient_matches_stata_mlexp(data, stata):
    def index(theta, d):
        return d["x1"] * theta[0] + d["x2"] * theta[1] + theta[2]

    def loglik(theta, d):
        xb = index(theta, d)
        return d["ybin"] * xb - np.log1p(np.exp(xb))

    def gradient(theta, d):
        r = d["ybin"] - 1 / (1 + np.exp(-index(theta, d)))
        return np.column_stack([r * d["x1"], r * d["x2"], r])

    names = ["x1", "x2", "_cons"]
    fit = sp.mle(loglik, [0, 0, 0], data, gradient=gradient, param_names=names)
    close(fit.diagnostics["log_likelihood"], stata["mlexp.ll"], 1e-12)
    for v in names:
        close(fit.params[v], stata[f"mlexp.b.xb:{v}"], 1e-10)
        close(fit.std_errors[v], stata[f"mlexp.se.xb:{v}"])


def test_sqreg_default_standard_errors_match_stata_qreg(data, stata):
    table = sp.sqreg(data, "y", ["x1", "x2"], [0.25, 0.5, 0.75])
    table = table.set_index("variable")
    for q in (25, 50, 75):
        for ours, name in (("x1", "x1"), ("x2", "x2"), ("Intercept", "_cons")):
            close(table.loc[ours, f"Q({q / 100})"], stata[f"qreg{q}.b.{name}"], 1e-8)
            close(table.loc[ours, f"SE({q / 100})"], stata[f"qreg{q}.se.{name}"], 1e-8)


def test_threshold_absorb_matches_areg_on_every_candidate(data, stata):
    kw = dict(regime=["x1"], absorb="id", trim=0.15)
    names = {
        "x1": "x1",
        "x2": "x2",
        "above": "above_",
        "above:x1": "c.x1#c.above_",
    }
    for vce in ("ols", "robust"):
        fit = sp.threshold("yth ~ x1 + x2", data, "q", vce=vce, **kw)
        assert fit.model_info["threshold"] == stata["threshold.q"]
        close(fit.diagnostics["Residual SS"], stata["threshold.rss"], 1e-12)
        for ours, name in names.items():
            close(fit.params[ours], stata[f"threshold_{vce}.b.{name}"])
            close(fit.std_errors[ours], stata[f"threshold_{vce}.se.{name}"])


def test_xtrc_unit_predictors_match_stata_betas(data, stata):
    fit = sp.xtrc(data, "y ~ x1 + x2", id="id", time="t")
    beta, se = fit.model_info["unit_blp"], fit.model_info["unit_blp_se"]
    for g in range(1, 21):
        for col, j in (("x1", 1), ("x2", 2), ("Intercept", 3)):
            close(beta.loc[g, col], stata[f"xtrc.beta.{g}.{j}"], 1e-12)
            close(se.loc[g, col] ** 2, stata[f"xtrc.var.{g}.{j}"], 1e-12)


@pytest.mark.parametrize("key, trafo", [("disp0", None), ("disp1", 1), ("disp2", 2)])
def test_dispersiontest_after_an_offset_matches_aer(data, ref, key, trafo):
    d = data.assign(q3=(np.exp(data["q"]) * 2).round(), expo=np.exp(data["x2"] / 2))
    out = sp.dispersiontest(sp.poisson("q3 ~ x1", d, exposure="expo"), trafo=trafo)
    close(out["statistic"], ref[key]["z"], 1e-8)
    close(out["estimate"], ref[key]["alpha"], 1e-8)
    close(out["pvalue"], ref[key]["p"], 1e-7)


def test_dispersiontest_refuses_weights_that_aer_ignores(data, ref):
    # AER's statistic for a weighted fit is not the one of the repeated rows
    d = data.assign(q3=(np.exp(data["q"]) * 2).round(), w3=1 + data["id"] % 3)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="weights"):
        sp.dispersiontest(sp.poisson("q3 ~ x1", d, weights="w3"))
    rows = d.loc[d.index.repeat(d["w3"])].reset_index(drop=True)
    out = sp.dispersiontest(sp.poisson("q3 ~ x1", rows))
    close(out["statistic"], ref["dispw_rows"]["z"], 1e-8)
    assert ref["dispw"]["z"] < 0.75 * ref["dispw_rows"]["z"]


# --- rolling windows in time -------------------------------------------------


def _same_windows(path, stata, key):
    n = max(int(k.split(".")[1]) for k in stata if k.startswith(key + "."))
    assert len(path) == n
    for r, (_, row) in enumerate(path.iterrows(), start=1):
        assert row["start"] == stata[f"{key}.{r}.start"]
        assert row["end"] == stata[f"{key}.{r}.end"]
        size = stata[f"{key}.{r}.n"]
        if np.isnan(size):  # Stata's regress refused the window
            assert row["nobs"] < 2 and np.isnan(row["x1"])
            continue
        assert row["nobs"] == size
        close(row["x1"], stata[f"{key}.{r}.b"])
        if size > 2:
            close(row["se_x1"], stata[f"{key}.{r}.se"])
        else:  # no residual degrees of freedom: Stata prints zero
            assert np.isnan(row["se_x1"]) and stata[f"{key}.{r}.se"] == 0


def test_rolling_over_a_series_with_gaps_matches_stata(data, stata):
    d = data[data["id"] <= 2].assign(tt=lambda f: f["t"] + 15 * (f["id"] - 1))
    d = d[~d["tt"].isin([8, 9, 20])]
    path = sp.rolling("y ~ x1", d.sample(frac=1, random_state=0), 8, time="tt")
    _same_windows(path, stata, "roll")
    # a missing outcome is a gap too, not a longer window
    holes = data[data["id"] <= 2].assign(tt=lambda f: f["t"] + 15 * (f["id"] - 1))
    holes.loc[holes["tt"].isin([8, 9, 20]), "y"] = np.nan
    _same_windows(sp.rolling("y ~ x1", holes, 8, time="tt"), stata, "roll")


def test_rolling_within_panel_units_matches_stata(data, stata):
    d = data[data["id"] <= 3]
    d = d[~((d["id"] == 2) & ((d["t"] < 4) | d["t"].isin([9, 10])))]
    d = d[~((d["id"] == 3) & (d["t"] > 11))]
    path = sp.rolling("y ~ x1", d, 7, step=2, time="t", id="id")
    _same_windows(path, stata, "rollp")
    assert [stata[f"rollp.{r}.id"] for r in range(1, 12)] == path["id"].tolist()


def test_rolling_thin_and_recursive_windows_match_stata(data, stata):
    d = data[(data["id"] == 1) & ~data["t"].isin([4, 5, 6, 7])]
    with pytest.warns(UserWarning, match="fewer than 2"):
        thin = sp.rolling("y ~ x1", d, 4, time="t")
    _same_windows(thin, stata, "rollt")
    grown = sp.rolling("y ~ x1", d, 4, time="t", recursive=True)
    _same_windows(grown, stata, "rollr")


def test_rolling_time_refusals(data):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="repeats"):
        sp.rolling("y ~ x1", data, 5, time="t")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="needs time"):
        sp.rolling("y ~ x1", data, 5, id="id")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="integer period"):
        sp.rolling("y ~ x1", data, 5, time="q")


# --- agreement, correlation, exact inference -----------------------------------


@pytest.mark.parametrize("weights", ["unweighted", "linear", "quadratic"])
def test_kappa_standard_error_and_interval_match_vcd(data, ref, weights):
    fit = sp.cohen_kappa(data["rater_a"], data["rater_b"], weights=weights)
    want = ref["kappa"][weights]
    close(fit.kappa, want["kappa"], 1e-12)
    close(fit.se, want["se"], 1e-11)
    close(fit.ci, want["ci"], 1e-11)
    wald = sp.cohen_kappa(
        data["rater_a"], data["rater_b"], weights=weights, test_se="asymptotic"
    )
    close(wald.z, want["kappa"] / want["se"], 1e-11)
    close([wald.se, *wald.ci], [fit.se, *fit.ci], 1e-15)


@pytest.mark.parametrize(
    "weights, key", [("unweighted", "kap"), ("linear", "kapw"), ("quadratic", "kapw2")]
)
def test_kappa_null_z_matches_stata_kap(data, stata, weights, key):
    fit = sp.cohen_kappa(data["rater_a"], data["rater_b"], weights=weights)
    close(fit.kappa, stata[f"{key}.kappa"], 1e-12)
    close(fit.z, stata[f"{key}.z"], 1e-12)


@pytest.mark.parametrize("weights", ["unweighted", "linear", "quadratic"])
def test_kappa_default_test_matches_irr(data, weights):
    """``_fixtures/_generate_kappa_null.R``."""
    text = (FIX / "kappa_null_R.json").read_text(encoding="utf-8")
    ref = json.loads(text)
    for rows, want in ((len(data), ref[weights]), (20, ref[f"{weights}20"])):
        d = data[:rows]
        fit = sp.cohen_kappa(d["rater_a"], d["rater_b"], weights=weights)
        close(fit.kappa, want["kappa"], 1e-12)
        close(fit.z, want["z"], 1e-11)
    # irr's 1 - pnorm(z) is 0 in the full sample, so the p-value is compared here
    assert want["p"] > 1e-8
    np.testing.assert_allclose(fit.p_value, want["p"], rtol=1e-7)


@pytest.mark.parametrize("n", [4, 5, 7, 10, 11, 12, 20])
def test_swilk_in_small_samples_matches_stata_and_r(data, stata, ref, n):
    row = sp.swilk(data["y"][:n]).iloc[0]
    close(row["W"], stata[f"swilk{n}.W"])
    close(row["V"], stata[f"swilk{n}.V"], 1e-8)
    close(row["z"], stata[f"swilk{n}.z"], 1e-7)
    close(row["pvalue"], stata[f"swilk{n}.p"], 1e-7)
    (r,) = [s for s in ref["swilk"] if s["n"] == n]
    close(row["W"], r["W"], 1e-8)
    close(row["pvalue"], r["p"], 5e-7)


def test_partial_correlation_interval_matches_psych(data, ref):
    fit = sp.cor_test(data, "y", "x1", covariates=["x2"])
    close(fit.statistic, ref["partial"]["r"], 1e-12)
    est = fit.estimates
    close([est["ci_lower"], est["ci_upper"]], ref["partial"]["ci"], 1e-11)


def test_fisher_exact_interval_is_the_set_ri2_does_not_reject(ref):
    want = ref["fisher"]
    d = pd.DataFrame({"y": want["y"], "z": want["z"]})
    fit = sp.fisher_exact(d, "y", "z", alpha=0.10)
    assert fit.enumerated
    close(fit.p_value, want["p0"], 1e-12)
    close(fit.p_value, want["ri2_p0"], 1e-12)
    close(fit.ci, want["ci"])
    # ri2 at 1e-6 inside and outside each limit
    assert min(want["ri2_inside"]) > 0.10 >= max(want["ri2_outside"])


def test_moulton_default_icc_matches_the_pairwise_definition(data, ref):
    d = data[data["keep"] == 1]
    fit = sp.moulton(sp.regress("y ~ xout + x2", d), d, cluster="id")
    want = ref["moulton"]
    info = fit.diagnostics["moulton"]
    names = ["Intercept", "xout", "x2"]
    close(info["rho_e"], want["rho_e"])
    close([info["rho_x"][v] for v in names], want["rho_x"])
    close([fit.std_errors[v] for v in names], want["se"])


def test_ppi_mean_default_tuned_interval_matches_r(data, ref):
    f = data["x1"] + 0.2 * data["x2"]
    fit = sp.ppi_mean(y=data["y"][:80], yhat=f[:80], yhat_unlabeled=f[80:])
    want = ref["ppi"]
    close(fit.model_info["lambda"], want["lambda"], 1e-12)
    close(fit.estimate, want["estimate"], 1e-12)
    close(fit.se, want["se"], 1e-12)
    close(fit.ci, want["ci"], 1e-12)
    # stats::t.test of the two independent means gives the same variance
    close(fit.estimate, want["welch"]["estimate"], 1e-12)
    close(fit.se, want["welch"]["se"], 1e-12)


def test_xttest0_with_a_negative_honda_statistic(data, stata, ref):
    fit = sp.panel(data, "yneg ~ x1", entity="id", time="t", method="re")
    out = sp.xttest0(fit)
    assert ref["honda"]["statistic"] < 0
    close(out["chibar2"], ref["honda"]["statistic"] ** 2)
    # Stata reports lm = 0, p = 1; plm's one-sided p is 0.9995
    assert stata["xttest0.lm"] == 0 and stata["xttest0.p"] == 1
    assert out["pvalue"] == 1


def test_paf_interval_with_estimated_exposure_matches_stata_punaf(stata):
    fit = sp.epi.attributable_risk(40, 60, 20, 80, ddof=1)
    close(fit.paf, stata["punaf.1"], 1e-7)
    close(fit.paf_ci, [stata["punaf.2"], stata["punaf.3"]], 1e-7)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="ddof"):
        sp.epi.attributable_risk(40, 60, 20, 80, prevalence="fixed", ddof=1)
