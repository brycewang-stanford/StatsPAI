"""Classic inference against R and Stata on the same bytes (2026-12-20 round).

Data: ``_fixtures/inference_dec20.csv`` and ``inference_dec20_ppi.csv``
(``_generate_inference_dec20_data.py``; six-decimal text, read here with
``float_precision="round_trip"``).

References, both frozen:

* ``inference_dec20_R.json`` from ``_generate_inference_dec20_R.R``: R 4.5.2
  ``t.test``, ``prop.test``, ``binom.test``, ``var.test``, ``shapiro.test``,
  ``cor.test``, ``fisher.test``; ``BSDA::z.test``, ``DescTools::BinomCI`` /
  ``VarCI``, ``moments::agostino.test`` / ``anscombe.test``,
  ``tseries::jarque.bera.test``, ``ggm::pcor.test``, ``MASS::huber``,
  ``estimatr::difference_in_means``, ``clusterSEs::cluster.im.glm``,
  ``boot::boot`` / ``boot.ci`` and ``ipd::ppi_mean`` / ``ppi_ols``. The
  package versions are in the fixture.
* ``inference_dec20_Stata.txt`` from ``_generate_inference_dec20_Stata.do``:
  Stata 18 ``ttest``, ``prtest``, ``bitest``, ``sdtest``, ``ztest``, ``ci``,
  ``sktest``, ``swilk``, ``pwcorr``, ``pcorr``, ``tabulate, exact``,
  ``loneway``, ``oneway`` and ``regress``.

Tolerances. Every quantity is a closed form or an exact enumeration, so the
default is 1e-10 relative (observed 1e-13 or better). The exceptions are
stated where they are used: p-values that a reference computes as
``1 - cdf`` (1e-7), the Shapiro-Wilk statistic (1e-9; its p-value 1e-6), and
the conditional odds ratio of ``fisher.test``, which R solves with
``uniroot`` at its default tolerance.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
RTOL = 1e-10
# a p-value near 1e-8 computed as 1 - cdf carries about eight digits
P_TAIL = 1e-7


@pytest.fixture(scope="module")
def R():
    return json.loads((FIX / "inference_dec20_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def S():
    text = (FIX / "inference_dec20_Stata.txt").read_text(encoding="utf-8")
    return {k: float(v) for k, v in (line.split() for line in text.splitlines())}


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FIX / "inference_dec20.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def ppi():
    frame = pd.read_csv(FIX / "inference_dec20_ppi.csv", float_precision="round_trip")
    return frame[frame["lab"] == 1], frame[frame["lab"] == 0]


def close(ours, ref, rtol=RTOL):
    np.testing.assert_allclose(
        np.asarray(ours, dtype=float), np.asarray(ref, dtype=float), rtol=rtol, atol=0
    )


# --------------------------------------------------------------------- ttest
@pytest.mark.parametrize(
    "key, stata, kw",
    [
        ("one", "one", dict(mu=1.5)),
        ("pooled", "pooled", dict(by="d")),
        ("welch", "unequal", dict(by="d", unequal=True)),
        ("paired", "paired", dict(other="y2")),
    ],
)
def test_ttest_matches_r_and_stata(R, S, d, key, stata, kw):
    res = sp.ttest(d, "y", **kw)
    ref = R["ttest"][key]
    two = ref["two"]
    close(res.statistic, two["statistic"])
    close(res.df, two["df"])
    close(res.se, two["se"])
    close(res.ci, two["ci"])
    close(res.pvalue, two["p"])
    close(res.pvalue_less, ref["less"]["p"])
    close(res.pvalue_greater, ref["greater"]["p"])
    estimate = np.atleast_1d(two["estimate"])
    close(res.estimate, estimate[0] - estimate[1] if len(estimate) == 2 else estimate)
    for ours, name in (
        (res.statistic, "t"),
        (res.df, "df_t"),
        (res.se, "se"),
        (res.pvalue, "p"),
        (res.pvalue_less, "p_l"),
        (res.pvalue_greater, "p_u"),
    ):
        close(ours, S[f"tt.{stata}.{name}"])


def test_ttest_welch_degrees_of_freedom_and_level(R, S, d):
    # Stata's `welch` option is Welch's (1947) formula; R's default and
    # Stata's `unequal` are Satterthwaite's. The statistic is the same.
    res = sp.ttest(d, "y", by="d", unequal=True, welch=True)
    close(res.df, S["tt.welch.df_t"])
    close(res.pvalue, S["tt.welch.p"])
    close(res.statistic, S["tt.welch.t"])
    ninety = sp.ttest(d, "y", by="d", alpha=0.10)
    close(ninety.ci, R["ttest"]["pooled90"]["ci"])
    close(ninety.ci, [S["tt.pooled90.lb"], S["tt.pooled90.ub"]])
    groups = sp.ttest(d, "y", by="d").groups.iloc[:2]
    close(groups["mean"], [S["tt.pooled.mu0"], S["tt.pooled.mu1"]])
    close(groups["sd"], [S["tt.pooled.sd0"], S["tt.pooled.sd1"]])


# ------------------------------------------------------------- prtest, bitest
def test_prtest_matches_stata_and_prop_test(R, S, d):
    ref = R["prtest"]
    one = sp.prtest(d, "b", p=0.4)
    close(one.statistic, S["pr.one.z"])
    close(one.se, S["pr.one.se"])
    close(one.ci, [S["pr.one.lb"], S["pr.one.ub"]])
    close(one.pvalue, S["pr.one.p"])
    close(one.pvalue_less, S["pr.one.p_l"])
    close(one.pvalue_greater, S["pr.one.p_u"])
    close(one.estimate, S["pr.one.P"])
    # R reports the square of z; its interval is Wilson's, not this one
    close(one.statistic**2, ref["one"]["statistic"])
    close(one.pvalue, ref["one"]["p"])

    two = sp.prtest(d, "b", by="d")
    close(two.statistic, S["pr.two.z"])
    close(two.se, S["pr.two.se_diff"])
    close(two.se_null, S["pr.two.se_diff0"])
    close(two.ci, [S["pr.two.lb_diff"], S["pr.two.ub_diff"]])
    close(two.pvalue, S["pr.two.p"])
    close(two.pvalue_less, S["pr.two.p_l"])
    close(two.estimate, S["pr.two.P_diff"])
    close(two.statistic**2, ref["two"]["statistic"])
    close(two.pvalue, ref["two"]["p"])
    close(two.ci, ref["two"]["ci"])


def test_prtest_continuity_correction_is_prop_test(R, d):
    ref = R["prtest"]
    one = sp.prtest(d, "b", p=0.4, correct=True)
    close(one.statistic**2, ref["one_cc"]["statistic"])
    close(one.pvalue, ref["one_cc"]["p"])
    close(one.ci, ref["one_cc"]["ci"])
    two = sp.prtest(d, "b", by="d", correct=True)
    close(two.statistic**2, ref["two_cc"]["statistic"])
    close(two.pvalue, ref["two_cc"]["p"])
    close(two.ci, ref["two_cc"]["ci"])
    summary = sp.prtest(n=ref["n"], proportion=ref["k"] / ref["n"], p=0.4, correct=True)
    close(summary.statistic**2, ref["one_cc"]["statistic"])


def test_bitest_matches_binom_test_and_stata(R, S, d):
    ref = R["bitest"]
    res = sp.bitest(d, "b", p=0.4)
    assert (res.successes, res.n_obs) == (S["bi.k"], S["bi.N"])
    close(res.pvalue, ref["two"]["p"])
    close(res.pvalue_less, ref["less"]["p"])
    close(res.pvalue_greater, ref["greater"]["p"])
    close(res.ci, ref["two"]["ci"])  # Clopper-Pearson
    close(res.pvalue, S["bi.p"])
    close(res.pvalue_less, S["bi.p_l"])
    close(res.pvalue_greater, S["bi.p_u"])
    assert res.k_opposite == S["bi.k_opp"]
    other = sp.bitest(d, "b", p=0.55)
    close(other.pvalue, ref["p30"]["p"])
    close(other.pvalue, S["bi55.p"])
    assert other.k_opposite == S["bi55.k_opp"]
    counts = sp.bitest(n=int(S["bi.N"]), successes=int(S["bi.k"]), p=0.4)
    close(counts.pvalue, S["bi.p"])


# -------------------------------------------------------------- sdtest, ztest
def test_sdtest_matches_var_test_and_stata(R, S, d):
    ref = R["sdtest"]
    two = sp.sdtest(d, "y", by="d")
    close(two.statistic, ref["two"]["statistic"])
    assert (
        tuple(two.df) == tuple(ref["two"]["df"]) == (S["sd.two.df_1"], S["sd.two.df_2"])
    )
    close(two.pvalue, ref["two"]["p"])
    close(two.pvalue_less, ref["less"]["p"])
    close(two.pvalue_greater, ref["greater"]["p"])
    # R's interval is for the ratio of variances, ours for the ratio of sds
    close(np.square(two.ci), ref["two"]["ci"])
    close(two.statistic, S["sd.two.F"])
    close(two.pvalue, S["sd.two.p"])
    close(two.pvalue_less, S["sd.two.p_l"])
    close(two.pvalue_greater, S["sd.two.p_u"])
    one = sp.sdtest(d, "y", sd0=2)
    close(one.statistic, S["sd.one.chi2"])
    assert one.df == S["sd.one.df"]
    close(one.pvalue, S["sd.one.p"])
    close(one.pvalue_less, S["sd.one.p_l"])
    close(one.pvalue_greater, S["sd.one.p_u"])
    close(one.ci, [S["ci.sd.lb"], S["ci.sd.ub"]])


def test_ztest_matches_bsda_and_stata(R, S, d):
    ref = R["ztest"]
    one = sp.ztest(d, "y", mu=1, sd=2)
    close(one.statistic, ref["one"]["statistic"])
    close(one.ci, ref["one"]["ci"])
    close(one.pvalue, ref["one"]["p"])
    close(one.statistic, S["z.one.z"])
    close(one.se, S["z.one.se"])
    close(one.ci, [S["z.one.lb"], S["z.one.ub"]])
    # Stata forms the p-value of 9e-7 by subtraction
    close(one.pvalue, S["z.one.p"], rtol=P_TAIL)
    close(one.pvalue_less, S["z.one.p_l"])
    two = sp.ztest(d, "y", by="d", sd=(2, 3))
    close(two.statistic, ref["two"]["statistic"])
    close(two.ci, ref["two"]["ci"])
    close(two.pvalue, ref["two"]["p"])
    close(two.statistic, S["z.two.z"])
    close(two.se, S["z.two.se_diff"])
    close(two.ci, [S["z.two.lb_diff"], S["z.two.ub_diff"]])
    close(two.pvalue, S["z.two.p"])
    close(two.pvalue_less, S["z.two.p_l"])


# ------------------------------------------------------------------------ ci
def test_ci_matches_r_and_stata(R, S, d):
    ref = R["ci"]
    mean = sp.ci(d, "y").loc["y"]
    close(mean["mean"], S["ci.mean.mean"])
    close(mean["se"], S["ci.mean.se"])
    close(mean["se"], ref["mean_se"])
    close([mean["ci_lower"], mean["ci_upper"]], [S["ci.mean.lb"], S["ci.mean.ub"]])
    close([mean["ci_lower"], mean["ci_upper"]], ref["mean"])
    ninety = sp.ci(d, "y", alpha=0.10).loc["y"]
    close([ninety["ci_lower"], ninety["ci_upper"]], ref["mean90"])
    var = sp.ci(d, "y", stat="variances").loc["y"]
    close([var["ci_lower"], var["ci_upper"]], ref["variance"])
    close([var["ci_lower"], var["ci_upper"]], [S["ci.var.lb"], S["ci.var.ub"]])
    sd = sp.ci(d, "y", stat="sd").loc["y"]
    close([sd["ci_lower"], sd["ci_upper"]], [S["ci.sd.lb"], S["ci.sd.ub"]])
    for method in ("exact", "wald", "wilson", "agresti", "jeffreys"):
        prop = sp.ci(d, "b", stat="proportions", method=method).loc["b"]
        ours = [prop["ci_lower"], prop["ci_upper"]]
        close(ours, ref[method])
        close(ours, [S[f"ci.{method}.lb"], S[f"ci.{method}.ub"]])


# ----------------------------------------------------------------- normality
def test_swilk_matches_shapiro_test_and_stata(R, S, d):
    out = sp.swilk(d, ["y", "x"])
    for name in ("y", "x"):
        # R and Stata agree on W to 1e-15; ours comes from scipy's routine,
        # which carries about ten digits (observed 1e-10). z and the p-value
        # magnify the difference (observed 1.3e-7 and 3e-8).
        close(out.loc[name, "W"], R["swilk"][name]["W"], rtol=1e-9)
        close(out.loc[name, "pvalue"], R["swilk"][name]["p"], rtol=1e-6)
        close(out.loc[name, "W"], S[f"sw.{name}.W"], rtol=1e-9)
        close(out.loc[name, "V"], S[f"sw.{name}.V"], rtol=1e-6)
        close(out.loc[name, "z"], S[f"sw.{name}.z"], rtol=1e-6)
        close(out.loc[name, "pvalue"], S[f"sw.{name}.p"], rtol=1e-6)


def test_sktest_matches_stata_and_moments(R, S, d):
    out = sp.sktest(d, "y").loc["y"]
    for col in ("p_skew", "p_kurt", "chi2", "p_chi2"):
        close(out[col], S[f"sk.{col}"])
    # the two marginal tests are D'Agostino's and Anscombe-Glynn's
    close(out["p_skew"], R["sktest"]["p_skew"])
    close(out["p_kurt"], R["sktest"]["p_kurt"])
    plain = sp.sktest(d, "y", adjust=False).loc["y"]
    close(plain["chi2"], S["sk.noadj.chi2"])
    close(plain["p_chi2"], S["sk.noadj.p_chi2"])
    # without Royston's adjustment the joint statistic is z_s^2 + z_k^2
    close(plain["chi2"], R["sktest"]["z_skew"] ** 2 + R["sktest"]["z_kurt"] ** 2)


def test_jarque_bera_matches_tseries(R, d):
    ref = R["jarque_bera"]
    res = sp.jarque_bera(d, "y")
    close(res.statistic, ref["statistic"])
    close(res.skewness, ref["skewness"])
    close(res.kurtosis, ref["kurtosis"])
    # tseries: 1 - pchisq() of a p-value near 1e-8
    close(res.pvalue, ref["p"], rtol=P_TAIL)
    close(res.pvalue, stats.chi2.sf(ref["statistic"], 2))


# --------------------------------------------------------------- correlation
def test_cor_test_matches_cor_test_pcor_test_and_stata(R, S, d):
    ref = R["cor_test"]
    res = sp.cor_test(d, "y", "x")
    close(res.statistic, ref["plain"]["estimate"])
    close(res.estimates["t"], ref["plain"]["statistic"])
    assert res.df == ref["plain"]["df"]
    close(res.pvalue, ref["plain"]["p"])
    close([res.estimates["ci_lower"], res.estimates["ci_upper"]], ref["plain"]["ci"])
    close(res.statistic, S["cor.rho"])
    close(res.pvalue, S["cor.p"])
    ninety = sp.cor_test(d, "y", "x", alpha=0.10).estimates
    close([ninety["ci_lower"], ninety["ci_upper"]], ref["ci90"])
    part = sp.cor_test(d, "y", "x", covariates=["w", "d"])
    close(part.statistic, ref["partial"]["r"])
    close(part.estimates["t"], ref["partial"]["t"])
    assert part.df == ref["partial"]["df"]
    close(part.pvalue, ref["partial"]["p"])
    close(part.statistic, S["cor.partial"])


# -------------------------------------------------------------- Fisher exact
def test_fisher_test_p_values_match_r_and_stata(R, S, d):
    ref = R["fisher_test"]
    res = sp.fisher_test(d, "d", "b")
    est = res.estimates
    close(res.pvalue, ref["two"]["p"])
    close(est["pvalue_less"], ref["less"]["p"])
    close(est["pvalue_greater"], ref["greater"]["p"])
    close(res.pvalue, S["fi.p"])
    close(est["pvalue_one_sided"], S["fi.p1"])
    for alt in ("less", "greater"):
        one = sp.fisher_test(d, "d", "b", alternative=alt)
        close(one.pvalue, ref[alt]["p"])
    rxc = sp.fisher_test(d.iloc[:60], "r3", "c4")
    close(rxc.pvalue, ref["rxc_p"])
    close(rxc.pvalue, S["fi.rxc.p"])


def test_fisher_test_odds_ratio_solves_the_equations_r_solves_loosely(R, d):
    """``fisher.test`` finds the conditional MLE and the interval ends with
    ``uniroot`` at its default tolerance (about 1.2e-4), so its numbers
    carry four to five digits (observed gaps 2e-6 to 7e-5). Ours are
    compared at that precision, and then held to the defining equations."""
    ref = R["fisher_test"]
    res = sp.fisher_test(d, "d", "b")
    est = res.estimates
    close(est["odds_ratio"], ref["two"]["estimate"], rtol=5e-4)
    close([est["ci_lower"], est["ci_upper"]], ref["two"]["ci"], rtol=5e-4)
    ninety = sp.fisher_test(d, "d", "b", alpha=0.10).estimates
    close([ninety["ci_lower"], ninety["ci_upper"]], ref["ci90"], rtol=5e-4)

    table = res.table.to_numpy()
    x = int(table[0, 0])
    total, row, col = int(table.sum()), int(table[0].sum()), int(table[:, 0].sum())

    def dist(odds):
        return stats.nchypergeom_fisher(total, row, col, odds)

    # conditional MLE: the mean of the noncentral hypergeometric is the cell
    close(dist(est["odds_ratio"]).mean(), x, rtol=1e-9)
    assert abs(dist(ref["two"]["estimate"]).mean() - x) > 1e-7 * x
    # interval ends: each tail has probability alpha / 2
    close(dist(est["ci_lower"]).sf(x - 1), 0.025, rtol=1e-7)
    close(dist(est["ci_upper"]).cdf(x), 0.025, rtol=1e-7)


# ------------------------------------------------------------ Huber location
@pytest.mark.parametrize(
    "key, column, kw",
    [
        ("k15", "y", {}),
        ("k2", "y", dict(k=2)),
        ("k1_y2", "y2", dict(k=1, tol=1e-10)),
    ],
)
def test_huber_location_matches_mass(R, d, key, column, kw):
    res = sp.huber_location(d[column], **kw)
    close(res.mu, R["huber_location"][key]["mu"])
    close(res.s, R["huber_location"][key]["s"])


# ------------------------------------------------------- loneway and moulton
def test_loneway_matches_stata(S, d):
    res = sp.loneway(d, "y", "g")
    est = res.estimates
    close(est["icc"], S["lw.rho"])
    close(est["icc_se"], S["lw.se"])
    close(est["icc_ci"], [S["lw.lb"], S["lw.ub"]])
    close(est["sd_between"], S["lw.sd_b"])
    close(est["sd_within"], S["lw.sd_w"])
    close(est["reliability"], S["lw.rho_t"])
    close(res.statistic, S["lw.F"])
    assert tuple(res.df) == (S["lw.df_m"], S["lw.df_r"])
    assert res.n_obs == S["lw.N"]
    ninety = sp.loneway(d, "y", "g", alpha=0.10).estimates
    close(ninety["icc_ci"], [S["lw90.lb"], S["lw90.ub"]])
    close(sp.loneway(d, "x", "blk").estimates["icc"], S["lwneg.rho"])


def test_moulton_matches_the_factor_built_from_stata_pieces(S, d):
    """Stata side: ``regress`` standard errors, ``loneway`` intraclass
    correlations of the residual and of each regressor partialled out on
    the other, mean and variance (divisor G - 1) of the group sizes."""
    fit = sp.regress("y ~ x + w", data=d)
    res = sp.moulton(fit, data=d, cluster="g", icc="anova")
    info = res.diagnostics["moulton"]
    close(info["rho_e"], S["mo.rho_e"])
    close(info["rho_x"]["x"], S["mo.rho_x"])
    close(info["rho_x"]["w"], S["mo.rho_w"])
    close(info["mean_group_size"], S["mo.mbar"])
    close(info["var_group_size"], S["mo.vng"])
    close(res.params[["x", "w"]], [S["mo.b_x"], S["mo.b_w"]])
    inflate = S["mo.vng"] / S["mo.mbar"] + S["mo.mbar"] - 1
    for name in ("x", "w"):
        factor = 1 + inflate * S["mo.rho_e"] * S[f"mo.rho_{name}"]
        close(info["factor"][name], factor)
        close(res.std_errors[name], S[f"mo.se_{name}"] * np.sqrt(factor))
    # the constant does not vary within groups: rho_x = 1
    close(
        res.std_errors["Intercept"],
        S["mo.se_cons"] * np.sqrt(1 + inflate * S["mo.rho_e"]),
    )


# ------------------------------------------------------ difference in means
@pytest.mark.parametrize(
    "key, kw",
    [
        ("simple", dict(treat="d")),
        ("blocked", dict(treat="db", blocks="blk")),
        ("clustered", dict(treat="dc", cluster="g")),
        ("simple90", dict(treat="d", alpha=0.10)),
    ],
)
def test_difference_in_means_matches_estimatr(R, d, key, kw):
    ref = R["difference_in_means"][key]
    res = sp.difference_in_means(d, "y", **kw)
    close(res.estimate, ref["estimate"])
    close(res.se, ref["se"])
    close(res.model_info["df"], ref["df"])
    close(res.ci, ref["ci"])
    close(res.pvalue, ref["p"])


# -------------------------------------------------------- Ibragimov-Mueller
def test_ibragimov_mueller_matches_clustersees(R, d):
    ref = R["ibragimov_mueller"]
    assert ref["q"] == 12
    for i, term in enumerate(ref["terms"]):
        coef = "Intercept" if term == "(Intercept)" else term
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sp.ibragimov_mueller(d, "y ~ x + w + d", cluster="g", coef=coef)
            ninety = sp.ibragimov_mueller(
                d, "y ~ x + w + d", cluster="g", coef=coef, alpha=0.10
            )
        close(res.estimate, ref["estimate"][i])
        # clusterSEs returns the variance of the q group estimates
        close(res.se, np.sqrt(ref["var_of_estimates"][i] / ref["q"]))
        close(res.pvalue, ref["p"][i])
        close(res.ci, [ref["ci_lower"][i], ref["ci_upper"][i]])
        close(ninety.ci, [ref["ci90_lower"][i], ref["ci90_upper"][i]])
        assert res.df == ref["q"] - 1


# ----------------------------------------------------------------- bootstrap
def _correlation(frame: pd.DataFrame) -> float:
    return float(np.corrcoef(frame["y"], frame["x"])[0, 1])


def test_bootstrap_on_the_resamples_boot_drew(R, d):
    """``sp.bootstrap(indices=)`` replays the 999 resamples ``boot::boot``
    drew (``boot.array(indices = TRUE) - 1``). Replicates, standard error
    and bias are then the same numbers; the intervals differ from
    ``boot.ci`` only by documented conventions, each pinned below."""
    ref = R["bootstrap"]
    sub = d.iloc[: ref["n"]]
    idx = np.asarray(ref["indices"])
    assert idx.shape == (999, ref["n"])
    res = sp.bootstrap(sub, _correlation, indices=idx)
    close(res.estimate, ref["t0"])
    close(res.boot_distribution, ref["replicates"])
    close(res.se, ref["se"])
    # bias is a difference of two close numbers (8.7e-4): ten digits
    close(res.bias, ref["bias"], rtol=1e-9)
    # percentile: numpy's default quantile is R's type 7 ...
    close([res.ci_lower, res.ci_upper], ref["type7"])
    # ... while boot.ci takes the order statistics (R + 1) alpha = 25 and 975
    order = np.sort(res.boot_distribution)
    close([order[24], order[974]], ref["percent"])

    normal = sp.bootstrap(sub, _correlation, indices=idx, ci_method="normal")
    # boot.ci's normal interval is centred at the bias-corrected estimate
    close(
        [normal.ci_lower - ref["bias"], normal.ci_upper - ref["bias"]],
        ref["normal"],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bca = sp.bootstrap(sub, _correlation, indices=idx, ci_method="bca")
    # BCa: same bias correction z0, and a jackknife acceleration that differs
    # by where the leave-one-out values are centred -- at the full-sample
    # statistic in boot (empinf(type = "jack")), at their mean here (Efron
    # and Tibshirani's formula). boot.ci prints the adjusted ranks on the
    # (R + 1) scale to two decimals: its centring reproduces them, ours
    # reproduces our interval.
    jack = np.array([_correlation(sub.drop(sub.index[i])) for i in range(len(sub))])
    z0 = stats.norm.ppf(np.mean(res.boot_distribution < res.estimate))
    z = stats.norm.ppf([0.025, 0.975])

    def adjusted_levels(dev):
        acc = np.sum(dev**3) / (6 * np.sum(dev**2) ** 1.5)
        return stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))

    np.testing.assert_allclose(
        1000 * adjusted_levels(res.estimate - jack), ref["bca_ranks"], atol=0.005
    )
    close(
        [bca.ci_lower, bca.ci_upper],
        np.percentile(res.boot_distribution, 100 * adjusted_levels(jack.mean() - jack)),
        rtol=1e-9,
    )
    # ... and boot.ci's ends sit between the order statistics next to them
    # (it interpolates on the normal-quantile scale, numpy linearly).
    for end, rank in zip(ref["bca"], ref["bca_ranks"]):
        lo, hi = order[int(np.floor(rank)) - 1], order[int(np.ceil(rank)) - 1]
        assert lo <= end <= hi


# -------------------------------------------- prediction-powered inference
def test_ppi_mean_matches_ipd_under_its_variance_divisor(R, ppi):
    ref = R["ppi"]
    lab, unl = ppi
    args = dict(y=lab["y"], yhat=lab["f"], yhat_unlabeled=unl["f"], tune=False)
    plug = sp.ppi_mean(**args, ddof=0)
    close(plug.estimate, ref["mean_est"])
    close(plug.ci, ref["mean_ci"])
    close(sp.ppi_mean(**args, ddof=0, alpha=0.10).ci, ref["mean_ci90"])
    # the default divides by n - 1: each variance is larger by n / (n - 1)
    default = sp.ppi_mean(**args)
    n, big = ref["n"], ref["N"]
    rect = lab["y"].to_numpy() - lab["f"].to_numpy()
    var = np.var(rect, ddof=1) / n + np.var(unl["f"].to_numpy(), ddof=1) / big
    close(default.se, np.sqrt(var))
    assert default.estimate == plug.estimate
    assert plug.se < default.se < plug.se * np.sqrt(n / (n - 1))


def test_ppi_mean_tuned_matches_ipd_with_the_pooled_variance(R, ppi):
    """PPI++ weight: covariance of y and f over the variance of f, times
    N / (n + N). ipd takes the variance of f from the pooled labelled and
    unlabelled rows, which is ``tune_variance="pooled"``; the default takes it
    from the labelled rows (the rows the covariance comes from). Both are
    consistent; the estimates differ in finite samples."""
    ref = R["ppi"]
    lab, unl = ppi
    y, f, fu = (v.to_numpy() for v in (lab["y"], lab["f"], unl["f"]))
    n, big = len(y), len(fu)
    shrink = 1.0 / (1.0 + n / big)
    cov0 = np.mean((y - y.mean()) * (f - f.mean()))
    lam_ipd = cov0 / np.var(np.concatenate([f, fu]), ddof=1) * shrink
    close(lam_ipd * fu.mean() + np.mean(y - lam_ipd * f), ref["mean_pp_est"])
    pooled = sp.ppi_mean(y=y, yhat=f, yhat_unlabeled=fu, tune_variance="pooled")
    close(pooled.model_info["lambda"], lam_ipd)
    close(pooled.estimate, ref["mean_pp_est"])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="tune_variance"):
        sp.ppi_mean(y=y, yhat=f, yhat_unlabeled=fu, tune_variance="all")
    res = sp.ppi_mean(y=y, yhat=f, yhat_unlabeled=fu)
    lam = np.cov(y, f, ddof=1)[0, 1] / np.var(f, ddof=1) * shrink
    close(res.model_info["lambda"], lam)
    close(res.estimate, lam * fu.mean() + np.mean(y - lam * f))


def test_ppi_ols_matches_ipd_under_its_variance_divisor(R, ppi):
    ref = R["ppi"]
    lab, unl = ppi
    args = dict(
        X=lab[["x1", "x2"]],
        y=lab["y"],
        yhat=lab["f"],
        X_unlabeled=unl[["x1", "x2"]],
        yhat_unlabeled=unl["f"],
        tune=False,
    )
    plug = sp.ppi_ols(**args, ddof=0)
    assert list(plug.detail["term"]) == ["const", "x1", "x2"]
    close(plug.detail["estimate"], ref["ols_est"])
    close(plug.detail["se"], ref["ols_se"])  # HC0 sandwich in each sample
    default = sp.ppi_ols(**args)
    close(default.detail["estimate"], ref["ols_est"])
    n, big = ref["n"], ref["N"]
    ratio = default.detail["se"].to_numpy() / plug.detail["se"].to_numpy()
    assert np.all(ratio > np.sqrt(big / (big - 1)))
    assert np.all(ratio < np.sqrt(n / (n - 1)))


def test_ppi_rejects_other_divisors(ppi):
    lab, unl = ppi
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.ppi_mean(y=lab["y"], yhat=lab["f"], yhat_unlabeled=unl["f"], ddof=2)


# ------------------------------------------------ transported effect (PATE)
def test_pate_ipw_matches_generalize(R, d):
    """``generalize(method = "weighting")`` (Ackerman et al., 0.1.3): a logit
    of trial membership on the covariates over the stacked samples, odds
    weights ``(1 - p) / p`` on the trial rows, weighted difference in means.

    The estimate agrees to 6e-13; both sides solve the logit to convergence.
    The standard errors are different estimators (a bootstrap here, the
    weighted-regression sandwich there), so that line is a screen, not a
    parity claim: 400 replications put the bootstrap's own Monte Carlo
    error near 3.5%, and the two agree within 15% (observed under 2%)."""
    ref = R["pate"]
    target = pd.read_csv(
        FIX / "inference_dec20_target.csv", float_precision="round_trip"
    )
    assert (len(d), len(target)) == (ref["n_trial"], ref["n_pop"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.pate(
            d, target, y="y", treatment="d", covariates=["x", "w"],
            method="ipw", n_boot=400, seed=20261220,
        )  # fmt: skip
    close(res.estimate, ref["tate"], rtol=1e-9)
    assert res.model_info["n_participation_clipped"] == 0
    assert abs(res.se / ref["tate_se"] - 1) < 0.15
    # the unweighted contrast is the sample effect the reweighting moves
    close(sp.difference_in_means(d, "y", "d").estimate, ref["sate"])


# ---------------------------------------------------------------- front door
def test_front_door_point_estimates_are_the_plug_in_formulas(R, d):
    """No R or Stata command estimates the front door. The fixture holds
    the textbook expressions evaluated in base R on the same bytes: Pearl's
    sum over the mediator with cell means (``by_arm``), and the product of
    two ``lm`` coefficients (``additive``; continuous treatment)."""
    ref = R["front_door"]
    kw = dict(n_boot=20, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_arm = sp.front_door(d, y="y", treat="d", mediator="b", **kw)
        additive = sp.front_door(
            d, y="y", treat="d", mediator="b", outcome_model="additive", **kw
        )
        slope = sp.front_door(d, y="y", treat="x", mediator="w", **kw)
    # the first two effects are near 4e-4, a difference of numbers near 1
    close(by_arm.estimate, ref["by_arm"], rtol=1e-9)
    close(additive.estimate, ref["additive"], rtol=1e-9)
    close(slope.estimate, ref["continuous"])
