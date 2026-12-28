"""What the level does where the limits are not ``centre + q se``.

``tests/test_level_contract.py`` recognises limits built from a quantile and a
standard error. The functions here report something else: the end of a set of
null values a test does not reject, a posterior or bootstrap quantile, a
critical value, the power of a test, or only a decision. Each has a definition
that ties it to the level, and that definition is checked at 90%, 95% and 99%.
"""

from __future__ import annotations

import contextlib
import functools
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats
from sklearn.dummy import DummyClassifier

import statspai as sp
from tests._level_scan import ALPHAS, arguments_of, fit_at
from tests._units_scan import examples

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "reference_parity" / "_fixtures"
at_every_level = pytest.mark.parametrize("alpha", ALPHAS)


@functools.lru_cache(maxsize=None)
def _arguments(name):
    return arguments_of(name, examples().get(name, "pass"))


def fit(name, alpha, **changes):
    """The result of the example on the card of ``name`` at this level."""
    return fit_at(name, {**_arguments(name), **changes}, alpha)


# ---------------------------------------------------------------- a decision
def _shown(result):
    """Everything a result says, without the digits of the level itself."""
    parts = [repr(result), str(getattr(result, "attrs", ""))]
    for attribute, value in (
        sorted(vars(result).items()) if hasattr(result, "__dict__") else ()
    ):
        if attribute != "alpha" and "provenance" not in attribute:
            parts.append(f"{attribute}={value!r}")
    with contextlib.suppress(Exception):
        parts.append(str(result.summary()))
    if isinstance(result, pd.DataFrame):
        parts.append(result.to_string())
    parts = [re.sub(r" at 0x[0-9A-Fa-f]+", "", part) for part in parts]
    return re.sub(r"\d[\d.e+-]*", "#", " ".join(parts))


#: name -> how to read the p-value the decision rests on
DECISIONS = {
    "anm": lambda r: r.pvalue_forward,
    "c_statistic": lambda r: r["pvalue"],
    "chow_test": lambda r: r["pvalue"],
    "clark_west": lambda r: r["pvalue"],
    "cumby_huizinga": lambda r: r["pvalue"],
    "dm_test": lambda r: r["pvalue"],
    "dwtest": lambda r: r["pvalue"],
    "gqtest": lambda r: r["pvalue"],
    "gw_test": lambda r: r["pvalue"],
    "hausman_test": lambda r: r["pvalue"],
    "hegy_test": lambda r: r.table["pvalue"].iloc[1],
    "iv_redundancy": lambda r: r["pvalue"],
    "llm_dag_validate": lambda r: r.edge_evidence["ci_pvalue"].iloc[2],
    "pagan_hall": lambda r: r["pvalue"],
    "pretrends_test": lambda r: r["pvalue"],
    "rd_external_validity": lambda r: r["ci_test"]["treated_side"]["p_value"],
    "rdbalance": lambda r: r["pvalue"].iloc[0],
    "resit": lambda r: r.tests["pvalue"].iloc[1],
    "schmidt_phillips_test": lambda r: r.pvalue,
    "scm_order": lambda r: r.tests["pvalue"].iloc[0],
    "xtoverid": lambda r: r["pvalue"],
    "xtserial": lambda r: r["pvalue"],
}


@pytest.mark.parametrize("name", sorted(DECISIONS))
def test_the_decision_changes_at_the_p_value(name):
    p = float(DECISIONS[name](fit(name, 0.05)))
    assert 0 < p < 1
    below, above = (_shown(fit(name, p * (1 + e))) for e in (-1e-6, 1e-6))
    assert below != above
    # and nowhere else near it
    assert below == _shown(fit(name, p * (1 - 2e-6)))
    assert above == _shown(fit(name, p * (1 + 2e-6)))


# ------------------------------------------------------- the end of a test's set
@at_every_level
@pytest.mark.parametrize(
    "name",
    ["coherent_signed_rank", "crosscut_test", "noether_test", "rosenbaum_stratified"],
)
def test_the_p_value_at_the_critical_gamma_is_alpha(name, alpha):
    gamma = fit(name, alpha).gamma_critical
    assert fit(name, alpha, gamma=gamma).pvalue == pytest.approx(alpha, rel=1e-6)


@at_every_level
def test_mhbounds_reports_the_first_gamma_of_the_grid_not_rejected(alpha):
    out = fit("mhbounds", alpha)
    worst = out.detail[["p_mh_plus", "p_mh_minus"]].max(axis=1)
    kept = out.detail["Gamma"][worst > alpha]
    assert out.gamma_critical == kept.iloc[0]


@at_every_level
def test_the_p_value_at_the_limits_of_msprt_is_alpha(alpha):
    for limit in fit("msprt", alpha).ci:
        path = fit("msprt", alpha, theta0=limit).path
        assert path["p_value"].iloc[-1] == pytest.approx(alpha, rel=1e-6)


@at_every_level
def test_the_anderson_rubin_p_value_at_the_limits_is_alpha(alpha):
    for limit in fit("anderson_rubin_test", alpha)["ar_ci"]:
        again = fit("anderson_rubin_test", alpha, h0=limit)
        assert again["ar_pvalue"] == pytest.approx(alpha, rel=1e-6)
    for limit in fit("iv_diag", alpha).ar_ci:
        again = fit("iv_diag", alpha, h0=limit)
        assert again.ar_pvalue == pytest.approx(alpha, rel=1e-6)


def test_the_tf_interval_exists_at_the_tabulated_levels_only():
    """Through 1.66.0 any other level gave a critical value of ``inf`` and the
    whole line as the interval, as if the first stage had no strength."""
    at95 = fit("iv_diag", 0.05)
    assert at95.effective_F > 106.09 and at95.tF_critical_value == 1.96
    half = 1.96 * at95.se_2sls
    want = at95.beta_2sls - half, at95.beta_2sls + half
    assert at95.tF_adjusted_ci == pytest.approx(want, rel=1e-12)
    at90 = fit("iv_diag", 0.10)
    assert np.isnan([at90.tF_critical_value, *at90.tF_adjusted_ci]).all()
    assert "tabulated for 95% and 99% intervals only" in at90.summary()
    # Lee et al. (2022), Table 3b: 2.726 from F = 252.342 on, never 2.576
    at99 = fit("iv_diag", 0.01)
    assert at99.tF_critical_value == sp.tF_critical_value(at99.effective_F, 0.01)
    assert at99.tF_critical_value >= 2.726
    for f in (sp.tF_critical_value, sp.tF_adjustment):
        with pytest.raises(sp.exceptions.MethodIncompatibility) as caught:
            f(100.0, alpha=0.10)
        assert "Anderson-Rubin" in caught.value.recovery_hint


@at_every_level
def test_threshold_set_is_the_likelihood_ratio_set(alpha):
    info = fit("threshold", alpha).model_info
    # Hansen (2000): P(LR <= c) = (1 - exp(-c / 2)) ** 2
    assert (1 - np.exp(-info["lr_critical"] / 2)) ** 2 == pytest.approx(1 - alpha)
    grid = info["criterion"]
    kept = grid["threshold"][grid["lr"] <= info["lr_critical"]]
    assert info["threshold_ci"] == (kept.min(), kept.max())


@at_every_level
def test_boxcox_ar_set_is_the_profile_likelihood_set(alpha):
    out = fit("boxcox_ar", alpha)
    profile = pd.Series(out.loglik)
    kept = profile[profile >= profile.max() - stats.chi2.ppf(1 - alpha, 1) / 2]
    assert tuple(out.ci) == (kept.index.min(), kept.index.max())


@at_every_level
def test_snaft_set_is_where_the_score_test_does_not_reject(alpha):
    out = fit("snaft", alpha)
    cells = out.profile[out.profile["objective"] <= stats.chi2.ppf(1 - alpha, 1)]
    assert out.ci == (cells["lower"].min(), cells["upper"].max())


@at_every_level
def test_rotemberg_limits_are_the_ends_of_the_accepted_grid(alpha):
    """The Anderson-Rubin t of each industry's own instrument, on the grid of
    0.1; the end of the grid itself is not a limit (``ci_bounded``)."""
    args = _arguments("rotemberg_summary")
    data = args["data"]
    table = fit("rotemberg_summary", alpha)["panel_d"]

    def p(industry, beta):
        frame = pd.DataFrame({"v": data["y"] - beta * data["x"], "z": data[industry]})
        return sp.regress("v ~ z", frame, vce="hc1").pvalues["z"]

    assert table["ci_bounded"].any()
    for industry, row in table[table["ci_bounded"]].iterrows():
        assert (
            p(industry, row["ci_lower"]) > alpha >= p(industry, row["ci_lower"] - 0.1)
        )
        assert (
            p(industry, row["ci_upper"]) > alpha >= p(industry, row["ci_upper"] + 0.1)
        )


# ---------------------------------------------- resampled null distributions
@at_every_level
def test_wild_cluster_inversion_ends_at_a_jump_of_the_p_value(alpha):
    args = dict(_arguments("wild_cluster_ci_inv"), n_boot=199)
    out = fit_at("wild_cluster_ci_inv", args, alpha)
    (lower, upper), grid = out["ci"], out["h0_grid"]
    same = {
        k: args[k] for k in ("data", "y", "x", "cluster", "test_var", "n_boot", "seed")
    }

    def p(h0):
        return sp.wild_cluster_bootstrap(**same, h0=h0, weight_type="webb")["p_boot"]

    step = 1e-7
    assert p(lower + step) >= alpha > p(lower - step) or lower == grid[0]
    assert p(upper - step) >= alpha > p(upper + step) or upper == grid[-1]


@at_every_level
def test_wild_bootstrap_t_limits(alpha):
    """``beta`` minus the ``1 - alpha / 2`` and the ``alpha / 2`` quantile of
    ``t*`` times the standard error. Ten clusters have 1,024 sign vectors and
    all are used, so two functions give the same interval."""
    data = pd.read_csv(FX / "opt27_level.csv").dropna().reset_index(drop=True)
    data["cl"] = ((data["g"] - 1) // 7) % 10
    how = dict(n_boot=9999, weight_type="rademacher", alpha=alpha)
    fitted = sp.regress("y ~ d + x1", data)
    out = sp.wild_cluster_boot(fitted, data, "cl", variable="d", **how)
    assert out["n_boot"] == 1024
    q = np.quantile(out["t_distribution"], [1 - alpha / 2, alpha / 2])
    want = out["beta_hat"] - q * out["se_cluster"]
    np.testing.assert_allclose(out["ci_boot"], want, rtol=1e-10)
    same = sp.wild_cluster_bootstrap(data, "y", ["d", "x1"], "cl", test_var="d", **how)
    np.testing.assert_allclose(same["ci_boot"], want, rtol=1e-9)


# ------------------------------------------------- posterior and draw quantiles
@pytest.mark.parametrize("alpha", [0.10, 0.01])
def test_scpi_alpha_sets_both_parts(alpha):
    """``u_alpha`` and ``e_alpha`` themselves are compared with R ``scpi`` at
    0.1 and 0.2 on R's draws (``test_scpi_cleanroom_parity.py``)."""
    args = {**_arguments("scpi"), "seed": 1}
    args.pop("alpha", None)
    one = sp.scpi(**args, alpha=alpha)
    two = sp.scpi(**args, u_alpha=alpha, e_alpha=alpha)
    limits = ["pi_lower", "pi_upper", "joint_lower", "joint_upper"]
    np.testing.assert_array_equal(one.detail[limits], two.detail[limits])
    assert one.ci == two.ci and one.alpha == pytest.approx(2 * alpha)
    with pytest.raises(sp.exceptions.MethodIncompatibility) as caught:
        one.tidy(conf_level=0.5)
    assert "u_alpha= and e_alpha=" in caught.value.recovery_hint


@at_every_level
def test_bf_ttest_limits_are_posterior_quantiles(alpha):
    out = fit("bf_ttest", alpha)
    t, df, n = out.statistic["t"], out.statistic["df"], out.n_obs

    def density(delta):
        cauchy = stats.cauchy.pdf(delta, scale=np.sqrt(0.5))
        return stats.nct.pdf(t, df, delta * np.sqrt(n)) * cauchy

    def mass(a, b):
        return integrate.quad(density, a, b, epsabs=0, epsrel=1e-10, limit=200)[0]

    whole = mass(-6, 0) + mass(0, 4)
    lower, upper = out.effect[["lower", "upper"]].iloc[0]
    assert mass(-6, lower) / whole == pytest.approx(alpha / 2, rel=1e-7)
    assert (mass(upper, 0) + mass(0, 4)) / whole == pytest.approx(alpha / 2, rel=1e-7)


@at_every_level
def test_bf_correlation_limits_are_posterior_quantiles(alpha):
    out = fit("bf_correlation", alpha)
    r, n = out.statistic["r"], out.n_obs

    def density(rho):  # Jeffreys' reduced likelihood, uniform prior
        x = (r * rho + 1) / 2
        power = (1 - rho**2) ** ((n - 1) / 2) * (1 - rho * r) ** (1.5 - n)
        return power * special.hyp2f1(0.5, 0.5, n - 0.5, x)

    def mass(a, b):
        return integrate.quad(density, a, b, epsabs=0, epsrel=1e-10, limit=200)[0]

    whole = mass(-1, 1)
    lower, upper = out.effect[["lower", "upper"]].iloc[0]
    assert mass(-1, lower) / whole == pytest.approx(alpha / 2, rel=1e-7)
    assert mass(upper, 1) / whole == pytest.approx(alpha / 2, rel=1e-7)


@at_every_level
def test_importance_sampling_limits_are_weighted_quantiles(alpha):
    out = fit("importance_sampling", alpha)
    for name, row in out.table.iterrows():
        x = out.draws[name].to_numpy()
        for limit, share in ((row["lower"], alpha / 2), (row["upper"], 1 - alpha / 2)):
            below, upto = out.weights[x < limit].sum(), out.weights[x <= limit].sum()
            assert below - out.max_weight <= share <= upto + out.max_weight


@at_every_level
def test_smc_filter_limits_are_weighted_quantiles(alpha):
    out = fit("smc_filter", alpha)
    x, last = out.particles[:, 0], out.filtered.iloc[-1]
    weights = out.weights / out.weights.sum()
    for limit, share in ((last["lower"], alpha / 2), (last["upper"], 1 - alpha / 2)):
        assert weights[x <= limit].sum() == pytest.approx(share, abs=2 * weights.max())


@at_every_level
def test_bayes_quadrature_limits_of_a_normal_posterior(alpha):
    out = sp.bayes_quadrature(
        lambda p: -0.5 * ((p[0] - 2.0) / 0.3) ** 2, [1.0], level=1 - alpha
    )
    z = stats.norm.ppf(1 - alpha / 2)
    got = out.table[["lower", "upper"]].iloc[0].astype(float)
    np.testing.assert_allclose(got, [2 - 0.3 * z, 2 + 0.3 * z], rtol=1e-4)


@at_every_level
def test_particle_filter_limits_of_a_normal_posterior(alpha):
    # one estimate 0.4 (0.5) under a N(0, 1) prior: N(0.32, 0.2)
    out = sp.particle_filter(
        [0.4], [0.5], n_particles=200_000, random_state=1, alpha=alpha
    )
    z = stats.norm.ppf(1 - alpha / 2)
    want = [0.32 - z * np.sqrt(0.2), 0.32 + z * np.sqrt(0.2)]
    # Monte Carlo error of a 0.5% quantile from 200,000 draws is about 0.01 sd
    np.testing.assert_allclose(out.posterior_ci[0], want, atol=0.04 * np.sqrt(0.2))


@at_every_level
def test_bayes_changepoint_limits_without_a_change(alpha):
    """No change: the posterior of a Poisson rate under its gamma prior."""
    args = _arguments("bayes_changepoint")
    out = fit("bayes_changepoint", alpha, n_changes=0)
    shape, rate = args["prior"][0] + args["data"].events.sum(), args["prior"][1] + 60
    want = stats.gamma.ppf([alpha / 2, 1 - alpha / 2], shape, scale=1 / rate)
    np.testing.assert_allclose(out.table[["lower", "upper"]].iloc[0], want, rtol=1e-7)


@at_every_level
def test_krippendorff_limits_are_order_statistics(alpha):
    out = fit("krippendorff_alpha", alpha)
    draws = np.sort(out.boot_dist)
    assert set(out.ci) <= set(draws)
    below, above = (draws < out.ci[0]).mean(), (draws > out.ci[1]).mean()
    assert max(below, above) <= alpha / 2 + 1 / len(draws)


@at_every_level
def test_dea_boot_limits_are_quantiles_of_the_replicates(alpha):
    out = fit("dea_boot", alpha)
    table = out.table
    positions = dict(prob=[1 - alpha / 2, alpha / 2], alphap=3 / 8, betap=3 / 8)
    # on the scale of the distances, the inverses of the scores
    q = np.asarray(stats.mstats.mquantiles(1 / out.replicates, axis=0, **positions))
    want = np.sort(1 / (2 / table["efficiency"].to_numpy() - q), axis=0)
    np.testing.assert_allclose(table[["ci_lower", "ci_upper"]].T, want, rtol=1e-10)


# ------------------------------------------------------------- critical values
@at_every_level
def test_critical_values_leave_alpha_in_the_tails(alpha):
    out = fit("arima_outliers", alpha)  # Bonferroni over time points and types
    tail = 2 * stats.norm.sf(out.critical) * out.n_tests
    assert tail == pytest.approx(alpha, rel=1e-9)
    assert (out.outliers["statistic"].abs() > out.critical).all()

    out = fit("cumulative_periodogram_test", alpha)
    ordinates = len(out.table)  # with frequency zero, as sp and Stata's wntestb count
    assert special.kolmogorov(out.band * np.sqrt(ordinates)) == pytest.approx(alpha)

    out = fit("rescaled_range_test", alpha)
    low, high = out.critical_values

    def cdf(v):  # Kuiper's: the range of the Brownian bridge
        k = np.arange(1, 200)[:, None]
        return float(1 + 2 * ((1 - 4 * k**2 * v**2) * np.exp(-2 * k**2 * v**2)).sum())

    assert (cdf(low), cdf(high)) == pytest.approx((alpha / 2, 1 - alpha / 2), rel=1e-7)


@at_every_level
def test_periodogram_limits_are_chi_squared(alpha):
    out = fit("periodogram", alpha)
    total = out.df * out.table["spectrum"]
    np.testing.assert_allclose(
        stats.chi2.sf(total / out.table["lower"], out.df), alpha / 2, rtol=1e-8
    )
    np.testing.assert_allclose(
        stats.chi2.cdf(total / out.table["upper"], out.df), alpha / 2, rtol=1e-8
    )


@at_every_level
def test_rd_optimized_half_length_is_a_folded_normal_quantile(alpha):
    out = fit("rd_optimized", alpha)
    info = out.model_info
    half = (out.ci[1] - out.ci[0]) / 2
    miss = stats.norm.sf((half - info["max_bias"]) / out.se)
    miss += stats.norm.cdf((-half - info["max_bias"]) / out.se)
    assert miss == pytest.approx(alpha, rel=1e-6)


@at_every_level
def test_fuzzy_bias_aware_limits_reject_the_reduced_form(alpha):
    """At a limit ``t`` zero is an end of the interval for ``y - t d``."""
    args = dict(_arguments("rd_bias_aware_fuzzy"), h=0.5)
    out = fit_at("rd_bias_aware_fuzzy", args, alpha)
    data = args["data"]
    for t in out.ci:
        moved = data.assign(w=data["y"] - t * data["d"])
        bound = args["M_y"] + abs(t) * args["M_d"]
        sharp = sp.rd_honest(moved, "w", "x", M=bound, h=0.5, alpha=alpha)
        assert min(np.abs(sharp.ci)) < 1e-5 * sharp.se


# ---------------------------------------------------------- power, simulations
@at_every_level
def test_power_did_has_one_noncentrality(alpha):
    def ncp(a):
        z = stats.norm.ppf(1 - a / 2)
        power = fit("power_did", a).power
        from scipy.optimize import brentq

        return brentq(
            lambda m: stats.norm.sf(z - m) + stats.norm.cdf(-z - m) - power, 0, 20
        )

    assert ncp(alpha) == pytest.approx(ncp(0.05), rel=1e-9)


@at_every_level
def test_weighted_rank_power_is_one_normal_deviate(alpha):
    out = fit("weighted_rank_power", alpha)
    probit = [
        stats.norm.ppf(fit("weighted_rank_power", a).power["power"].iloc[0])
        for a in (*ALPHAS, alpha)
    ]
    z = stats.norm.isf(np.array([*ALPHAS, alpha]))
    slopes = np.diff(probit[:3]) / np.diff(z[:3])
    assert slopes[0] == pytest.approx(slopes[1], rel=1e-7) and slopes[0] < 0
    assert out.alpha == alpha


@at_every_level
def test_pretrends_power_uses_the_normal_quantile(alpha):
    # 2e-6: SciPy before 1.16 integrates with draws that cannot be seeded, and two
    # calls on the same inputs differ by about 3e-7
    z = stats.norm.ppf(1 - alpha / 2)
    by_level = fit("pretrends_power", alpha)
    by_threshold = fit("pretrends_power", 0.05, threshold=z)
    assert by_level["threshold_tstat"] == pytest.approx(z, rel=1e-12)
    assert by_level["power"] == pytest.approx(by_threshold["power"], rel=2e-6)
    slopes = [
        fit("pretrends_slope_for_power", alpha)["slope"],
        fit("pretrends_slope_for_power", 0.05, threshold=z)["slope"],
    ]
    assert slopes[0] == pytest.approx(slopes[1], rel=2e-6)


@at_every_level
def test_simulated_rejection_rates_count_p_values(alpha):
    out = fit("diagnose_design", alpha)
    share = out.simulations.groupby("design", sort=False)["pvalue"].agg(
        lambda p: (p <= alpha).mean()
    )
    table = out.table.set_index("design")["power"]
    np.testing.assert_array_equal(table[share.index], share)
    sim = fit("balance_vs_randomization", alpha).sim
    count = (sim[["age", "female"]] < alpha).sum(axis=1)
    np.testing.assert_array_equal(sim["n_below_alpha"], count)


@at_every_level
def test_smoothest_path_touches_the_wald_region(alpha):
    out = fit("xtevent_smpath", alpha)
    crit = stats.chi2.ppf(1 - alpha, out.attrs["df"])
    assert out.attrs["critical"] == pytest.approx(crit, rel=1e-12)
    assert out.attrs["wald"] <= crit * (1 + 1e-6)


# ----------------------------------------- choices and flags made at the level
def _white_noise(seed=0, n=300, k=2):
    draws = np.random.default_rng(seed).normal(size=(n, k))
    return pd.DataFrame(draws, columns=list("abcd")[:k])


@at_every_level
def test_order_selection_reads_its_own_p_values(alpha):
    noise = _white_noise(3)
    ar = noise + 0.1 * noise.shift(1).fillna(0)

    out = sp.eccm(ar, max_ar=2, max_ma=2, alpha=alpha)
    kept = [
        (p + q, p, q)
        for p, row in out.pvalues.iterrows()
        for q, value in row.items()
        if value > alpha
    ]
    assert out.order == min(kept)[1:]

    table = sp.varsoc(ar, maxlag=4, alpha=alpha)
    rejected = [lag for lag in range(1, 5) if table.loc[lag, "p"] < alpha]
    assert table.attrs["selected"]["LR"] == max(rejected, default=0)


def test_the_p_value_decides_hausman():
    rng = np.random.default_rng(0)
    z, u, e = rng.normal(size=(3, 400))
    d = pd.DataFrame({"z": z, "x": z + 0.15 * u + e, "y": u})
    fits = sp.ivreg("y ~ (x ~ z)", d), sp.regress("y ~ x", d)
    p = sp.hausman(*fits)["pvalue"]
    assert 0.001 < p < 0.5
    for alpha, word in (
        (p * (1 - 1e-9), "Cannot reject H0"),
        (p * (1 + 1e-9), " Reject H0"),
    ):
        assert sp.hausman(*fits, alpha=alpha)["interpretation"].count(word) == 1


@pytest.mark.parametrize("trend", ["n", "c"])
@at_every_level
def test_phillips_ouliaris_compares_with_the_tabulated_value(alpha, trend):
    noise = _white_noise(1).cumsum()
    noise["b"] += 0.9 * noise["a"]
    for test, side in (("Pu", 1), ("Zt", -1)):
        out = sp.phillips_ouliaris(noise, trend=trend, test=test, alpha=alpha)
        if out.critical_values is not None:
            rejected = side * out.statistic > side * out.critical_values[alpha]
            assert out.cointegrated == rejected


@at_every_level
def test_kronecker_index_is_the_first_order_not_rejected(alpha):
    data = _arguments("kronecker_index")["data"]
    out = sp.kronecker_index(data, alpha=alpha)
    for variable, tests in out.tests.groupby("variable"):
        *rejected, last = tests["pvalue"]
        assert last > alpha and all(p <= alpha for p in rejected)
        assert out.index[out.variables.index(variable)] == tests["h"].iloc[-1]


@at_every_level
def test_mr_radial_flags_outliers_at_the_corrected_level(alpha):
    rng = np.random.default_rng(2)
    bx, se = rng.uniform(0.1, 0.4, 25), np.full(25, 0.02)
    by = 0.3 * bx + rng.normal(0, 0.035, 25)
    for bonferroni in (True, False):
        out = sp.mr_radial(bx, by, se, alpha=alpha, bonferroni=bonferroni)
        p = stats.chi2.sf(out.table["q_contribution"], 1)
        flagged = np.flatnonzero(p < (alpha / 25 if bonferroni else alpha))
        assert flagged.size and list(out.outliers) == list(flagged)


def test_pretrends_equivalence_verdict_changes_at_the_p_value():
    p = fit("pretrends_equivalence", 0.05).f_pvalue
    below, above = (
        fit("pretrends_equivalence", p * (1 + e)).verdict() for e in (-1e-6, 1e-6)
    )
    assert below.startswith("no pre-trend") and not above.startswith("no pre-trend")


def test_functional_form_test_rejects_from_its_p_value_on():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"id": np.repeat(np.arange(60), 2), "t": np.tile([1, 2], 60)})
    d["first"] = np.where(d["id"] < 30, 2, 0)
    d["y"] = rng.normal(size=120) + 2.5 * (d["first"] > 0) + 0.3 * (d["t"] == 2)

    def run(alpha):
        return sp.functional_form_test(
            d, y="y", g="first", t="t", i="id", n_bins=5, seed=1, alpha=alpha
        )

    p = run(0.05).pvalue
    assert 0.1 < p < 0.9
    assert "NOT rejected" in run(p * (1 - 1e-9)).summary()
    assert "NOT rejected" not in run(p * (1 + 1e-9)).summary()


@at_every_level
def test_tail_risk_of_a_portfolio(alpha):
    """``alpha`` is the tail of the expected shortfall, not a confidence level."""
    returns = _white_noise(5, 400, 3) / 100
    out = sp.portfolio_frontier(returns, risk="cvar", n_points=3, alpha=alpha)
    losses = np.sort(-(returns.to_numpy() @ out.weights.to_numpy().T), axis=0)[::-1]
    tail = losses[: round(400 * alpha)].mean(axis=0)
    np.testing.assert_allclose(out.table["cvar"], tail, rtol=1e-9)


@at_every_level
def test_conformal_ite_interval_adds_two_sets_at_half_the_level(alpha):
    args = {
        k: v for k, v in _arguments("conformal_ite_interval").items() if k != "alpha"
    }
    args["data"] = pd.concat([args["data"]] * 12, ignore_index=True)
    args["data"]["y"] += np.random.default_rng(1).normal(size=len(args["data"]))
    out = sp.conformal_ite_interval(**args, alpha=alpha)
    parts = sp.conformal_counterfactual(**args, alpha=alpha / 2)
    half = (parts.upper_Y1 - parts.lower_Y1 + parts.upper_Y0 - parts.lower_Y0) / 2
    centre = parts.point_Y1 - parts.point_Y0
    assert np.isfinite(half).all()
    np.testing.assert_allclose(out.lower, centre - half, rtol=1e-9)
    np.testing.assert_allclose(out.upper, centre + half, rtol=1e-9)


def test_conformal_counterfactual_takes_the_rank_of_its_level():
    """With an equal propensity for everybody the set is the ``ceil((m + 1)(1 -
    alpha))``-th smallest of ``m`` residuals (45 of the 150 of each arm), and
    the whole line when that rank is above ``m``. The half-width can only
    change at ``alpha = k / 46``."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=300), "d": np.tile([0, 1], 150)})
    data["y"] = data["x"] + data["d"] + rng.normal(size=300)

    def half(alpha):
        out = sp.conformal_counterfactual(
            data,
            y="y",
            treat="d",
            covariates=["x"],
            alpha=alpha,
            propensity_model=DummyClassifier(strategy="prior"),
            random_state=0,
        )
        assert out.marginal_coverage_estimate >= 1 - alpha
        width = np.array([out.upper_Y1 - out.lower_Y1, out.upper_Y0 - out.lower_Y0])
        np.testing.assert_allclose(width, width[:, :1] * np.ones(300), rtol=1e-9)
        return width[:, 0]

    assert np.isinf(half((1 - 1e-6) / 46)).all()
    last = half((1 + 1e-6) / 46)
    assert np.isfinite(last).all()
    for k in (2, 5):
        before, after = half((k - 1e-6) / 46), half((k + 1e-6) / 46)
        assert (after < before).all() and (before <= last * (1 + 1e-9)).all()
        last = after


@at_every_level
def test_forest_policy_tree_takes_half_the_level_per_split(alpha):
    """One split is a normal interval; the median over several splits is made
    of conditional intervals at half the level (stated in ``aggregation``)."""
    one, many = (fit("forest_policy_tree", alpha, n_splits=n)["value"] for n in (1, 3))
    for value, share in ((one, 1), (many, 2)):
        z = stats.norm.ppf(1 - alpha / share / 2)
        centre = (value["ci_high"] + value["ci_low"]) / 2
        assert value["ci_high"] - centre == pytest.approx(z * value["se"], rel=1e-9)
        assert centre == pytest.approx(value["estimate"], rel=1e-9)
    assert f"{100 * (1 - alpha / 2):g}% conditional" in many["aggregation"]


@at_every_level
def test_dyadic_regression_interval(alpha):
    rng = np.random.default_rng(0)
    i, j = np.triu_indices(25, 1)
    node, x = rng.normal(size=25), rng.normal(size=len(i))
    y = x + node[i] + node[j] + rng.normal(size=len(i))
    data = pd.DataFrame({"i": i, "j": j, "x": x, "y": y})
    table = sp.dyadic_regression(data, "y", ["x"], "i", "j", alpha=alpha).coefficients
    half = stats.norm.ppf(1 - alpha / 2) * table["se_dyadic"]
    np.testing.assert_allclose(table["ci_low"], table["coef"] - half, rtol=1e-9)
    np.testing.assert_allclose(table["ci_high"], table["coef"] + half, rtol=1e-9)


@at_every_level
def test_sign_restricted_bands_are_draw_quantiles(alpha):
    var = sp.var(_white_noise(7), lags=1)
    out = sp.svar(var, sign={"s1": {"a": "+"}}, n_draws=200, seed=1, alpha=alpha)
    band = out.irf(3).query("period == 0").set_index(["shock", "response"])
    for i, response in enumerate(out.var_names):
        for j, shock in enumerate(out.shock_names):
            want = np.quantile(out._draws[:, i, j], [alpha / 2, 1 - alpha / 2])
            got = band.loc[(shock, response), ["lower", "upper"]]
            np.testing.assert_allclose(got.astype(float), want, rtol=1e-12)


@at_every_level
def test_rdrandinf_keeps_the_effects_its_test_does_not_reject(alpha):
    """The limits are the last points of the grid (201 points over five
    standard errors) with a randomization p-value above ``alpha``."""
    base = fit("rdrandinf", alpha)
    step = 10 * base.se / 200
    for limit, outside in zip(base.ci, (-1, 1)):
        kept, dropped = (
            fit("rdrandinf", alpha, nulltau=limit + k * outside * step).pvalue
            for k in (0, 1)
        )
        assert dropped <= alpha < kept


@at_every_level
def test_rdsensitivity_repeats_rdrandinf_in_every_window(alpha):
    args = dict(_arguments("rdsensitivity"))
    table = fit("rdsensitivity", alpha)
    for window, row in zip(args.pop("wlist"), table.itertuples()):
        one = sp.rdrandinf(wl=-window, wr=window, **args, alpha=alpha)
        assert one.ci == (row.ci_lower, row.ci_upper)


def test_mmpc_keeps_a_neighbour_from_its_p_value_on():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 200))
    data = pd.DataFrame({"a": a, "b": b + 0.25 * a})
    p = stats.pearsonr(data["a"], data["b"]).pvalue
    assert 0.001 < p < 0.2
    for share, edges in ((1 - 1e-6, []), (1 + 1e-6, [("a", "b")])):
        assert sp.mmpc(data, alpha=p * share)["edges"] == edges


def test_mswitch_lrtest_rejects_from_its_bootstrap_p_value_on():
    y = np.random.default_rng(1).normal(size=40)

    def run(alpha):
        return sp.mswitch_lrtest(y, reps=4, starts=3, seed=1, alpha=alpha)

    p = run(0.05).pvalue
    assert p in (0.2, 0.4, 0.6, 0.8)  # 1 / (reps + 1) is one replicate
    assert run(p).reject and not run(p * (1 - 1e-9)).reject


@at_every_level
def test_distributional_did_draws_normal_limits(alpha):
    out = fit("distributional_did", alpha)
    axes = out.plot()
    (bars,) = [c for c in axes.collections if hasattr(c, "get_segments")]
    drawn = np.array(bars.get_segments())[:, :, 1]
    used = out.table[out.table["used"]]
    half = stats.norm.ppf(1 - alpha / 2) * used["se"]
    np.testing.assert_allclose(drawn[:, 0], used["estimate"] - half, rtol=1e-9)
    np.testing.assert_allclose(drawn[:, 1], used["estimate"] + half, rtol=1e-9)
    plt.close("all")


def test_conformal_fair_ite_says_when_a_group_is_too_small_for_the_level():
    """The finite-sample quantile of ``m`` residuals exists for ``alpha >= 1 /
    (m + 1)`` only; below it the interval ends at the largest residual."""
    args = {**_arguments("conformal_fair_ite")}
    args.pop("alpha", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp.conformal_fair_ite(**args, alpha=0.5)
    with pytest.warns(RuntimeWarning, match="largest"):
        sp.conformal_fair_ite(**args, alpha=0.001)


@at_every_level
def test_neural_estimators_have_a_normal_interval(alpha):
    """``cfrnet``, ``dragonnet``, ``snet`` and ``tarnet`` need PyTorch, which no
    test environment has; their limits come from this one function."""
    from statspai.neural_causal import models, snet

    assert snet._inference is models._inference
    half = stats.norm.ppf(1 - alpha / 2) * 0.3
    pvalue, ci = models._inference(1.2, 0.3, alpha)
    assert ci == pytest.approx((1.2 - half, 1.2 + half), rel=1e-12)
    assert pvalue == pytest.approx(2 * stats.norm.sf(4), rel=1e-9)


# ------------------------------------------------ another level after the fit
@pytest.mark.parametrize(
    "name",
    [
        "bayes_r2",
        "bitest",
        "dea_boot",
        "inla",
        "lee_bounds",
        "manski_bounds",
    ],
)
def test_tidy_refuses_a_level_it_cannot_give(name):
    """Through 1.66.0 some of them returned the 95% limits for
    ``conf_level=0.90``, and the bounds an interval around the middle of the
    identified set, narrower than the set."""
    out = fit(name, 0.05)
    with pytest.raises(sp.exceptions.MethodIncompatibility) as caught:
        out.tidy(conf_level=0.90)
    assert "Refit" in caught.value.recovery_hint
    low = {"dea_boot": "ci_lower", "inla": "lower"}.get(name, "conf_low")
    assert out.tidy(conf_level=0.95)[low].equals(out.tidy()[low])


@pytest.mark.parametrize(
    "kind", ["BayesianCausalResult", "BayesianDIDResult", "BayesianHTEIVResult"]
)
def test_a_posterior_interval_is_refused_at_another_level(kind):
    """Through 1.66.0 ``conf_level=0.90`` gave the 95% limits: the argument was
    documented as unused. The result keeps no draws."""
    mean, sd = 0.5, 0.1
    out = getattr(sp, kind)(
        method="m",
        estimand="ATT",
        posterior_mean=mean,
        posterior_median=mean,
        posterior_sd=sd,
        hdi_lower=0.3,
        hdi_upper=0.7,
        prob_positive=1.0,
        prob_rope=None,
        rhat=1.0,
        ess=1000.0,
        n_obs=100,
    )
    assert out.hdi_prob == 0.95 and out.tidy(conf_level=0.95).equals(out.tidy())
    with pytest.raises(sp.exceptions.MethodIncompatibility) as caught:
        out.tidy(conf_level=0.90)
    assert "hdi_prob=0.9" in caught.value.recovery_hint


def test_the_range_under_confounding_is_refused_at_another_level():
    """Its interval covers the range between the two bias bounds. Through
    1.66.0 ``conf_level=0.90`` gave the limits without confounding, which lie
    inside that range when the confounder is strong."""
    data = pd.read_csv(FX / "opt27_level.csv").dropna().reset_index(drop=True)
    fitted = sp.dml(data, y="y", treat="e1", covariates=["x1", "x2"], n_folds=2)
    out = sp.dml_sensitivity(fitted, cf_y=0.3, cf_d=0.3)
    row = out.tidy().iloc[0]
    assert row["conf_low"] < out.adjusted_estimate_low < row["estimate"]
    assert out.tidy(conf_level=0.95).equals(out.tidy())
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        out.tidy(conf_level=0.90)
    # without a scenario the row is the estimate itself, at any level
    plain = sp.dml_sensitivity(fitted).tidy(conf_level=0.90).iloc[0]
    z = stats.norm.ppf(0.95)
    assert plain["conf_high"] == pytest.approx(row["estimate"] + z * row["std_error"])


@pytest.mark.filterwarnings("default")
@pytest.mark.parametrize("name", ["cic", "did_had", "bootstrap", "bcf"])
def test_a_wald_interval_in_place_of_another_kind_is_announced(name):
    """The limits of these fits are percentiles or bias-corrected. At another
    level only ``estimate -/+ z se`` can be had from the result, and it says so;
    at the level of the fit the stored limits come back."""
    out = fit(name, 0.05)
    row, same = out.tidy().iloc[0], out.tidy(conf_level=0.95).iloc[0]
    assert (row["conf_low"], row["conf_high"]) == (same["conf_low"], same["conf_high"])
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="is of another kind"):
        wald = out.tidy(conf_level=0.90).iloc[0]
    z = stats.norm.ppf(0.95)
    assert wald["conf_high"] == pytest.approx(row["estimate"] + z * row["std_error"])
    if name in ("cic", "did_had"):
        with pytest.warns(sp.exceptions.StatsPAIWarning, match="is of another kind"):
            out.conf_int(alpha=0.10)


@pytest.mark.parametrize("arch", [0.07, 0.4])
def test_the_arch_coefficient_is_not_a_level(arch):
    """``GARCHResult.alpha`` holds the ARCH coefficients. Through 1.66.0
    ``tidy()`` of a model with one of them took it for the level: the limits of
    a fit with 0.07 had 93%, with 0.4 60%."""
    rng = np.random.default_rng(1)
    y, v = np.zeros(600), 1.0
    for t in range(1, 600):
        v = 0.2 + arch * y[t - 1] ** 2 + 0.5 * v
        y[t] = np.sqrt(v) * rng.normal()
    out = sp.garch(y, p=1, q=1)
    assert out.alpha.shape == (1,) and 0 < out.alpha[0] < 1
    plain, z = out.tidy(), stats.norm.ppf(0.975)
    half = z * plain["std_error"]
    np.testing.assert_allclose(plain["conf_high"], plain["estimate"] + half, rtol=1e-12)
    np.testing.assert_allclose(plain["conf_low"], plain["estimate"] - half, rtol=1e-12)


def test_tidy_takes_another_level_from_conf_int_where_it_has_one():
    """The result keeps its draws, so any level has a percentile interval."""
    out = sp.arima_bootstrap(**_arguments("arima_bootstrap"))
    for alpha in ALPHAS:
        got = out.tidy(conf_level=1 - alpha)[["conf_low", "conf_high"]]
        np.testing.assert_allclose(got, out.conf_int(alpha=alpha), rtol=1e-12)


# --------------------------------------------------------------- not used at all
@pytest.mark.parametrize(
    "name",
    [
        "abnormal_returns",
        "bacon_decomposition",
        "balke_pearl",
        "oster_bounds",
        "positive_correlation_test",
        "ri_test",
        "romano_wolf",
        "synth_loo",
        "synth_time_placebo",
    ],
)
def test_documented_as_not_used(name):
    text = " ".join((getattr(sp, name).__doc__ or "").split())
    said = re.search(
        r"alpha : float.{0,250}?(Accepted for API symmetry|Not used)", text
    )
    assert said, "the docstring says that the argument has no effect"
    assert _shown(fit(name, 0.10)) == _shown(fit(name, 0.01))
