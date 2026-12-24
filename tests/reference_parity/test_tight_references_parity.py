"""R references that stop early, rerun until they converge.

Several entries of the parity ledger used to carry tolerances of 1e-5 to 1e-3
because the reference stops its optimiser or root search there. In
``_fixtures/_generate_tight_references_R.R`` the same package functions run on
the same data with that search converged (a tight ``optim`` or ``uniroot`` put
in the scope of the package, its own tolerance arguments, or its own criterion
polished from the point it returned). StatsPAI then agrees within 1e-6, so
the looser numbers in the other files are the reference's stopping rules.

``GAP`` holds, for each case, the distance of the package's ordinary output
from the converged one; the tests check that it is there, so that a later
release of a package which converges will be noticed.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REL = 1e-6


def _json(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


T = _json("tight_references_R.json")


def close(ours, ref, rtol=REL, atol=1e-9):
    ours, ref = np.asarray(ours, dtype=float), np.asarray(ref, dtype=float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def gap(ordinary, converged):
    a, b = np.asarray(ordinary, dtype=float), np.asarray(converged, dtype=float)
    return float(np.max(np.abs(a / b - 1)))


# ---------------------------------------------------------------- fisher.test
def test_fisher_test_odds_ratio_and_interval():
    d = pd.read_csv(FIX / "inference_dec20.csv")

    def take(res):
        e = res.estimates
        return [e["odds_ratio"], e["ci_lower"], e["ci_upper"]]

    close(take(sp.fisher_test(d, "d", "b")), T["fisher"]["two"])
    close(take(sp.fisher_test(d, "d", "b", alpha=0.10)), T["fisher"]["ci90"])
    close(take(sp.fisher_test(np.array([[3, 2], [1, 6]]))), T["fisher"]["small"])
    ordinary = _json("inference_dec20_R.json")["fisher_test"]["two"]
    assert gap(ordinary["ci"], T["fisher"]["two"][1:]) > 1e-5


# ------------------------------------------------------------- extreme values
@pytest.fixture(scope="module")
def evt():
    return _json("evt_parity.json")


def test_gpd_fit_and_tail(evt):
    fit = sp.gpd_fit(evt["x"], 1.5)
    close([fit.xi, fit.beta], T["gpd"]["est"])
    ref = np.array(T["gpd"]["risk"], dtype=float)
    with pytest.warns(UserWarning, match="extrapolated"):
        got = fit.risk_measures(ref[:, 0], extrapolate=True)
    close(got[["quantile", "sfall"]], ref[:, 1:])
    level = fit.return_level(20 * 250)
    close([level["level"], fit.xi], T["fpot"]["est"])
    close(level[["lower", "upper"]], T["fpot"]["ci"])
    assert gap(evt["fpot"]["ci"], T["fpot"]["ci"]) > 1e-5


@pytest.mark.parametrize("key", ["r1", "r2", "r4", "missing"])
def test_gev_r_largest(evt, key):
    if key == "missing":
        top = -np.sort(-np.reshape(evt["x"], (-1, 20)), axis=1)[:, :4]
        top[3, 2:] = np.nan
        fit = sp.gev_fit(top, r=4)
        ordinary = evt["rlarg_missing"]
    else:
        fit = sp.gev_fit(evt["x"], 20, r=int(key[1]))
        ordinary = evt["rlarg"][key]
    ref = T["rlarg"][key]
    assert -fit.loglik == pytest.approx(ref["nllh"], rel=1e-12)
    close([fit.mu, fit.sigma, fit.xi], ref["est"])
    close(fit.se[["mu", "sigma", "xi"]], ref["se"])
    assert gap(ordinary["est"], ref["est"]) > 2e-6


def test_gev_return_level(evt):
    fit = sp.gev_fit(evt["x"], 20)
    got, ref = fit.return_level(20), T["fgev"]
    close([got["level"], fit.sigma, fit.xi], ref["est"])
    close(got[["lower", "upper"]], ref["ci"])
    wald = fit.return_level(20, interval="wald")
    close((wald["upper"] - wald["lower"]) / 2 / stats.norm.ppf(0.975), ref["se"][0])
    assert gap(evt["fgev"]["ci"], ref["ci"]) > 1e-5


def test_gev_pwm(evt):
    fit = sp.gev_fit(evt["x"], 20, method="pwm")
    close([fit.mu, fit.sigma, -fit.xi], T["gev_pwm"], rtol=1e-9)
    assert gap(evt["gev_pwm"], T["gev_pwm"]) > 1e-6  # the rational approximation


def test_pp_fit(evt):
    fit, ref = sp.pp_fit(evt["x"], 1.5, npy=250), T["pp"]
    assert -fit.loglik == pytest.approx(ref["nllh"], rel=1e-12)
    close([fit.mu, fit.sigma, fit.xi], ref["est"])
    close(fit.se, ref["se"])
    assert gap(evt["pp"]["se"], ref["se"]) > 1e-5


# ------------------------------------------------------ likelihoods of one law
def test_fit_distribution_gamma():
    J = _json("fitdistr_mass.json")
    m, ref = sp.fit_distribution(J["data"]["gamma"], dist="gamma"), T["fitdistr_gamma"]
    close(m.params, ref["est"])
    close(m.se, ref["se"])
    ordinary = list(J["fit"]["gamma"]["estimate"].values())
    assert gap(ordinary, ref["est"]) > 1e-6


@pytest.mark.parametrize("family", ["gaussian", "t", "clayton", "gumbel", "frank", "joe"])  # fmt: skip  # noqa: E501
def test_copula_pseudo_likelihood(family):
    x = np.array(_json("copula_parity.json")["fits"][family]["x"])
    fit, ref = sp.copula_fit(x, family), T["copula"][family]
    close(fit.params, ref["est"])
    assert fit.loglik == pytest.approx(ref["loglik"], rel=1e-10)


def test_copula_known_margins_and_three_variables():
    C = _json("copula_parity.json")
    fit = sp.copula_fit(np.array(C["ml"]["u"]), "gumbel", "ml")
    close([*fit.params, *fit.se], [T["copula_ml"]["est"], T["copula_ml"]["se"]])
    fit = sp.copula_fit(np.array(C["tri"]["x"]), "gaussian")
    close(fit.params, T["copula_tri"]["est"])
    assert gap(C["tri"]["gaussian"], T["copula_tri"]["est"]) > 1e-6


@pytest.mark.parametrize("family, key", [("skew_t", "ST"), ("skew_normal", "SN")])
def test_skew_t_fit(family, key):
    S = _json("skew_t_parity.json")
    fit, ref = sp.skew_t_fit(np.array(S["y"]), family), T[key]
    assert fit.loglik == pytest.approx(ref["loglik"], rel=1e-12)
    close(fit.coef["estimate"], ref["dp"])
    close(fit.coef["se"], ref["se"])
    assert gap(S[key]["dp"], ref["dp"]) > 3e-6


def test_compare_distributions_tail_measures():
    x = pd.read_csv(FIX / "risk_tail_returns.csv")["r"].to_numpy()
    res = sp.compare_distributions(
        x, dists=("t", "hyp", "nig"), symmetric=True, alpha=0.01
    )
    table = res.table.set_index("dist")
    labels = {
        "Asymm hyp": "hyp",
        "Asymm NIG": "nig",
        "Symm hyp": "hyp (symmetric)",
        "Symm NIG": "nig (symmetric)",
        "Symm t": "t",
    }
    ref, seen = T["ghyp"], 0
    for name, ll, var, es in zip(
        ref["names"], ref["loglik"], ref["var01"], ref["es01"]
    ):
        if name in labels:
            row = table.loc[labels[name]]
            assert row["loglik"] == pytest.approx(ll, rel=1e-12)
            close([row["var_0.01"], row["es_0.01"]], [var, es], atol=0)
            seen += 1
    assert seen == 5


def test_robust_cov_mm():
    F = _json("robust_cov_parity.json")
    fit = sp.robust_cov(F["x"], "mm")
    close(fit.center, T["mm"]["center"], rtol=1e-7)
    close(np.ravel(fit["cov"]), T["mm"]["cov"], rtol=1e-7)
    assert gap(F["mm"]["center"], T["mm"]["center"]) > 1e-6


# ------------------------------------------------------------------- smoothing
def test_silverman_critical_bandwidths():
    """``bw.crit`` counts modes of a binned density on a grid; on 2^18 points
    it converges to the bandwidth found here (1e-9)."""
    z = pd.read_csv(FIX / "np_semi_data.csv")["z"]
    ours = [sp.silverman_test(z, modes=k, n_boot=19).statistic for k in (1, 2, 3)]
    close(ours, T["bw_crit"], rtol=1e-8)


@pytest.mark.parametrize(
    "case, options",
    [("gcv", {}), ("gcv_weights", {"weights": "w"}), ("df8", {"df": 8})],
)
def test_smooth_spline_selected_lambda(case, options):
    d = pd.read_csv(FIX / "smooth_basis_data.csv")
    fit = sp.smooth_spline(d, "y", "x", convention="r", **options)
    close(fit.lam, T["spline"][case], atol=0)


@pytest.mark.parametrize("case", ["alc", "nn", "alc_nugget", "nn_nugget"])
def test_local_gp_parameters(case):
    d, ref = pd.read_csv(FIX / "local_gp_R_data.csv"), _json("local_gp_R.json")
    fit = sp.local_gp(
        d, "y", ["a", "b"], scale=False, demean=False,
        design=ref[case]["method"], end=ref[case]["end"],
        nugget="estimate" if case.endswith("nugget") else 1e-4,
    ).predict_table(pd.DataFrame(ref["new"]))  # fmt: skip  # noqa: E501
    ours = np.column_stack(
        [fit["lengthscale"], fit["nugget"], fit["prediction"], fit["sd"] ** 2]
    )
    close(ours, T["laGP"][case])


@pytest.mark.parametrize("case", ["lc cv.ls", "lc cv.aic", "ll cv.ls", "ll cv.aic"])
def test_npregress_bandwidths_np(case):
    data = pd.read_csv(FIX / "np_kernel_data.csv")
    kind, method = case.split()
    fit = sp.npregress(
        data, "y", ["a", "b", "u", "o"], unordered="u", ordered="o",
        unordered_kernel="aitchison-aitken", ordered_kernel="li-racine",
        degree=0 if kind == "lc" else 1, vce="none",
        bandwidth="cv" if method == "cv.ls" else "aicc",
    )  # fmt: skip  # noqa: E501
    want = np.array(T["np"]["select"][case])
    # a continuous regressor whose bandwidth runs off to infinity enters
    # linearly: any large value is the same fit
    finite = want < 100
    close(np.asarray(fit.bandwidths)[finite], want[finite])
    assert (np.asarray(fit.bandwidths)[~finite] > 1e3).all()


def test_npregress_bandwidths_stata():
    """The model Stata's ``npregress kernel`` is run on. Its simplex stops
    3e-6 short: the criterion, rebuilt in R from np's kernel weights, is
    lower at our bandwidths than at Stata's."""
    data, ref = pd.read_csv(FIX / "np_kernel_data.csv"), T["np"]["stata_model"]
    fit = sp.npregress(data, "y", ["a", "b"], vce="none")
    close(fit.bandwidths, ref["bw"])
    assert ref["at_best"] < ref["at_stata"]
    assert fit.criterion == pytest.approx(ref["at_best"], rel=1e-10)
    assert gap(ref["stata"], ref["bw"]) > 1e-6


def test_npcdensity_bandwidths_and_quantiles():
    data, K = pd.read_csv(FIX / "np_kernel_data.csv"), _json("np_kernel_np.json")
    ref = T["np"]["cdf"]
    fit = sp.npcdensity(data, "y", ["a", "u"], bandwidth="cv_cdf", unordered="u")
    assert ref["at_fval"] == pytest.approx(ref["fval"], rel=1e-9)  # np's criterion
    close(fit.bandwidths, ref["bw"])
    bw = K["cden_select"]["cdf"]["bw"]
    fit = sp.npcdensity(data, "y", ["a", "u"], bandwidth=bw, unordered="u")
    close(fit.quantile(q=0.3)[:12], T["np"]["q30"], atol=1e-8)
    assert gap(K["cden_select"]["cdf"]["q30"], T["np"]["q30"]) > 1e-5


# --------------------------------------------------------------------- kriging
def test_gp_regress_with_the_nugget_of_rkriging():
    """rkriging keeps a nugget of 1e-6 times the process variance when it
    interpolates; ``nugget=1e-6`` is that model. The default noise variance,
    1e-8 times the variance of the outcome, moves the length scale by 1e-6
    and the standard deviation next to a data point by 5e-5."""
    kr = _json("joseph_doe_R.json")["kriging"]
    df, test = pd.DataFrame({"x": kr["x"], "y": kr["y"]}), pd.DataFrame(
        {"x": kr["test"]}
    )
    ref = T["kriging"]["nugget6"]
    fit = sp.gp_regress("y ~ x", df, interpolate=True, seed=0, nugget=1e-6)
    close(fit.params[["length_scale[x]", "signal_var", "mean"]],
          [ref["lengthscale"], ref["nu2"], ref["mu"]])  # fmt: skip  # noqa: E501
    assert fit.params["noise_var"] == pytest.approx(1e-6 * fit.params["signal_var"])
    pred = fit.predict(test)
    close(pred["mean"], ref["mean"], atol=1e-8)
    close(pred["sd"], ref["sd"], atol=1e-8)
    default = sp.gp_regress("y ~ x", df, interpolate=True, seed=0).predict(test)
    assert np.abs(default["sd"] - ref["sd"]).max() > 1e-5


def test_gp_regress_with_noise():
    kr, ref = _json("joseph_doe_R.json")["kriging"], T["kriging"]["noisy"]
    d = pd.DataFrame({"x": kr["noisy"]["x"], "y": kr["noisy"]["y"]})
    fit = sp.gp_regress("y ~ x", d, seed=0)
    close(fit.params, [ref["lengthscale"], ref["nu2"], ref["sigma2"], ref["mu"]])
    pred = fit.predict(pd.DataFrame({"x": kr["test"]}))
    close(pred["mean"], ref["mean"], atol=1e-8)
    close(pred["sd"], ref["sd"], atol=1e-8)
    assert gap(kr["noisy"]["sigma2"], ref["sigma2"]) > 2e-6


@pytest.mark.parametrize("bad", [dict(nugget=1e-6), dict(nugget=0.0, interpolate=True)])
def test_gp_regress_nugget_is_checked(bad):
    d = pd.DataFrame({"x": np.arange(8.0), "y": np.sin(np.arange(8.0))})
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="nugget"):
        sp.gp_regress("y ~ x", d, **bad)


# ----------------------------------------------------------- Rosenbaum, weak IV
def test_rosenbaum_mstat_intervals():
    d = pd.read_csv(FIX / "rosenbaum_mstat_data.csv")
    d, ref = d[d.design == "sets"], T["senmci"]

    def fit(**kw):
        return sp.rosenbaum_mstat(d, "y", "z", "mset", ci=True, **kw)

    for key, kw in (("g1", {}), ("inner", dict(gamma=1.5, inner=0.5))):
        res = fit(alternative="two-sided", **kw)
        close(res.estimate, ref[key]["estimate"])
        close(res.conf_int, ref[key]["ci"])
    close(fit(alternative="greater", gamma=1.5).conf_int[0], ref["one_sided"][0])
    close(fit(alternative="less", gamma=1.5).conf_int[1], ref["one_sided"][1])
    ordinary = [float(v) for v in _json("rosenbaum_mstat_R.json")["ci"]["g1"]["ci"]]
    assert gap(ordinary, ref["g1"]["ci"]) > 1e-5


@pytest.mark.parametrize("key, k, alpha", [("k2", 2, 0.05), ("k3", 3, 0.1), ("k5", 5, 0.01)])  # fmt: skip  # noqa: E501
def test_planned_scheffe(key, k, alpha):
    """The two critical values are defined by their joint level: a planned
    contrast beyond ``a`` or a Scheffe statistic beyond ``c`` has probability
    alpha under the null. That probability is a one-dimensional integral.
    At our values it is alpha; at planScheffe's it is off by up to 4e-5 of
    alpha, though both sides split alpha equally between the two events."""

    def joint(a, c):
        inside, _ = integrate.quad(
            lambda z: stats.norm.pdf(z) * stats.chi2.cdf(c - z * z, k - 1),
            -np.sqrt(c),
            min(a, np.sqrt(c)),
            epsabs=1e-14,
            epsrel=1e-13,
            limit=400,
        )
        return 1.0 - inside

    ours = sp.planned_scheffe(k, alpha)
    a, c = ours["critical_planned"], ours["critical_any"]
    ref = _json("coherent_crosscut_R.json")["planScheffe"][key]
    assert joint(a, c) == pytest.approx(alpha, rel=1e-9)
    assert stats.norm.sf(a) == pytest.approx(stats.chi2.sf(c, k), rel=1e-9)
    assert 1e-6 < abs(joint(*ref) - alpha) / alpha < 5e-5
    assert gap([a, c], ref) < 1e-5


@pytest.mark.parametrize("phi", ["wilc", "quade", "u868", "u878"])
@pytest.mark.parametrize("gamma", [1, 2])
def test_weighted_rank_intervals(phi, gamma):
    y = pd.read_csv(FIX / "rosenbaum_itos_hdl.csv").to_numpy()
    res = sp.weighted_rank(
        y, gamma=gamma, phi=phi, alternative="two-sided", estimates=True
    )
    ref = T["wgtRankCI"][f"{phi} {gamma}"]
    close(res.estimate, ref["estimate"], rtol=1e-8, atol=1e-8)
    close(res.conf_int, ref["ci"], rtol=1e-8, atol=1e-8)


def test_weakrobust_clr_set():
    d = pd.read_csv(FIX / "rd_iv_ivw.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.weakrobust(
            d, y="y", endog="d", instruments=["z1", "z2", "z3"], exog=["x1", "x2"]
        ).to_dict()
    close(res["clr_ci"], T["clr_ci"], rtol=1e-9)
    ordinary = _json("rd_iv_R.json")["ivmodel_ivw3"]["clr_ci"]
    assert gap(ordinary, T["clr_ci"]) > 1e-6


# ------------------------------------------------------------------------- BMA
@pytest.mark.parametrize(
    "key, outcome, kwargs",
    [
        ("logit", "yb", {"family": "binomial"}),
        ("poisson", "yc", {"family": "poisson"}),
        ("gamma_log", "yg", {"family": "gamma", "link": "log"}),
        ("gamma_inverse", "yg", {"family": "gamma"}),
    ],
)
def test_bma_bic_glm(key, outcome, kwargs):
    d, ref = pd.read_csv(FIX / "bayes_bma.csv"), T["bicglm"][key]
    rhs = " + ".join(f"x{j}" for j in range(1, 10))
    out = sp.bma(f"{outcome} ~ {rhs}", d, **kwargs)
    close(out.models["post_prob"], ref["postprob"])
    close(out.table["post_mean"], ref["postmean"], atol=1e-8)
    close(out.table["post_sd"], ref["postsd"])
    close(out.table["cond_sd"], ref["condpostsd"])
