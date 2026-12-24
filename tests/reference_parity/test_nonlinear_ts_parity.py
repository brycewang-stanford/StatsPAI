"""Threshold, smooth-transition, random-coefficient, price-change and count
time-series models against R and Stata on the same bytes.

``_fixtures/_generate_nonlinear_ts.R`` (TSA, NTS, tsDyn, sstvars, glarma,
nnet, portes, run as black boxes) and ``_generate_nonlinear_ts.do``
(Stata 18) read ``nonlinear_ts_data.csv``.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _count_ts_core as counts

from ._exact_derivs import gradient, hessian, maximise

DIR = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((DIR / "nonlinear_ts_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(DIR / "nonlinear_ts_data.csv")
_stata = pd.read_csv(DIR / "nonlinear_ts_stata.csv")
STATA = {
    str(k): g.sort_values("pos")["value"].to_numpy() for k, g in _stata.groupby("item")
}

#: closed-form results printed with 15 digits
EXACT = 1e-9
#: iterative maxima: both sides stop where the objective is flat
MAXIMUM = 5e-7


def series(name: str) -> np.ndarray:
    return DATA[name].dropna().to_numpy(dtype=float)


def close(a, b, rtol, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float).ravel(),
        np.asarray(b, dtype=float).ravel(),
        rtol=rtol,
        atol=atol,
    )


# -- threshold autoregression ------------------------------------------------


@pytest.mark.parametrize("case", range(len(R["tar"])))
def test_tar_matches_tsa(case):
    r = R["tar"][case]
    fit = sp.tar(
        series(r["series"]),
        r["p1"],
        r["p2"],
        r["d"],
        method=r["method"].lower(),
        trim=r["a"],
    )
    close(fit.threshold, r["thd"], EXACT)
    assert fit.orders == (r["op1"], r["op2"])
    assert fit.n_regime == {"low": r["n1"], "high": r["n2"]}
    close([fit.sigma2["low"], fit.sigma2["high"]], [r["rms1"], r["rms2"]], EXACT)
    close(fit.params, np.r_[r["coef1"], r["coef2"]], 1e-8)
    if r["method"] == "MAIC":  # four significant digits; variances not counted
        aic = float(np.ravel(r["AIC"])[0])
        half = 0.0501 if aic < 1000 else 0.501
        assert fit.aic - 4.0 == pytest.approx(aic, abs=half)


@pytest.mark.parametrize("r", R["tlrt"])
def test_tar_lr_test_matches_tsa_tlrt(r):
    res = sp.tar_test(series("tar"), r["p"], r["d"], trim=r["a"])
    close(res.statistic, r["stat"], EXACT)
    close(res.pvalue, r["pvalue"], 1e-8, atol=1e-14)


@pytest.mark.parametrize("r", R["thr"])
def test_tar_arranged_test_matches_nts_thr_test(r):
    res = sp.tar_test(
        series("tar"),
        r["p"],
        r["d"],
        method="arranged",
        initial=r["ini"],
        constant=r["mean"],
    )
    close(res.statistic, r["out"][0], EXACT)
    assert list(res.df) == r["out"][1:3]


@pytest.mark.parametrize("r", R["ftest"])
def test_tsay_test_with_selected_lags_matches_nts_f_test(r):
    res = sp.tsay_test(series("loglynx"), order=11, min_abs_t=r["thres"])
    stat, pvalue, _ = r["out"]  # printed with four significant digits
    assert res.statistic == pytest.approx(stat, abs=5.01e-4)
    assert res.pvalue == pytest.approx(pvalue, rel=5e-4)


@pytest.mark.parametrize("r", R["mahdi_mcleod"])
def test_prnd_determinant_matches_portes(r):
    # Mahdi-McLeod is 3n / (2m + 1) times minus the log determinant of the
    # same matrix; the determinant statistic here is n / (m + 1) times it
    m = r["lags"]
    n = series("star").size
    res = sp.prnd_test(series("star"), lags=m, standardize=False)
    raw = res.determinant_statistic * (m + 1) / n
    close(3.0 * n / (2 * m + 1) * raw, r["stat"], EXACT)


# -- smooth transition ---------------------------------------------------------


def test_star_matches_tsdyn_and_stata_nl():
    fit = sp.star(series("star"), order=2, delay=2)
    b = STATA["lstar_b"]  # a0 a1 a2 g c b0 b1 b2
    ours = fit.params.to_numpy(float)  # low, high, gamma, c
    order = [0, 1, 2, 6, 7, 3, 4, 5]
    close(ours[order], b, MAXIMUM)
    close(fit.std_errors.to_numpy()[order], STATA["lstar_se"], MAXIMUM)
    close(fit.ssr, STATA["lstar_rss"], EXACT)
    robust = sp.star(series("star"), order=2, delay=2, vce="robust")
    close(robust.std_errors.to_numpy()[order], STATA["lstar_robust_se"], MAXIMUM)
    close(fit.ssr, R["lstar"]["ssr"], EXACT)
    ref = R["lstar"]["coef"]  # its high-regime block is the difference
    close(ours[:3], [ref["const.L"], ref["phiL.1"], ref["phiL.2"]], 1e-6)
    close(
        ours[3:6] - ours[:3], [ref["const.H"], ref["phiH.1"], ref["phiH.2"]], 1e-6, 1e-7
    )


def test_estar_matches_stata_nl():
    fit = sp.star(series("estar"), order=1, delay=1, model="estar")
    order = [0, 1, 4, 5, 2, 3]
    close(fit.params.to_numpy()[order], STATA["estar_b"], MAXIMUM, atol=1e-8)
    close(fit.std_errors.to_numpy()[order], STATA["estar_se"], MAXIMUM)
    close(fit.ssr, STATA["estar_rss"], EXACT)


def test_star_test_matches_stata_regress_and_manova():
    res = sp.star_test(series("star"), order=2, delay=1)
    F, df1, df2, p = STATA["star_test"]
    close([res.statistic, *res.df, res.pvalue], [F, df1, df2, p], 1e-8)
    pair = DATA[["sv_a", "sv_b"]].dropna()
    res = sp.star_test(pair, order=1, delay=1, threshold_var="sv_b")
    _, F, df1, df2, _, _ = STATA["stvar_test"]
    close([res.statistic, *res.df], [F, df1, df2], 1e-8)


def test_stvar_constant_covariance_matches_stata_nlsur():
    pair = DATA[["sv_a", "sv_b"]].dropna()
    fit = sp.stvar(pair, lags=1, threshold_var="sv_b")
    # Stata: a low (3), gamma, c, a high (3), b low (3), b high (3)
    p = fit.params.to_numpy(float)
    order = [0, 1, 2, 12, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    close(p[order], STATA["stvar_b"], MAXIMUM)
    close(fit.std_errors.to_numpy()[order], STATA["stvar_se"], MAXIMUM)
    close(fit.log_likelihood, STATA["stvar_ll"], 1e-9)


def test_stvar_regime_covariance_matches_sstvars():
    pair = DATA[["sv_a", "sv_b"]].dropna()
    fit = sp.stvar(pair, lags=1, threshold_var="sv_b", covariance="regime")
    r = R["stvar"]
    close(fit.log_likelihood, r["loglik"], EXACT)
    # their optimiser, started at our estimates, finds nothing higher
    assert r["loglik_iterated"] - r["loglik"] < 1e-7
    p, se = fit.params.to_numpy(float), fit.std_errors.to_numpy(float)
    order = [0, 6, 3, 9, 1, 7, 2, 8, 4, 10, 5, 11, 14, 15, 16, 17, 18, 19, 13, 12]
    close(p[order], r["params"], 1e-8)
    # their likelihood differenced with extrapolation; calc_std_errors takes a
    # single step of 1e-3 and is 1e-5 off
    close(se[order], r["se_richardson"], 1e-6)
    close(r["se"], r["se_richardson"], 2e-5)


# -- threshold cointegration ----------------------------------------------------


def _pair() -> pd.DataFrame:
    return DATA[["tv_a", "tv_b"]].dropna().set_axis(["a", "b"], axis=1)


def test_tvecm_matches_tsdyn_at_its_threshold_and_is_never_worse():
    df, r = _pair(), R["tvecm"]
    fit = sp.tvecm(df, beta=1.0, threshold=r["all1"]["th"], criterion="ssr")
    close(fit.ssr, r["all1"]["ssr"], EXACT)
    # rows a, b; columns ECT, constant, lags in both
    close(fit.coefs["low"].T, r["all1"]["coef"]["Bdown"], 1e-8)
    close(fit.coefs["high"].T, r["all1"]["coef"]["Bup"], 1e-8)
    T, k = fit.n_obs, 17  # their AIC: n log|S| and 16 coefficients + threshold
    aic = T * np.linalg.slogdet(fit.sigma)[1] + 2 * k
    close(aic, r["all1"]["aic"], EXACT)
    # tsDyn searches an evenly spaced grid, here every observed value is tried
    best = sp.tvecm(df, beta=1.0, criterion="ssr", trim=0.05)
    assert best.ssr <= r["all1"]["ssr"]
    two = sp.tvecm(
        df, beta=1.0, criterion="ssr", n_thresholds=2, threshold=r["all2"]["th"]
    )
    close(two.ssr, r["all2"]["ssr"], EXACT)
    found = sp.tvecm(df, beta=1.0, criterion="ssr", n_thresholds=2)
    assert found.ssr <= r["all2"]["ssr"]


def test_tvecm_with_regimes_in_the_adjustment_only_matches_tsdyn():
    df, r = _pair(), R["tvecm"]
    one = sp.tvecm(df, lags=2, beta=1.0, criterion="ssr", regime_terms="ect")
    close(one.ssr, r["ect1"]["ssr"], EXACT)
    close(one.thresholds, r["ect1"]["th"], EXACT)
    two = sp.tvecm(df, beta=1.0, criterion="ssr", regime_terms="ect", n_thresholds=2)
    close(two.ssr, r["ect2"]["ssr"], EXACT)  # the same split of the sample
    assert (two.coefs["middle"].loc["ECT"] == 0).all()


def test_tvecm_standard_errors_match_stata_regress():
    df = _pair()
    th = R["tvecm"]["all1"]["th"]
    n, k = 498, 8
    for vce, tag, scale in (
        ("ols", "", 1.0),
        # Stata's HC1 factor is left out, as in Hansen and Seo
        ("robust", "_robust", np.sqrt((n - k) / n)),
    ):
        fit = sp.tvecm(df, beta=1.0, threshold=th, vce=vce)
        for i, eq in enumerate("ab"):
            block = slice(i * k, (i + 1) * k)
            close(fit.params.iloc[block], STATA[f"tvecm_{eq}{tag}_b"], 1e-8)
            close(
                fit.std_errors.iloc[block], STATA[f"tvecm_{eq}{tag}_se"] * scale, 1e-8
            )


def test_tvecm_test_matches_tsdyn_hstest():
    df, r = _pair(), R["hs"]
    est = sp.tvecm_test(df, reps=0, n_grid=None)
    # the cointegrating vector of the two rank-one fits agrees to 1e-9
    close(est.beta, R["vecm_beta"], 1e-7)
    close(est.statistic, r["est"]["stat"], 1e-7)
    assert est.n_candidates == r["est"]["n"]
    fixed = sp.tvecm_test(df, lags=2, beta=1.0, trim=0.1, reps=0, n_grid=None)
    close(fixed.statistic, r["fixed"]["stat"], EXACT)
    # without a constant tsDyn keeps the vector of the model with one
    none = sp.tvecm_test(df, beta=R["vecm_beta"], trend="n", reps=0, n_grid=None)
    close(none.statistic, r["noint"]["stat"], 1e-8)


def test_tvecm_test_bootstrap_agrees_with_tsdyn():
    res = sp.tvecm_test(_pair(), reps=1000, n_grid=100, seed=3)
    p = R["hs_boot"]["pvalue"]
    # two independent simulations of 1000 samples: 4 standard errors
    assert abs(res.pvalue - p) < 4.0 * np.sqrt(2.0 * p * (1 - p) / 1000)


@pytest.mark.parametrize("r", R["seo"])
def test_no_cointegration_statistic_matches_tsdyn_seo_test(r):
    n, pair = r["n"], _pair()
    if r["series"] == "walk":  # integrated, not cointegrated
        pair = DATA[["sv_a", "sv_b"]].dropna().cumsum()
    kw = dict(lags=r["lags"], beta=1.0, trim=r["trim"], n_grid=None, reps=0)
    res = sp.tvecm_test(pair.iloc[:n], null="no_cointegration", **kw)
    # tsDyn multiplies by the length of the series, not of the sample used,
    # and its lower regime is strictly below the first threshold
    path, scale = res.path, n / res.n_obs
    low = path["low"][path["low"] < r["g1"] - 1e-9].max()
    at = np.isclose(path["low"], low) & np.isclose(path["high"], r["g2"])
    assert at.sum() == 1
    close(path["wald"][at].iloc[0] * scale, r["stat"], EXACT)
    # tsDyn asks for observations in the middle regime as well; here it may be
    # empty, so the largest value is at least as large
    assert res.statistic * scale >= r["stat"] * (1 - EXACT)
    if r["series"] == "tv":
        close(res.statistic * scale, r["stat"], EXACT)


# -- neural network -------------------------------------------------------------


@pytest.mark.parametrize("r", R["nnet"])
def test_nnar_reaches_the_minimum_of_nnet(r):
    fit = sp.nnar(
        series("tar"),
        2,
        r["size"],
        decay=r["decay"],
        skip=r["skip"],
        scale=False,
        repeats=12,
    )
    # nnet stops on the relative change of the objective
    close(fit.objective, r["value"], 1e-7)
    close(fit.ssr, r["ssr"], 1e-6)
    at = fit._step(np.array([[1.0, 0.0], [-1.0, 2.0]]))
    close(at, r["at"], MAXIMUM)


# -- random coefficients ---------------------------------------------------------


def test_rcar_matches_stata_mlexp():
    # mlexp is given the scores (derivative()); with its own numerical ones it
    # stops up to 1e-5 short and its standard errors are off by up to 2e-4
    order = ["sigma2", "omega[1,1]", "omega[2,1]", "omega[2,2]"]
    order += ["_cons", "L1.ar", "L2.ar"]
    for vce, tag in (("oim", ""), ("robust", "_robust")):
        fit = sp.rcar(series("rca"), 2, vce=vce)
        # Stata multiplies the sandwich by N / (N - 1)
        scale = np.sqrt(fit.n_obs / (fit.n_obs - 1)) if vce == "robust" else 1.0
        close(fit.params[order], STATA[f"rcar{tag}_b"], EXACT, atol=1e-10)
        close(fit.std_errors[order] * scale, STATA[f"rcar{tag}_se"], MAXIMUM)
        close(fit.log_likelihood, STATA["rcar_ll"], 1e-12)


def test_charma_matches_stata_mlexp():
    fit = sp.charma(series("charma"), ar=1, order=2)
    order = ["sigma2", "omega[1,1]", "_cons", "L1.ar", "omega[2,1]", "omega[2,2]"]
    close(fit.params[order], STATA["charma_b"], EXACT)
    close(fit.std_errors[order], STATA["charma_se"], MAXIMUM)
    close(fit.log_likelihood, STATA["charma_ll"], 1e-12)


# -- price changes ---------------------------------------------------------------


def test_price_change_model_matches_stata_logit_and_geometric():
    df = DATA[["tick", "tick_x"]].dropna()
    kw = dict(data=df, activity=["L1.A", "tick_x"])
    fit = sp.price_change_model("tick", **kw)
    for part, k in (
        ("activity", 3),
        ("direction", 2),
        ("size_up", 2),
        ("size_down", 2),
    ):
        names = [n for n in fit.params.index if n.startswith(part + ":")]
        names = names[1:] + names[:1]  # Stata puts the constant last
        assert len(names) == k
        tol = 1e-7 if part.startswith("size") else 1e-8  # mlexp stops earlier
        close(fit.params[names], STATA[f"{part}_b"], tol)
        close(fit.std_errors[names], STATA[f"{part}_se"], tol)
        close(fit.parts.loc[part, "log_likelihood"], STATA[f"{part}_ll"], EXACT)
    robust = sp.price_change_model("tick", vce="robust", **kw)
    names = ["activity:L1.A", "activity:tick_x", "activity:_cons"]
    n = fit.n_obs
    close(
        robust.std_errors[names] * np.sqrt(n / (n - 1)),
        STATA["activity_robust_se"],
        1e-8,
    )


# -- GLARMA ------------------------------------------------------------------------

GLARMA = {
    "poisson_pearson": dict(y="gl_y", ma=2),
    "poisson_score": dict(y="gl_y", ma=2, residuals="score"),
    "binomial_pearson": dict(y="gl_bin", ar=1, family="binomial", trials="gl_m"),
    "binomial_score": dict(
        y="gl_bin", ar=1, family="binomial", trials="gl_m", residuals="score"
    ),
    "binomial_identity": dict(
        y="gl_bin", ar=1, family="binomial", trials="gl_m", residuals="identity"
    ),
}


@pytest.mark.parametrize("key", sorted(GLARMA))
def test_glarma_matches_r_glarma(key):
    kw = dict(GLARMA[key])
    fit = sp.glarma(kw.pop("y"), ["gl_x"], data=DATA.iloc[:400], **kw)
    r = R["glarma"][key]
    close(fit.log_likelihood, r["loglik"], 1e-10)
    close(fit.params, r["delta"], 1e-6)
    close(fit.fitted.iloc[-2:], r["mu"], 1e-6)
    if key != "poisson_score":
        # for the Poisson with score residuals the matrix in R is not the
        # Hessian of its own log-likelihood (its standard errors differ by
        # 1 to 8 percent); ours is checked by finite differences in
        # tests/test_count_and_random_coefficient_ts.py
        close(fit.std_errors, r["se"], 1e-6)
    if key == "poisson_pearson":
        close(fit.lr_stat, R["glarma_lr"], 1e-7)


@pytest.mark.parametrize("kind", ["pearson", "score"])
def test_glarma_negative_binomial_has_r_likelihood_and_a_higher_maximum(kind):
    df = DATA.iloc[:400]
    fit = sp.glarma(
        "gl_nb", ["gl_x"], data=df, ar=1, ma=1, family="negbin", residuals=kind
    )
    y, X = series("gl_nb"), np.column_stack([np.ones(400), series("gl_x")])
    lag, one = np.array([1]), np.ones(400)
    for r in (R["glarma_negbin_points"][kind], R["glarma"][f"negbin_{kind}"]):
        b0, b1, phi, theta, alpha = np.ravel(r["delta"])
        W = counts.kernel("glarma")(
            y,
            X @ [b0, b1],
            np.array([phi]),
            lag,
            np.array([theta]),
            lag,
            counts.FAMILIES["negbin"],
            counts.RESIDUALS[kind],
            alpha,
            one,
        )
        ll = counts.log_density(y, np.exp(W), "negbin", alpha, one).sum()
        close(ll, r["loglik"], 1e-10)
    # R stops at a lower local maximum
    assert fit.log_likelihood > R["glarma"][f"negbin_{kind}"]["loglik"] + 0.1
    close(fit.params, R["glarma_negbin_points"][kind]["delta"], 1e-6)


# -- autoregressive conditional mean -------------------------------------------------


@pytest.mark.parametrize("key", sorted(R["acm"]))
def test_acm_likelihood_matches_nts_acmx(key):
    r = R["acm"][key]
    family = key.replace("_x", "")
    with_x = key.endswith("_x")
    y = series("acm_y" if with_x else "acm_nb")
    est = np.asarray(r["est"])
    b = est[0] if with_x else 0.0
    omega, alpha, gamma = est[int(with_x) : int(with_x) + 3]
    shape = est[-1] if family != "poisson" else 1.0
    mult = np.exp(b * series("acm_x"))
    ones = np.ones(y.size)

    # With regressors NTS 1.1.3 feeds the lagged count into the recursion as
    # it is, where its manual (and sp.acm) divides it by exp(x'b)
    arg = (omega, np.array([alpha]), np.array([gamma]), (y / mult).mean())
    mu = mult * counts.kernel("acm")(y, *arg)
    close((y - mu)[1:5], r["resid"], 1e-8)
    ll = counts.log_density(y, mu, family, shape, ones)[1:].sum()
    close(ll, r["loglik"], 1e-9)


def _acm_loglik(y, family):
    """The ACM(1, 1) log likelihood for real or complex parameters."""
    fact = np.cumsum(np.log(np.r_[1.0, np.arange(1, y.max() + 1)]))[y.astype(int)]
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0)), 0.0)

    def f(p):
        mu, m = np.empty(y.size, dtype=complex), y.mean()
        mu[0] = m
        for t in range(1, y.size):
            m = p[0] + p[1] * y[t - 1] + p[2] * m
            mu[t] = m
        mu, z, lf, yy = mu[1:], y[1:], fact[1:], ylogy[1:]
        if family == "poisson":
            return (z * np.log(mu) - mu - lf).sum()
        s = p[3]
        if family == "double_poisson":
            c = 1 + (1 - s) / (12 * mu * s) * (1 + 1 / (mu * s))
            out = 0.5 * np.log(s) - s * mu - z + yy - lf
            return (out + s * (z + z * np.log(mu) - yy) - np.log(c)).sum()
        up = np.arange(int(y.max()))  # log of gamma(s + y) / gamma(s)
        rise = np.r_[0.0, np.cumsum(np.log(s + up))][z.astype(int)]
        out = rise - lf + s * np.log(s / (s + mu)) + z * np.log(mu / (s + mu))
        return out.sum()

    return f


@pytest.mark.parametrize("family", ["poisson", "negbin", "double_poisson"])
def test_acm_gap_to_nts_is_the_stopping_point_of_nts(family):
    """NTS reports a point that is not a maximum of its own likelihood.

    For the last two families one of its search bounds binds (theta 3.015,
    omega 0.52438); for the Poisson its optimiser stops early. Newton steps
    on exact derivatives from NTS's estimates lead to ours."""
    r = R["acm"][family]
    y, ref = series("acm_nb"), np.asarray(r["est"], float)
    fit = sp.acm(y, family=family)
    f = _acm_loglik(y, family)
    ours = fit.params.to_numpy(float)
    close(f(ref).real, r["loglik"], 1e-9)
    close(f(ours).real, fit.log_likelihood, 1e-12)
    assert fit.log_likelihood > r["loglik"]
    info = -hessian(f, ours)
    miss = [
        np.sqrt(g @ np.linalg.solve(info, g))
        for g in map(lambda p: gradient(f, p), (ours, ref))
    ]  # in standard errors
    assert miss[0] < 1e-8 and miss[1] > 1e-3
    close(maximise(f, ref), ours, 1e-8)
    close(fit.std_errors, np.sqrt(np.diag(np.linalg.inv(info))), 1e-7)


def test_multinomial_acm_with_two_states_is_the_binomial_glarma():
    # eta_t = c + a e_{t-1} + b eta_{t-1} is W_t = c / (1 - b) + Z_t with
    # phi = b and theta = a - b
    y = series("binary")
    r = R["glarma_identity_point"]
    beta, phi, theta = r["delta"]
    W = counts.kernel("glarma")(
        y,
        np.full(y.size, beta),
        np.array([phi]),
        np.array([1]),
        np.array([theta]),
        np.array([1]),
        2,
        2,
        1.0,
        np.ones(y.size),
    )
    ll = counts.log_density(
        y, 1 / (1 + np.exp(-W)), "binomial", 1.0, np.ones(y.size)
    ).sum()
    close(ll, r["loglik"], 1e-10)
    acm = sp.multinomial_acm(y, base=0)
    gl = sp.glarma(y, family="binomial", ar=1, ma=1, residuals="identity")
    close(acm.log_likelihood, gl.log_likelihood, 1e-10)
    c, a, b = acm.params
    close([c / (1 - b), b, a - b], gl.params, 1e-6)
    assert acm.log_likelihood >= ll


def test_references_were_recorded_with_versions():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert set(R["versions"]) >= {"TSA", "NTS", "tsDyn", "sstvars", "glarma"}
    assert STATA["version"][0] == 18
