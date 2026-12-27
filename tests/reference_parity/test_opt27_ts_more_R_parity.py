"""Priors, starting rules and search settings of time-series functions that no
comparison had used, against R (``_fixtures/_generate_opt27_ts_more.R``: KFAS,
bvartools and vars run as black boxes), and equalities with calls that are
compared elsewhere.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _bvar_priors, _bvar_ssvs_sv

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_more.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")
AT = [0, 4, 239]


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


# -- drifting coefficients -----------------------------------------------------------
def test_error_covariance_that_is_given_matches_kfas():
    """Without forgetting the filter is a regression with known errors."""
    ref = R["sigma0"]
    data = pd.read_csv(FIX / "tvp_var.csv")
    kw = dict(lags=1, method="forgetting", lam=1.0, kappa=1.0, C0=ref["C0"])
    fit = sp.tvp_var(data, sigma0=ref["S0"], **kw)
    close(fit.loglik, ref["loglik"], 1e-11)
    close(fit.coef_filtered[-1], ref["coef"])
    close(fit.se_filtered[-1], ref["se"])
    close(fit.coef_filtered[59], ref["mid"])
    close(fit.sigma, ref["S0"], 1e-14)


def _sv(**kw):
    data = pd.read_csv(FIX / "tvp_var_sv.csv")
    data["when"] = np.arange(len(data)) + 1900
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.tvp_var_sv(
            kw.pop("order", lambda d: d)(data),
            ["x", "z"],
            lags=1,
            training=40,
            draws=20,
            burnin=5,
            seed=1,
            **kw,
        )


def test_multiples_of_the_training_sample_priors():
    """The least squares quantities are those of ``vars::VAR`` and ``lm``, the
    multiples those of the definition of the prior."""
    ref, k = R["training"], dict(k_B=3, k_A=5, k_sig=2, k_Q=0.02, k_S=0.3, k_W=0.04)
    prior = _sv(**k).model_info["prior"]
    # vars puts the constant first in the covariance, ours last
    V = np.array(ref["vcov"])[np.ix_([1, 2, 0, 4, 5, 3], [1, 2, 0, 4, 5, 3])]
    close(prior["b0"], np.r_[ref["b"]["x"], ref["b"]["z"]])
    close(prior["b0_var"], 3 * V)
    close(prior["Q_scale"], 0.02**2 * 40 * V)
    close(prior["a0"], ref["a"])
    close(prior["a0_var"], 5 * ref["va"])
    close(prior["S_scale"], 0.3**2 * 2 * ref["va"])
    sd = [np.sqrt(ref["sigma"][0][0]), ref["sd2"]]
    close(prior["logsig0"], np.log(sd), 1e-9, 1e-12)
    close(prior["logsig0_var"], 2 * np.eye(2))
    close(prior["W_scale"], 0.04**2 * 3 * np.eye(2))
    assert [float(np.ravel(prior[v])[0]) for v in ("Q_df", "S_df", "W_df")] == [
        40,
        2,
        3,
    ]


def test_rows_out_of_order_and_tries_per_sweep():
    a = _sv()
    b = _sv(order=lambda d: d.sample(frac=1, random_state=3), time="when")
    close(a.coef_draws, b.coef_draws, 0)
    assert list(b.index[:2]) == [1940, 1941]
    # no path is rejected without stationary=True
    close(_sv(max_tries=3).coef_draws, a.coef_draws, 0)


def test_spike_and_slab_in_units_of_the_standard_errors_match_bvartools():
    """``ssvs_prior(semiautomatic = )``. bvartools applies it to the constant
    too, ours keeps the constant in with the wide prior."""
    ref = R["ssvs"]
    kw = dict(lags=2, prior="ssvs", draws=20, burnin=5, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bvar(D[["y1", "y2"]], ssvs_scales=(0.05, 20), ssvs_prob=0.3, **kw)
        cov = sp.bvar(D[["y1", "y2"]], ssvs_covariance=True, ssvs_prob=0.3, **kw)
    got = fit.prior_params["ssvs"]
    close(got["s0"], ref["tau0"])
    close(got["s1"], ref["tau1"])
    assert (got["prob"][:-1] == 0.3).all() and (got["prob"][-1] == 1).all()
    assert (fit.inclusion.iloc[-1] == 1).all()
    assert cov.prior_params["iw"] is None
    assert cov.covariance_inclusion.notna().sum().sum() == 1


class _Fixed:
    """A generator without noise: the draws are the conditional means."""

    def __init__(self, u=0.5):
        self.u = u

    def standard_normal(self, size=None):
        return np.zeros(size)

    def random(self, size=None):
        return np.broadcast_to(self.u, size)

    def gamma(self, shape, *_):
        return shape


def test_conditional_means_and_inclusion_probabilities_of_the_bvar_priors(monkeypatch):
    ref = R["bvar"]
    v0, S = np.array(ref["v0"]), np.array(ref["S"])
    seen = {}
    real = _bvar_priors.independent_nw_gibbs

    def keep(Y, X, b0, v, *rest):
        seen["args"] = (Y, X, b0, v)
        return real(Y, X, b0, v, *rest)

    monkeypatch.setattr(_bvar_priors, "independent_nw_gibbs", keep)
    kw = dict(prior="normal-wishart", prior_mean=0.0, draws=20, burnin=5, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.bvar(D[["y1", "y2"]], lags=1, coef_prior_var=v0, **kw)
    monkeypatch.setattr(_bvar_priors, "rinvwishart", lambda rng, df, scale: scale)
    out = real(*seen["args"], 4.0, S, 1, 0, _Fixed(), start_sigma=S)
    close(np.ravel(out["coef"][0], order="F"), ref["mean"])
    # drawn in when the uniform number is below the probability
    dev, p = np.array(ref["dev"]), np.array(ref["prob"])
    par = (dev, np.full(4, 0.04), np.full(4, 0.8), np.full(4, 0.3))
    assert _bvar_ssvs_sv.ssvs_indicators(_Fixed(p * (1 - 1e-9)), *par).all()
    assert not _bvar_ssvs_sv.ssvs_indicators(_Fixed(p * (1 + 1e-9)), *par).any()


def test_conditionals_of_the_factor_of_the_precision_matrix():
    """Two equations, ``Sigma^-1 = P P'`` with P upper triangular: with the
    sums of squares S the density is ``|P|^n exp(-tr(P' S P) / 2)``, so that
    p12 given p22 is normal and the squared diagonal gamma; the squares are put
    together here."""
    S, n, tau2 = np.array([[90.0, 25.0], [25.0, 70.0]]), 120, 0.36
    P = _bvar_ssvs_sv.ssvs_precision(_Fixed(), S, n, np.full((2, 2), tau2))
    shape = 0.01 + n / 2
    close(P[0, 0] ** 2, shape / (0.01 + 90 / 2))
    left = 70 - 25**2 / (90 + 1 / tau2)
    close(P[1, 1] ** 2, shape / (0.01 + left / 2))
    close(P[0, 1], -P[1, 1] * 25 / (90 + 1 / tau2))

    # the same from the density itself, as a function of (p12, p22)
    def logpdf(p12, p22):
        Q = np.array([[1.0, p12], [0.0, p22]])
        prior = -0.5 * p12**2 / tau2 + (2 * 0.01 - 1) * np.log(p22) - 0.01 * p22**2
        return n * np.log(p22) - 0.5 * np.trace(Q.T @ S @ Q) + prior

    def ours(p12, p22):  # normal times gamma of the square
        prec = 90 + 1 / tau2
        out = -0.5 * prec * (p12 + p22 * 25 / prec) ** 2
        return out + (2 * shape - 1) * np.log(p22) - (0.01 + left / 2) * p22**2

    a, b = (0.1, 0.8), (-0.4, 1.3)
    close(logpdf(*a) - logpdf(*b), ours(*a) - ours(*b))


# -- state space ----------------------------------------------------------------------------
ARMA = dict(F=[[0.6, 0.2], [1, 0]], G=[[1, 0.3]], Q=[[0.9, 0], [0, 0]], R=0.4)


def test_stationary_start_matches_kfas():
    ref = R["stationary"]
    for init in ("stationary", "auto"):
        out = sp.kalman_filter(D["y3"], init=init, smooth=True, **ARMA)
        close(out.loglik, ref["loglik"])
        close(np.asarray(out.filtered_state)[AT], ref["filtered"], 1e-9, 1e-12)
        close(np.asarray(out.smoothed_state)[AT], ref["smoothed"], 1e-9, 1e-12)
    kw = dict(state_names=["now", "before"], init="stationary")
    fit = sp.statespace(
        D["y3"],
        lambda th: {**ARMA, "R": np.exp(th[0])},
        [np.log(0.4)],
        transform=lambda th: {"sigma2": np.exp(th[0])},
        **kw,
    )
    auto = sp.statespace(
        D["y3"], lambda th: {**ARMA, "R": np.exp(th[0])}, [np.log(0.4)]
    )
    close(fit.log_likelihood, auto.log_likelihood, 1e-13)
    close(fit.transformed.loc["sigma2"].iloc[0], np.exp(fit.params.iloc[0]), 1e-12)


@pytest.mark.parametrize("key, kappa", [("k4", 1e4), ("k6", 1e6)])
def test_width_of_the_approximate_diffuse_start_matches_kfas(key, kappa):
    ref = R["wide"][key]
    kw = dict(F=1.0, G=1.0, Q=4.0, R=25.0)
    out = sp.kalman_filter(D["q"], init="diffuse", kappa=kappa, smooth=True, **kw)
    close(out.loglik, ref["loglik"])
    close(np.asarray(out.smoothed_state).ravel()[AT], ref["smoothed"])
    close(np.asarray(out.filtered_state).ravel()[AT], ref["filtered"])


# -- the same number by another call -----------------------------------------------------------
def test_reflected_bootstrap_band_is_the_percentile_band_turned_round():
    """``hall`` is ``2 b - q``; the quantiles are of the same replicates."""
    fit = sp.var(D, ["y1", "y2"], lags=1)
    kw = dict(periods=4, ci="bootstrap", reps=60, seed=3)
    out = {b: sp.irf(fit, boot=b, **kw) for b in ("efron", "hall")}
    e, h = out["efron"], out["hall"]
    for pair, point in e["irf"].items():
        b = np.asarray(point)
        close(h["irf"][pair], b, 0)
        close(h["lower"][pair], 2 * b - e["upper"][pair], 1e-12, 1e-13)
        close(h["upper"][pair], 2 * b - e["lower"][pair], 1e-12, 1e-13)


def test_sign_restrictions_hold_up_to_the_horizon():
    """With ``alpha`` at zero the band is the range of the kept rotations."""
    fit = sp.var(D, ["y1", "y2"], lags=1)
    kw = dict(sign={"swing": {"y1": "+", "y2": "-"}}, seed=2, alpha=1e-12)
    reach = {}
    for horizon in (0, 3):
        path = sp.svar(fit, sign_horizon=horizon, n_draws=300, **kw).irf(3)
        path = path[path["shock"] == "swing"].set_index("response")
        low, high = path.loc["y1", "lower"], path.loc["y2", "upper"]
        kept = (low > 0).to_numpy() & (high < 0).to_numpy()
        assert kept[: horizon + 1].all()
        reach[horizon] = kept.all()
    # the later periods bind: without them some rotation breaks a sign
    assert reach == {0: False, 3: True}
    with pytest.warns(UserWarning):
        few = sp.svar(fit, sign_horizon=3, n_draws=5000, max_tries=600, **kw)
    assert few.n_accepted < 5000 and few.n_tried >= 600


def test_middle_out_from_history_is_top_down_below_the_middle():
    bottom = 5 + np.abs(D[["y1", "y2", "y3", "x1"]].to_numpy()[:30])
    S = pd.DataFrame(
        [[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1], *np.eye(4)],
        index=["T", "A", "B", "a1", "a2", "b1", "b2"],
        columns=["a1", "a2", "b1", "b2"],
    )
    hist = pd.DataFrame(bottom @ S.T.to_numpy(), columns=S.index)
    base = hist.iloc[-2:].reset_index(drop=True) * [1.1, 0.9, 1.2, 1, 1.05, 1, 0.95]
    out = sp.reconcile(
        base, S, method="middle_out", history=hist, middle=["A", "B"]
    ).forecasts
    close(out[["A", "B"]], base[["A", "B"]], 1e-12)
    for top, low in (("A", ["a1", "a2"]), ("B", ["b1", "b2"])):
        part = S.loc[[top, *low], low]
        one = sp.reconcile(
            base[[top, *low]], part, method="top_down", history=hist[[top, *low]]
        ).forecasts
        close(out[low], one[low], 1e-12)


def test_names_labels_and_aliases():
    TS = pd.read_csv(FIX / "var_dynamic_data.csv")
    v = ["p", "q", "r"]
    for long, short in (("constant", "c"), ("none", "n"), ("trend", "ct")):
        close(
            sp.johansen(TS, v, trend=long).test_stats,
            sp.johansen(TS, v, trend=short).test_stats,
            0,
        )
    close(
        sp.garch(100 * D["r1"], in_mean="variance").params,
        sp.garch(100 * D["r1"], in_mean=True).params,
        0,
    )
    x, y = D["x1"], D["y1"]
    kw = dict(lags=5, prewhiten="ar")
    a, b = (sp.xcorr(x, y, ar_method=m, **kw) for m in ("yw", "yule-walker"))
    for k, val in a.__dict__.items():
        if isinstance(val, (pd.Series, pd.DataFrame)):
            pd.testing.assert_frame_equal(
                pd.DataFrame(val), pd.DataFrame(getattr(b, k))
            )
    phi, sig = [[0.5, 0.1], [0.0, 0.3]], np.eye(2)
    named = sp.var_autocov(phi, sig, lags=2, names=["a", "b"])
    plain = sp.var_autocov(phi, sig, lags=2)
    assert list(named[1].columns) == ["a", "b"]
    close(named[1], plain[1], 0)


def test_long_run_covariance_options_of_cointreg():
    """Prewhitened, the long-run variance and the standard errors are Stata's
    (``vlag(1)``, single precision). Its coefficients are not compared: its
    one-sided covariance is not the sum of the autocovariances of the fitted
    VAR (test_cointreg.py checks ours against that sum)."""
    data = pd.read_csv(FIX / "cointreg_data.csv")
    S = pd.read_csv(FIX / "cointreg_stata.csv", sep=";")
    S = S[S["case"].str.contains("vlag")].set_index("term")
    call = lambda **kw: sp.cointreg(data, "y", ["x1", "x2"], **kw)  # noqa: E731
    fit = call(kernel="parzen", bandwidth=6, prewhite=1, df_adjust=False)
    names = ["x1", "x2", "Intercept"]
    close(fit.std_errors[names], S.loc[["x1", "x2", "_cons"], "se"], 2e-7)
    close(fit.long_run["lrse"], S["lrse"].iloc[0], 2e-7)
    # 'rule' is the integer number of lags plus one
    n = np.floor(4 * (len(data) / 100) ** (2 / 9)) + 1
    close(call(bandwidth="rule").params, call(bandwidth=n).params, 0)
    close(call(bandwidth="rule").std_errors, call(bandwidth=n).std_errors, 0)


def test_structural_vec_scoring_limit():
    TS = pd.read_csv(FIX / "var_dynamic_data.csv")
    ec = sp.vec(TS, ["p", "q", "r"], lags=1, rank=1)
    short = np.array([[np.nan, 0, 0], [np.nan, np.nan, 0], [np.nan] * 3])
    one = sp.svec(ec, short_run=short, shock_names=["a", "b", "c"])
    two = sp.svec(ec, short_run=short, maxiter=5000)
    close(one.short_run, two.short_run, 1e-9, 1e-12)
    assert list(one.short_run.columns) == ["a", "b", "c"]


# -- calls that use another function's comparison ----------------------------------------------
def test_midas_from_starting_values_that_are_given():
    """The default search is compared with midasr in test_midas_parity.py."""
    rng = np.random.default_rng(4)
    x = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"x_{j}" for j in range(6)])
    w = np.exp(0.3 * np.arange(6) - 0.1 * np.arange(6) ** 2)
    d = x.assign(y=1 + 2 * x.to_numpy() @ (w / w.sum()) + 0.3 * rng.normal(size=150))
    fit = sp.midas(d, "y", {"x": list(x)})
    for start in ([1.0, 0.0, 0.0], [3.0, 0.5, -0.2]):
        one = sp.midas(d, "y", {"x": list(x)}, start={"x": start})
        close(one.params, fit.params, 1e-6)
        close(one.ssr, fit.ssr, 1e-12)


def test_words_for_the_default_and_a_prior_that_has_no_place():
    """``vce=None`` of the panel VAR is compared with ``xtreg, fe`` in
    test_panel_var_fe_parity.py."""
    data = pd.read_csv(FIX / "panel_ec_data.csv")
    kw = dict(method="fe")
    a = sp.panel_var(data, ["y1", "y2"], "id", "t", vce="nonrobust", **kw)
    b = sp.panel_var(data, ["y1", "y2"], "id", "t", **kw)
    close(a.std_errors, b.std_errors, 0)
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.bvar(D[["y1", "y2"]], lags=1, coef_prior_var=10.0)
    y = ["y1", "y2"]
    kw = dict(lags=1, prior="normal-wishart", draws=20, burnin=5, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = sp.bvar(D[y], coef_prior_var=[1.0, 2.0, 50.0], **kw)
        full = sp.bvar(D[y], coef_prior_var=np.outer([1.0, 2.0, 50.0], [1, 1]), **kw)
    close(rows.coef, full.coef, 0)
