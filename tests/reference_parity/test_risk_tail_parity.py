"""Risk measures, tail index, extremal index, rolling forecasts, backtests and
distribution ranking against R.

``_fixtures/_generate_risk_tail_R.R`` runs evir, evd, ReIns, texmex,
PerformanceAnalytics, rugarch, GAS and ghyp on ``risk_tail_returns.csv`` (900
GARCH returns with t(5) shocks, written once by
``_generate_risk_tail_data.py``) and freezes the numbers in
``risk_tail_R.json``. Nothing here calls R.

Conventions the numbers depend on (each is pinned below):

* PerformanceAnalytics' Gaussian VaR / ES use the standard deviation with
  divisor ``n`` (``ddof=0``); ``sp.value_at_risk`` defaults to ``n - 1``.
* ReIns' Weissman quantile uses the plotting position ``(k + 1) / ((n + 1) p)``
  where ``sp.hill`` uses Weissman's ``k / (n p)``.
* evir's ``hill(option = "quantile")`` drops the non-positive observations
  and uses their count as ``n``.
* rugarch ``VaRTest`` reports ``floor(alpha n)`` expected violations; the
  likelihood ratios use ``alpha`` itself on both sides.
* rugarch's integrated GARCH filter starts the variance at ``mean(x^2)``.
* ghyp's ``"gauss"`` row evaluates the normal likelihood at the standard
  deviation with divisor ``n - 1``, which is not its maximum.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "risk_tail_R.json").read_text(encoding="utf-8"))
X = pd.read_csv(FIX / "risk_tail_returns.csv")["r"].to_numpy()  # 6 decimals
LOSS = -X
N = X.size
W = R["roll"]["window"]

# Closed-form quantities (order statistics, moments, counts): rounding only.
EXACT = 1e-12


def close(got, want, rtol):
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(want, float), rtol=rtol, atol=0
    )


# -- sp.value_at_risk ---------------------------------------------------------


@pytest.mark.parametrize("i, alpha", list(enumerate([0.01, 0.05, 0.95, 0.99])))
def test_historical_var_is_r_quantile_for_all_nine_types(i, alpha):
    got = [sp.value_at_risk(X, alpha, type=t).var for t in range(1, 10)]
    close(got, R["var"]["quantile"][i], EXACT)


@pytest.mark.parametrize("ref", R["var"]["pa"], ids=lambda r: f"p{r['p']}")
def test_var_es_match_performance_analytics(ref):
    alpha = 1.0 - ref["p"]
    hist = sp.value_at_risk(X, alpha)
    close([hist.var, hist.es], [ref["hist_var"], ref["hist_es"]], EXACT)
    norm = sp.value_at_risk(X, alpha, method="normal", ddof=0)
    close([norm.var, norm.es], [ref["norm_var"], ref["norm_es"]], EXACT)
    # the default divisor n - 1 rescales the deviation from the mean
    dflt = sp.value_at_risk(X, alpha, method="normal")
    scale = np.sqrt(N / (N - 1.0))
    close(dflt.var - X.mean(), scale * (ref["norm_var"] - X.mean()), EXACT)
    close(dflt.es - X.mean(), scale * (ref["norm_es"] - X.mean()), EXACT)


def test_gpd_var_es_match_evir_riskmeasures():
    ref = R["var"]["gpd"]
    for p, var, es in zip(ref["p"], ref["var"], ref["es"]):
        up = sp.value_at_risk(LOSS, p, method="gpd", threshold=ref["threshold"])
        # two optimisers on the same likelihood (evir: Nelder-Mead, reltol
        # 1e-15); the parameters agree to 5e-7, the tail measures to 3e-8
        close([up.fit.xi, up.fit.beta], [ref["xi"], ref["beta"]], 2e-6)
        close([up.var, up.es], [var, es], 1e-6)
        low = sp.value_at_risk(X, 1 - p, method="gpd", threshold=-ref["threshold"])
        close([-low.var, -low.es], [var, es], 1e-6)


def test_student_t_var_es_match_ghyp():
    ref = R["compare"]
    j = ref["all_names"].index("Symm t")
    got = sp.value_at_risk(X, 0.01, method="t")
    # maximum-likelihood fits by two optimisers; observed 1e-8 and 9e-8
    close([got.var, got.es], [ref["var01"][j], ref["es01"][j]], 1e-6)


# -- sp.hill ------------------------------------------------------------------


def test_hill_matches_evir():
    ref = R["hill"]["evir"]
    res = sp.hill(LOSS, k=ref["k"], convention="evir")
    close(res.table["xi"], ref["xi"], EXACT)
    close(res.table["alpha"], ref["alpha"], EXACT)


def test_weissman_quantile_matches_evir_on_the_positive_losses():
    # evir::hill keeps the positive observations only, so its quantile is
    # that of the positive losses (n = 418 here), not of the whole series
    ref = R["hill"]["evir"]
    positive = LOSS[LOSS > 0]
    res = sp.hill(positive, k=ref["quantile_k"], convention="evir", p=0.99)
    close(res.table["quantile"], ref["quantile"], EXACT)


def test_hill_and_weissman_quantile_match_reins():
    ref = R["hill"]["reins"]
    a = np.abs(X)
    a = a[a > 0]
    assert a.size == ref["n"]
    k = np.asarray(ref["k"])
    res = sp.hill(a, k=k, p=0.99)
    close(res.table["xi"], ref["xi"], EXACT)
    # ReIns: X(k+1) ((k + 1) / ((n + 1) p))^xi; sp.hill: X(k+1) (k / (n p))^xi
    position = (k + 1.0) * a.size / ((a.size + 1.0) * k)
    close(res.table["quantile"] * position ** res.table["xi"], ref["quantile"], EXACT)
    close(res.table["se"], np.asarray(ref["xi"]) / np.sqrt(k), EXACT)


# -- sp.extremal_index --------------------------------------------------------


@pytest.mark.parametrize("ref", R["exi"]["evd"], ids=lambda r: f"u{r['u']}")
@pytest.mark.parametrize("series, key", [(LOSS, "upper"), (X, "gains")])
def test_extremal_index_matches_evd(ref, series, key):
    got = [sp.extremal_index(series, ref["u"], method="intervals").theta]
    got += [
        sp.extremal_index(series, ref["u"], method="runs", run_length=r).theta
        for r in range(1, 5)
    ]
    close(got, ref[key], EXACT)
    if key == "upper":  # the lower tail of the returns is the same question
        low = sp.extremal_index(X, -ref["u"], tail="lower").theta
        close(low, ref[key][0], EXACT)


def test_intervals_estimator_matches_texmex():
    got = [sp.extremal_index(LOSS, u).theta for u in (0.010, 0.015, 0.020)]
    close(got, R["exi"]["texmex"], EXACT)


def test_blocks_estimator_matches_evir_exindex():
    ref = R["exi"]["evir"]
    assert len(ref["N"]) >= 30
    for n_exc, k_hit, un, theta in zip(ref["N"], ref["K"], ref["un"], ref["theta"]):
        res = sp.extremal_index(LOSS, un, method="blocks", block=ref["block"])
        assert (res.n_exceed, res.n_blocks_exceed) == (n_exc, k_hit)
        close(res.theta, theta, EXACT)


# -- sp.rolling_var -----------------------------------------------------------


@pytest.mark.parametrize("key, alpha", [("p95", 0.05), ("p99", 0.01)])
def test_rolling_historical_and_normal_match_performance_analytics(key, alpha):
    ref = R["roll"][key]
    hist = sp.rolling_var(X, W, alpha).forecasts
    close(hist["var"], ref["hist_var"], EXACT)
    close(hist["es"], ref["hist_es"], EXACT)
    norm = sp.rolling_var(X, W, alpha, method="normal", ddof=0).forecasts
    # a moving standard deviation: 1e-10 leaves room for the summation order
    close(norm["var"], ref["norm_var"], 1e-10)
    close(norm["es"], ref["norm_es"], 1e-10)
    np.testing.assert_array_equal(hist["return"], X[W:])


def test_rolling_ewma_matches_rugarch_igarch_filter():
    ref = R["roll"]["ewma"]
    res = sp.rolling_var(X, W, 0.05, method="ewma", lam=ref["lam"], init=ref["init"])
    close(ref["init"], np.mean(X**2), EXACT)
    # a 900-step recursion in two languages; observed 7e-11
    close(res.forecasts["sigma"], ref["sigma"], 1e-9)
    close(res.forecasts["var"], ref["var05"], 1e-9)
    close(res.forecasts["es"], ref["es05"], 1e-9)


def test_rolling_danielsson_rules():
    ref = R["roll"]["definition"]
    hs = sp.rolling_var(X, W, 0.05, type=1, es_rule="order").forecasts
    close(hs["var"], ref["hs_type1_var"], EXACT)
    close(hs["es"], ref["hs_order_es"], EXACT)
    zero = sp.rolling_var(X, W, 0.05, method="normal", zero_mean=True).forecasts
    close(zero["var"], ref["normal0_var"], 1e-10)
    close(zero["es"], ref["normal0_es"], 1e-10)


# -- sp.var_backtest ----------------------------------------------------------

FORECASTS = {
    "hist05": lambda: (X[W:], R["roll"]["p95"]["hist_var"]),
    "norm05": lambda: (X[W:], R["roll"]["p95"]["norm_var"]),
    "hist01": lambda: (X[W:], R["roll"]["p99"]["hist_var"]),
    "norm01": lambda: (X[W:], R["roll"]["p99"]["norm_var"]),
    "ewma05": lambda: (X[W:], R["roll"]["ewma"]["var05"]),
    "const05": lambda: (X, -0.017),
    "const01": lambda: (X, -0.03),
}


@pytest.mark.parametrize("name", list(FORECASTS))
def test_var_backtest_matches_rugarch_and_gas(name):
    ref = R["backtest"][name]
    actual, var = FORECASTS[name]()
    bt = sp.var_backtest(actual, var, ref["alpha"])
    assert bt.n_violations == ref["actual"]
    assert np.floor(bt.expected_violations) == ref["expected"]
    # likelihood ratios of counts: differences of logs of order 1e2 lose
    # about three digits, hence 1e-10 and not 1e-13
    close([bt.lr_uc, bt.lr_cc], [ref["uc"], ref["cc"]], 1e-10)
    close([bt.p_uc, bt.p_cc], [ref["uc_p"], ref["cc_p"]], 1e-10)
    close([bt.lr_uc, bt.lr_cc], [ref["gas_uc"], ref["gas_cc"]], 1e-10)
    close([bt.p_uc, bt.p_cc], [ref["gas_uc_p"], ref["gas_cc_p"]], 1e-10)
    close(bt.violation_ratio, ref["gas_ae"], EXACT)
    close(bt.lr_ind, bt.lr_cc - bt.lr_uc, EXACT)


def test_normalised_expected_shortfall():
    ref = R["backtest"]["ewma05"]
    ewma = R["roll"]["ewma"]
    bt = sp.var_backtest(X[W:], ewma["var05"], 0.05, es=ewma["es05"])
    close(bt.nes, ref["nes"], EXACT)


# -- sp.compare_distributions -------------------------------------------------

NAMES = {
    ("NIG", True): "nig (symmetric)",
    ("NIG", False): "nig",
    ("hyp", True): "hyp (symmetric)",
    ("hyp", False): "hyp",
    ("VG", True): "vg (symmetric)",
    ("VG", False): "vg",
    ("ghyp", True): "ghyp (symmetric)",
    ("ghyp", False): "ghyp",
    ("t", True): "t",
}


@pytest.fixture(scope="module")
def comparison():
    return sp.compare_distributions(
        X, dists=("normal", "t", "hyp", "nig", "vg", "ghyp"), symmetric=True
    )


def test_compare_distributions_matches_ghyp_stepaic(comparison):
    ref = R["compare"]
    table = comparison.table.set_index("dist")
    for model, sym, llh, aic in zip(
        ref["model"], ref["symmetric"], ref["llh"], ref["aic"]
    ):
        if (model, sym) not in NAMES:
            continue  # ghyp's skewed t and its "gauss" row, see below
        row = table.loc[NAMES[(model, sym)]]
        # maximised log-likelihoods of about 2838; the two optimisers reach
        # the same maximum to 6e-10 absolute (2e-13 relative)
        close([row["loglik"], row["aic"]], [llh, aic], 1e-10)
    assert all(ref["converged"])
    # same ranking over the models both sides fit
    ours = [d for d in comparison.table["dist"] if d != "normal"]
    theirs = [
        NAMES[(m, s)] for m, s in zip(ref["model"], ref["symmetric"]) if (m, s) in NAMES
    ]
    assert ours == theirs
    assert comparison.best == NAMES[(ref["best"], ref["best_symmetric"])]


def test_compare_distributions_tail_measures_match_ghyp():
    ref = R["compare"]
    labels = {
        "Asymm hyp": "hyp",
        "Asymm NIG": "nig",
        "Symm hyp": "hyp (symmetric)",
        "Symm NIG": "nig (symmetric)",
        "Symm t": "t",
    }
    res = sp.compare_distributions(
        X, dists=("t", "hyp", "nig"), symmetric=True, alpha=0.01
    )
    table = res.table.set_index("dist")
    for name, var, es in zip(ref["all_names"], ref["var01"], ref["es01"]):
        if name not in labels:
            continue
        row = table.loc[labels[name]]
        # quantile and tail mean at the two maximisers (ghyp::qghyp and
        # ESghyp); the likelihood is flat near its maximum, so the
        # parameters and these functions of them agree to about 1e-6
        # (observed: at most 1.1e-6) where the likelihood agrees to 1e-13
        close([row["var_0.01"], row["es_0.01"]], [var, es], 5e-6)


def test_normal_row_is_the_maximum_and_ghyp_gauss_is_not(comparison):
    ref = R["compare"]
    j = ref["model"].index("gauss")
    row = comparison.table.set_index("dist").loc["normal"]
    at_ml = stats.norm.logpdf(X, X.mean(), X.std(ddof=0)).sum()
    at_unbiased = stats.norm.logpdf(X, X.mean(), X.std(ddof=1)).sum()
    close(row["loglik"], at_ml, EXACT)
    close(ref["llh"][j], at_unbiased, EXACT)
