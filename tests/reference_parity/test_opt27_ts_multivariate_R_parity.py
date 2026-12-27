"""Options of the multivariate time-series functions that no comparison had
used, against R (``_fixtures/_generate_opt27_ts_multivariate.R``: MTS, urca,
KFAS, midasr, nnet and vars run as black boxes) and Stata 18
(``_fixtures/_generate_opt27_ts_Stata.do``: ``mgarch ccc``, ``estat sbsingle``,
``estat sbknown``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_fit
from statspai.timeseries import _varma_core as core

from ._exact_derivs import hessian, maximise, newton_steps

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_multivariate.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")
M = pd.read_csv(FIX / "mts_varma_data.csv")
MG = pd.read_csv(FIX / "mgarch_data.csv")
STATA = pd.read_csv(FIX / "opt27_ts_Stata.csv", skipinitialspace=True)


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def stata(case, kind):
    s = STATA[(STATA["case"] == case) & (STATA["kind"] == kind)]
    return s.set_index("name")["value"].astype(float)


def _our_name_ccc(name):
    if name.startswith("/corr"):
        return "rho[r3,r1]"
    eq, term = name.split(":")
    if not eq.startswith("ARCH_"):
        return f"{eq}:mu"
    terms = {"L.arch": "alpha[1]", "L.garch": "beta[1]", "L2.garch": "beta[2]"}
    return f"{eq[5:]}:{terms.get(term, 'omega')}"


# -- vector ARMA --------------------------------------------------------------------
SCM = dict(scm=[(1, 0), (0, 1), (1, 1)], startup="recursive")


def test_scalar_components_normalised_on_other_series():
    """``SCMfit(Tdx = c(2, 1, 3))``. Its search has box bounds and ends 107 below
    the maximum, so the likelihood function is compared at its estimates; which
    weight is one does not change the maximum."""
    ref, names = R["scm"], ["u1", "u2", "u3"]
    fit = sp.varma(M, names, scm_pivots=["u2", "u1", "u3"], **SCM)
    assert fit.n_params == len(ref["coef"])
    reduced = fit._spec.reduced(np.array(ref["coef"], float))
    e = core.innovations(reduced, M[names].to_numpy(), 1, None)[1:]
    close(core.concentrated(e, 3)[0], ref["loglik"], 1e-12)
    usual = sp.varma(M[names], **SCM)
    close(fit.log_likelihood, usual.log_likelihood, 1e-12)
    close(
        sp.varma(M[names], scm_pivots=[1, 0, 2], **SCM).params, fit.params, rtol=1e-12
    )


def test_varma_starting_values_and_stopping_rule():
    kw = dict(p=1, q=1, startup="recursive")
    fit = sp.varma(M, ["y1", "y2"], **kw)
    near = dict(zip(fit.params.index, fit.params + 0.3 * fit.std_errors))
    for more in (dict(start=near), dict(maxiter=1000, tol=1e-18)):
        close(sp.varma(M, ["y1", "y2"], **more, **kw).params, fit.params, 1e-7)
    # tol is the rise of the log likelihood that is still to come
    loose = sp.varma(M, ["y1", "y2"], tol=1e-8, **kw)
    close(loose.log_likelihood, fit.log_likelihood, 0, 1e-8)


def test_regression_with_var_errors_without_an_intercept():
    ref = R["regts"]
    y, x = ["w1", "w2"], ["x1", "x2"]
    fit = sp.reg_var_errors(M, y, x, lags=2, intercept=False)
    assert fit.n_obs == ref["n"]
    assert 0 <= fit.log_likelihood - ref["loglik"] < 1e-7
    ours = np.hstack([fit.coef, fit.ar[1], fit.ar[2]])
    theirs = np.hstack([ref["beta"], ref["Phi"]])
    # nlminb stops at 1e-8 of the likelihood, about 1e-5 in the coefficients:
    # Newton steps on the common likelihood lead from its estimates to ours
    assert np.abs(ours - theirs).max() < 1e-5
    Y, X = M[y].to_numpy(), M[x].to_numpy()

    def loglik(v):
        v = v.reshape(2, 6)
        u = Y - X @ v[:, :2].T
        e = u[2:] - u[1:-1] @ v[:, 2:4].T - u[:-2] @ v[:, 4:6].T
        S, n = e.T @ e / len(e), len(e)
        det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        return -0.5 * n * (np.log(det) + 2 * np.log(2 * np.pi) + 2)

    close(loglik(theirs.ravel()), ref["loglik"], 1e-12)
    close(ours, maximise(loglik, theirs.ravel()), 0, 1e-8)
    for more in (dict(tol=1e-14), dict(maxiter=5000, tol=1e-8)):
        other = sp.reg_var_errors(M, y, x, lags=2, intercept=False, **more)
        close(other.params, fit.params, 1e-5)
        close(other.log_likelihood, fit.log_likelihood, 1e-11)


def test_order_tools_use_the_columns_that_are_named():
    names = ["u1", "u2", "u3"]
    a, b = sp.scm_order(M, names), sp.scm_order(M[names])
    close(a.counts, b.counts, 0)
    a, b = sp.kronecker_index(M, names), sp.kronecker_index(M[names])
    assert a.index == b.index
    a, b = sp.eccm(M, names), sp.eccm(M[names])
    close(a.pvalues, b.pvalues, 0)
    H = np.c_[[1, 1, 1, 0], [0, 0, 1, 1]]
    five = ["y1", "u2", "y3", "w1"]
    a = sp.constrained_factor(M, H, variables=five)
    b = sp.constrained_factor(M[five], H)
    close(a.omega, b.omega, 0)
    model = sp.varma(M[["y1", "y2"]], p=1)
    gap = M.copy()
    gap.loc[49, ["y1", "y2"]] = np.nan
    a = sp.varma_impute(gap, model, ["y1", "y2"]).estimates["estimate"]
    b = sp.varma_impute(gap[["y1", "y2"]], model).estimates["estimate"]
    close(a, b, 0)


# -- volatility -----------------------------------------------------------------------
def test_cholesky_volatility_from_another_window():
    ref = R["chol"]
    fit = sp.mgarch(MG, y=["r1", "r2", "r3"], model="cholesky", window=50)
    assert fit.n_obs == ref["k"] == ref["n"]
    ours = fit.extra["components"].to_numpy()[np.array(ref["rows"]) - 1]
    close(ours, ref["bt"], 1e-12)


def _slope(model, theta, h=1e-3):
    """Fourth-order central differences of the log likelihood."""
    out = []
    for step in h * np.diag(np.maximum(np.abs(theta), 1e-2)):
        ll = [float(np.sum(model.terms(theta + k * step))) for k in (-2, -1, 1, 2)]
        out.append((ll[0] - 8 * ll[1] + 8 * ll[2] - ll[3]) / (12 * step.sum()))
    return np.array(out)


def test_constant_correlation_with_two_lagged_variances_matches_stata(monkeypatch):
    """As in test_mgarch_stata_parity.py: the log likelihood at Stata's
    estimates is its e(ll), and Newton steps from there end at ours. The
    standard errors in e(V) come from one-step numerical derivatives; the two
    lagged variances are nearly collinear, which magnifies their error."""
    kw = dict(y=["r1", "r3"], model="ccc", p=2, estimation="ml")
    fit = sp.mgarch(MG, **kw)
    b, se = (stata("ccc_garch2", k).rename(_our_name_ccc) for k in ("b", "se"))
    hold = {}

    def stay(model, max_starts=3):
        theta = b[model.names].to_numpy()
        hold["model"] = model
        return {"theta": theta, "loglik": float(np.sum(model.terms(theta)))}

    with monkeypatch.context() as patch, warnings.catch_warnings():
        # Stata's point is not our maximum: the fit says "did not converge"
        warnings.simplefilter("ignore", RuntimeWarning)
        patch.setattr(_mgarch_fit, "maximize", stay)
        there, model = sp.mgarch(MG, **kw), hold["model"]
    assert set(b.index) == set(fit.params.index)
    close(there.log_likelihood, stata("ccc_garch2", "ll")["ll"], 1e-13)
    size = se[model.names].to_numpy()
    moved = newton_steps(model.terms, b[model.names].to_numpy(), model.scale, 2)
    ours = fit.params[model.names].to_numpy()
    assert np.abs((moved - ours) / size).max() < 1e-7
    close(there.std_errors[se.index], se, 4e-4)
    # differences of the likelihood extrapolated three times: ours are right
    at = b[model.names].to_numpy()
    info = -hessian(None, at, step=1e-2, grad=lambda th: _slope(model, th))
    close(there.std_errors[model.names], np.sqrt(np.diag(np.linalg.inv(info))), 1e-6)


def test_copula_with_skewed_margins_fits_garch_to_every_margin():
    """The margins are ``sp.garch(dist="skewt")``, compared with rugarch in
    test_garch_variants_gap_parity.py."""
    fit = sp.mgarch(MG, y=["r1", "r2"], model="copula", dist="skewt")
    for name in ("r1", "r2"):
        one = sp.garch(name, data=MG, dist="skewt")
        close(fit.params[[f"{name}:{k}" for k in one.params.index]], one.params, 1e-6)


# -- factors, priors, drifting coefficients -----------------------------------------------
def test_criteria_for_the_number_of_factors():
    """The Bai-Ng formulas on the eigenvalues of ``prcomp`` (composed in R)."""
    ref = R["apca"]
    squares = (D[["y1", "y2", "x1"]] ** 2 / [3, 5, 7]).add_suffix("2")
    v = ["y1", "y2", "y3", "x1", "x2", "r1", "r2", "r3"]
    X = D[v].join(squares)
    X = ((X - X.mean()) / X.std()).iloc[:60]
    names = list(X)
    fit = sp.asymptotic_pca(
        X.assign(other=np.arange(60.0) ** 2), variables=names, max_factors=4
    )
    close(fit.criteria.to_numpy().T, [ref[k] for k in ("ic1", "ic2", "ic3")], 1e-10)


def test_conjugate_prior_with_one_variance_per_row():
    """The normal-inverse-Wishart posterior, composed in R from matrix products."""
    ref = R["conjugate"]
    fit = sp.bvar(
        D[["y2", "y3"]],
        lags=2,
        prior="conjugate",
        prior_mean=0.0,
        coef_prior_var=ref["v0"],
        sigma_df=6,
        sigma_scale=0.7,
    )
    close(fit.coef, ref["coef"])
    close(fit.sigma, ref["sigma"])
    close(fit.coef_sd, ref["sd"])


def test_one_innovation_variance_per_equation_matches_kfas():
    """The likelihood is that of ``KFAS`` with the variance of the first state
    given; its maximum is searched with ``optim``."""
    ref = R["common"]
    data = pd.read_csv(FIX / "tvp_var.csv")
    fit = sp.tvp_var(data, lags=1, common=True, C0=ref["C0"])
    close(fit.log_likelihood, sum(e["loglik"] for e in ref["eq"]), 1e-11)
    for i, eq in enumerate(ref["eq"]):
        # optim() stops within 1e-8 of the likelihood: half its digits
        close(fit.variances.iloc[i, 0], eq["par"][0], 1e-6)
        assert np.ptp(fit.variances.iloc[i, 1:].to_numpy(dtype=float)) == 0
        close(fit.variances.iloc[i, 1], eq["par"][1], 1e-5, 1e-12)
        # smoothed coefficients, where the variances are within 1e-6
        close(fit.coef_smoothed[-1, i], eq["last"], 2e-6)
        close(fit.coef_smoothed[59, i], eq["mid"], 2e-6)


# -- cointegration rank and restrictions with exogenous columns -------------------------------
def test_johansen_restrictions_with_exogenous_columns():
    ref = R["johansen"]
    Z = pd.read_csv(FIX / "var_dynamic_data.csv").iloc[:120].reset_index(drop=True)
    Z = Z[["p", "q", "r"]].join(D[["x1", "x2"]])
    names, ex = ["p", "q", "r"], ["x1", "x2"]
    trace = sp.johansen(Z, names, lags=2, trend="c", exog=ex).test_stats
    close(trace, ref["trace"])
    kw = dict(rank=1, lags=2, exog=ex)
    for side, option in (
        ("beta", dict(beta=ref["H"])),
        ("alpha", dict(loading=ref["A"])),
    ):
        res = sp.johansen_lrtest(Z, names, **option, **kw)
        close([res.statistic, res.pvalue], [ref[side]["stat"], ref[side]["p"]], 1e-8)


# -- mixed frequencies, neural and global models -----------------------------------------------
def test_midas_lags_of_a_longer_series():
    ref = R["mls"]
    x = pd.read_csv(FIX / "dec20_ts2_high.csv")["x"]
    ours = sp.midas_lags(x, m=3, lags=5, n_low=ref["n_low"]).to_numpy()
    theirs = pd.DataFrame(ref["X"]).apply(pd.to_numeric, errors="coerce").to_numpy()
    # mls() blanks a row with any missing lag, ours keeps the lags it has
    keep = ~np.isnan(theirs).any(axis=1)
    assert keep.sum() == ref["n_low"] - 1
    close(ours[keep], theirs[keep], 1e-14)
    assert np.isnan(ours[~keep]).any()


def test_neural_autoregression_from_given_weights_matches_nnet():
    ref = R["nnet"]
    kw = dict(lags=2, size=2, decay=0.1, repeats=1)
    start = np.array(ref["wts"]) * 1.03
    fit = sp.nnar(D["y1"], start=start, **kw)
    close(fit.objective, ref["value"], 1e-12)
    close(fit.weights, ref["wts"], 1e-6)
    fitted = (fit.fitted.dropna().iloc[:5] - ref["center"]) / ref["spread"]
    close(fitted, ref["fitted"], 1e-6)
    more = sp.nnar(D["y1"], start=start, max_iter=20000, **kw)
    close(more.weights, fit.weights, 1e-7)


def test_dominant_unit_of_a_global_var_is_a_var_of_its_own():
    ref = R["dominant"]
    data = pd.read_csv(FIX / "dec20_ts2_global.csv")
    w = pd.read_csv(FIX / "dec20_ts2_weights.csv").set_index("unit")
    kw = dict(id="unit", time="period", lags=2, foreign_lags=2)
    fit = sp.gvar(data, ["gdp", "inf"], w, foreign={ref["unit"]: []}, **kw)
    own = fit.params.index.str.startswith(f"{ref['unit']}.")
    close(fit.params[own], ref["coef"])
    # vars::VAR has the residual variance over T - k, ours over T
    close(fit.std_errors[own] * np.sqrt(fit.n_obs / (fit.n_obs - 5)), ref["se"])
    # the models of the other units do not change
    every = sp.gvar(data, ["gdp", "inf"], w, **kw)
    rest = fit.params.index[~own]
    close(fit.params[rest], every.params[rest], 1e-12)


def test_mixed_frequency_var_of_named_columns():
    high = pd.read_csv(FIX / "dec20_ts2_high.csv")
    low = pd.read_csv(FIX / "dec20_ts2_low.csv")
    a = sp.mfvar(high[["x"]], low[["y"]], lags=2)
    b = sp.mfvar(
        high[["x"]].assign(other=1.0 * np.arange(len(high)) ** 2),
        low[["y"]].assign(other=1.0 * np.arange(len(low)) ** 2),
        lags=2,
        high_vars=["x"],
        low_vars=["y"],
    )
    close(a.params, b.params, 0)


# -- subset models -------------------------------------------------------------------------------
@pytest.mark.parametrize("criterion", ["aic", "bic", "cp", "adj_r2"])
def test_order_of_the_subset_models(criterion):
    """The best subset of each size and its criteria from ``lm``, ``AIC``,
    ``BIC`` on the residuals of ``ar.ols``."""
    tab = sp.arma_subsets(D["y1"], 3, 3, criterion=criterion, ar_order=6).table
    ref = pd.DataFrame(R["subsets"]).set_index("size")
    sign = -1 if criterion == "adj_r2" else 1
    theirs = (sign * ref[criterion]).sort_values()
    assert tab["size"].tolist() == theirs.index.tolist()
    # AIC and BIC are those of leaps: the penalty counts the intercept
    shift = {"aic": 2.0, "bic": np.log(231)}.get(criterion, 0.0)
    close(tab[criterion], sign * theirs + shift, 1e-9, 1e-9)
    for size, terms in zip(tab["size"], zip(tab["ar"], tab["ma"])):
        mine = [f"a.{j}" for j in terms[0]] + [f"e.{j}" for j in terms[1]]
        assert mine == list(ref.loc[size, "terms"])


# -- a break in some of the coefficients ------------------------------------------------------------
@pytest.mark.parametrize("vce, case", [("nonrobust", "ols"), ("hc1", "robust")])
def test_break_in_some_coefficients_matches_stata(vce, case):
    kw = dict(y="y1", x=["x1", "y2"], vce=vce)
    stat, p = stata(case, "stat"), stata(case, "p")
    for key, names in (("x1+const", ["x1", "const"]), ("y2", ["y2"])):
        # ltrim(20) rtrim(20): Stata's r(ltrim) = 50 is the first date of the
        # second regime
        res = sp.structural_break(
            D, method="sup-f", break_vars=names, candidates=range(49, 194), **kw
        )
        close(res.sup_wald, stat[key], 1e-10)
        # one table of Hansen's response surface each, both simulated
        assert res.p_values == pytest.approx(p[key], abs=6e-3)
    for date in (80, 150):
        res = sp.structural_break(
            D,
            method="chow",
            break_vars=["x1", "const"],
            candidates=[date - 1],
            **kw,
        )
        close(res.sup_wald, stat[str(date)], 1e-10)
