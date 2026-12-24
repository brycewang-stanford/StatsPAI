"""Causes of the gaps above 1e-6 between StatsPAI and R / Stata, shown one by one.

Three kinds of evidence, used by ``scripts/parity_residuals/w5_options.json``:

* the reference rerun at tight tolerances
  (``_fixtures/_generate_optimisers_tight_Stata.do``,
  ``_fixtures/_generate_oaxaca_suest_Stata.do``, Stata 18);
* Newton steps on derivatives that belong to neither side
  (``_exact_derivs``), started from the reference's own estimates;
* the reference's arithmetic imitated until its number comes out.
"""

from __future__ import annotations

import copy
import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import loggamma
from scipy.stats import norm

import statspai as sp

from ._exact_derivs import gradient, hessian, maximise, scores

FIX = Path(__file__).parent / "_fixtures"


def _stata(name):
    d = pd.read_csv(FIX / name, skipinitialspace=True)
    for c in ("b", "se"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return {k: g.set_index("name") for k, g in d.groupby("case")}


TIGHT = _stata("optimisers_tight_Stata.csv")


# ---- Stata's default stopping rule -----------------------------------------
@pytest.mark.parametrize("vce", ["oim", "robust", "cluster"])
@pytest.mark.parametrize(
    "family, terms",
    [
        (
            "betareg",
            {"yf:x1": "x1", "yf:_cons": "Intercept", "scale:_cons": "_cons_phi"},
        ),
        ("truncreg", {"eq1:x1": "x1", "eq1:x2": "x2", "eq1:_cons": "Intercept"}),
        ("zinb", {"yzn:x1": "x1", "inflate:x2": "inflate:x2", "/lnalpha": "ln_alpha"}),
        ("glm_log", {"yl:x1": "x1", "yl:x2": "x2", "yl:_cons": "Intercept"}),
    ],
)
def test_vce_grid_meets_stata_run_to_convergence(family, terms, vce):
    from .test_vce_grammar_stata_parity import _VCE, _estimators

    fit = _estimators()[family][0](_VCE[vce])
    ref = TIGHT[f"{family}_{vce}"]
    for theirs, ours in terms.items():
        assert fit.params[ours] == pytest.approx(ref.b[theirs], rel=5e-7), theirs
        assert fit.std_errors[ours] == pytest.approx(ref.se[theirs], rel=1e-6), theirs


@pytest.mark.parametrize(
    "options, case", [("", "xtpa"), (" corr(ar 1) vce(robust)", "xtpa_ar1")]
)
def test_xtreg_pa_meets_stata_run_to_convergence(options, case):
    data = pd.read_csv(FIX / "panel_hac_data.csv")
    fit = sp.stata(f"xtset id t\nxtreg y x x2, pa{options}", data=data)
    ref = TIGHT[case]
    names = ["x", "x2", "Intercept"]
    ref = ref.iloc[: len(names)]
    assert [n.split(":")[-1] for n in ref.index] == ["x", "x2", "_cons"]
    np.testing.assert_allclose(fit.params[names], ref.b, rtol=1e-7)
    np.testing.assert_allclose(fit.std_errors[names], ref.se, rtol=1e-7)


def test_tnbreg_constant_meets_stata_run_to_convergence():
    d = pd.read_csv(FIX / "pc_regression_ldv.csv")
    fit = sp.tnbreg(d[d.cnt > 0], y="cnt", x=["x1", "x2"], dispersion="constant")
    ref = TIGHT["tnbreg_constant"].drop(index="_ll")
    names = ["x1", "x2", "Intercept", "lndelta"]
    np.testing.assert_allclose(fit.params[names], ref.b, rtol=1e-7)
    np.testing.assert_allclose(fit.std_errors[names], ref.se, rtol=1e-7)


def test_nls_opg_meets_mlexp_with_derivatives():
    """``mlexp`` without ``derivative()`` differentiates numerically, and a
    and b nearly cancel on this data."""
    d = pd.read_csv(FIX / "estopt_nls.csv")
    fit = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 0.5}, vce="opg")
    ref = TIGHT["nls_opg"].iloc[:3]
    np.testing.assert_allclose(fit.params[["a", "b", "c"]], ref.b, rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[["a", "b", "c"]], ref.se, rtol=1e-8)


# ---- Heckman's two-step: the probit it starts from --------------------------
def test_heckman_twostep_gap_is_the_variance_of_statas_probit():
    """``heckman, twostep`` takes its first-step variance from a probit that
    stops at the default tolerance, and has no option to change it. The
    two-step variance written out gives Stata's standard errors with that
    matrix and ours with the converged one."""
    d = sp.datasets.nsw_lalonde()
    d = d.assign(y=d.re78.where(d.re78 > 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.heckman(d, y="y", x=["age", "educ"], z=["age", "educ", "married"])
    ref, probit = TIGHT["heckman_twostep"], TIGHT["heckman_probit"].iloc[:4]
    select = fit.model_info["selection_equation"].set_index("variable")
    order = ["age", "educ", "married", "Intercept"]
    np.testing.assert_allclose(select.loc[order, "coefficient"], probit.b, rtol=1e-8)
    np.testing.assert_allclose(select.loc[order, "se"], probit.se, rtol=1e-9)

    Z = np.column_stack([d.age, d.educ, d.married, np.ones(len(d))])
    s = d.y.notna().to_numpy()
    q = 2.0 * s - 1
    index = Z @ probit.b.to_numpy()
    lam = q * norm.pdf(index) / norm.cdf(q * index)
    V_tight = np.linalg.inv(Z.T @ ((lam * (lam + index))[:, None] * Z))
    V_stata = TIGHT["heckman_select_V"].b.to_numpy().reshape(4, 4)

    Zs, mills = Z[s], lam[s]
    X = np.column_stack([d.age[s], d.educ[s], np.ones(s.sum()), mills])
    y = d.y[s].to_numpy()
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ y
    delta = mills * (mills + index[s])
    sigma2 = b[-1] ** 2  # rho is truncated to -1 on this sample

    def se(V):
        F = X.T @ (delta[:, None] * Zs)
        meat = X.T @ ((1 - delta)[:, None] * X) + F @ V @ F.T
        return np.sqrt(np.diag(sigma2 * A @ meat @ A))

    theirs = ref.loc[["y:age", "y:educ", "y:_cons", "/mills:lambda"], "se"]
    ours = fit.detail.set_index("variable").se[
        ["age", "educ", "Intercept", "mills:lambda"]
    ]
    np.testing.assert_allclose(se(V_stata), theirs, rtol=1e-8)
    np.testing.assert_allclose(se(V_tight), ours, rtol=1e-8)


# ---- crossed random effects -------------------------------------------------
@pytest.mark.parametrize("method", ["reml", "ml"])
def test_crossed_mixed_estimates_solve_the_score(method):
    """The likelihood written with the full 630 x 630 covariance. At ours the
    score is zero; one Newton step from Stata's variances lands on ours."""
    from .test_scope_multilevel_parity import NAMES, D, S, _fit, _mixed

    X = np.column_stack([D.x, D.z, np.ones(len(D))])
    y = D.y.to_numpy()
    K = [
        (D[g].to_numpy()[:, None] == D[g].to_numpy()[None, :]).astype(float)
        for g in ("rater", "sch")
    ] + [np.eye(len(D))]

    def pieces(v):
        Vi = np.linalg.inv(sum(a * k for a, k in zip(v, K)))
        XtVi = X.T @ Vi
        C = np.linalg.inv(XtVi @ X)
        P = Vi - XtVi.T @ C @ XtVi
        return Vi, C, P

    def score(v):
        Vi, _, P = pieces(v)
        W, r = (P if method == "reml" else Vi), P @ y
        return np.array([(r @ k @ r - np.sum(W * k)) / 2 for k in K])

    fit = _fit(_mixed, "y", "cr", method=method)
    vc = fit.variance_components
    ours = np.array([vc[f"var({n})"] for n in ("_cons|rater", "_cons|sch", "Residual")])
    ref = S[f"mixed.cr.{method}.oim"]
    names = ["_all:var(R_rater)", "sch:var(_cons)", "Residual:var(e)"]
    stata = ref.loc[names, "b"].to_numpy(dtype=float)

    def jacobian(v):
        rows = []
        for h in 1e-3 * np.diag(v):
            wide, half = (
                (score(v + e) - score(v - e)) / (2 * e.sum()) for e in (h, h / 2)
            )
            rows.append((4 * half - wide) / 3)
        return np.array(rows)

    H = jacobian(ours)
    np.testing.assert_allclose(np.linalg.solve(H, score(ours)) / ours, 0, atol=2e-8)
    step = stata - np.linalg.solve(jacobian(stata), score(stata))
    np.testing.assert_allclose(step, ours, rtol=2e-8)
    # standard errors at our variances: closed form, and the observed information
    se = np.sqrt(np.diag(pieces(ours)[1]))
    np.testing.assert_allclose(fit.std_errors[NAMES], se, rtol=1e-8)
    vse = fit.variance_components_se
    np.testing.assert_allclose(
        [vse[f"var({n})"] for n in ("_cons|rater", "_cons|sch", "Residual")],
        np.sqrt(np.diag(np.linalg.inv(-H))),
        rtol=1e-6,
    )


# ---- interval-censored Weibull ----------------------------------------------
def test_stintreg_ancillary_is_the_maximum():
    d = pd.read_csv(FIX / "stintreg_data.csv")
    lo, hi = d.lo.fillna(0).to_numpy(), d.hi.to_numpy()
    x1, x2 = d.x1.to_numpy(), d.x2.to_numpy()
    exact = lo == hi
    left, right = lo == 0, np.isnan(hi)
    interval = ~(exact | left | right)
    t_lo, t_hi = np.where(left, 1.0, lo), np.where(right, 1.0, hi)

    def loglik(b):
        eta, lnp = b[0] * x1 + b[1] * x2 + b[2], b[3] * x2 + b[4]
        p = np.exp(lnp)
        H_lo = np.exp(eta + p * np.log(t_lo))
        H_hi = np.exp(eta + p * np.log(t_hi))
        out = np.sum((eta + lnp + (p - 1) * np.log(t_lo) - H_lo)[exact])
        out -= np.sum(H_lo[right])
        out += np.sum(np.log(1 - np.exp(-H_hi[left])))
        return out + np.sum(np.log(np.exp(-H_lo) - np.exp(-H_hi))[interval])

    s = pd.read_csv(FIX / "stintreg_stata.csv")
    s = s[(s.spec == "weibull_ph_anc")].set_index(["stat", "term"])["value"]
    terms = ["lo:x1", "lo:x2", "lo:_cons", "ln_p:x2", "ln_p:_cons"]
    stata = np.array([float(s["b", t]) for t in terms])
    top = maximise(loglik, stata)
    fit = sp.stintreg(
        "lo + hi ~ x1 + x2", d, dist="weibull", metric="ph", ancillary=["x2"]
    )
    keys = ["x1", "x2", "_cons", "ln_p:x2", "ln_p:_cons"]
    np.testing.assert_allclose(fit.params[keys], top, rtol=1e-8)
    se = np.sqrt(np.diag(np.linalg.inv(-hessian(loglik, top))))
    np.testing.assert_allclose(fit.std_errors[keys], se, rtol=1e-8)
    assert np.abs((stata - top) / se).max() < 2e-6


# ---- survival margins ---------------------------------------------------------
@lru_cache(maxsize=None)
def _survival():
    from . import test_survreg_margins_parity as m

    d = m.data.__wrapped__()
    return m, d, m.fits.__wrapped__(d, m.frail.__wrapped__())


@pytest.mark.parametrize(
    "model, predict",
    [
        ("exponential", "hr"),
        ("exponential", "median time"),
        ("weibull", "hr"),
        ("weibull", "median time"),
        ("weibull", "median lntime"),
        ("weibull, time", "hr"),
        ("gompertz", "hr"),
        ("gompertz", "median time"),
        ("loglogistic", "median time"),
        ("lognormal", "median time"),
        ("ggamma", "mean lntime"),
        ("ggamma", "median time"),
        ("interval ggamma", "mean time"),
        ("interval lognormal", "mean time"),
    ],
)
def test_survival_margins_se_is_the_delta_method(model, predict):
    """Estimates agree with Stata to 1e-7, so differentiating them settles the
    standard error; the gaps to Stata are its numerical derivatives."""
    m, data, fits = _survival()
    fit = fits[model]
    V = np.asarray(fit.data_info["var_cov"], dtype=float)
    calls = {(w, t.split(".")[-1]) for w, t, *_ in m.CELLS[model, predict]}
    checked = 0
    for what, term in sorted(calls):
        if what in ("pred", "at"):
            continue
        kw = dict(variables=[term], predict=predict)
        kw["method"] = "mem" if what == "mem" else "ame"

        def effect(theta):
            moved = copy.copy(fit)
            moved.params = pd.Series(theta, index=fit.params.index)
            return sp.margins(moved, data, **kw)["dy/dx"].to_numpy(dtype=float)

        theta = fit.params.to_numpy(dtype=float)
        J = []
        for h in 1e-2 * np.diag(np.sqrt(np.diag(V))):
            wide, half = (
                (effect(theta + e) - effect(theta - e)) / (2 * e.sum())
                for e in (h, h / 2)
            )
            J.append((4 * half - wide) / 3)
        J = np.array(J)
        se = np.sqrt(np.einsum("ij,ik,kj->j", J, V, J))
        np.testing.assert_allclose(sp.margins(fit, data, **kw)["se"], se, rtol=2e-7)
        checked += 1
    assert checked


# ---- optimisers in R ------------------------------------------------------------
def test_mle_is_the_maximum_bbmle_stops_short_of():
    J = json.loads((FIX / "model_tools_R.json").read_text(encoding="utf-8"))["mle"]
    x = np.array(J["x"])

    def loglik(t):
        a, b = t
        return np.sum(a * np.log(b) - loggamma(a) + (a - 1) * np.log(x) - b * x)

    from .test_model_tools_r_parity import _gamma

    fit = sp.mle(_gamma, start={"a": 1.5, "b": 1.0}, lower=0.1, upper=dict(a=10, b=5))
    theirs = np.array(list(J["interior"]["coef"].values()))
    top = maximise(loglik, theirs)
    np.testing.assert_allclose(fit.params, top, rtol=1e-7)
    ours = np.abs(gradient(loglik, fit.params.to_numpy())).max()
    assert ours < np.abs(gradient(loglik, theirs)).max() / 5


@lru_cache(maxsize=None)
def _mts():
    R = json.loads((FIX / "mts_varma.json").read_text(encoding="utf-8"))
    return R, pd.read_csv(FIX / "mts_varma_data.csv")[["y1", "y2"]]


def _varma_loglik(y, p):
    """Conditional Gaussian likelihood of a VARMA(p, 1) with the covariance
    concentrated out. The recursion starts at the first row with the lags
    before it at zero; the first p residuals stay out of the likelihood."""
    zero = np.zeros(2)

    def loglik(theta):
        B = theta.reshape(2, -1)
        c, phi, theta1 = B[:, 0], B[:, 1 : 1 + 2 * p], B[:, 1 + 2 * p :]
        e, out = np.zeros(2, dtype=theta.dtype), []
        for t in range(len(y)):
            lags = np.concatenate(
                [y[t - k] if t >= k else zero for k in range(1, p + 1)]
            )
            e = y[t] - c - phi @ lags - theta1 @ e
            out.append(e)
        a = np.array(out)[p:]
        n = len(a)
        S = a.T @ a / n
        det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        return -n / 2 * (2 * np.log(2 * np.pi) + np.log(det) + 2)

    return loglik


@pytest.mark.parametrize("name, p", [("varma11", 1), ("varma21", 2)])
def test_varma_is_the_maximum_of_the_likelihood_MTS_climbs(name, p):
    R, y = _mts()
    ref = R[name]
    loglik = _varma_loglik(y.to_numpy(), p)
    theirs = np.hstack(
        [np.reshape(ref["Ph0"], (2, 1)), ref["Phi"], -np.array(ref["Theta"])]
    ).ravel()
    assert loglik(theirs) == pytest.approx(ref["loglik"], abs=1e-9)
    top = maximise(loglik, theirs)
    fit = sp.varma(y, p=p, q=1, startup="recursive")
    gap = (fit.params.to_numpy() - top) / fit.std_errors.to_numpy()
    np.testing.assert_allclose(gap, 0, atol=1e-6)


def test_varma_forecast_formulas_at_the_estimates_of_MTS():
    """MTS's forecasts, psi weights and autocovariances come out of the
    recursions at MTS's own estimates; ours are the same functions at ours."""
    R, y = _mts()
    m, pred = R["varma11"], R["varma11_pred"]
    phi, theta = np.array(m["Phi"]), np.array(m["Theta"])
    S, c = np.array(m["Sigma"]), np.ravel(m["Ph0"])

    def forecasts(phi, M, S, c, last):
        z, e, psi = y.to_numpy()[-1], last, [np.eye(2)]
        out, se, var = [], [], np.zeros((2, 2))
        for h in range(4):
            z = c + phi @ z + (M @ e if h == 0 else 0)
            var = var + psi[-1] @ S @ psi[-1].T
            psi.append(phi @ psi[-1] + (M if h == 0 else 0))
            out.append(z)
            se.append(np.sqrt(np.diag(var)))
        return np.array(out), np.array(se)

    mean, se = forecasts(phi, -theta, S, c, np.ravel(m["last"]))
    np.testing.assert_allclose(mean, pred["pred"], rtol=1e-9)
    np.testing.assert_allclose(se, pred["se.err"], rtol=1e-9)
    fit = sp.varma(y, p=1, q=1, startup="recursive")
    B = fit.params.to_numpy().reshape(2, -1)
    e = np.asarray(fit.residuals)
    out = fit.forecast(4)
    mean, se = forecasts(B[:, 1:3], B[:, 3:], np.asarray(fit.sigma_u), B[:, 0], e[-1])
    np.testing.assert_allclose(out[["y1", "y2"]], mean, rtol=1e-9)
    np.testing.assert_allclose(out[["y1_se", "y2_se"]], se, rtol=1e-9)

    # autocovariances: 400 terms of the moving-average form
    theirs = np.array(R["cov"]["autocov"]).reshape(2, 4, 2).transpose(1, 0, 2)
    psi = [np.eye(2), phi - theta]
    for _ in range(420):
        psi.append(phi @ psi[-1])
    for lag in range(4):
        G = sum(psi[j + lag] @ S @ psi[j].T for j in range(400))
        np.testing.assert_allclose(G, theirs[lag], rtol=1e-9)
    # psi weights of the VARMA(2,1)
    m = R["varma21"]
    P, theta = np.array(m["Phi"]), np.array(m["Theta"])
    psi = [np.eye(2), P[:, :2] - theta]
    for _ in range(5):
        psi.append(P[:, :2] @ psi[-1] + P[:, 2:] @ psi[-2])
    theirs = np.array(R["psi"]).reshape(2, 7, 2).transpose(1, 0, 2)
    np.testing.assert_allclose(psi, theirs, atol=1e-10)


# ---- halfmoon's area under the curve -------------------------------------------
@pytest.mark.parametrize("weighted", [False, True])
def test_halfmoon_auc_runs_vertical_steps_backwards(weighted):
    """``halfmoon`` stores the curve by ascending threshold, so the false
    positive rate descends, and then sorts by that rate. A stable sort keeps
    the points of a vertical step in their old order, with the sensitivity
    falling, and the trapezoids on both sides of the step use the wrong end.
    Ordering ties by sensitivity gives the Mann-Whitney area."""
    from .test_barrett_causal_inference_in_r_parity import FIX as F
    from .test_barrett_causal_inference_in_r_parity import X

    d = pd.read_csv(F / "barrett_ps_workflow.csv")
    path = F / "barrett_causal_inference_in_r_R.json"
    ref = json.loads(path.read_text(encoding="utf-8"))["auc"]
    ps, t = sp.propensity_score(d, "t", X).to_numpy(), d["t"].to_numpy()
    w = sp.ps_weights(ps, t) if weighted else np.ones(len(t))
    cuts = np.unique(np.round(ps, 15))
    fpr = [w[(t == 0) & (ps >= c - 1e-14)].sum() / w[t == 0].sum() for c in cuts]
    tpr = [w[(t == 1) & (ps >= c - 1e-14)].sum() / w[t == 1].sum() for c in cuts]
    x, y = np.r_[1.0, fpr, 0.0], np.r_[1.0, tpr, 0.0]
    x = np.round(x, 14)  # equal rates reached by different sums

    def area(order):
        a, b = x[order], y[order]
        return np.sum(np.diff(a) * (b[1:] + b[:-1]) / 2)

    theirs = area(np.argsort(x, kind="stable"))
    assert theirs == pytest.approx(ref["w" if weighted else "observed"], rel=1e-10)
    ours = sp.auc(t, ps, weights=w) if weighted else sp.auc(t, ps)
    assert area(np.lexsort((y, x))) == pytest.approx(ours, rel=1e-10)


# ---- switches --------------------------------------------------------------------
@pytest.mark.parametrize("means", ["fixed", "stochastic"])
@pytest.mark.parametrize("case, reference", [("pooled", "pooled"), ("a", 0), ("b", 1)])
def test_oaxaca_suest_equals_stata(case, reference, means):
    """Stata's ``oaxaca`` takes the joint covariance from ``suest``, which
    scales every regression by N / (N - 1)."""
    data = pd.read_csv(Path(sp.__file__).parent / "datasets" / "data" / "card_1995.csv")
    x = ["educ", "exper", "expersq", "south", "smsa"]
    kw = dict(reference=reference, means=means)
    fit = sp.oaxaca(data, "lwage", "black", x, vce="suest", **kw)
    ref = _stata("oaxaca_suest_Stata.csv")[f"{case}_{means}"]
    for ours, theirs in (
        ("gap", "difference"),
        ("explained", "explained"),
        ("unexplained", "unexplained"),
    ):
        row = ref.loc[f"overall:{theirs}"]
        assert fit.overall[ours] == pytest.approx(row.b, rel=1e-10)
        assert fit.overall[f"{ours}_se"] == pytest.approx(row.se, rel=1e-10)
    np.testing.assert_allclose(
        fit.detailed.se, ref.loc[[f"explained:{v}" for v in x], "se"], rtol=1e-10
    )


def test_lpoly_dpill_is_kernsmooth():
    want = json.loads((FIX / "smoothers_R.json").read_text(encoding="utf-8"))["dpill"]
    data = pd.read_csv(FIX / "np_kernel_data.csv")
    for name in ("a", "b"):
        fit = sp.lpoly(data, "y", name, bandwidth="dpill", kernel="gaussian")
        assert fit.bandwidth == pytest.approx(want[name], rel=1e-6)


# ---- ARIMA ------------------------------------------------------------------
def test_arima_estimates_and_every_variance_from_exact_derivatives():
    """The ARMA(1,1) likelihood by the innovations recursion, differentiated
    by the complex step. Newton steps from Stata's estimates land on ours, and
    the three covariance matrices built from these derivatives are ours; what
    is left to Stata (1.0e-6 on a robust standard error) is on its side."""
    from .test_scope_timeseries_parity import D, S, _arima

    y = D["a"].to_numpy(dtype=float)

    def terms(t):
        c, phi, theta, s = t
        r = (1 + 2 * phi * theta + theta**2) / (1 - phi**2)
        pred, out = 0.0, []
        for u in y - c:
            e = u - pred
            out.append(-0.5 * (np.log(2 * np.pi * s**2 * r) + e**2 / (s**2 * r)))
            pred = phi * u + theta / r * e
            r = 1 + theta**2 - theta**2 / r
        return np.array(out)

    def loglik(t):
        return np.sum(terms(t))

    ref = S["arima.arma11.ml.oim"]
    stata = ref.drop(index="_ll")["b"].to_numpy(dtype=float)
    assert loglik(stata) == pytest.approx(ref.loc["_ll", "b"], rel=1e-10)
    top = maximise(loglik, stata)
    B = np.linalg.inv(-hessian(loglik, top))
    G = scores(terms, top)
    n = len(y)
    V = {
        "oim": B,
        "opg": np.linalg.inv(G.T @ G),
        "robust": B @ G.T @ G @ B * n / (n - 1),
    }
    for vce, matrix in V.items():
        se = np.sqrt(np.diag(matrix))[:3]
        for method in ("statespace", "innovations_mle"):
            fit, names = _arima("arma11", vce=vce, method=method)
            gap = (fit.params[names].to_numpy() - top[:3]) / se
            np.testing.assert_allclose(gap, 0, atol=1e-7)
            np.testing.assert_allclose(fit.std_errors[names], se, rtol=3e-7)
