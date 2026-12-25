"""Options that no comparison had used: forecasting, penalised regression,
2 x 2 tables, networks, panel tests, frontiers, extremes, additive models and
geographically weighted regression, against R on the same rows
(``_fixtures/_generate_option_gaps_misc_R.R``).
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _ets_core as core

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "option_gaps_misc_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "option_gaps_ldv.csv")
X6 = ["x1", "x2", "z", "w", "ivt", "prop"]


def part(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"option_gaps_misc_{name}.csv")


def close(got: Any, want: Any, rtol: float = 1e-6, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(
        np.asarray(got, dtype=float).ravel(),
        np.asarray(want, dtype=float).ravel(),
        rtol=rtol,
        atol=atol,
    )


# ----------------------------------------------------------- exponential smoothing
ETS: Dict[str, Dict[str, Any]] = {
    "ic_aic": dict(ic="aic"),
    "ic_aicc": dict(ic="aicc"),
    "ic_bic": dict(ic="bic"),
    "additive": dict(additive_only=True),
    "bounds_usual": dict(model="AAA", damped=False, bounds="usual"),
    "bounds_admissible": dict(model="AAA", damped=False, bounds="admissible"),
    "bounds_both": dict(model="AAA", damped=False, bounds="both"),
    "fixed": dict(model="MAM", damped=True, alpha=0.3, beta=0.05, gamma=0.1, phi=0.9),
    "AAdN": dict(model="AAN", damped=True),
    "MMM": dict(model="MMM", damped=False, allow_multiplicative_trend=True),
    "unrestricted": dict(model="ANM", restrict=False),
}


@pytest.mark.parametrize("tag", sorted(ETS))
def test_ets_options(tag):
    """Same model chosen, same likelihood at R's parameters, and a maximum at
    least as high (R's simplex stops at 2,000 steps)."""
    y, r = part("ts")["y"].to_numpy(dtype=float), R["ets"][tag]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.ets(y, period=12, **ETS[tag])
    assert fit.model == r["method"]
    assert fit.log_likelihood >= r["loglik"] - 1e-6
    n_par = (fit.aic + 2.0 * fit.log_likelihood) / 2.0
    assert n_par == pytest.approx((r["aic"] + 2.0 * r["loglik"]) / 2.0, abs=1e-8)

    letters = r["method"][4:-1].replace("d", "").split(",")
    code = {"N": 0, "A": 1, "M": 2}
    err, tr, se = int(letters[0] == "M"), code[letters[1]], code[letters[2]]
    given = ETS[tag]
    par = {
        k: r["par"].get(k, given.get(k, d))
        for k, d in (("alpha", 0.0), ("beta", 0.0), ("gamma", 0.0), ("phi", 1.0))
    }
    m = 12 if se else 1
    init = np.atleast_1d(np.asarray(r["init"], dtype=float))
    k = 2 if tr else 1
    n = len(y)
    fitted = np.zeros(n)
    sse, sumlog, bad = core.ets_filter(
        y,
        m,
        err,
        tr,
        se,
        par["alpha"],
        par["beta"],
        par["gamma"],
        par["phi"],
        init[0],
        init[1] if tr else 0.0,
        init[k:] if se else np.zeros(1),
        np.zeros((n + 1, 2 + (m if se else 0))),
        fitted,
        np.zeros(n),
    )
    assert bad == 0
    close(fitted, r["fitted"], 1e-9)
    close(-0.5 * core.neg2loglik(sse, sumlog, n, err), r["loglik"], 1e-9)


def test_ets_holds_the_parameters_it_is_given():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.ets(part("ts")["y"], period=12, **ETS["fixed"])
    for name in ("alpha", "beta", "gamma", "phi"):
        assert fit.params[name] == ETS["fixed"][name]


@pytest.mark.parametrize("tag", sorted(R["dm"]))
def test_dm_test_absolute_loss(tag):
    v, h, a = tag.split("_")
    e = part("dm")
    r = sp.dm_test(
        e["e1"],
        e["e2"],
        h=int(h),
        varestimator=v,
        alternative=a.replace(".", "-"),
        power=1,
    )
    close([r["statistic"], r["pvalue"]], R["dm"][tag], 1e-10)


# ----------------------------------------------------------- penalised regression
@pytest.mark.parametrize("tag", sorted(R["glmnet"]))
@pytest.mark.parametrize("sparse", [False, True])
def test_glmnet_intercept_and_mixing(tag, sparse):
    """Without an intercept R scales the outcome by its root mean square."""
    inter, al = tag.split("_")
    lams = [0.3, 0.1, 0.03, 0.01]
    kw = dict(
        alpha=float(al), lambda_=lams, intercept=inter == "TRUE", cv=False, tol=1e-20
    )
    if sparse:
        from scipy.sparse import csr_matrix

        fit = sp.glmnet(csr_matrix(D[X6].to_numpy()), D["yc"].to_numpy(), **kw)
    else:
        fit = sp.glmnet(D, "yc", X6, **kw)
    close([fit.coef(v) for v in lams], R["glmnet"][tag])


def test_stepwise_adjusted_r2_path():
    fit = sp.stepwise(D, "yc", X6, criterion="adjr2", method="forward", verbose=False)
    close(fit.history["adjr2"], R["adjr2"][:5], 1e-10)
    assert int(np.argmax(R["adjr2"])) == 4  # R's best size: five predictors


# ----------------------------------------------------------- 2 x 2 tables
TAB, ZERO = (12, 38, 5, 45), (7, 23, 0, 30)


def test_odds_ratio_exact_interval():
    r = sp.odds_ratio(*TAB, method="exact", alpha=0.1)
    close([*r.ci, r.p_value], R["or_exact"], 1e-9)
    assert r.estimate == pytest.approx(12 * 45 / (38 * 5), rel=1e-14)


def test_tables_with_a_correction_or_score_limits():
    a = sp.odds_ratio(*ZERO, correction="haldane", alpha=0.1)
    b = sp.relative_risk(*ZERO, correction="haldane", alpha=0.1)
    c = sp.risk_difference(*TAB, method="newcombe", alpha=0.1)
    e = sp.incidence_rate_ratio(14, 1200, 25, 1100, method="wald", alpha=0.1)
    close([a.estimate, *a.ci], R["or_haldane"], 1e-9)
    close([b.estimate, *b.ci], R["rr_haldane"], 1e-9)
    close([c.estimate, *c.ci], R["rd_newcombe"], 1e-9)
    close([e.estimate, *e.ci], R["irr_wald"], 1e-9)


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_mantel_haenszel_measures(measure):
    tables = np.array([[[12, 38], [5, 45]], [[20, 30], [12, 40]], [[7, 23], [4, 33]]])
    r = sp.mantel_haenszel(tables, measure=measure, alpha=0.1)
    close([r.estimate, *r.ci], R["mh"][measure], 1e-9)


# ----------------------------------------------------------- networks
@pytest.mark.parametrize("weighted", [True, False])
def test_network_centralities(weighted):
    A, r = part("net").to_numpy(), R["net"][str(weighted).upper()]
    w = dict(weighted=weighted)

    def top(v):
        v = np.asarray(v, dtype=float)
        return v / v.max()

    close(sp.pagerank(A, alpha=0.7, **w), r["pagerank"], 1e-9)
    close(sp.betweenness_centrality(A, **w), r["betweenness"], 1e-9)
    close(sp.closeness_centrality(A, **w), r["closeness"], 1e-9)
    close(
        top(sp.eigenvector_centrality(A, tol=1e-13, max_iter=20000, **w)),
        r["eigen"],
        1e-9,
    )
    close(sp.katz_centrality(A, alpha=0.03, normalized=False, **w), r["katz"], 1e-9)
    hub = sp.hits(A, tol=1e-14, max_iter=20000, **w).iloc[:, 0]
    close(top(hub), r["hub"], 1e-9)
    close(sp.bonacich_power(A, beta=0.05, **w), r["bonacich"], 1e-9)


# ----------------------------------------------------------- panel tests
FORMULA = "inv ~ value + capital"


@pytest.mark.parametrize("tag", sorted(R["plmtest"]))
def test_panel_lm_test_every_effect(tag):
    test, effect = tag.split("_")
    r = sp.panel_lm_test(
        part("grunfeld"), FORMULA, id="firm", time="year", test=test, effect=effect
    )
    p = getattr(r, "pvalue", getattr(r, "p_value", None))
    close([r.statistic, p], R["plmtest"][tag], 1e-9)


@pytest.mark.parametrize("test", sorted(R["pcdtest"]))
def test_pcdtest_every_statistic(test):
    r = sp.pcdtest(part("grunfeld"), id="firm", time="year", formula=FORMULA, test=test)
    close(r.statistic, R["pcdtest"][test], 1e-9)


# ----------------------------------------------------------- frontiers, extremes
@pytest.mark.parametrize("tag", sorted(R["dea"]))
def test_dea_returns_and_orientations(tag):
    rts, side = tag.split("_")
    r = sp.dea(
        part("dea"), inputs=["x1", "x2"], outputs="y1", rts=rts, orientation=side
    )
    v = getattr(r, "efficiency", getattr(r, "scores", None))
    close(v, R["dea"][tag], 1e-7)


def test_gev_lower_tail():
    fit, r = sp.gev_fit(part("gev")["x"], tail="lower"), R["gev_lower"]
    close([fit.mu, fit.sigma, fit.xi], r["par"])
    close(fit.se[["mu", "sigma", "xi"]], r["se"])
    close(-2.0 * fit.loglik, r["dev"], 1e-9)


# ----------------------------------------------------------- additive models
def _gam_cases():
    for block in ("gam_gamma", "gam_binomial", "gam_poisson"):
        for link in R[block]:
            yield pytest.param(block, link, id=f"{block[4:]}-{link}")


@pytest.mark.parametrize("block, link", _gam_cases())
def test_gam_reml_under_every_link(block, link):
    """The smoothing parameter that REML picks. Outside the canonical link the
    criterion takes the observed information, and the dispersion of the gamma
    family is estimated jointly."""
    d = D.assign(gam_y=np.exp(0.8 + 0.2 * D["x1"] + 0.1 * D["tob"]) + 0.5)
    y = {"gam_gamma": "gam_y", "gam_binomial": "bin", "gam_poisson": "cntp"}[block]
    r = R[block][link]
    fit = sp.gam(f"{y} ~ s(x1, k=8) + x2", d, family=block[4:], link=link)
    close([fit.params["x2"], fit.edf, fit.deviance], [r["coef"], r["edf"], r["dev"]])


# ----------------------------------------------------------- frailty, GWR
def test_cox_frailty_breslow_ties():
    fit = sp.cox_frailty(
        "time + bin2 ~ x1 + x2", part("surv"), cluster="g", ties="breslow"
    )
    close(fit.params, R["frailty"]["coef"])
    # theta comes from a one-dimensional search over a flat likelihood
    close(fit.theta, R["frailty"]["theta"], 2e-6)


@pytest.mark.parametrize("tag", sorted(R["gwr"]))
def test_gwr_kernels(tag):
    kernel, adaptive = tag.split("_")
    g, r = part("gwr"), R["gwr"][tag]
    fit = sp.gwr(
        g[["u", "v"]].to_numpy(),
        g["yc"].to_numpy(),
        g[["x1", "x2"]].to_numpy(),
        bw=60 if adaptive == "TRUE" else 3,
        kernel=kernel,
        fixed=adaptive != "TRUE",
    )
    close(np.asarray(fit.params)[:, 1], r["b1"], 1e-9)
    close(fit.aicc, r["aicc"], 1e-9)
