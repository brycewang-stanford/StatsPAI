"""Parts of treatment-effect estimators against R and Stata.

The options and by-products that the fixtures of the main estimates do not
reach: weights by hand, standard errors, kernels, mass points, a second
bound. ``_fixtures/parts_m2_te_R.json`` (``_generate_parts_m2_te.R``),
``parts_m2_te_Stata.csv`` (``_generate_parts_m2_te.do``) and
``parts_m2_rd_R.json`` (``_generate_parts_m2_rd.R``).

Agreement is 1e-6 or better except where a test says otherwise and shows why.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

import statspai as sp

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=UserWarning)

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "parts_m2_te_R.json").read_text(encoding="utf-8"))
RD = json.loads((FIX / "parts_m2_rd_R.json").read_text(encoding="utf-8"))
ST = pd.read_csv(FIX / "parts_m2_te_Stata.csv", skipinitialspace=True)
ST = dict(zip(ST["key"], pd.to_numeric(ST["value"], errors="coerce")))


def _csv(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


def _num(values):
    return np.array([float(v) for v in np.atleast_1d(values)])


DTR = _csv("dtr_backward.csv")
DMP = _csv("dmp_regsens.csv")


# ------------------------------------------------------------------ sp.ipcw


@pytest.mark.parametrize(
    "key,options",
    [
        ("default", {}),
        ("numerator", {"treatment_covariates": ["a1"]}),
        ("raw", {"stabilize": False, "truncate": None}),
    ],
)
def test_ipcw_pooled_logistic_is_two_logits(key, options):
    """Marginal over conditional probability of being observed, both from
    ``glm``, cut at the 1st and 99th percentile of the observed rows."""
    d = DTR.assign(time=1.0, seen=R["ipcw"]["observed"])
    got = sp.ipcw(d, "time", "seen", ["x1", "b0"], **options)
    np.testing.assert_allclose(got.weights, R["ipcw"][key], rtol=1e-9)


# ------------------------------------------------------------ sp.q_learning


def test_q_learning_without_interactions_matches_dyntxregime():
    """A constant contrast at every stage: ``moCont = ~ 1``."""
    ref = R["q_main_only"]
    res = sp.q_learning(
        DTR,
        y="y",
        actions=["a1", "a2", "a3"],
        stage_covariates=[["x1"], ["x2"], ["x3"]],
        baseline=["b0"],
        include_interactions=False,
    )
    assert res.value == pytest.approx(ref["value"], rel=1e-9)
    for k, stage in enumerate(ref["stages"]):
        np.testing.assert_array_equal(res.optimal_actions[:, k], stage["opt"])
        assert res.stage_coefs[k]["advantage_norm"] == pytest.approx(
            np.linalg.norm(stage["advantage"]), rel=1e-9
        )


# ---------------------------------------------------------------- sp.bartik


def test_bartik_leave_one_out_matches_ivreg():
    loc = _csv("shiftshare_weighted_loc.csv")
    names = [f"k{j}" for j in range(25)]
    shares = pd.read_csv(
        FIX / "shiftshare_weighted_shares.csv",
        header=None,
        names=names,
        float_precision="round_trip",
    )
    g = pd.Series(_csv("shiftshare_weighted_shocks.csv")["g"].to_numpy(), index=names)
    i, k = np.arange(1, len(loc) + 1)[:, None], np.arange(1, 26)[None, :]
    growth = pd.DataFrame(g.to_numpy() + 0.5 * np.sin(1.7 * i + 0.9 * k), columns=names)
    ref = R["bartik"]
    res = sp.bartik(
        loc, "y", "x", shares, g, covariates=["c1", "c2"], regional_shocks=growth
    )
    order = [res.params.index.get_loc(v) for v in ("x", "c1", "c2")]
    np.testing.assert_allclose(res.params.iloc[order], ref["b"][1:], rtol=1e-9)
    np.testing.assert_allclose(res.std_errors.iloc[order], ref["se"][1:], rtol=1e-9)
    # it is another instrument than the national one
    plain = sp.bartik(loc, "y", "x", shares, g, covariates=["c1", "c2"])
    assert abs(plain.params["x"] / res.params["x"] - 1) > 1e-4


# ------------------------------------------------------------------ sp.rdit


@pytest.mark.parametrize("key", sorted(R["rdit"]))
def test_rdit_kernels_dates_and_seasons(key):
    """``lm`` with kernel weights and ``sandwich::NeweyWest``; the seasonal
    cases regress the outcome on ``factor(season)`` first."""
    tau, se, lag = R["rdit"][key]
    d = _csv("rd_closure_time.csv")
    if key in ("epanechnikov", "gaussian"):
        res = sp.rdit(d, "y", "t", 200.5, h=120, kernel=key)
    else:
        d["date"] = pd.Timestamp("2015-01-01") + pd.to_timedelta(d["t"] - 1, unit="D")
        kernel = {"quarter": "epanechnikov", "dow": "gaussian"}.get(key, "triangular")
        season = None if key == "date" else key
        res = sp.rdit(
            d, "y", "date", "2015-07-20", h=120, kernel=kernel, seasonality=season
        )
    assert res.model_info["max_lag_hac"] == lag
    assert res.estimate == pytest.approx(tau, rel=1e-9)
    assert res.se == pytest.approx(se, rel=1e-9)


# ------------------------------------------------------------------- sp.mte


@pytest.mark.parametrize("degree", [1, 2])
def test_mte_with_a_covariate_is_least_squares_by_arm(degree):
    """Coefficients, the curve, ATE / ATT / ATU and every HC1 error."""
    d = _csv("mte_mtefe.csv")
    d["x"] = np.cos(np.arange(1, len(d) + 1))
    ref = R["mte"][f"k{degree}"]
    res = sp.mte(
        "y",
        "d",
        ["z1", "z2"],
        exog=["x"],
        data=d,
        poly_degree=degree,
        u_grid=np.array([0.25, 0.5, 0.75]),
    )
    assert res.n_obs == ref["n"]
    tol = dict(rtol=1e-7)
    np.testing.assert_allclose(res.theta1.ravel(), ref["theta1"], **tol)
    np.testing.assert_allclose(res.theta0.ravel(), ref["theta0"], **tol)
    np.testing.assert_allclose(res.theta1_se.ravel(), ref["se1"], **tol)
    np.testing.assert_allclose(res.theta0_se.ravel(), ref["se0"], **tol)
    np.testing.assert_allclose([res.ate, res.att, res.atu], ref["est"], **tol)
    errors = [res.ate_se, res.extra["att_se"], res.extra["atu_se"]]
    np.testing.assert_allclose(errors, ref["se"], **tol)
    np.testing.assert_allclose(res.mte_curve["mte"], ref["curve"], **tol)
    np.testing.assert_allclose(res.mte_curve["se"], ref["curve_se"], **tol)


# -------------------------------------------------------- sp.mediate_linear


@pytest.mark.parametrize("key,interaction", [("int", True), ("noint", False)])
def test_mediate_linear_errors_match_stata_mediate(key, interaction):
    """``mediate (y x1) (x2 x1) (a1)``, robust errors of every effect."""
    res = sp.mediate_linear(
        DTR, "y", "a1", ["x2"], covariates=["x1"], interaction=interaction
    )
    tab = res.detail.set_index("effect")
    effects = ["NIE", "NDE", "TE"] + (["PNIE", "TNDE"] if interaction else [])
    for name in effects:
        stem = f"mediate_{key}_{name}:r1vs0.a1"
        assert tab.loc[name, "estimate"] == pytest.approx(ST[stem + "_b"], rel=1e-9)
        assert tab.loc[name, "se"] == pytest.approx(ST[stem + "_se"], rel=1e-9)


def test_mediate_linear_two_mediators_match_stata_gmm():
    """The outcome and mediator regressions as one ``gmm`` system, the effects
    from ``nlcom``; the covariate mean is a moment of its own."""
    res = sp.mediate_linear(
        DTR, "y", "a1", ["x2", "x3"], covariates=["x1"], interaction=True
    )
    tab = res.detail.set_index("effect")
    for name in ("NIE", "NDE", "PNIE", "TNDE", "TE"):
        stem = f"two_{name.lower()}"
        assert tab.loc[name, "estimate"] == pytest.approx(ST[stem + "_b"], rel=1e-9)
        assert tab.loc[name, "se"] == pytest.approx(ST[stem + "_se"], rel=1e-8)


# ------------------------------------------------------------- sp.bayes_cox


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_bayes_cox_kernel_is_the_coxph_partial_likelihood(ties):
    """The likelihood the sampler walks on, at three given coefficients: the
    model the call builds, not a copy of its formula."""
    d = pd.DataFrame(R["cox"]["data"]).rename(columns={"ph.ecog": "ecog"})
    d["dead"] = (d["status"] == 2).astype(int)
    fit = sp.bayes_cox(
        "time ~ age + sex + ecog",
        d,
        event="dead",
        ties=ties,
        draws=50,
        burnin=50,
        seed=1,
    )
    got = [fit._model.log_lik(np.array(b, dtype=float)) for b in R["cox"]["at"]]
    np.testing.assert_allclose(got, R["cox"][ties], rtol=1e-10)


# ---------------------------------------------------- sp.breakdown_frontier

DMP_KW = dict(data=DMP, y="y", treat="x", covariates=["w1", "w2", "w3"])


def _idset(ref, **options):
    res = sp.breakdown_frontier(
        **DMP_KW,
        rxbar=sorted(set(ref["rxbar"])),
        rybar=sorted(set(_num(ref["rybar"]))),
        **options,
    )
    key = ["rxbar", "rybar"]
    got = res.model_info["identified_set"].sort_values(key)
    want = pd.DataFrame({k: _num(v) for k, v in ref.items()}).sort_values(key)
    return got, want


def test_breakdown_frontier_finite_rybar_matches_r():
    got, want = _idset(R["rybar"]["half"], cbar=0.5)
    np.testing.assert_allclose(got["lower"], want["lower"], rtol=1e-6)
    np.testing.assert_allclose(got["upper"], want["upper"], rtol=1e-6)


def _reached(cbar, rx, ry, side):
    """Our bound rebuilt as a covariance matrix of ``(Y, X, W1, W2)``.

    Scans the omitted variable's correlation with the controls, solves the
    two long regressions from the matrix and returns the largest deviation
    that satisfies every restriction there: a lower bound on the true one,
    from linear algebra alone.
    """
    from scipy.optimize import minimize

    d = DMP
    W = d[["w1", "w2", "w3"]] - d[["w1", "w2", "w3"]].mean()
    L = np.linalg.cholesky(np.cov(W.T))
    W = np.linalg.solve(L, W.T).T
    V = np.cov(np.column_stack([d["y"], d["x"], W]).T)
    cy, cx = V[0, 2:], V[1, 2:]
    k0 = V[1, 1] - cx @ cx
    med = (V[0, 1] - cx @ cy) / k0
    sign = 1.0 if side == "upper" else -1.0

    def slack(p):
        c, z, dev = p[:3], p[3], sign * p[4]
        s = np.sqrt(1 - c @ c)
        beta = med + dev
        g2 = -dev * k0 / (z * s)  # W2's coefficient in the outcome equation
        cov_yw2 = beta * (z * s + c @ cx) + c @ (cy - beta * cx) + g2 * s**2
        S = np.empty((6, 6))
        S[:5, :5] = V
        S[5] = S[:, 5] = np.r_[cov_yw2, z * s + c @ cx, c, 1.0]
        out = np.linalg.solve(S[1:, 1:], S[1:, 0])
        first = np.linalg.solve(S[2:, 2:], S[2:, 1])
        assert out[0] == pytest.approx(beta, abs=1e-6)
        return np.array(
            [
                cbar**2 - c @ c,
                rx**2 * first[:3] @ first[:3] - first[3] ** 2,
                ry**2 * out[1:4] @ out[1:4] - out[4] ** 2,
                S[0, 0] - S[0, 1:] @ out,
            ]
        )

    best = 0.0
    rng = np.random.default_rng(1)
    for _ in range(40):
        c = rng.normal(size=3)
        c *= cbar * rng.uniform(0.3, 0.98) / np.linalg.norm(c)
        x0 = np.r_[c, rng.choice([-1, 1]) * 0.1, 0.01]
        limit = [(-1, 1)] * 3 + [(-np.sqrt(k0), np.sqrt(k0)), (0, 10)]
        try:
            fit = minimize(
                lambda p: -p[4],
                x0,
                method="SLSQP",
                bounds=limit,
                constraints={"type": "ineq", "fun": slack},
                options={"maxiter": 500, "ftol": 1e-14},
            )
            if fit.success and slack(fit.x).min() > -1e-9:
                best = max(best, fit.x[4])
        except (AssertionError, np.linalg.LinAlgError, ValueError):
            continue
    return med + sign * best


def test_breakdown_frontier_reaches_further_than_the_reference_searches():
    """``cbar = 1``, where two restrictions bind at the optimum. R stops up to
    3e-5 inside the set there; every bound of ours is at least as wide, and
    a search over covariance matrices attains it."""
    got, want = _idset(R["rybar"]["full"], cbar=1.0)
    finite = np.isfinite(want["lower"].to_numpy())
    np.testing.assert_array_equal(np.isfinite(got["lower"].to_numpy()), finite)
    lo, hi = got["lower"][finite], got["upper"][finite]
    rlo, rhi = want["lower"][finite], want["upper"][finite]
    assert (lo.to_numpy() <= rlo.to_numpy() + 1e-9).all()
    assert (hi.to_numpy() >= rhi.to_numpy() - 1e-9).all()
    np.testing.assert_allclose(lo, rlo, atol=5e-5)
    np.testing.assert_allclose(hi, rhi, atol=5e-5)
    assert _reached(1.0, 0.4, 1.0, "lower") == pytest.approx(lo.iloc[1], abs=1e-6)
    assert _reached(1.0, 0.4, 1.0, "upper") == pytest.approx(hi.iloc[1], abs=1e-6)


def test_breakdown_frontier_at_zero_correlation():
    """R's shortcut for ``cbar = 0`` disagrees with its own general routine at
    ``cbar = 1e-7`` (.6887 against .6941); ours is continuous there."""
    zero, near = R["rybar"]["zero"], R["rybar"]["near_zero"]
    got, want = _idset(near, cbar=0.0)
    np.testing.assert_allclose(got["lower"], want["lower"], atol=3e-7)
    np.testing.assert_allclose(got["upper"], want["upper"], atol=3e-7)
    assert abs(_num(zero["lower"])[0] - _num(near["lower"])[0]) > 5e-3


def test_breakdown_frontier_matches_stata_and_breakdown_points():
    for tag, cbar in ((5, 0.5), (10, 1.0)):
        res = sp.breakdown_frontier(**DMP_KW, rxbar=[0.3, 0.5, 0.6], cbar=cbar, rybar=2)
        t = res.model_info["identified_set"]
        lo = [ST[f"rybar_c{tag}_{i}_lower"] for i in (1, 2, 3)]
        hi = [ST[f"rybar_c{tag}_{i}_upper"] for i in (1, 2, 3)]
        # Stata's search also stops inside the set, by up to 2.1e-4
        assert (t["lower"].to_numpy() <= np.array(lo) + 1e-9).all()
        assert (t["upper"].to_numpy() >= np.array(hi) - 1e-9).all()
        np.testing.assert_allclose(t["lower"], lo, atol=2.5e-4)
        np.testing.assert_allclose(t["upper"], hi, atol=2.5e-4)


@pytest.mark.parametrize("ry,key", [(1, "breakdown_ry1"), (2, "breakdown_ry2")])
def test_breakdown_point_with_finite_rybar(ry, key):
    """R solves for the point to ``tol = 1e-4``. At ours the bound is zero, in
    R as well: its lower bound there is nearer zero than at its own point, or
    above by the 2e-6 its search for the bound stops inside the set."""
    res = sp.breakdown_frontier(**DMP_KW, rxbar=[0.0], cbar=0.5, rybar=ry)
    point = res.model_info["breakdown_point"]
    zero = json.loads((FIX / "breakdown_zero_R.json").read_text(encoding="utf-8"))
    assert point == pytest.approx(zero["point"][f"ry{ry}"], rel=1e-8)
    assert -1e-9 < zero["at_ours"][f"ry{ry}"] < 3e-6
    assert point == pytest.approx(R["rybar"][key], abs={1: 2e-6, 2: 2e-5}[ry])
    at = sp.breakdown_frontier(**DMP_KW, rxbar=[point], cbar=0.5, rybar=ry)
    assert abs(at.lower) < 1e-8


def test_breakdown_point_with_tied_bounds():
    res = sp.breakdown_frontier(**DMP_KW, rxbar=[0.0], cbar=[0.5, 1.0], rybar="rxbar")
    got = res.model_info["breakdown_frontier"]["breakdown"]
    # tol = 1e-4 in R; Stata's root sits on its own, slightly narrow, bounds
    assert got.iloc[1] == pytest.approx(R["rybar"]["breakdown_tied"], abs=1e-4)
    want = [ST["rybar_tied_c5"], ST["rybar_tied_c10"]]
    np.testing.assert_allclose(got, want, atol=1e-4)


# --------------------------------------------------------- sp.survival_tmle


def _surv(t0, fluctuation):
    d = _csv("survival_tmle.csv")
    d.loc[d["t2"] > t0, "e2"] = 0
    d["t2"] = d["t2"].clip(upper=t0)
    res = sp.survival_tmle(
        d,
        "t2",
        "e2",
        "a",
        ["w1", "w2"],
        outcome_learner="linear",
        propensity_learner="linear",
        censoring_learner="linear",
        n_folds=1,
        propensity_bounds=(1e-6, 1 - 1e-6),
        censoring_bound=1e-3,
        time_grid=range(1, t0 + 1),
        fluctuation=fluctuation,
    )
    t = res.detail
    t = t[(t["time"] == t0) & (t["quantity"] == "cuminc")]
    return t.set_index(["cause", "arm"]).sort_index()


@pytest.mark.parametrize("t0", [1, 3, 5])
def test_survival_tmle_two_event_types(t0):
    """survtmle's working model with its clever covariate put right.

    survtmle 1.1.3 multiplies the clever covariate by one minus the other
    types' hazards twice. Its targeting then stops with a mean influence
    curve of 1e-4 to 2e-3 where 1e-9 was asked for. Without the extra factor
    (and with the inner ``optim`` at 1e-15) it solves its equation and gives
    our numbers under ``fluctuation="conditional"``.
    """
    fixed = pd.DataFrame(R["survtmle"]["fixed"])
    ref = fixed[fixed["t0"] == t0].set_index(["cause", "arm"]).sort_index()
    got = _surv(t0, "conditional")
    n = 400
    np.testing.assert_allclose(got["estimate"], ref["est"], atol=5e-8)
    np.testing.assert_allclose(got["se"] * np.sqrt((n - 1) / n), ref["se"], rtol=1e-6)
    as_is = pd.DataFrame(R["survtmle"]["as_is"])
    as_is = as_is[as_is["t0"] == t0]
    assert as_is["mean_ic"].max() > 5e-4
    assert ref["mean_ic"].max() < 1e-7
    # the default moves the hazard itself: a second-order difference
    plain = _surv(t0, "hazard")
    assert (abs(plain["estimate"] - got["estimate"]) < 5e-3 * got["se"]).all()


# ----------------------------------- sp.distributional_te, bounds, binsreg


def test_distributional_te_cic_matches_qte_and_stata():
    """Quantile effects of R ``qte::CiC`` / Stata ``cic`` on the same panel, and
    the counterfactual distribution from ``ecdf`` and ``quantile``."""
    d = _csv("cic_qte_panel.csv")
    ref = json.loads((FIX / "cic_qte_panel_R.json").read_text(encoding="utf-8"))
    group = d.groupby("id")["treat"].transform("max")
    d["cell"] = 2 * group + (d["t"] == d["t"].max())
    res = sp.distributional_te(
        d, y="y", treatment="cell", method="cic", quantiles=ref["probs"], n_boot=5
    )
    np.testing.assert_allclose(res.qte_effects, ref["qtt"], rtol=1e-9)
    stata = pd.read_csv(FIX / "cic_qte_panel_Stata.csv", skipinitialspace=True)
    stata = dict(zip(stata["name"].str.strip(), stata["value"]))
    want = [stata[f"discrete_ci:q{round(100 * p)}"] for p in ref["probs"]]
    np.testing.assert_allclose(res.qte_effects, want, rtol=1e-9)
    cells = [np.sort(d.loc[d["cell"] == c, "y"]) for c in range(4)]
    rank = np.searchsorted(cells[0], cells[2], side="right") / cells[0].size
    step = np.ceil(np.round(rank * cells[1].size, 9)).astype(int).clip(1)
    counterfactual = np.sort(cells[1][step - 1])
    grid = np.asarray(res.grid)
    cdf = np.searchsorted(counterfactual, grid, side="right") / counterfactual.size
    np.testing.assert_allclose(res.cdf_counterfactual, cdf, atol=1e-12)


@pytest.mark.parametrize(
    "case,z,controls",
    [("c1", "zneg", None), ("c2", "zneg", ["w1", "w2"]), ("c4", "zpos", ["w1", "w2"])],
)
def test_partial_identification_iv_matches_imperfectiv(case, z, controls):
    ref = pd.read_csv(FIX / "nonpar1_bounds_Stata.csv")
    ref = ref[(ref.iloc[:, 0] == "imperfectiv") & (ref.iloc[:, 1] == case)]
    ref = dict(zip(ref.iloc[:, 2], pd.to_numeric(ref.iloc[:, 3], errors="coerce")))
    res = sp.partial_identification(
        _csv("nonpar1_iv.csv"), "y", "x", controls, method="iv", instrument=z, n_boot=3
    )
    for got, want in ((res.lower, ref["lower"]), (res.upper, ref["upper"])):
        if np.isnan(want):  # an open side
            assert np.isinf(got)
        else:
            assert got == pytest.approx(want, rel=1e-8)


@pytest.mark.parametrize("key", ["plain", "control"])
def test_binsreg_number_of_bins_with_mass_points(key):
    """``nbinsrot.poly``, ``nbinsrot.regul`` and ``nbinsdpi`` of R
    ``binsregselect`` on regressors with 60 to 400 distinct values in 700 rows."""
    from statspai.plots._binsreg import select_nbins

    d = pd.read_csv(FIX / "binsreg_ties.csv", dtype=str).astype(float)
    rank = d["normal"].rank().to_numpy() - 1
    w = d["w"].to_numpy() if key == "control" else None
    for name, want in R["nbins"][key].items():
        if name.startswith("g"):
            v = np.floor(rank * int(name[1:]) / 700)
            x = v / 7 + v**2 / 500
        else:
            x = d[name].to_numpy()
        got = select_nbins(x, d["y"].to_numpy(), w)
        assert [got["rot_poly"], got["rot"], got["dpi"]] == want, name


# ------------------------------------------------------------- sp.rdsummary


def _rd_data():
    d = _csv("rd_closure.csv")
    i = np.arange(1, len(d) + 1)
    d["g"] = (i - 1) // 12
    d["t"] = ((d["x"] >= 0) != (i % 6 == 0)).astype(float)
    return d


@pytest.fixture(
    scope="module",
    params=[
        ("cluster", {"cluster": "g"}),
        ("fuzzy", {"fuzzy": "t"}),
        ("both", {"cluster": "g", "fuzzy": "t"}),
    ],
    ids=lambda p: p[0],
)
def summary(request):
    key, options = request.param
    out = sp.rdsummary(
        _rd_data(), y="y", x="x", covs=["z1", "z2"], verbose=False, full=True, **options
    )
    return key, out, RD[key]


def _fits(table, fits):
    np.testing.assert_allclose(
        table["estimate"], [f["coef"][2] for f in fits], rtol=1e-6
    )
    np.testing.assert_allclose(table["se"], [f["se"][2] for f in fits], rtol=1e-6)


def test_rdsummary_clustered_and_fuzzy_match_rdrobust(summary):
    key, out, ref = summary
    est, main = out["estimate"], ref["main"]
    assert est.estimate == pytest.approx(main["coef"][2], rel=1e-6)
    assert est.se == pytest.approx(main["se"][2], rel=1e-6)
    assert est.model_info["bandwidth_h"] == pytest.approx(main["h"][0], rel=1e-6)
    _fits(out["balance"], ref["balance"])
    _fits(out["bw_sensitivity"], ref["bw"]["fits"])
    tab, sel = out["bandwidth_comparison"], ref["select"]
    assert tab["method"].tolist() == sel["names"]
    np.testing.assert_allclose(tab["h_left"], sel["h_l"], rtol=1e-6)
    np.testing.assert_allclose(tab["b_right"], sel["b_r"], rtol=1e-6)


def test_rdsummary_power_uses_the_rdrobust_error(summary):
    """rdpower counts a cluster with rows on both sides of the cutoff twice, so
    its standard error is ``sqrt(clusters / (left + right))`` of rdrobust's.
    Its power equals ours once the clusters stay on one side."""
    key, out, ref = summary
    power, count = out["power"], RD["cluster_counts"]
    twice = (count["left"] + count["right"]) / count["all"] if key != "fuzzy" else 1.0
    assert power.se == pytest.approx(ref["main"]["se"][2], rel=1e-6)
    assert power.se == pytest.approx(ref["power"]["se"] * np.sqrt(twice), rel=1e-6)
    if key == "fuzzy":
        assert power.power == pytest.approx(ref["power"]["power"], rel=1e-6)
    elif key == "cluster":
        one_side = RD["power_nested"]
        assert one_side["se"] == pytest.approx(one_side["se_rdrobust"], rel=1e-9)
        assert power.power == pytest.approx(one_side["power"], rel=1e-6)


def test_rdsummary_clustered_honest_interval(summary):
    key, out, _ = summary
    if key == "fuzzy":
        pytest.skip("no clusters")
    ref, got = RD["honest_cluster"], out["honest_ci"]
    assert got.estimate == pytest.approx(ref["estimate"], rel=1e-6)
    assert got.se == pytest.approx(ref["std.error"], rel=1e-6)
    want = [ref["conf.low"], ref["conf.high"]]
    np.testing.assert_allclose(got.ci, want, atol=1e-6 * ref["std.error"])
