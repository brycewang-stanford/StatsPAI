"""Options that only choose or translate another function's call.

Each test compares the option with the call it stands for; the target
functions have their own comparisons with R and Stata.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("measure", ["RR", "OR", "HR", "OLS", "SMD"])
def test_unified_sensitivity_measure_is_that_of_evalue(measure):
    """``'SMD'`` was divided by the outcome SD as if it were a raw coefficient."""
    ratio = measure in ("RR", "OR", "HR")
    fit = SimpleNamespace(
        estimate=1.8 if ratio else 0.4,
        se=0.1,
        ci=(1.4, 2.3) if ratio else (0.2, 0.6),
        pvalue=0.001,
    )
    options = dict(ci=fit.ci) if ratio else dict(se=fit.se)
    if measure == "OLS":
        options["sd"] = 2.0
    ref = sp.evalue(fit.estimate, measure=measure, **options)
    for sd in [2.0] if measure == "OLS" else [2.0, None]:
        out = sp.unified_sensitivity(fit, measure=measure, outcome_sd=sd)
        assert out.e_value_point == ref["evalue_estimate"]
        assert out.e_value_ci == ref["evalue_ci"]


@pytest.fixture(scope="module")
def visits():
    rng = np.random.default_rng(3)
    n, T = 300, 4
    d = pd.DataFrame({"id": np.repeat(np.arange(n), T), "t": np.tile(np.arange(T), n)})
    d["v"] = np.repeat(rng.normal(size=n), T)
    d["l"] = 0.5 * d.v + rng.normal(size=n * T)
    d["a"] = (rng.random(n * T) < 1 / (1 + np.exp(-0.6 * d.l))).astype(int)
    d["dose"] = 0.5 * d.l + rng.normal(size=n * T)
    d["y"] = d.a + 0.5 * d.dose + d.l + rng.normal(size=n * T)
    return d


@pytest.mark.parametrize("treat,kind", [("a", "binary"), ("dose", "continuous")])
def test_explicit_treat_type_is_what_auto_finds(visits, treat, kind):
    where = dict(treat=treat, id="id", time="t", time_varying=["l"], baseline=["v"])
    np.testing.assert_array_equal(
        sp.stabilized_weights(visits, **where),
        sp.stabilized_weights(visits, treat_type=kind, **where),
    )
    a = sp.msm(visits, y="y", **where)
    b = sp.msm(visits, y="y", treat_type=kind, **where)
    assert (a.estimate, a.se) == (b.estimate, b.se)


@pytest.mark.parametrize("options", [{}, dict(test="levene_wilcoxon")], ids=str)
@pytest.mark.parametrize("regression", ["gam", "linear"])
def test_icp_nonlinear_is_the_function_of_that_name(options, regression):
    rng = np.random.default_rng(8)
    e = np.repeat([0, 1], 150)
    X = pd.DataFrame({"a": rng.normal(size=300) + e, "b": rng.normal(size=300)})
    y = np.sin(X.a) + 0.3 * rng.normal(size=300)
    a = sp.icp(X, y, e, method="nonlinear", regression=regression, **options)
    b = sp.nonlinear_icp(X, y, e, regression=regression, **options)
    assert a.to_dict() == b.to_dict()
    assert a.regression == regression


def test_lognormal_interval_of_a_standardised_rate():
    args = ([10, 30, 60], [1000, 2000, 1500], [0.5, 0.3, 0.2])
    out = sp.direct_standardize(*args, ci_method="lognormal")
    r, se = out.rate, out.se
    z = 1.959963984540054
    want = r * np.exp(np.array([-1, 1]) * z * se / r)
    np.testing.assert_allclose(out.ci, want, rtol=1e-12)
    assert sp.direct_standardize(*args).se == se


def test_hanley_variance_of_the_auc():
    """Hanley and McNeil's Q1 = A / (2 - A), Q2 = 2 A^2 / (1 + A)."""
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40), np.zeros(70)]
    out = sp.roc_curve(y, rng.normal(size=110) + y, se_method="hanley")
    A = out.auc
    q1, q2 = A / (2 - A), 2 * A**2 / (1 + A)
    v = A * (1 - A) + 39 * (q1 - A**2) + 69 * (q2 - A**2)
    assert out.auc_se == pytest.approx(np.sqrt(v / (40 * 70)), rel=1e-12)


def test_bjs_pretrend_joint_takes_the_cluster_either_way():
    rng = np.random.default_rng(4)
    n, T = 60, 8
    d = pd.DataFrame({"i": np.repeat(np.arange(n), T), "t": np.tile(np.arange(T), n)})
    d["g"] = np.repeat(rng.choice([0, 4, 6], n), T)
    d["s"] = d.i % 15
    d["y"] = d.i / 50 + d.t + ((d.g > 0) & (d.t >= d.g)) + rng.normal(size=n * T)
    names = dict(group="i", time="t", first_treat="g")
    fit = sp.did_imputation(d, y="y", **names, horizon=list(range(-3, 2)))
    run = dict(data=d, y="y", **names, n_boot=20, seed=2)
    a = sp.bjs_pretrend_joint(fit, cluster="s", **run)
    b = sp.bjs_pretrend_joint(fit, vce="cluster s", **run)
    c = sp.bjs_pretrend_joint(fit, **run)
    stat = [k for k, v in a.items() if isinstance(v, float)]
    assert stat and all(a[k] == b[k] for k in stat)
    assert any(a[k] != c[k] for k in stat)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def network():
    rng = np.random.default_rng(0)
    n = 10
    A = np.triu((rng.random((n, n)) < 0.35).astype(int), 1)
    A = A + A.T
    Z = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0])
    return rng.normal(size=n) + Z, Z, A


@pytest.mark.parametrize("thresholds", [(0.0, 0.5), (0.0, 0.34, 0.67), (0.4,)])
def test_exposure_thresholds_by_full_enumeration(network, thresholds):
    """Horvitz-Thompson means with probabilities from all 2^10 assignments."""
    Y, Z, A = network
    deg = A.sum(axis=1)
    share = lambda z: np.where(deg > 0, A @ z / np.maximum(deg, 1), 0.0)
    bins = lambda z: sum((share(z) >= t).astype(int) for t in thresholds)
    draws = [np.array([(k >> i) & 1 for i in range(10)]) for k in range(1024)]
    levels = [(own, b) for own in (0, 1) for b in range(len(thresholds) + 1)]
    prob = {
        (own, b): np.mean([(z == own) & (bins(z) == b) for z in draws], axis=0)
        for own, b in levels
    }
    levels = [lev for lev in levels if prob[lev].any()]  # no share is below 0
    eligible = np.all([prob[lev] > 0 for lev in levels], axis=0)
    out = sp.network_exposure(
        Y, Z, A, mapping="fraction", thresholds=thresholds, p_treat=0.5, estimator="ht"
    )
    assert out.n_eligible == eligible.sum()
    table = out.estimates.set_index("exposure")["mean_Y(d)"]
    compared = 0
    for own, b in levels:
        hit = eligible & (Z == own) & (bins(Z) == b)
        if hit.any():
            ref = np.sum(Y[hit] / prob[own, b][hit]) / eligible.sum()
            np.testing.assert_allclose(table[f"z{own}_b{b}"], ref, rtol=1e-12)
            compared += 1
    assert compared >= 3


def _regression_on_neighbours(kind):
    def statistic(Y, Z, A, focal):
        k, deg = A @ Z, A.sum(axis=1)
        s = (k > 0).astype(float) if kind == "any" else k / np.maximum(deg, 1)
        X = np.column_stack([np.ones(len(Y)), Z, s])[focal]
        return np.linalg.lstsq(X, np.asarray(Y)[focal], rcond=None)[0][2]

    return statistic


def _mean_gap(Y, Z, A, focal):
    y, z = np.asarray(Y)[focal], np.asarray(Z)[focal]
    return y[z == 1].mean() - y[z == 0].mean()


@pytest.mark.parametrize(
    "null,name,fn",
    [
        ("no_spillover", "neighbor_share", _regression_on_neighbours("share")),
        ("no_spillover", "any_neighbor", _regression_on_neighbours("any")),
        ("no_effect", "difference_in_means", _mean_gap),
    ],
)
def test_interference_statistic_written_out(null, name, fn):
    rng = np.random.default_rng(5)
    n = 60
    A = np.zeros((n, n), dtype=int)
    for i in range(n):  # ring with two neighbours a side: no isolated unit
        for j in (1, 2):
            A[i, (i + j) % n] = A[(i + j) % n, i] = 1
    Z = rng.permutation(np.repeat([0, 1], n // 2))
    Y = Z + 0.4 * (A @ Z) + rng.normal(size=n)
    options = dict(null=null, n_perm=200, seed=2)
    a = sp.interference_test(Y, Z, A, statistic=name, **options)
    b = sp.interference_test(Y, Z, A, statistic=fn, **options)
    np.testing.assert_allclose(a.statistic, b.statistic, rtol=1e-10)
    assert a.pvalue == b.pvalue


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chain():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["z"] = 2 * d.x + rng.normal(size=n)
    d["y"] = d.z - 0.5 * d.x + rng.normal(size=n)
    d["b"] = (rng.random(n) < 1 / (1 + np.exp(-d.x))).astype(int)
    return d


def test_scm_mechanisms_are_the_regressions_they_name(chain):
    dag = "x -> z; z -> y; x -> y; x -> b"
    fit = sp.fit_scm(chain, dag, regressor="linear")
    pd.testing.assert_frame_equal(
        fit.coefficients(), sp.fit_scm(chain, dag).coefficients()
    )
    coef = fit.coefficients().set_index(["child", "parent"])["coefficient"]
    ols = sp.regress("y ~ x + z", data=chain).params
    for parent, name in (("(Intercept)", "Intercept"), ("x", "x"), ("z", "z")):
        np.testing.assert_allclose(coef["y", parent], ols[name], rtol=1e-9)


@pytest.mark.parametrize("noise", ["equal", "unequal"])
def test_golem_standardize_is_golem_on_standardized_columns(chain, noise):
    d = chain[["x", "y", "z"]] * [1.0, 3.0, 0.2]
    s = (d - d.mean()) / d.std(ddof=0)
    a = sp.golem(d, noise=noise, standardize=True)["weights"]
    b = sp.golem(s, noise=noise, standardize=False)["weights"]
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_notears_mlp_standardize_is_the_fit_on_standardized_columns(chain):
    d = chain[["x", "y", "z"]] * [1.0, 3.0, 0.2]
    s = (d - d.mean()) / d.std(ddof=0)
    a = sp.notears_mlp(d, standardize=True)["weights"]
    b = sp.notears_mlp(s, standardize=False)["weights"]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_explicit_data_type_is_what_auto_finds(chain):
    d = chain[["x", "y", "z"]]
    labels = d.apply(lambda c: pd.cut(c, 3, labels=["l", "m", "h"]).astype(str))
    for frame, kind in ((d, "gaussian"), (labels, "discrete")):
        a = sp.hill_climb(frame)
        b = sp.hill_climb(frame, data_type=kind)
        assert a["data_type"] == kind
        assert (a["score"], str(a["edges"])) == (b["score"], str(b["edges"]))
        a, b = sp.mmpc(frame), sp.mmpc(frame, data_type=kind)
        assert a["data_type"] == kind
        assert (a["n_tests"], a["neighbours"]) == (b["n_tests"], b["neighbours"])


# ---------------------------------------------------------------------------
# Headline and aggregation
# ---------------------------------------------------------------------------


def test_cate_eval_target_changes_only_the_headline(chain):
    args = [chain[c].to_numpy() for c in ("x", "y", "b")] + [chain[["x"]].to_numpy()]
    a = sp.cate_eval(*args, target="AUTOC")
    b = sp.cate_eval(*args, target="QINI")
    assert (a.target, b.target) == ("AUTOC", "QINI")
    for name in ("autoc", "autoc_se", "qini", "qini_se"):
        assert getattr(a, name) == getattr(b, name)


def test_sequential_sdid_cohort_weights():
    rng = np.random.default_rng(1)
    rows = []
    for u in range(40):
        g = 0 if u < 24 else 6 if u < 30 else 8
        unit = rng.normal()
        for t in range(1, 11):
            on = g > 0 and t >= g
            rows.append((u, t, g, unit + 0.2 * t + on * (1 + 0.03 * g) + rng.normal()))
    d = pd.DataFrame(rows, columns=["u", "t", "g", "y"])
    names = dict(outcome="y", unit="u", time="t", cohort="g", n_reps=20, seed=1)
    for scheme, w in (("size", [0.375, 0.625]), ("equal", [0.5, 0.5])):
        out = sp.sequential_sdid(d, cohort_weights=scheme, **names)
        assert list(out.detail["n_treated"]) == [6, 10]
        np.testing.assert_allclose(out.estimate, out.detail["att"] @ w, rtol=1e-12)
        # The cohorts are drawn independently.
        se = np.sqrt((out.detail["se"] ** 2) @ np.square(w))
        np.testing.assert_allclose(out.se, se, rtol=1e-12)


def test_longitudinal_methods_are_the_estimators_they_name(visits):
    where = dict(id="id", time="t", treatment="a", outcome="y")
    history = dict(where, time_varying=["l"], baseline=["v"])
    a = sp.longitudinal_analyze(visits, method="msm", **history)
    b = sp.msm(
        visits,
        y="y",
        treat="a",
        id="id",
        time="t",
        time_varying=["l"],
        baseline=["v"],
        exposure="cumulative",
        trim=0.01,
    )
    assert (a.estimate, a.se) == (b.estimate, b.se)
    a = sp.longitudinal_analyze(visits, method="g-formula", seed=1, **history)
    b = sp.longitudinal_analyze(visits, seed=1, **history)
    assert (a.method, a.estimate, a.se) == (b.method, b.estimate, b.se)

    # A point treatment: the inverse-probability weighted mean of one arm.
    d = visits.copy()
    d["a"] = d.groupby("id")["a"].transform("first")
    last = d.groupby("id").tail(1).reset_index(drop=True)
    p = sp.logit("a ~ v", data=last).params
    last["w"] = 1 + np.exp(-(p["Intercept"] + p["v"] * last.v))
    ref = sp.regress("y ~ 1", data=last[last.a == 1], weights="w", vce="HC0")
    a = sp.longitudinal_analyze(
        d, method="ipw", **dict(where, treatment="a"), baseline=["v"]
    )
    np.testing.assert_allclose(a.estimate, ref.params["Intercept"], rtol=1e-9)
    np.testing.assert_allclose(a.se, ref.std_errors["Intercept"], rtol=1e-9)


@pytest.mark.parametrize("truncate", [None, (0.01, 0.99), (0.1, 0.9)])
def test_transport_truncate_clips_the_odds_weights(truncate):
    rng = np.random.default_rng(6)
    s = pd.DataFrame({"x": rng.normal(size=300), "a": rng.integers(0, 2, 300)})
    s["y"] = s.a * (1 + s.x) + rng.normal(size=300)
    t = pd.DataFrame({"x": rng.normal(0.7, 1, 200)})
    both = pd.concat([s[["x"]].assign(src=1), t.assign(src=0)], ignore_index=True)
    p = sp.logit("src ~ x", data=both).params
    w = np.exp(-(p["Intercept"] + p["x"] * s.x))
    if truncate:
        w = w.clip(*np.quantile(w, truncate))
    ref = sp.regress("y ~ a", data=s.assign(w=w), weights="w", vce="HC0")
    out = sp.transport_weights_fn(s, t, ["x"], "a", "y", truncate=truncate)
    np.testing.assert_allclose(out.effect_transported, ref.params["a"], rtol=1e-7)
    np.testing.assert_allclose(out.se_transported, ref.std_errors["a"], rtol=1e-7)


def test_multi_treatment_reference_only_names_the_control_arm():
    rng = np.random.default_rng(2)
    x = rng.normal(size=600)
    level = np.digitize(0.4 * x + rng.normal(size=600), [-0.5, 0.5])
    d = pd.DataFrame({"x": x, "t": level, "y": level + x + rng.normal(size=600)})
    other = d.assign(t=d.t.map({2: 0, 1: 1, 0: 2}))
    for how in ("influence", "sandwich"):
        kw = dict(outcome_model="linear", se_method=how)
        a = sp.multi_treatment(d, "y", "t", ["x"], reference=2, **kw).detail
        b = sp.multi_treatment(other, "y", "t", ["x"], **kw).detail
        cols = ["estimate", "se"]
        left = a.set_index("treatment").loc[[1, 0], cols]
        right = b.set_index("treatment").loc[[1, 2], cols]
        np.testing.assert_allclose(left, right, rtol=1e-6)


@pytest.fixture(scope="module")
def front():
    rng = np.random.default_rng(8)
    n = 600
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["d"] = (rng.random(n) < 1 / (1 + np.exp(-0.8 * d.x))).astype(int)
    d["m"] = d.d + 0.4 * d.x + rng.normal(size=n)
    d["mb"] = (d.m > 0).astype(int)
    d["y"] = d.m * (1 + 0.5 * d.d) + d.x + rng.normal(size=n)
    return d


@pytest.mark.parametrize("med,kind", [("m", "continuous"), ("mb", "binary")])
def test_front_door_explicit_mediator_type(front, med, kind):
    kw = dict(covariates=["x"], n_boot=5, seed=1)
    a = sp.front_door(front, "y", "d", med, **kw)
    b = sp.front_door(front, "y", "d", med, mediator_type=kind, **kw)
    assert (a.estimate, a.se) == (b.estimate, b.se)


@pytest.mark.parametrize(
    "how,draws,tol", [("marginal", 400_000, 5e-3), ("conditional", 1500, 2e-3)]
)
def test_front_door_integration_reaches_the_closed_form(front, how, draws, tol):
    """With linear models the integral over the mediator is its mean.

    ``tol`` bounds the simulation error of ``n_mc`` draws, not a disagreement.
    """
    arm = [front[front.d == k] for k in (0, 1)]
    y = [sp.regress("y ~ m + x", data=a).params["m"] for a in arm]
    m = [sp.regress("m ~ x", data=a).params for a in arm]
    p = sp.logit("d ~ x", data=front).params
    share = 1 / (1 + np.exp(-(p["Intercept"] + p["x"] * front.x)))
    shift = m[1]["Intercept"] - m[0]["Intercept"] + (m[1]["x"] - m[0]["x"]) * front.x
    exact = np.mean(shift * ((1 - share) * y[0] + share * y[1]))
    fit = sp.front_door(
        front,
        "y",
        "d",
        "m",
        covariates=["x"],
        integrate_by=how,
        n_mc=draws,
        n_boot=2,
        seed=3,
    )
    np.testing.assert_allclose(fit.estimate, exact, atol=tol)


def test_gain_curve_ascending_ranks_the_negated_score(front):
    kw = dict(y="y", treat="d", n_steps=6, n_quantiles=4)
    a = sp.cate_gain_curve(front, front.x, ascending=True, **kw)
    b = sp.cate_gain_curve(front, -front.x, **kw)
    np.testing.assert_allclose(a.auc, b.auc, rtol=1e-12)


def test_rct_heavy_counts_the_trial_twice():
    kw = dict(rct_estimate=0.5, rct_se=0.2, rwd_estimate=0.8, rwd_se=0.1)
    fit = sp.synthesise_evidence(weight_mode="rct_heavy", **kw)
    w = np.array([2 / 0.04, 1 / 0.01])
    w = w / w.sum()
    np.testing.assert_allclose(fit.pooled_estimate, w @ [0.5, 0.8], rtol=1e-12)
    np.testing.assert_allclose(fit.pooled_se, np.hypot(*(w * [0.2, 0.1])), rtol=1e-12)
