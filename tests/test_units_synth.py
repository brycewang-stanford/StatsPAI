"""Units of measurement: synthetic control, DiD and balancing weights.

Multiplying the outcome by ``c`` multiplies an estimate, its standard error and
its interval by ``c`` and leaves the p-value alone. Multiplying a covariate by
``c`` changes nothing about the effect. Solvers with absolute tolerances, fixed
ridges and fixed floors broke both. The factors are powers of two, which are
exact in floating point, so the tolerance only has to cover the few operations
that mix the data with constants (an intercept column, the stopping rule of an
iterative solver): 1e-7 relative unless a test says otherwise.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FACTORS = [2.0**10, 2.0**-10, 2.0**17, 2.0**-17]
IDS = ["2^10", "2^-10", "2^17", "2^-17"]
RTOL = 1e-7


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _headline(res):
    """(estimate, se, ci low, ci high) and the p-value."""
    ci = np.asarray(res.ci, dtype=float).ravel()
    scaled = np.array([res.estimate, res.se, *ci], dtype=float)
    return scaled, float(res.pvalue)


def _same(new, old, c=1.0, rtol=RTOL):
    a, p_a = _headline(new)
    b, p_b = _headline(old)
    # A bound near zero is compared on the scale of the interval.
    np.testing.assert_allclose(a / c, b, rtol=rtol, atol=rtol * np.nanmax(np.abs(b)))
    np.testing.assert_allclose(p_a, p_b, rtol=1e-6)


# --------------------------------------------------------------------------
# Synthetic control, one treated unit
# --------------------------------------------------------------------------

J, T, T0 = 9, 18, 12
ARGS = dict(outcome="y", unit="unit", time="time", treated_unit=0, treatment_time=T0)


def _panel(seed=3):
    r = np.random.default_rng(seed)
    f = r.normal(size=(T, 2)).cumsum(0) * 0.5
    load = r.uniform(0, 1.5, (J + 1, 2))
    y = r.uniform(7, 9, J + 1) + f @ load.T + r.normal(0, 0.3, (T, J + 1))
    y[T0:, 0] += 2.0
    w = r.normal(5, 2, J + 1)
    return pd.DataFrame(
        [(j, t, y[t, j], w[j] + 0.1 * t) for j in range(J + 1) for t in range(T)],
        columns=["unit", "time", "y", "x"],
    )


PANEL = _panel()

METHODS = {
    "classic": {},
    "penalized": {},
    "demeaned": {},
    "detrended": {},
    "unconstrained": {},
    "elastic_net": {},
    "augmented": {},
    "mc": dict(seed=1),
    "penscm": {},
    "cluster": {},
    "sparse": {},
    "kernel_ridge": {},
    "bsts": dict(seed=1),
    "bayesian": dict(n_iter=300, n_warmup=100, seed=1),
    "scpi": dict(sims=10, seed=1),
}


@pytest.fixture(scope="module")
def synth_base():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {m: sp.synth(PANEL, method=m, **ARGS, **kw) for m, kw in METHODS.items()}


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
@pytest.mark.parametrize("method", sorted(METHODS))
def test_synth_scales_with_the_outcome(method, c, synth_base):
    frame = PANEL.assign(y=PANEL.y * c)
    res = sp.synth(frame, method=method, **ARGS, **METHODS[method])
    _same(res, synth_base[method], c)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
@pytest.mark.parametrize(
    "method", ["augmented", "mc", "penscm", "sparse", "kernel", "kernel_ridge", "bsts"]
)
def test_synth_ignores_the_units_of_a_covariate(method, c):
    kw = dict(ARGS, method=method, covariates=["x"], **METHODS.get(method, {}))
    _same(sp.synth(PANEL.assign(x=PANEL.x * c), **kw), sp.synth(PANEL, **kw))


def test_default_ridge_is_one_percent_of_the_donor_variance():
    wide = PANEL.pivot(index="time", columns="unit", values="y").loc[: T0 - 1]
    donors = wide.drop(columns=0)
    var = float(((donors - donors.mean()) ** 2).to_numpy().mean())
    for c in (1.0, 2.0**10, 2.0**-10):
        res = sp.robust_synth(PANEL.assign(y=PANEL.y * c), **ARGS)
        np.testing.assert_allclose(
            res.model_info["l2_penalty"], 0.01 * var * c**2, rtol=1e-12
        )
    # A number given by the user is used as it is.
    res = sp.robust_synth(PANEL, **ARGS, l2_penalty=0.25)
    assert res.model_info["l2_penalty"] == 0.25


def test_penalised_weights_satisfy_the_kkt_conditions():
    """min ||y1 - Y0'w||^2 + lam sum_j w_j d_j on the simplex, solved exactly."""
    from statspai.synth.penscm import _penalized_weights

    wide = PANEL.pivot(index="time", columns="unit", values="y").loc[: T0 - 1]
    y1, y0 = wide[0].to_numpy(), wide.drop(columns=0).to_numpy().T
    dist = ((y0 - y1) ** 2).sum(axis=1)
    lam = 0.05
    w = _penalized_weights(y1, y0, dist, lam, "pairwise")
    assert w.min() >= 0.0
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    grad = 2.0 * y0 @ (y0.T @ w - y1) + lam * dist
    level = float(w @ grad)
    size = float(np.abs(grad).max())
    assert grad.min() >= level - 1e-10 * size
    np.testing.assert_allclose(grad[w > 0], level, atol=1e-10 * size)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_staggered_synth_scales(c):
    tr = (PANEL.unit == 0) & (PANEL.time >= 11) | (PANEL.unit == 1) & (PANEL.time >= 14)
    frame = PANEL.assign(tr=tr.astype(int))
    kw = dict(outcome="y", unit="unit", time="time", treatment="tr")
    base = sp.staggered_synth(frame, **kw)
    _same(sp.staggered_synth(frame.assign(y=frame.y * c), **kw), base, c)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_synth_experimental_design_picks_the_same_units(c):
    kw = dict(outcome="y", unit="unit", time="time", k=2)
    base = sp.synth_experimental_design(PANEL, **kw)
    res = sp.synth_experimental_design(PANEL.assign(y=PANEL.y * c), **kw)
    assert list(res.selected) == list(base.selected)
    for u, w in base.weights.items():
        np.testing.assert_allclose(res.weights[u], w, atol=1e-7)


@pytest.mark.parametrize("method", ["bsts", "plugin"])
@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_causal_impact_scales(c, method):
    r = np.random.default_rng(4)
    e = np.zeros(60)
    for t in range(1, 60):
        e[t] = 0.7 * e[t - 1] + r.normal(0, 0.3)
    x = np.sin(np.arange(60) / 4.0)
    frame = pd.DataFrame(dict(t=range(60), x=x, y=10 + x + e))
    kw = dict(y="y", time="t", intervention_time=45, covariates=["x"], method=method)
    base = sp.causal_impact(frame, **kw)
    _same(sp.causal_impact(frame.assign(y=frame.y * c), **kw), base, c)
    _same(sp.causal_impact(frame.assign(x=frame.x * c), **kw), base)


# --------------------------------------------------------------------------
# Difference in differences
# --------------------------------------------------------------------------


def _staggered(seed=1, n=72, periods=6):
    r = np.random.default_rng(seed)
    g = r.choice([0, 4, 5], n, p=[0.4, 0.3, 0.3])
    a, x = r.normal(5, 1, n), r.normal(1, 0.5, n)
    d = pd.DataFrame(
        [(i, t, g[i], x[i]) for i in range(n) for t in range(1, periods + 1)],
        columns=["id", "t", "g", "x"],
    )
    d["d"] = ((d.g > 0) & (d.t >= d.g)).astype(int)
    d["xt"] = r.normal(0, 1, len(d))
    d["y"] = (
        a[d.id]
        + 0.3 * d.t
        + 0.2 * d.x * d.t
        + d.d * (1 + 0.5 * d.x)
        + r.normal(0, 0.5, len(d))
    )
    return d


DID = _staggered()


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_honest_did_smoothness_scales(c):
    def fit(frame, unit):
        es = sp.sun_abraham(frame, y="y", g="g", t="t", i="id")
        sets = sp.honest_did(es, method="smoothness", m_grid=[0.0, 0.1 * unit])
        ends = sets[["ci_lower", "ci_upper"]].to_numpy(dtype=float)
        return np.append(ends.ravel(), sp.breakdown_m(es, method="smoothness")) / unit

    np.testing.assert_allclose(
        fit(DID.assign(y=DID.y * c), c), fit(DID, 1.0), rtol=1e-6, atol=1e-8
    )


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_harvest_did_scales(c):
    kw = dict(outcome="y", unit="id", time="t", cohort="g")
    _same(sp.harvest_did(DID.assign(y=DID.y * c), **kw), sp.harvest_did(DID, **kw), c)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_did_forest_unit_standard_errors_scale(c):
    kw = dict(y="y", id="id", time="t", cohort="g", x=["x"], n_estimators=100)
    kw.update(min_group_size=5, random_state=1)
    base = sp.did_forest(DID, **kw)
    res = sp.did_forest(DID.assign(y=DID.y * c), **kw)
    se = base.unit_cate["cate_se"].to_numpy()
    assert np.median(se) > 0
    np.testing.assert_allclose(res.unit_cate["cate_se"] / c, se, rtol=RTOL)


@pytest.mark.parametrize("c", [2.0**20, 2.0**-20], ids=["2^20", "2^-20"])
@pytest.mark.parametrize("estimator", ["dr", "ipw", "reg"])
def test_a_covariate_in_small_units_is_not_dropped(estimator, c):
    """Its variance is below 1e-12 at 2^-20; it used to leave the model."""
    frame = DID.assign(x=DID.x * c)
    kw = dict(y="y", g="g", t="t", i="id", x=["x"], estimator=estimator)
    base = sp.callaway_santanna(DID, **kw)
    _same(sp.callaway_santanna(frame, **kw), base)
    # and the covariate matters here
    plain = sp.callaway_santanna(DID, y="y", g="g", t="t", i="id")
    assert abs(plain.estimate - base.estimate) > 0.1 * base.se


@pytest.mark.parametrize("c", [2.0**20, 2.0**-20], ids=["2^20", "2^-20"])
def test_bacon_with_a_covariate_adds_up_to_the_regression(c):
    out = sp.bacon_decomposition(
        DID.assign(y=DID.y * c), y="y", treat="d", time="t", id="id", covariates=["xt"]
    )
    np.testing.assert_allclose(out["weighted_sum"], out["beta_twfe"], rtol=1e-9)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_lp_did_ignores_the_units_of_a_control(c):
    kw = dict(y="y", unit="id", time="t", treatment="d", horizons=(-2, 1))
    base = sp.lp_did(DID, controls=["xt"], **kw)
    _same(sp.lp_did(DID.assign(xt=DID.xt * c), controls=["xt"], **kw), base)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_did_calibrated_simulation_scales(c):
    kw = dict(y="y", id="id", time="t", cohort="g", n_sims=3, seed=1)
    kw["estimators"] = ("twfe", "callaway_santanna")
    base = sp.did_calibrated_simulation(DID, effect=0.5, **kw).table
    res = sp.did_calibrated_simulation(
        DID.assign(y=DID.y * c), effect=0.5 * c, **kw
    ).table
    np.testing.assert_allclose(res.mean_estimate / c, base.mean_estimate, rtol=RTOL)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_bjs_pretrend_joint_accepts_a_rescaled_fit(c):
    kw = dict(y="y", group="id", time="t", first_treat="g")

    def test(frame):
        fit = sp.did_imputation(frame, horizon=[0, 1, -1, -2], **kw)
        return sp.bjs_pretrend_joint(fit, frame, n_boot=12, seed=1, **kw)

    base, res = test(DID), test(DID.assign(y=DID.y * c))
    np.testing.assert_allclose(res["statistic"], base["statistic"], rtol=1e-6)


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_bridge_did_sc_scales(c):
    kw = dict(y="y", unit="unit", time="time", treated_unit=0, treatment_time=T0)
    base = sp.bridge(kind="did_sc", data=PANEL, **kw)
    res = sp.bridge(kind="did_sc", data=PANEL.assign(y=PANEL.y * c), **kw)
    for name in ("estimate_a", "se_a", "estimate_b", "se_b", "estimate_dr", "se_dr"):
        np.testing.assert_allclose(
            getattr(res, name) / c, getattr(base, name), rtol=RTOL, err_msg=name
        )
    np.testing.assert_allclose(res.diff_p, base.diff_p, rtol=1e-6)


# --------------------------------------------------------------------------
# Balancing weights and matching: the units of a covariate
# --------------------------------------------------------------------------


def _cross_section(seed=2, n=240):
    r = np.random.default_rng(seed)
    a, b = r.normal(1, 1, n), r.normal(0, 2, n)
    t = r.binomial(1, 1 / (1 + np.exp(1.5 - 0.7 * a + 0.2 * b)))
    return pd.DataFrame(dict(a=a, b=b, t=t, y=1 + a + 0.3 * b + t + r.normal(size=n)))


CROSS = _cross_section()


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
@pytest.mark.parametrize("objective", ["variance", "entropy"])
def test_sbw_ignores_the_units_of_a_covariate(objective, c):
    kw = dict(y="y", treat="t", covariates=["a", "b"], estimand="atc", delta=0.05)
    kw["objective"] = objective
    _same(sp.sbw(CROSS.assign(a=CROSS.a * c), **kw), sp.sbw(CROSS, **kw))


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
@pytest.mark.parametrize("moments", [1, 2, 3])
def test_ebalance_ignores_the_units_of_a_covariate(moments, c):
    """At 2^17 and three moments the standard error used to be 66% too large."""
    kw = dict(y="y", treat="t", covariates=["a", "b"], moments=moments)
    _same(sp.ebalance(CROSS.assign(a=CROSS.a * c), **kw), sp.ebalance(CROSS, **kw))


@pytest.mark.parametrize("c", FACTORS, ids=IDS)
def test_genmatch_balance_ignores_the_units_of_a_covariate(c):
    kw = dict(y="y", treat="t", covariates=["a", "b"])
    kw.update(population_size=8, generations=2)
    base = sp.genmatch(CROSS, **kw)
    res = sp.genmatch(CROSS.assign(a=CROSS.a * c), **kw)
    cols = ["smd_pre", "smd_post"]
    np.testing.assert_allclose(res.balance[cols], base.balance[cols], rtol=1e-9)
    np.testing.assert_allclose(res.att, base.att, rtol=1e-12)


def test_balance_tables_keep_the_digits_of_a_small_covariate():
    """A share of 0.0003 printed with four decimals has one digit left."""
    frame = CROSS.assign(a=CROSS.a * 2.0**-10)
    kw = dict(y="y", treat="t", covariates=["a", "b"])
    mean = frame.loc[frame.t == 1, "a"].mean()
    # the mean keeps four decimals of a standard deviation
    tol = 1e-3 * frame.a.std()
    for table in (sp.match(frame, **kw).detail, sp.ebalance(frame, **kw).detail):
        assert abs(table["mean_treated"].iloc[0] - mean) < tol
