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
