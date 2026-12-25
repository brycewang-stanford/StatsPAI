"""Option values of common estimators that lead to an engine compared with R
or Stata elsewhere: the same numbers as that engine called directly.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    units, periods = 10, 20
    f = np.cumsum(rng.normal(size=(periods, 2)), axis=0)
    y = 10 + f @ rng.uniform(0, 1, (units, 2)).T
    y += rng.normal(0, 0.2, (periods, units))
    y[14:, 0] += 2
    out = pd.DataFrame(
        {
            "unit": np.repeat([f"u{i}" for i in range(units)], periods),
            "t": np.tile(np.arange(periods), units),
            "y": y.T.ravel(),
        }
    )
    out["d"] = ((out.unit == "u0") & (out.t >= 14)).astype(int)
    out["y2"] = 2 * out.y + rng.normal(size=len(out))
    return out


ONE = dict(unit="unit", time="t", treated_unit="u0", treatment_time=14)


@pytest.mark.parametrize(
    "method,direct,options",
    [
        ("detrended", "demeaned_synth", dict(variant="detrended")),
        ("elastic_net", "robust_synth", dict(variant="elastic_net")),
        ("discos", "discos", {}),
        ("distributional", "discos", {}),
        ("scpi", "scpi", {}),
        ("prediction_interval", "scpi", {}),
    ],
)
def test_synth_method_is_the_named_function(panel, method, direct, options):
    seed = {} if options else dict(seed=1)
    a = sp.synth(panel, outcome="y", method=method, **ONE, **seed)
    b = getattr(sp, direct)(panel, outcome="y", **ONE, **options, **seed)
    assert np.isfinite(a.estimate) and a.estimate == b.estimate
    np.testing.assert_array_equal(a.se, b.se)
    np.testing.assert_array_equal(a.ci, b.ci)


@pytest.fixture(scope="module")
def cross():
    rng = np.random.default_rng(12)
    n = 400
    out = pd.DataFrame(rng.normal(size=(n, 4)), columns=["z1", "z2", "x", "u"])
    out["d"] = out.z1 + 0.5 * out.z2 + 0.3 * out.x + out.u + rng.normal(size=n)
    out["y"] = 1 + 0.5 * out.d + out.x + out.u + rng.normal(size=n)
    out["g"] = rng.integers(0, 25, n)
    return out


F = "y ~ (d ~ z1 + z2) + x"


@pytest.mark.parametrize(
    "a,b",
    [
        (dict(robust="jackknife", cluster="g"), dict(robust="cr3", cluster="g")),
        (dict(robust="boottest", cluster="g"), dict(robust="wild", cluster="g")),
        (dict(robust="wre", cluster="g"), dict(robust="wild", cluster="g")),
        (dict(vcov="HC0"), dict(robust="hc0")),
        (dict(vcov="HC3"), dict(robust="hc3")),
        (dict(vcov="iid"), dict(robust="nonrobust")),
        (dict(vcov={"CRV1": "g"}), dict(cluster="g")),
    ],
    ids=str,
)
def test_ivreg_variance_words(cross, a, b):
    one, two = sp.ivreg(F, cross, **a), sp.ivreg(F, cross, **b)
    pd.testing.assert_series_equal(one.params, two.params)
    pd.testing.assert_series_equal(one.std_errors, two.std_errors)
    other = sp.ivreg(F, cross, robust="hc1").std_errors
    assert not np.allclose(one.std_errors, other, rtol=1e-6)


@pytest.mark.parametrize("vce", ["hc0", "hc1", "hc2", "hc3"])
def test_rdrandinf_2sls_is_iv_in_the_window(vce):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 400)
    z = (x >= 0).astype(int)
    t = (rng.uniform(size=400) < 0.2 + 0.6 * z).astype(int)
    d = pd.DataFrame(dict(x=x, z=z, t=t, y=1 + t + rng.normal(size=400) * (1 + t)))
    fit = sp.rdrandinf(
        d, "y", "x", wl=-0.5, wr=0.5, fuzzy="t", fuzzy_stat="tsls", vce=vce, n_perms=5
    )
    ref = sp.iv("y ~ (t ~ z)", d[d.x.abs() <= 0.5], robust=vce)
    assert fit.estimate == pytest.approx(ref.params["t"], rel=1e-10)
    assert fit.se == pytest.approx(ref.std_errors["t"], rel=1e-10)


def test_sbw_squares_are_covariates():
    rng = np.random.default_rng(3)
    X = ["a", "b"]
    d = pd.DataFrame(rng.normal(size=(300, 2)), columns=X)
    d["t"] = (rng.uniform(size=300) < 1 / (1 + np.exp(-0.5 * d.a))).astype(int)
    d["y"] = d.t + d.a + d.b**2 + rng.normal(size=300)
    long = d.assign(a2=d.a**2, b2=d.b**2)
    a = sp.sbw(d, treat="t", covariates=X, y="y", include_squares=True)
    b = sp.sbw(long, treat="t", covariates=X + ["a2", "b2"], y="y")
    np.testing.assert_allclose(a.weights, b.weights, rtol=1e-8, atol=1e-12)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-9)
    assert a.estimate != sp.sbw(d, treat="t", covariates=X, y="y").estimate


@pytest.fixture(scope="module")
def staggered():
    rng = np.random.default_rng(5)
    rows = []
    for c in range(24):
        first = 4 if c < 8 else (6 if c < 16 else 0)
        level = rng.normal()
        for t in range(9):
            effect = 1.5 * (first > 0 and t >= first)
            y = level + 0.2 * t + effect + rng.normal(scale=0.3)
            rows.append(dict(c=c, t=t, g=first, y=y))
    return pd.DataFrame(rows)


def test_cluster_staggered_lags_choose_the_rows_averaged(staggered):
    call = (staggered, "y", "c", "t", "g")
    full = sp.cluster_staggered_rollout(*call, lags=4).event_study
    for lags in (0, 1, 3):
        fit = sp.cluster_staggered_rollout(*call, lags=lags)
        kept = full[full.rel_time <= lags].reset_index(drop=True)
        pd.testing.assert_frame_equal(fit.event_study.reset_index(drop=True), kept)
        after = kept[kept.rel_time >= 0]
        assert fit.overall_att == pytest.approx(after.att.mean(), rel=1e-12)


def test_pretrends_test_names_the_leads_by_their_number():
    b = np.array([0.1, -0.2, 0.05, 0.9, 1.1])
    a = np.random.default_rng(1).normal(size=(5, 5))
    V = (a @ a.T + np.eye(5)) / 50
    one = sp.pretrends_test(b, sigma=V, num_pre_periods=3)
    two = sp.pretrends_test(b, sigma=V, event_times=[-4, -3, -2, 0, 1])
    wald = b[:3] @ np.linalg.solve(V[:3, :3], b[:3])
    assert one["statistic"] == pytest.approx(wald, rel=1e-10)
    assert one["statistic"] == two["statistic"] and one["pvalue"] == two["pvalue"]


@pytest.mark.parametrize("t_max", [0.0, 1.0, 1.96, 1e6])
def test_ps_blocks_splits_until_t_is_below_the_limit(t_max):
    rng = np.random.default_rng(2)
    ps = rng.uniform(0.1, 0.9, 1500)
    d = pd.DataFrame(dict(ps=ps, t=(rng.uniform(size=1500) < ps).astype(int)))
    fit = sp.ps_blocks(d, "t", "ps", t_max=t_max)
    if t_max == 1e6:
        assert fit.n_blocks == 1
    finer = sp.ps_blocks(d, "t", "ps", t_max=t_max / 2)
    assert finer.n_blocks >= fit.n_blocks
    if t_max == 0.0:
        assert fit.n_blocks > sp.ps_blocks(d, "t", "ps").n_blocks


def test_twoway_cluster_is_regress_with_a_factor_per_term(cross):
    d = cross.assign(h=np.arange(len(cross)) % 7)
    one = sp.twoway_cluster(sp.regress("y ~ x + u", d), d, cluster1="g", cluster2="h")
    two = sp.regress("y ~ x + u", d, cluster=["g", "h"], cluster_df="per_term")
    np.testing.assert_allclose(one.std_errors, two.std_errors, rtol=1e-10)
