"""Items from the 2026-12-08 problem reports on The Remix, QuantEcon and ROS."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# ---------------------------------------------------------------------------
# causal-inference-remix:B1 -- mspe_period as a range
# ---------------------------------------------------------------------------


def _synth_panel(seed=15, n_units=12, n_t=14):
    rng = np.random.default_rng(seed)
    rows = []
    f = rng.normal(size=n_t).cumsum()
    for u in range(n_units):
        load = rng.uniform(0.5, 1.5)
        for t in range(n_t):
            y = load * f[t] + rng.normal(scale=0.3) + (2.0 if u == 0 and t >= 10 else 0)
            rows.append((u, t, y, rng.normal() + load))
    return pd.DataFrame(rows, columns=["unit", "time", "y", "cov"])


_SYNTH = dict(
    outcome="y",
    unit="unit",
    time="time",
    treated_unit=0,
    treatment_time=10,
    special_predictors=[
        ("y", 3, "mean"),
        ("y", 6, "mean"),
        ("cov", slice(0, 8), "mean"),
    ],
    v_method="regression",
    placebo=False,
)


def _weights(res):
    return res.model_info["weights"].set_index("unit")["weight"].sort_index()


def test_synth_mspe_period_slice_is_the_inclusive_range():
    df = _synth_panel()
    as_list = sp.synth(df, mspe_period=list(range(2, 9)), **_SYNTH)
    as_slice = sp.synth(df, mspe_period=slice(2, 8), **_SYNTH)
    np.testing.assert_array_equal(_weights(as_slice), _weights(as_list))


def test_synth_mspe_period_pair_is_two_periods_and_warns():
    df = _synth_panel()
    with pytest.warns(UserWarning, match=r"two periods 2 and 8 only"):
        pair = sp.synth(df, mspe_period=(2, 8), **_SYNTH)
    two = sp.synth(df, mspe_period=[2, 8], **_SYNTH)
    np.testing.assert_array_equal(_weights(pair), _weights(two))
    # adjacent periods have nothing between them: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sp.synth(df, mspe_period=(7, 8), **_SYNTH)


# ---------------------------------------------------------------------------
# causal-inference-remix:B2 -- (b + 1) / (m + 1) next to b / m
# ---------------------------------------------------------------------------


def test_fisher_exact_plus_one_p_value_with_random_draws():
    rng = np.random.default_rng(0)
    d = np.repeat([0, 1], 50)
    df = pd.DataFrame({"y": 3.0 * d + rng.normal(size=100), "d": d})
    r = sp.fisher_exact(df, y="y", treatment="d", statistic="ate", n_perm=200, seed=1)
    assert r.enumerated is False
    # no draw reaches an effect of 3 sd: b = 0
    assert r.p_one_sided == 0.0
    assert r.p_value == 0.0
    assert r.p_one_sided_plus_one == pytest.approx(1 / 201, rel=1e-15)
    assert r.p_value_plus_one == pytest.approx(1 / 201, rel=1e-15)


def test_fisher_exact_plus_one_equals_b_over_m_when_enumerated():
    d = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([0.1, 0.4, 0.2, 0.3, 1.1, 0.9, 1.3, 1.0])
    r = sp.fisher_exact(
        pd.DataFrame({"y": y, "d": d}), y="y", treatment="d", statistic="ate"
    )
    # C(8, 4) = 70 assignments; only the observed one is as extreme
    assert r.enumerated is True
    assert r.n_perm == 70
    assert r.p_one_sided == pytest.approx(1 / 70, rel=1e-12)
    assert r.p_one_sided_plus_one == r.p_one_sided
    assert r.p_value_plus_one == r.p_value


# ---------------------------------------------------------------------------
# quantecon-lectures:D1 -- one place for the log-likelihood
# ---------------------------------------------------------------------------


def _ll_data():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": rng.poisson(np.exp(0.3 + 0.5 * x)),
            "yo": np.digitize(x + rng.normal(size=n), [-0.5, 0.5]),
            "yt": 1 + x + rng.normal(size=n),
        }
    )


def test_log_likelihood_property_reads_each_estimators_store():
    d = _ll_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pois = sp.poisson("y ~ x", data=d)
        glm = sp.glm("y ~ x", data=d, family="poisson")
        olog = sp.ologit("yo ~ x", data=d)
        trunc = sp.truncreg("yt ~ x", data=d[d.yt > 0], ll=0)
        tob = sp.tobit("yt ~ x", data=d, ll=0)
    # the same Poisson likelihood from two estimators
    assert pois.log_likelihood == pytest.approx(glm.log_likelihood, rel=1e-10)
    assert pois.log_likelihood == pois.model_info["ll"]
    assert olog.log_likelihood == olog.model_info["log_likelihood"]
    assert trunc.log_likelihood == trunc.diagnostics["log_likelihood"]
    assert tob.log_likelihood == tob.diagnostics["log_likelihood"]


def test_log_likelihood_absent_without_a_likelihood():
    d = _ll_data()
    r = sp.regress("yt ~ x", data=d)
    r.diagnostics.pop("Log-Likelihood", None)
    assert not hasattr(r, "log_likelihood")


def test_lrtest_between_regressions_still_takes_the_regression_path():
    d = _ll_data()
    small = sp.poisson("y ~ 1", data=d)
    big = sp.poisson("y ~ x", data=d)
    res = sp.lrtest(small, big)
    stat = 2 * (big.log_likelihood - small.log_likelihood)
    assert res.chi2 == pytest.approx(stat, rel=1e-10)
    assert res.df == 1
