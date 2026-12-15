"""``sp.cmtest``: RESET and duration tests, checked on known truths."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _durations(rng, n, sigma=0.7, dist="weibull", cens=4.0):
    x1, x2 = rng.normal(size=n), rng.integers(0, 2, n)
    e = np.log(rng.exponential(size=n)) if dist == "weibull" else rng.normal(size=n)
    t = np.exp(0.5 + 0.4 * x1 - 0.3 * x2 + sigma * e)
    return pd.DataFrame(
        {"t": np.minimum(t, cens), "d": (t < cens).astype(int), "x1": x1, "x2": x2}
    )


def test_probit_reset_opg_form_is_the_normality_test():
    """Same moments, and the outer-product form needs no derivative."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 2))
    d = pd.DataFrame(x, columns=["a", "b"])
    d["y"] = (0.3 + x[:, 0] - 0.5 * x[:, 1] + rng.normal(size=400) > 0).astype(int)
    fit = sp.probit("y ~ a + b", data=d)
    one = sp.cmtest(fit, "reset", opg=True)["statistic"]
    two = sp.cmtest(fit, "normality", opg=True)["statistic"]
    assert one == pytest.approx(two, rel=1e-9)


def test_size_of_the_duration_tests_with_censoring():
    """Rejection rate at 5% under a true Weibull with about 20% censoring.

    ``powers=2``: with the cube the test over-rejects at a few hundred rows
    (15% at n = 400, 8.5% at n = 2000 in 200 replications), as the
    docstring says."""
    rng = np.random.default_rng(20261214)
    reps, hits = 120, {"exponential": 0, "reset": 0}
    for _ in range(reps):
        fit = sp.survreg("t ~ x1 + x2", data=_durations(rng, 1000), event="d")
        for test in hits:
            hits[test] += sp.cmtest(fit, test, powers=2)["pvalue"] < 0.05
    for test, k in hits.items():
        # P(1 <= Binomial(120, 0.05) <= 14) = 0.994
        assert 1 <= k <= 14, (test, k)


def test_moments_are_zero_in_a_large_censored_sample():
    """``E(e^k | observed) - k!`` averages to zero at the truth."""
    rng = np.random.default_rng(3)
    d = _durations(rng, 60_000, cens=1.4)
    fit = sp.survreg("t ~ x1 + x2", data=d, event="d")
    share = 1 - d["d"].mean()
    assert share > 0.35
    out = sp.cmtest(fit, powers=(2, 3, 4))
    assert out["pvalue"] > 0.01
    # sd of the k = 2, 3, 4 moments is below 5, 30, 250
    bound = 4 * np.array([5.0, 30.0, 250.0]) / np.sqrt(len(d))
    assert np.all(np.abs(out["moments"]) < bound)
    # the power of the first censored moment, (c + 1)^2, would be off by the
    # censored share, four times the bound
    assert share > 4 * bound[0]


def test_power_against_the_wrong_distribution_and_the_wrong_index():
    rng = np.random.default_rng(5)
    d = _durations(rng, 1500, dist="lognormal")
    assert sp.cmtest(sp.survreg("t ~ x1 + x2", data=d, event="d"))["pvalue"] < 1e-4
    right = sp.survreg("t ~ x1 + x2", data=d, event="d", dist="lognormal")
    assert sp.cmtest(right)["pvalue"] > 0.01
    d = _durations(rng, 1500)
    d["x1"] = np.exp(d["x1"])  # the index is linear in log(x1)
    bent = sp.survreg("t ~ x1 + x2", data=d, event="d")
    assert sp.cmtest(bent, "reset")["pvalue"] < 1e-6


def test_statistic_does_not_depend_on_the_metric_or_the_time_unit():
    rng = np.random.default_rng(6)
    d = _durations(rng, 500)
    d["s"] = 365.0 * d["t"]
    a = sp.cmtest(sp.survreg("t ~ x1 + x2", data=d, event="d"))
    b = sp.cmtest(sp.survreg("t ~ x1 + x2", data=d, event="d", metric="ph"))
    c = sp.cmtest(sp.survreg("s ~ x1 + x2", data=d, event="d"))
    assert a["statistic"] == pytest.approx(b["statistic"], rel=1e-8)
    assert a["statistic"] == pytest.approx(c["statistic"], rel=1e-6)


@pytest.mark.parametrize(
    "kwargs", [{"dist": "ggamma"}, {"dist": "gompertz"}, {"frailty": "gamma"}]
)
def test_other_duration_models_give_the_likelihood_they_were_fitted_with(kwargs):
    """The design kept for the test reproduces the maximised likelihood,
    with delayed entry, and its residual is -log S."""
    rng = np.random.default_rng(8)
    d = _durations(rng, 600)
    d["t0"] = np.where(np.arange(600) % 3 == 0, 0.5 * d["t"], 0.0)
    fit = sp.survreg("t ~ x1 + x2", data=d, event="d", start="t0", **kwargs)
    kept = fit._cm_design["fit"]
    ll = float(kept.obs(kept.theta, kept.X).sum())
    assert ll == pytest.approx(fit.model_info["ll"], rel=1e-10)
    out = sp.cmtest(fit)
    assert out["df"] == 2 and 0.0 <= out["pvalue"] <= 1.0
    again = pickle.loads(pickle.dumps(fit))
    assert sp.cmtest(again)["statistic"] == pytest.approx(out["statistic"], rel=1e-12)


def test_refusals():
    rng = np.random.default_rng(9)
    d = _durations(rng, 300).assign(g=np.repeat(np.arange(60), 5))
    fit = sp.survreg("t ~ x1", data=d, event="d")
    with pytest.raises(MethodIncompatibility, match="not defined for a duration"):
        sp.cmtest(fit, "normality")
    with pytest.raises(MethodIncompatibility, match="not available"):
        sp.cmtest(fit, "ramsey")
    with pytest.raises(MethodIncompatibility, match="distinct whole numbers"):
        sp.cmtest(fit, powers=(1, 2))
    with pytest.raises(MethodIncompatibility, match="distinct whole numbers"):
        sp.cmtest(fit, powers=(2, 2))
    shared = sp.survreg("t ~ x1", data=d, event="d", shared="g")
    with pytest.raises(MethodIncompatibility, match="shared by a group"):
        sp.cmtest(shared)
