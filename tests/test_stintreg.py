"""``sp.stintreg``: special cases, recovery and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility


def _spells(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    g = rng.integers(0, 3, n)
    t = np.exp(0.8 + 0.5 * x - 0.3 * (g == 1)) * rng.weibull(1.5, n)
    return pd.DataFrame({"t": np.maximum(t, 1e-3), "x": x, "g": g})


@pytest.mark.parametrize("dist", ["weibull", "lognormal", "gompertz", "ggamma"])
def test_exact_and_right_censored_rows_are_survreg(dist):
    d = _spells()
    d["e"] = (d["t"] < 4).astype(int)
    d["lo"] = np.minimum(d["t"], 4)
    d["hi"] = np.where(d["e"] == 1, d["lo"], np.nan)
    a = sp.stintreg("lo + hi ~ x", data=d, dist=dist)
    b = sp.survreg("lo ~ x", data=d, event="e", dist=dist)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-7)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)
    assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], rel=1e-11)


def test_likelihood_by_hand():
    """The four kinds of rows, log-normal, against scipy."""
    d = _spells(120, 1)
    d["lo"], d["hi"] = np.floor(d["t"]), np.floor(d["t"]) + 1
    d.loc[:20, "hi"] = np.inf
    d.loc[21:40, "lo"] = d.loc[21:40, "hi"] = d.loc[21:40, "t"]
    fit = sp.stintreg("lo + hi ~ x", data=d, dist="lognormal")
    b0, b1, ln_s = fit.params
    law = stats.lognorm(s=np.exp(ln_s), scale=np.exp(b0 + b1 * d["x"]))
    exact = d["lo"] == d["hi"]
    with np.errstate(divide="ignore"):
        ll = np.where(
            exact, law.logpdf(d["lo"]), np.log(law.cdf(d["hi"]) - law.cdf(d["lo"]))
        )
    assert fit.model_info["ll"] == pytest.approx(ll.sum(), rel=1e-12)
    info = fit.model_info
    n_left = int(((d["lo"] == 0) & ~exact & np.isfinite(d["hi"])).sum())
    assert info["n_left_censored"] == n_left
    assert info["n_uncensored"] == int(exact.sum())
    open_rows = int(((d["lo"] > 0) & ~exact).sum())
    assert info["n_interval"] + info["n_right_censored"] == open_rows
    # a row that is only known to end in (0, inf) says nothing
    empty = int(((d["lo"] == 0) & np.isinf(d["hi"])).sum())
    assert empty > 0 and fit.data_info["nobs"] == len(d) - empty


def test_ph_and_aft_weibull_are_one_model():
    d = _spells()
    d["lo"], d["hi"] = np.floor(d["t"]), np.floor(d["t"]) + 1
    aft = sp.stintreg("lo + hi ~ x", data=d)
    ph = sp.stintreg("lo + hi ~ x", data=d, metric="ph")
    assert ph.model_info["ll"] == pytest.approx(aft.model_info["ll"], rel=1e-12)
    p = np.exp(ph.params["ln_p"])
    assert ph.params["x"] == pytest.approx(-aft.params["x"] * p, rel=1e-7)
    assert ph.params["ln_p"] == pytest.approx(-aft.params["log(sigma)"], rel=1e-7)


def test_coverage_with_wide_intervals():
    """Intervals about as wide as the median duration: the 95% interval
    covers the truth and the shape is recovered."""
    rng = np.random.default_rng(4)
    reps, hit, shape = 150, 0, []
    for _ in range(reps):
        x = rng.normal(size=250)
        t = np.exp(0.5 + 0.5 * x) * rng.weibull(1.5, 250)
        lo = 2.0 * np.floor(t / 2.0)
        d = pd.DataFrame({"lo": lo, "hi": lo + 2.0, "x": x})
        fit = sp.stintreg("lo + hi ~ x", data=d)
        hit += abs(fit.params["x"] - 0.5) < 1.96 * fit.std_errors["x"]
        shape.append(np.exp(-fit.params["log(sigma)"]))
    # 150 replications of a 95% interval: at least 135 hits with prob. 0.998
    assert hit >= 135
    # mean of the shape 1.5: simulation sd below 0.2 per fit
    assert np.mean(shape) == pytest.approx(1.5, abs=0.06)


def test_units_index_and_missing_rows():
    d = _spells()
    d["lo"], d["hi"] = np.floor(d["t"]), np.floor(d["t"]) + 1
    base = sp.stintreg("lo + hi ~ x + C(g)", data=d)
    big = d.assign(lo=365.0 * d["lo"], hi=365.0 * d["hi"])
    days = sp.stintreg("lo + hi ~ x + C(g)", data=big)
    assert days.params["_cons"] - base.params["_cons"] == pytest.approx(
        np.log(365.0), abs=1e-7
    )
    np.testing.assert_allclose(days.params.iloc[1:], base.params.iloc[1:], rtol=1e-6)
    # a shuffled frame with string labels and rows that carry nothing
    extra = pd.DataFrame({"lo": [np.nan, 1.0], "hi": [np.nan, 2.0], "x": [0.0, np.nan]})
    mixed = pd.concat([d, extra]).sample(frac=1, random_state=0)
    mixed["g"] = mixed["g"].fillna(0)
    mixed.index = [f"r{i}" for i in range(len(mixed))]
    again = sp.stintreg("lo + hi ~ x + C(g)", data=mixed)
    assert again.data_info["nobs"] == len(d)
    np.testing.assert_allclose(again.params, base.params, rtol=1e-7)
    assert again.predict().index.tolist() == [
        i for i, ok in zip(mixed.index, mixed["x"].notna() & mixed["hi"].notna()) if ok
    ]


def test_predictions_are_consistent():
    d = _spells()
    d["lo"], d["hi"] = np.floor(d["t"]), np.floor(d["t"]) + 1
    fit = sp.stintreg("lo + hi ~ x + C(g)", data=d, dist="ggamma")
    new = pd.DataFrame({"x": [0.3], "g": [2]})
    median = float(fit.predict(new).iloc[0])
    surv = fit.predict(new, what="survival", times=[median, 2 * median])
    assert surv.iloc[0, 0] == pytest.approx(0.5, abs=1e-10)

    def s(u):
        return float(fit.predict(new, what="survival", times=[u]).iloc[0, 0])

    area = integrate.quad(s, 0, 60, limit=200)[0]
    assert float(fit.predict(new, what="mean").iloc[0]) == pytest.approx(area, rel=1e-6)
    # the hazard is minus the slope of log S
    h, e = float(fit.predict(new, what="hazard", times=[1.0]).iloc[0, 0]), 1e-5
    assert h == pytest.approx((np.log(s(1 - e)) - np.log(s(1 + e))) / (2 * e), rel=1e-6)


def test_collinear_covariate_is_reported():
    d = _spells()
    d["lo"], d["hi"], d["x2"] = np.floor(d["t"]), np.floor(d["t"]) + 1, 2 * d["x"] + 1
    with pytest.warns(UserWarning, match="x2"):
        fit = sp.stintreg("lo + hi ~ x + x2", data=d)
    assert list(fit.params.index) == ["_cons", "x", "log(sigma)"]


def test_errors():
    d = _spells(50)
    d["lo"], d["hi"] = np.floor(d["t"]), np.floor(d["t"]) + 1
    with pytest.raises(MethodIncompatibility, match="not available"):
        sp.stintreg("lo + hi ~ x", data=d, dist="gamma2")
    with pytest.raises(MethodIncompatibility, match="no metric='ph' form"):
        sp.stintreg("lo + hi ~ x", data=d, dist="lognormal", metric="ph")
    with pytest.raises(MethodIncompatibility, match="lo > hi"):
        sp.stintreg("lo + hi ~ x", data=d.assign(lo=d["hi"] + 0.5))
    with pytest.raises(MethodIncompatibility, match="must name the lower"):
        sp.stintreg("lo ~ x", data=d)
    with pytest.raises(ColumnNotFound):
        sp.stintreg("lo + upper ~ x", data=d)
    with pytest.raises(DataInsufficient, match="same side"):
        sp.stintreg("lo + hi ~ x", data=d.assign(hi=np.nan, lo=d["t"]))
    with pytest.raises(MethodIncompatibility, match="ancillary"):
        sp.stintreg("lo + hi ~ x", data=d, dist="exponential", ancillary=["x"])
