"""``sp.discrete_hazard``: brute-force likelihoods, recovery, edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


def _spells(n=400, seed=0, K=10, frailty="gamma"):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    if frailty == "gamma":
        v = rng.gamma(1.0, 1.0, n)
    else:
        v = np.where(rng.random(n) < 0.4, np.exp(2.0), 1.0)
    weeks, ended = np.full(n, K), np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for t in range(1, K + 1):
        h = 1 - np.exp(-v * np.exp(-2.5 + 0.8 * x + 0.5 * np.log(t)))
        hit = alive & (rng.random(n) < h)
        weeks[hit], ended[hit] = t, 1
        alive &= ~hit
    return pd.DataFrame({"weeks": weeks, "exit": ended, "x": x})


def _long(d):
    out = d.assign(id=np.arange(len(d))).loc[lambda f: f.index.repeat(f["weeks"])]
    out["t"] = out.groupby("id").cumcount() + 1
    out["exit"] = ((out["t"] == out["weeks"]) & (out["exit"] == 1)).astype(int)
    return out.reset_index(drop=True)


def _by_hand(d, b, mix):
    """``sum log E_v prod_t``, the mixture given as a function of the two
    conditional probabilities of a spell."""
    total = 0.0
    for k, e, x in d.itertuples(index=False):
        risk = np.exp(
            b["_cons"] + b["x"] * x + b["log(_period)"] * np.log(np.arange(1, k + 1))
        )

        def spell(v):
            h = 1 - np.exp(-v * risk)
            return np.prod(1 - h[:-1]) * (h[-1] if e else 1 - h[-1])

        total += np.log(mix(spell))
    return total


def test_gamma_likelihood_against_numerical_integration():
    d = _spells(60)
    fit = sp.discrete_hazard("weeks + exit ~ x", data=d, baseline="log")
    s = fit.frailty_distribution.loc["variance", "estimate"]
    law = stats.gamma(a=1 / s, scale=s)
    # over the probability scale: the density may be unbounded at zero
    u, w = np.polynomial.legendre.leggauss(400)
    v, w = law.ppf(0.5 * (u + 1)), 0.5 * w
    ll = _by_hand(d, fit.params, lambda f: sum(wi * f(vi) for vi, wi in zip(v, w)))
    # 1e-5: 400 nodes on the quantile scale
    assert fit.model_info["ll"] == pytest.approx(ll, rel=1e-5)


def test_mass_point_likelihood_by_hand():
    d = _spells(150, seed=2, frailty="points")
    fit = sp.discrete_hazard(
        "weeks + exit ~ x", data=d, baseline="log", frailty="mass_points"
    )
    f = fit.frailty_distribution["estimate"]
    mass, prob = np.exp(f[["m1", "m2"]]), f[["Pr(type1)", "Pr(type2)"]]
    ll = _by_hand(d, fit.params, lambda g: sum(p * g(v) for p, v in zip(prob, mass)))
    assert fit.model_info["ll"] == pytest.approx(ll, rel=1e-11)
    assert mass.iloc[1] > 1 and prob.sum() == pytest.approx(1.0, abs=1e-14)
    # posterior types average to the mixing probabilities at the maximum
    post = fit.type_probabilities
    assert post.shape == (150, 2)
    np.testing.assert_allclose(post.mean(), prob, atol=1e-6)


def test_recovers_the_frailty_model_and_shows_the_bias_without_it():
    d = _spells(4000, seed=3)
    fit = sp.discrete_hazard("weeks + exit ~ x", data=d, baseline="log")
    truth = {"_cons": -2.5, "x": 0.8, "log(_period)": 0.5, "ln_varg": 0.0}
    for name, value in truth.items():
        assert abs(fit.params[name] - value) < 4 * fit.std_errors[name], name
        assert fit.std_errors[name] < 0.2, name
    plain = fit.model_info["no_frailty_params"]
    # ignoring the frailty pulls the duration dependence down by far more
    # than its standard error
    assert plain["log(_period)"] < 0.5 - 4 * fit.std_errors["log(_period)"]
    assert fit.model_info["lr_pvalue"] < 1e-6


def test_person_period_and_spell_data_agree():
    d = _spells(300)
    a = sp.discrete_hazard("weeks + exit ~ x", data=d, baseline="log")
    rows = _long(d).sample(frac=1, random_state=0)
    rows.index = [f"r{i}" for i in range(len(rows))]
    b = sp.discrete_hazard("exit ~ x", data=rows, id="id", time="t", baseline="log")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-8)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-8)
    assert b.predict().index.is_unique and set(b.predict().index) == set(rows.index)


def test_dummies_baseline_skips_periods_without_events():
    """The same likelihood as a cloglog with period dummies on the rows of
    the periods in which something happened."""
    d = _spells(400)
    d = d[~((d["weeks"] == 4) & (d["exit"] == 1))]
    fit = sp.discrete_hazard(
        "weeks + exit ~ x", data=d, baseline="dummies", frailty="none"
    )
    assert "_period=4" not in fit.params and "_period=5" in fit.params
    rows = _long(d)
    glm = sp.cloglog("exit ~ x + C(t)", data=rows[rows["t"] != 4])
    names = ["Intercept", "x"] + [k for k in glm.params.index if "C(t)" in k]
    np.testing.assert_allclose(fit.params, glm.params[names], rtol=1e-6)
    assert fit.data_info["nobs"] == int((rows["t"] != 4).sum())


def test_hazards_follow_the_life_table():
    d = _spells(600, seed=4).drop(columns="x")
    fit = sp.discrete_hazard(
        "weeks + exit ~ 1", data=d, baseline="dummies", frailty="none"
    )
    new = pd.DataFrame(
        {"_spell": 1, "_period": np.arange(1, 11)}, index=list("abcdefghij")
    )
    table = _long(d).groupby("t")["exit"].mean().to_numpy()
    got = fit.predict(new)
    np.testing.assert_allclose(got, table, rtol=1e-8)
    assert got.index.equals(new.index)
    surv = fit.predict(new, what="survival")
    np.testing.assert_allclose(surv, np.cumprod(1 - table), rtol=1e-8)
    with pytest.raises(MethodIncompatibility, match="no event was observed"):
        fit.predict(new.assign(_period=11))


def test_marginal_predictions_average_over_the_frailty():
    d = _spells(800, seed=4)
    fit = sp.discrete_hazard("weeks + exit ~ x", data=d, baseline="log")
    new = pd.DataFrame({"_spell": 1, "_period": np.arange(1, 6), "x": 0.3})
    h = fit.predict(new).to_numpy()
    cum = np.cumsum(-np.log1p(-h))
    s = fit.frailty_distribution.loc["variance", "estimate"]
    u, w = np.polynomial.legendre.leggauss(400)
    v = stats.gamma(a=1 / s, scale=s).ppf(0.5 * (u + 1))
    want = np.exp(-np.outer(cum, v)) @ (0.5 * w)
    got = fit.predict(new, what="marginal_survival").to_numpy()
    # 1e-4: quadrature on the quantile scale, unbounded at one
    np.testing.assert_allclose(got, want, rtol=1e-4)
    marginal = fit.predict(new, what="marginal_hazard").to_numpy()
    np.testing.assert_allclose(1 - marginal, got / np.append(1.0, got[:-1]), rtol=1e-12)
    # the survivors are selected on a low frailty
    assert np.all(marginal < h) and np.all(np.diff(marginal / h) < 0)


def test_cluster_by_subject_is_robust():
    rows = _long(_spells(200))
    kw = {"data": rows, "id": "id", "time": "t", "baseline": "log"}
    robust = sp.discrete_hazard("exit ~ x", vce="robust", **kw)
    cluster = sp.discrete_hazard("exit ~ x", cluster="id", **kw)
    np.testing.assert_allclose(robust.std_errors, cluster.std_errors, rtol=1e-10)


def test_late_entry_and_separation_warn():
    rows = _long(_spells(200))
    late = rows[~((rows["id"] < 20) & (rows["t"] == 1))]
    with pytest.warns(AssumptionWarning, match="first observed after the first"):
        sp.discrete_hazard("exit ~ x", data=late, id="id", time="t")
    d = _spells(200).assign(
        never=lambda f: ((f["exit"] == 0) & (f.index % 2 == 0)) * 1.0
    )
    with pytest.warns(ConvergenceWarning, match="flat"):
        sp.discrete_hazard("weeks + exit ~ x + never", data=d, frailty="none")


def test_errors():
    d = _spells(50)
    rows = _long(d)
    with pytest.raises(MethodIncompatibility, match="mecloglog"):
        sp.discrete_hazard("weeks + exit ~ x", data=d, frailty="normal")
    with pytest.raises(MethodIncompatibility, match="n_points"):
        sp.discrete_hazard(
            "weeks + exit ~ x", data=d, frailty="mass_points", n_points=9
        )
    with pytest.raises(MethodIncompatibility, match="whole periods"):
        sp.discrete_hazard("weeks + exit ~ x", data=d.assign(weeks=d["weeks"] + 0.5))
    with pytest.raises(MethodIncompatibility, match="both id= and time="):
        sp.discrete_hazard("exit ~ x", data=rows, id="id")
    with pytest.raises(MethodIncompatibility, match="two rows for the same period"):
        sp.discrete_hazard("exit ~ x", data=rows.assign(t=1), id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="rows after its event"):
        sp.discrete_hazard("exit ~ x", data=rows.assign(exit=1), id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="must be 0/1"):
        sp.discrete_hazard("weeks + exit ~ x", data=d.assign(exit=d["exit"] + 1))
    with pytest.raises(DataInsufficient, match="no event"):
        sp.discrete_hazard("weeks + exit ~ x", data=d.assign(exit=0))
    with pytest.raises(IdentificationFailure, match="not identified"):
        sp.discrete_hazard("weeks + exit ~ 1", data=d, baseline="dummies")
    with pytest.raises(ColumnNotFound):
        sp.discrete_hazard("weeks ~ x", data=d, event="ended")
