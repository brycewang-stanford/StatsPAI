"""``sp.panel(method='chamberlain')``: input handling, identities, refusals.

The numbers are compared with Stata and R in
``tests/reference_parity/test_chamberlain_parity.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from statspai.panel._chamberlain import fit_minimum_distance
from statspai.panel.panel_reg import _independent_columns

HOW = dict(entity="id", time="t", method="chamberlain")
MD = dict(HOW, cre_estimator="minimum_distance")
BOTH = pytest.mark.parametrize("how", [HOW, MD], ids=["gls", "md"])


@pytest.fixture(scope="module")
def d():
    rng = np.random.default_rng(1982)
    n, t = 120, 4
    unit = np.repeat(np.arange(n), t)
    a = rng.normal(size=n)[unit]
    out = pd.DataFrame({"id": unit, "t": np.tile(np.arange(1, t + 1), n)})
    out["z"] = rng.normal(size=n)[unit]
    out["x1"] = 0.6 * a + rng.normal(size=n * t)
    out["x2"] = rng.normal(size=n * t) - 0.3 * out["x1"]
    out["y"] = 1 + 0.5 * out["x1"] - 0.3 * out["x2"] + 0.2 * out["z"] + a
    out["y"] += rng.normal(size=n * t) + 0.1 * out["t"]
    return out


@BOTH
def test_row_order_labels_and_units_of_measurement(d, how):
    base = sp.panel(d, "y ~ x1 + x2", **how)
    other = d.sample(frac=1, random_state=3)
    other.index = [f"row{i}" for i in range(len(other))]
    other["id"] = "unit " + other["id"].astype(str)
    fit = sp.panel(other, "y ~ x1 + x2", **how)
    np.testing.assert_allclose(fit.params[base.params.index], base.params, rtol=1e-10)
    np.testing.assert_allclose(
        fit.std_errors[base.params.index], base.std_errors, rtol=1e-10
    )
    # fitted values sit on their own rows
    order = d.sample(frac=1, random_state=3).index
    np.testing.assert_allclose(
        fit.predict(as_series=True)[other.index],
        base.predict(as_series=True)[order],
        rtol=1e-9,
    )
    scaled = sp.panel(d.assign(x1=d.x1 * 1e6, y=d.y * 1e-4), "y ~ x1 + x2", **how)
    for name in ("x1", "_lambda_x1_t3"):
        assert scaled.params[name] * 1e10 == pytest.approx(base.params[name], rel=1e-8)
        assert scaled.std_errors[name] * 1e10 == pytest.approx(
            base.std_errors[name], rel=1e-8
        )


def test_mundlak_is_the_projection_with_equal_coefficients(d):
    """x_i1 ... x_iT with one common coefficient is T times the unit mean:
    both slopes are the within estimate."""
    chamberlain = sp.panel(d, "y ~ x1 + x2 + z", **HOW)
    mundlak = sp.panel(d, "y ~ x1 + x2 + z", entity="id", time="t", method="mundlak")
    within = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="fe")
    for fit in (chamberlain, mundlak):
        np.testing.assert_allclose(
            fit.params[["x1", "x2"]], within.params[["x1", "x2"]], rtol=1e-10
        )
    # z does not vary over time: its copies are not in the projection
    assert "z" in chamberlain.params and "_lambda_z_t1" not in chamberlain.params
    assert "_lambda_z_t1" in chamberlain.model_info["projection_omitted"]


def test_the_projection_leaves_the_other_periods(d):
    """The reduced form implied by the estimates: Pi_ts = 1[t = s] b + l_s.
    With one regressor and an outcome that satisfies it exactly, minimum
    distance returns b and l."""
    x = d["x1"].to_numpy().reshape(-1, 4)
    lam = np.array([0.4, -0.2, 0.0, 0.7])
    noise = np.random.default_rng(5).normal(size=x.shape)
    design = np.column_stack([np.ones(len(x)), x])
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    y = np.array([1.0, 2.0, 3.0, 4.0]) + 0.5 * x + (x @ lam)[:, None] + noise
    fit = sp.panel(d.assign(y=y.ravel()), "y ~ x1", **MD)
    np.testing.assert_allclose(fit.params["x1"], 0.5, rtol=1e-10)
    names = [f"_lambda_x1_t{s}" for s in range(1, 5)]
    np.testing.assert_allclose(fit.params[names], lam, atol=1e-10)
    np.testing.assert_allclose(
        list(fit.model_info["period_intercepts"].values()), [1, 2, 3, 4], rtol=1e-9
    )
    assert fit.diagnostics["Minimum distance chi2"] == pytest.approx(0, abs=1e-10)
    assert fit.diagnostics["Minimum distance df"] == 4 * 4 - 5
    pi = fit.data_info["pi"].to_numpy()
    np.testing.assert_allclose(pi, 0.5 * np.eye(4) + lam, atol=1e-10)


@BOTH
def test_predict(d, how):
    fit = sp.panel(d, "y ~ x1 + x2 + z", **how)
    np.testing.assert_allclose(fit.predict(d), fit.predict(), rtol=1e-10)
    some = d[d["id"].isin([3, 50])].iloc[::-1]
    np.testing.assert_allclose(
        fit.predict(newdata=some, as_series=True),
        fit.predict(as_series=True)[some.index],
        rtol=1e-10,
    )
    with pytest.raises(MethodIncompatibility, match="no value of 'x1' in period 4"):
        fit.predict(d[d["t"] < 4])
    with pytest.raises(MethodIncompatibility, match="missing column"):
        fit.predict(d.drop(columns="x2"))
    with pytest.raises(MethodIncompatibility, match="not available"):
        fit.predict(d, what="confidence")
    with pytest.raises(MethodIncompatibility, match="more than one row"):
        fit.predict(pd.concat([d, d.iloc[:1]]))
    later = pd.concat([d, d[d["t"] == 4].assign(t=5)])
    if how is MD:
        with pytest.raises(MethodIncompatibility, match="no intercept for period"):
            fit.predict(later)
    else:
        assert np.isfinite(fit.predict(later)).all()


@BOTH
@pytest.mark.parametrize("names", [("tax", "tax_total"), ("x", "x_t1")])
def test_predict_with_a_name_that_continues_another(d, how, names):
    """``_lambda_tax_t...`` is also the start of ``_lambda_tax_total_t1``."""
    base = sp.panel(d, "y ~ x1 + x2", **how)
    other = d.rename(columns=dict(zip(("x1", "x2"), names)))
    fit = sp.panel(other, "y ~ " + " + ".join(names), **how)
    np.testing.assert_allclose(fit.predict(other), base.predict(), rtol=1e-10)


@BOTH
def test_predict_leaves_out_the_omitted_columns(d, how):
    """``2 * x1`` has no coefficient, nor have its copies."""
    base = sp.panel(d, "y ~ x1", **how)
    twice = d.assign(x3=2 * d["x1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.panel(twice, "y ~ x1 + x3", **how)
    np.testing.assert_allclose(fit.predict(twice), base.predict(), rtol=1e-9)


@BOTH
def test_predict_takes_a_polars_frame(d, how):
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    fit = sp.panel(d, "y ~ x1 + x2", **how)
    np.testing.assert_allclose(
        fit.predict(pl.from_pandas(d)), fit.predict(), rtol=1e-10
    )


@BOTH
def test_refusals(d, how):
    with pytest.raises(MethodIncompatibility, match="1 of 120 units"):
        sp.panel(d.iloc[1:], "y ~ x1", **how)
    with pytest.raises(MethodIncompatibility, match="only once"):
        sp.panel(pd.concat([d, d.iloc[:1]]), "y ~ x1", **how)
    with pytest.raises(DataInsufficient, match="too few"):
        sp.panel(d[d["id"] < 9], "y ~ x1 + x2", **how)
    with pytest.raises(DataInsufficient, match="two periods"):
        sp.panel(d[d["t"] == 1], "y ~ x1", **how)
    with pytest.raises(DataInsufficient, match="no unit has complete rows"):
        sp.panel(d[(d["id"] + d["t"]) % 4 > 0], "y ~ x1", balance=True, **how)
    with pytest.raises(MethodIncompatibility, match="not numeric"):
        sp.panel(d.assign(g=np.where(d.x2 > 0, "a", "b")), "y ~ x1 + g", **how)


def test_balance_uses_the_units_left_after_missing_values(d):
    gap = d.copy()
    gap.loc[[0, 401], "x1"] = np.nan
    whole = d[~d["id"].isin([0, 100])]
    for how in (HOW, MD):
        fit = sp.panel(gap, "y ~ x1", balance=True, **how)
        ref = sp.panel(whole, "y ~ x1", **how)
        np.testing.assert_allclose(fit.params, ref.params, rtol=1e-12)
        assert fit.diagnostics["N entities"] == 118


def test_cre_estimator_belongs_to_chamberlain(d):
    with pytest.raises(MethodIncompatibility, match="does not use it"):
        sp.panel(d, "y ~ x1", entity="id", time="t", cre_estimator="minimum_distance")
    with pytest.raises(MethodIncompatibility, match="is not one of"):
        sp.panel(d, "y ~ x1", cre_estimator="gmm", **HOW)


def test_minimum_distance_refusals_and_warnings(d):
    d = d.assign(st=d["id"] % 20, age=d["t"] + d["id"] % 7)
    for bad in (dict(cluster="st"), dict(robust="driscoll-kraay")):
        with pytest.raises(MethodIncompatibility, match="another variance"):
            sp.panel(d, "y ~ x1", **MD, **bad)
    with pytest.raises(MethodIncompatibility, match="ssc='linearmodels'"):
        sp.panel(d, "y ~ x1", ssc="linearmodels", **MD)
    with pytest.raises(MethodIncompatibility, match="no slope is identified"):
        sp.panel(d, "y ~ z", **MD)
    # what the period intercepts take: a trend, period dummies, age
    plain = sp.panel(d, "y ~ x1", **MD)
    for term in ("t", "C(t)", "age"):
        with pytest.warns(UserWarning, match="period intercepts absorb"):
            fit = sp.panel(d, f"y ~ x1 + {term}", **MD)
        np.testing.assert_allclose(fit.params, plain.params, rtol=1e-9)
    with pytest.raises(DataInsufficient, match="singular"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sp.panel(d[d["id"] < 30], "y ~ x1 + x2", robust="robust", **MD)


def test_the_variance_is_named_and_the_next_step_keeps_the_estimator(d):
    big = pd.concat([d.assign(id=d["id"] + 1000 * k) for k in range(2)])
    fit = sp.panel(big, "y ~ x1", **MD)  # 240 units, 16 coefficients
    assert "classical" not in fit.summary()
    label = fit.to_agent_summary()["inference"]["vcov"]
    assert "any covariance over time" in label and "homoskedastic" in label
    robust = sp.panel(big, "y ~ x1", robust="robust", **MD)
    # the audit still asks for a variance robust to heteroskedasticity
    for result, status in ((fit, "failed"), (robust, "passed")):
        checks = {c["name"]: c["status"] for c in sp.audit(result)["checks"]}
        assert checks["robust_se"] == status
    assert "heteroskedastic" in robust.to_agent_summary()["inference"]["vcov"]

    def refits(result):
        steps = [step["action"] for step in result.next_steps()]
        return [a for a in steps if a.startswith("sp.panel(")]

    # the suggested call is a fit of the same estimator
    (action,) = refits(fit)
    again = eval(action, {"sp": sp, "df": big})
    np.testing.assert_array_equal(again.params, robust.params)
    np.testing.assert_array_equal(again.std_errors, robust.std_errors)
    assert refits(robust) == []
    # 120 units are too few for 16 coefficients
    assert refits(sp.panel(d, "y ~ x1", **MD)) == []
    # GLS: clustered on the unit, on the same sample
    gls = sp.panel(d.iloc[1:], "y ~ x1", balance=True, **HOW)
    (action,) = refits(gls)
    again = eval(action, {"sp": sp, "df": d.iloc[1:]})
    np.testing.assert_allclose(again.params, gls.params, rtol=1e-14)
    assert again.model_info["cluster"] == "id"


def _few_units(d, n, formula="y ~ x1 + x2", **how):
    """The warnings about few units of a fit on the first ``n`` units."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sp.panel(d[d["id"] < n], formula, **MD, **how)
    caught = [w for w in caught if issubclass(w.category, AssumptionWarning)]
    # they name the user's line and stay with the result
    assert all(w.filename == __file__ for w in caught)
    messages = [str(w.message) for w in caught]
    assert fit.model_info["convention_notes"] == messages
    for message in messages:
        assert message[:40] in " ".join(fit.summary().split())
    return messages


def test_few_units_are_reported(d):
    """T = 4 and two regressors: 8 projection columns, 32 moments. The 4 x 4
    weight matrix has N - 9 degrees of freedom and should have 30."""
    assert _few_units(d, 39) == []
    (plain,) = _few_units(d, 38)
    assert "38 units leave 29 degrees of freedom" in plain
    assert "about 10%" in plain and "Prefer cre_estimator='gls'" in plain
    # 32 coefficients of the reduced form from 120 and from 38 units
    (robust,) = _few_units(d, 120, robust="robust")
    assert "of 32 coefficients from 120 units" in robust
    assert "Prefer robust='nonrobust' or cre_estimator='gls'" in robust
    (robust,) = _few_units(d, 38, robust="robust")
    assert "Prefer cre_estimator='gls'" in robust  # nonrobust is no way out
    assert _few_units(d, 120, "y ~ x1", cluster="entity")  # 16 of them
    # the variance of the weight: the standard errors and also the test
    plain, test = _few_units(d, 38, ssc="stata")
    assert "chi-square test of the 22 restrictions" in test
    size = stats.chi2.sf(stats.chi2.ppf(0.95, 22) * (38 - 13) / 38, 22)
    assert f"about {100 * size:.0f}% of samples" in test


def test_the_default_test_keeps_its_size():
    """400 samples of a true model, 50 units: at the 5% level the test with
    the variance at the restricted residuals (the default, plm::piest)
    rejects about 5%; with the variance of the weight (ssc='stata') the
    expected share is 22%, chi2(19) times n / (n - p - T - 1)."""
    rng = np.random.default_rng(1)
    n, t = 50, 5
    reject = {"none": 0, "stata": 0}
    for _ in range(400):
        a = rng.normal(size=(n, 1))
        x = rng.normal(size=(n, t, 1)) + 0.5 * a[:, None]
        y = 0.5 * x[:, :, 0] + a + rng.normal(size=(n, t))
        for ssc in reject:
            fit = fit_minimum_distance(
                y=y,
                x=x,
                x_names=["x"],
                w=x[:, :, 0],
                w_names=[f"l{s}" for s in range(t)],
                robust=False,
                restricted_omega=ssc == "none",
                independent=_independent_columns,
            )
            reject[ssc] += stats.chi2.sf(fit["chi2"], fit["df"]) < 0.05
    # four binomial standard errors around the nominal and expected shares
    assert reject["none"] / 400 == pytest.approx(0.05, abs=0.044)
    assert reject["stata"] / 400 == pytest.approx(0.216, abs=0.083)


def test_joint_test_needs_enough_clusters(d):
    """Two clusters, eight terms (method='mundlak': test_panel_cre_theta)."""
    with pytest.warns(RuntimeWarning, match="CRE / Mundlak test"):
        fit = sp.panel(d.assign(st=d["id"] % 2), "y ~ x1 + x2", cluster="st", **HOW)
    terms = [v for v in fit.params.index if v.startswith("_")]
    assert fit.diagnostics["Chamberlain terms"] == len(terms) == 8
    kept = max(terms, key=lambda v: fit.std_errors[v])
    assert fit.diagnostics["CRE Wald df"] == 1
    assert fit.diagnostics["CRE Wald chi2"] == pytest.approx(
        (fit.params[kept] / fit.std_errors[kept]) ** 2, rel=1e-10
    )
