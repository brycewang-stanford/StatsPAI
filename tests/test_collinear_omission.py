"""A collinear regressor is omitted with a note, and nothing else moves.

The fit with the redundant column equals the fit without it: estimates,
covariance, degrees of freedom. The numbers of Stata and plm for the same
calls are in ``reference_parity/test_collinear_regressors_parity.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._collinear import largest_columns
from statspai.exceptions import DataInsufficient, IdentificationFailure


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Unbalanced, string ids, shuffled rows, odd index, missing values."""
    rng = np.random.default_rng(5)
    N, T = 15, 14
    i, t = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    a, z = rng.normal(size=N)[i], rng.normal(size=N)[i]
    d = pd.DataFrame({"id": [f"u{v:02d}" for v in i], "t": t, "z": z})
    d["x1"] = rng.normal(size=N * T) + 0.3 * a
    d["x2"] = 2 * rng.normal(size=N * T)
    d["g"] = rng.integers(0, 3, N * T)
    d["y"] = 1 + 0.6 * d["x1"] - 0.4 * d["x2"] + a + rng.normal(size=N * T)
    d["yc"] = d["y"].clip(lower=0)
    d["cnt"] = rng.poisson(np.exp(0.3 * d["x1"] + 0.4 * a))
    d.loc[rng.choice(N * T, 9, replace=False), "x2"] = np.nan
    d["three"] = d["x1"] / 3 - d["x2"] / 7 + 0.1  # depends on two and the constant
    d["half"] = d["x1"] / 2
    for j in range(3):
        d[f"g{j}"] = (d["g"] == j).astype(int)
    d.index = pd.Index(np.arange(N * T) * 3 + 11)
    return d.sample(frac=1.0, random_state=2)


KEYS = dict(id="id", time="t")
FITS = {
    "xtregar_re": lambda d, x: sp.xtregar(d, y="y", x=x, **KEYS),
    "xtregar_fe": lambda d, x: sp.xtregar(d, y="y", x=x, method="fe", **KEYS),
    "xtregar_nagar": lambda d, x: sp.xtregar(d, y="y", x=x, rhotype="nagar", **KEYS),
    "xtpcse": lambda d, x: sp.xtpcse(d, y="y", x=x, pairwise=True, nmk=True, **KEYS),
    "xtpcse_ar1": lambda d, x: sp.xtpcse(
        d, y="y", x=x, correlation="ar1", hetonly=True, **KEYS
    ),
    "xtpoisson": lambda d, x: sp.xtpoisson(d, "cnt", x, "id"),
    "xtpoisson_irr": lambda d, x: sp.xtpoisson(d, "cnt", x, "id", irr=True),
    "xtrc": lambda d, x: sp.xtrc(d, f"y ~ {' + '.join(x)}", **KEYS),
    "xtrc_swamy": lambda d, x: sp.xtrc(
        d, f"y ~ {' + '.join(x)}", delta="swamy", **KEYS
    ),
    "xtmg": lambda d, x: sp.xtmg(d, f"y ~ {' + '.join(x)}", **KEYS),
    "xtmg_dmg": lambda d, x: sp.xtmg(d, f"y ~ {' + '.join(x)}", method="dmg", **KEYS),
    "xtmg_cce": lambda d, x: sp.xtmg(d, f"y ~ {' + '.join(x)}", method="cce", **KEYS),
    "xtmg_pooled": lambda d, x: sp.xtmg(
        d, f"y ~ {' + '.join(x)}", method="cce_pooled", cce_scaling="unit", **KEYS
    ),
    "xttobit_fe": lambda d, x: sp.xttobit_fe(d, y="yc", x=x, id="id", ll=0),
}


@pytest.mark.parametrize("name", list(FITS))
@pytest.mark.parametrize("extra", ["half", "three"])
def test_fit_equals_the_fit_without_the_column(panel, name, extra):
    fit = FITS[name]
    base = fit(panel, ["x1", "x2"])
    with pytest.warns(UserWarning, match="omitted because of collinearity") as record:
        full = fit(panel, ["x1", "x2", extra])
    notes = [w for w in record if "omitted because of" in str(w.message)]
    assert len(notes) == 1
    assert notes[0].filename == __file__  # points at the call, not inside statspai
    gone = [
        o["variable"] if isinstance(o, dict) else o for o in full.model_info["omitted"]
    ]
    kept = list(full.params.index)
    assert len(gone) == 1 and gone[0] not in kept
    assert len(kept) == len(base.params)
    V = np.asarray(full.data_info["var_cov"])
    assert V.shape == (len(kept), len(kept))
    np.testing.assert_allclose(np.sqrt(np.diag(V)), full.std_errors, rtol=1e-12)
    np.testing.assert_allclose(full.data_info["nobs"], base.data_info["nobs"])
    if "df_resid" in base.data_info:
        assert full.data_info["df_resid"] == base.data_info["df_resid"]
    if gone == [extra]:
        assert kept == list(base.params.index)
        np.testing.assert_allclose(full.params, base.params, rtol=1e-7)
        np.testing.assert_allclose(full.std_errors, base.std_errors, rtol=1e-7)
    else:
        # another member of the set went: the untouched column's t is the same
        # when it is not in the set, the Wald test of all slopes in any case
        def wald(res):
            use = [
                j
                for j, n in enumerate(res.params.index)
                if n in {"x1", "x2", "half", "three"}
            ]
            b = res.params.to_numpy()[use]
            v = np.asarray(res.data_info["var_cov"])[np.ix_(use, use)]
            return b @ np.linalg.solve(v, b)

        if name != "xtrc" and name != "xtrc_swamy":
            np.testing.assert_allclose(wald(full), wald(base), rtol=1e-6)
    # the tables and tests that read a result
    assert gone[0] not in full.tidy()["term"].tolist()
    assert "x2" in full.summary() or gone == ["x2"]
    assert full.to_latex()


@pytest.mark.parametrize("name", ["xtregar_fe", "xtrc", "xtmg", "xttobit_fe"])
def test_time_invariant_regressor(panel, name):
    fit = FITS[name]
    base = fit(panel, ["x1", "x2"])
    with pytest.warns(UserWarning, match="z omitted"):
        full = fit(panel, ["x1", "z", "x2"])
    assert list(full.params.index) == list(base.params.index)
    np.testing.assert_allclose(full.params, base.params, rtol=1e-9)
    np.testing.assert_allclose(full.std_errors, base.std_errors, rtol=1e-9)


@pytest.mark.parametrize("name", ["xtregar_re", "xtpcse", "xtpoisson"])
def test_time_invariant_regressor_stays_without_unit_effects(panel, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "z" in FITS[name](panel, ["x1", "z", "x2"]).params.index


@pytest.mark.parametrize("name", list(FITS))
def test_full_rank_design_has_no_note(panel, name):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*omitted because of")
        res = FITS[name](panel, ["x1", "x2", "g1", "g2"])
    assert res.model_info["omitted"] == []


@pytest.mark.parametrize("name", [n for n in FITS if n != "xtpoisson_irr"])
def test_units_of_the_columns_do_not_decide(panel, name):
    """A tiny column is not a zero column, and a huge one hides nothing."""
    d = panel.assign(x1=panel["x1"] * 1e-9, x2=panel["x2"] * 1e7)
    base, res = FITS[name](panel, ["x1", "x2"]), FITS[name](d, ["x1", "x2"])
    assert res.model_info["omitted"] == []
    for x, size in (("x1", 1e-9), ("x2", 1e7)):
        assert res.params[x] * size == pytest.approx(base.params[x], rel=1e-7)
        assert res.std_errors[x] * size == pytest.approx(base.std_errors[x], rel=1e-7)


@pytest.mark.parametrize("name", [n for n in FITS if not n.startswith("xtpoisson")])
def test_nothing_left_to_estimate(panel, name):
    d = panel.assign(k=3.0, nil=0.0)
    if name.startswith("xtpcse"):  # a mean with its standard error, as in Stata
        with pytest.warns(UserWarning, match="nil omitted"):
            assert len(FITS[name](d, ["k", "nil"]).params) == 1
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(sp.exceptions.StatsPAIError):
            FITS[name](d, ["k", "nil"])


def test_a_later_test_of_the_omitted_term_says_so(panel):
    with pytest.warns(UserWarning, match="half omitted"):
        res = sp.xtregar(panel, y="y", x=["x1", "x2", "half"], **KEYS)
    with pytest.raises(sp.exceptions.StatsPAIError, match="omitted"):
        sp.test(res, "half = 0")
    ok = sp.test(res, "x1 = 0")
    base = sp.test(sp.xtregar(panel, y="y", x=["x1", "x2"], **KEYS), "x1 = 0")
    assert ok["pvalue"] == pytest.approx(base["pvalue"], rel=1e-9)


# --- units that cannot estimate every coefficient ---------------------------


def _exact_panel():
    """``y = 1 + x + q`` without error; ``q`` is constant in two of ten units."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {"id": np.repeat(np.arange(10), 8), "t": np.tile(np.arange(8), 10)}
    )
    d["x"], d["q"] = rng.normal(size=80), rng.normal(size=80)
    d.loc[d["id"] < 2, "q"] = 5.0
    d["y"] = 1 + d["x"] + d["q"]
    return d


def test_partial_unit_is_not_averaged_as_zero():
    """The slope of ``q`` is one in every unit that shows it.

    Counting the two silent units as zeros (Stata xtmg) would report 0.8.
    """
    d = _exact_panel()
    with pytest.warns(UserWarning, match=r"q omitted .*collinear in 2 of 10 units"):
        res = sp.xtmg(d, "y ~ x + q", id="id", time="t")
    assert "q" not in res.params.index
    assert res.params["x"] == pytest.approx(1.0, abs=1e-12)
    q = res.model_info["unit_coefs"]["q"]
    assert q.isna().sum() == 2
    np.testing.assert_allclose(q.dropna(), 1.0, atol=1e-12)
    assert res.model_info["units_partial"] == [0, 1]


def test_partial_unit_with_no_other_slope_is_refused():
    with pytest.raises(DataInsufficient, match="collinear"):
        sp.xtmg(_exact_panel(), "y ~ q", id="id", time="t")


def test_pooltest_counts_the_coefficients_that_were_estimated():
    d = _exact_panel()
    rng = np.random.default_rng(1)
    d["y"] += rng.normal(size=len(d))
    with pytest.warns(UserWarning):
        tests = sp.xtmg(d, "y ~ x + q", id="id", time="t").model_info["pooltest"]
    # 10 units, 3 coefficients each, 2 missing: 28 of 80 degrees of freedom
    assert (tests["pooled"]["df1"], tests["pooled"]["df2"]) == (25.0, 52.0)
    assert (tests["within"]["df1"], tests["within"]["df2"]) == (16.0, 52.0)


def test_pooled_cce_slopes_do_not_depend_on_the_convention():
    d = _exact_panel()
    d["y"] += np.random.default_rng(1).normal(size=len(d))
    with pytest.warns(UserWarning, match="convention"):
        a = sp.xtmg(d, "y ~ x + q", id="id", time="t", method="cce_pooled")
        b = sp.xtmg(
            d, "y ~ q + x", id="id", time="t", method="cce_pooled", cce_scaling="unit"
        )
    np.testing.assert_allclose(a.params, b.params[a.params.index], rtol=1e-10)
    assert a.model_info["omitted"] == []


# --- spatial_iv -------------------------------------------------------------


@pytest.fixture(scope="module")
def ring():
    rng = np.random.default_rng(3)
    n = 80
    W = np.zeros((n, n))
    W[np.arange(n), (np.arange(n) + 1) % n] = 0.5
    W[np.arange(n), (np.arange(n) - 1) % n] = 0.5
    d = pd.DataFrame(rng.normal(size=(n, 4)), columns=["x1", "x2", "z1", "z2"])
    u = rng.normal(size=n)
    d["d"] = 0.5 * d["x1"] + d["z1"] + 0.5 * d["z2"] + 0.5 * u + rng.normal(size=n)
    d["y"] = np.linalg.solve(
        np.eye(n) - 0.3 * W, 1 + d["d"] + 0.4 * d["x1"] - 0.2 * d["x2"] + u
    )
    d["half"] = d["x1"] / 2
    d["dx"] = d["d"] + d["x1"]
    d["k"] = 4.0
    return d, W


@pytest.mark.parametrize("lags", [False, True])
def test_spatial_iv_equals_the_fit_without_the_column(ring, lags):
    d, W = ring
    kw = dict(y="y", W=W, instruments=["z1", "z2"])
    kw.update(lag_instruments=lags, lag_constant=lags)
    base = sp.spatial_iv(d, endog=["d"], exog=["x1", "x2"], **kw)
    with pytest.warns(UserWarning, match="half omitted") as record:
        full = sp.spatial_iv(d, endog=["d"], exog=["x1", "x2", "half"], **kw)
    assert record[0].filename == __file__
    pd.testing.assert_frame_equal(full.coefficients, base.coefficients, rtol=1e-9)
    assert full.rho == pytest.approx(base.rho, rel=1e-9)
    # neither the column nor its lags count as further instruments
    assert full.detail["instruments"] == base.detail["instruments"]
    assert [o["variable"] for o in full.detail["omitted"]] == ["half"]


def test_spatial_iv_keeps_the_exogenous_instrument(ring):
    """``dx = d + x1`` takes the place of ``x1``, which still instruments."""
    d, W = ring
    kw = dict(y="y", W=W, instruments=["z1", "z2"])
    base = sp.spatial_iv(d, endog=["d"], exog=["x1", "x2"], **kw)
    with pytest.warns(UserWarning, match="x1 omitted"):
        full = sp.spatial_iv(d, endog=["d", "dx"], exog=["x1", "x2"], **kw)
    assert "x1" in full.detail["instruments"]
    b = full.coefficients.set_index("variable")["coef"]
    ref = base.coefficients.set_index("variable")["coef"]
    assert b["dx"] == pytest.approx(ref["x1"], rel=1e-9)
    assert b["d"] + b["dx"] == pytest.approx(ref["d"], rel=1e-9)


def test_spatial_iv_constant_column(ring):
    d, W = ring
    kw = dict(y="y", endog=["d"], W=W, instruments=["z1", "z2"])
    base = sp.spatial_iv(d, exog=["x1"], **kw)
    with pytest.warns(UserWarning, match=r"\(Intercept\) omitted"):
        full = sp.spatial_iv(d, exog=["x1", "k"], **kw)
    b = full.coefficients.set_index("variable")["coef"]
    ref = base.coefficients.set_index("variable")["coef"]
    assert 4 * b["k"] == pytest.approx(ref["(Intercept)"], rel=1e-9)
    assert full.rho == pytest.approx(base.rho, rel=1e-9)


def test_spatial_iv_order_condition_is_not_met_by_repeats(ring):
    """Two endogenous regressors need two instruments, not one and its double."""
    d, W = ring
    d = d.assign(z1b=2 * d["z1"], d3=d["d"] + d["z2"])
    with pytest.raises(IdentificationFailure, match="instruments identify only"):
        sp.spatial_iv(
            d,
            y="y",
            endog=["d", "d3"],
            exog=[],
            W=W,
            instruments=["z1", "z1b"],
            include_WY=False,
        )


# --- the rule ---------------------------------------------------------------


def test_largest_columns_picks_by_size_not_by_order():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
    X = np.column_stack([X, 3 * X[:, 1]])
    names = ["_cons", "a", "b", "a3"]
    keep, omitted = largest_columns(X, names)
    assert keep == [0, 2, 3]
    assert omitted == [{"variable": "a", "reason": "collinear with 'a3'"}]
    keep, omitted = largest_columns(X[:, [0, 3, 2, 1]], ["_cons", "a3", "b", "a"])
    assert keep == [0, 1, 2]
    assert largest_columns(X[:, :3], names[:3]) == ([0, 1, 2], [])


def test_nearly_collinear_design_is_left_alone():
    """Only an exact dependence is acted on; Stata's 1e-9 rule is not used."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    X = np.column_stack([np.ones(200), x, x + 1e-5 * rng.normal(size=200)])
    assert largest_columns(X, ["_cons", "x", "x_near"]) == ([0, 1, 2], [])
