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
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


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


# --- close to collinear, which is not collinear ------------------------------


@pytest.fixture(scope="module")
def ages() -> pd.DataFrame:
    """Balanced, with a year that differs by unit, its powers and centred ones."""
    rng = np.random.default_rng(8)
    N, T = 15, 18
    i, t = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    yr = 1965.0 + rng.integers(0, 30, N)[i] + t + rng.integers(0, 3, N * T) / 2
    c = (yr - 1990) / 10
    d = pd.DataFrame({"id": i, "t": t, "x1": rng.normal(size=N * T)})
    d["x2"] = rng.normal(size=N * T)
    for p in (1, 2, 3):
        d[f"yr{p}"], d[f"c{p}"] = yr**p, c**p
    a, b = rng.normal(size=N)[i], 0.5 + 0.2 * rng.normal(size=N)[i]
    d["y"] = a + b * d["x1"] - 0.2 * d["x2"] + 0.3 * c + rng.normal(size=N * T)
    d["yc"] = d["y"].clip(lower=0)
    d["cnt"] = rng.poisson(np.exp(0.2 * a + 0.3 * d["x1"]))
    return d


@pytest.mark.parametrize("name", [n for n in FITS if n != "xtpoisson_irr"])
@pytest.mark.parametrize("top", [2, 3])
def test_powers_of_a_calendar_year(ages, name, top):
    """Raw and centred powers span one space: the other slopes are the same.

    The cross-product of ``1, yr, yr^2, yr^3`` is singular in double
    precision; the normal equations gave slopes of any size, silently.
    """
    raw = [f"yr{p}" for p in range(1, top + 1)]
    cen = [f"c{p}" for p in range(1, top + 1)]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*omitted because of")
        a, b = (FITS[name](ages, ["x1", "x2", *v]) for v in (raw, cen))
    at = ["x1", "x2"]
    np.testing.assert_allclose(a.params[at], b.params[at], rtol=1e-7)
    # xttobit_fe: the Hessian of the trimmed objective is not rescaled
    rtol = 1e-5 if name == "xttobit_fe" else 1e-7
    np.testing.assert_allclose(a.std_errors[at], b.std_errors[at], rtol=rtol)
    for stat in ("chi2", "F", "chi2_constancy", "r2"):
        if stat in b.model_info:
            assert a.model_info[stat] == pytest.approx(b.model_info[stat], rel=1e-5)


def test_pooled_cce_keeps_the_digits_of_a_large_level(ages):
    """The constant is projected off, so a level added to a variable is nothing.

    Raw cubes of a year lost seven digits of the standard error to that level.
    """
    fits = [
        FITS["xtmg_pooled"](ages, ["x1", "x2", *(f"{v}{p}" for p in (1, 2, 3))])
        for v in ("yr", "c")
    ]
    at = ["x1", "x2"]
    np.testing.assert_allclose(fits[0].params[at], fits[1].params[at], rtol=1e-8)
    np.testing.assert_allclose(
        fits[0].std_errors[at], fits[1].std_errors[at], rtol=1e-8
    )


@pytest.mark.parametrize("level", [0.0, 1.0, 1e6])
def test_pooled_cce_omits_a_regressor_that_moves_in_one_unit_only(level):
    """Its period means are the variable itself there; zero or level elsewhere."""
    rng = np.random.default_rng(5)
    N, T = 12, 20
    d = pd.DataFrame({"id": np.repeat(np.arange(N), T), "t": np.tile(np.arange(T), N)})
    d["x1"] = rng.normal(size=N * T)
    d["x3"] = level + np.where(d["id"] == 3, np.round(rng.normal(size=N * T), 3), 0.0)
    d["y"] = d["x1"] + rng.normal(size=N * T)
    kw = dict(id="id", time="t", method="cce_pooled")
    with pytest.warns(UserWarning, match="x3 omitted"):
        fit = sp.xtmg(d, "y ~ x1 + x3", **kw)
    assert [o["variable"] for o in fit.model_info["omitted"]] == ["x3"]
    assert list(fit.params.index) == ["x1"]


@pytest.mark.parametrize("corr", ["independent", "ar1", "psar1"])
def test_a_redundant_column_takes_only_itself_out(corr):
    """``dd = 2 x1`` goes with ``x1``; the powers of the year and the constant stay."""
    rng = np.random.default_rng(12)
    N, T = 12, 30
    d = pd.DataFrame({"id": np.repeat(np.arange(N), T), "t": np.tile(np.arange(T), N)})
    d["x1"] = rng.normal(size=N * T)
    d["dd"] = 2 * d["x1"]
    d["yr"] = 1990.0 + d["t"]
    d["yr2"] = d["yr"] ** 2
    d["y"] = 1 + 0.5 * d["x1"] - 0.03 * (d["t"] - 10) ** 2 + rng.normal(size=N * T)
    kw = dict(y="y", correlation=corr, **KEYS)
    base = sp.xtpcse(d, x=["x1", "yr", "yr2"], **kw)
    with pytest.warns(UserWarning, match="x1 omitted"):
        full = sp.xtpcse(d, x=["x1", "dd", "yr", "yr2"], **kw)
    assert full.model_info["omitted"] == [
        {"variable": "x1", "reason": "collinear with 'dd'"}
    ]
    assert list(full.params.index) == ["dd", "yr", "yr2", "_cons"]
    np.testing.assert_allclose(2 * full.params["dd"], base.params["x1"], rtol=1e-8)
    same = ["yr", "yr2", "_cons"]
    np.testing.assert_allclose(full.params[same], base.params[same], rtol=1e-8)
    np.testing.assert_allclose(full.std_errors[same], base.std_errors[same], rtol=1e-8)
    assert full.model_info["r2"] == pytest.approx(base.model_info["r2"], rel=1e-10)


@pytest.mark.parametrize("rhotype", ["theil", "nagar"])
def test_rho_counts_the_regressors_of_its_own_regression(panel, rhotype):
    """A regressor constant within panels adds nothing to the demeaned fit."""
    kw = dict(y="y", rhotype=rhotype, **KEYS)
    base = sp.xtregar(panel, x=["x1", "x2"], **kw).model_info["rho_ar"]
    full = sp.xtregar(panel, x=["z", "x1", "x2"], **kw).model_info["rho_ar"]
    assert full == pytest.approx(base, rel=1e-12)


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


def test_spatial_iv_repeated_names(ring):
    d, W = ring
    kw = dict(y="y", W=W)
    base = sp.spatial_iv(d, endog=["d"], exog=["x1"], instruments=["z1", "z2"], **kw)
    with pytest.warns(UserWarning, match="x1 omitted because of .*with 'x1'"):
        twice = sp.spatial_iv(
            d, endog=["d"], exog=["x1", "x1"], instruments=["z1", "z2"], **kw
        )
    pd.testing.assert_frame_equal(twice.coefficients, base.coefficients, rtol=1e-9)
    # an included regressor, or one instrument twice, is no further instrument
    for z in (["z1", "z2", "x1"], ["z1", "z2", "z1"]):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = sp.spatial_iv(d, endog=["d"], exog=["x1"], instruments=z, **kw)
        pd.testing.assert_frame_equal(res.coefficients, base.coefficients, rtol=1e-9)
        assert res.detail["instruments"] == base.detail["instruments"]


@pytest.mark.parametrize(
    "roles,name",
    [
        (dict(endog=["d"], exog=["d", "x1"], instruments=["z1", "z2"]), "d"),
        (dict(endog=["d"], exog=["d", "x1"]), "d"),
        (dict(endog=["d"], exog=["x1"], instruments=["d", "z1"]), "d"),
        (dict(endog=["d"], exog=["y", "x1"], instruments=["z1"]), "y"),
        (dict(endog=["d", "y"], exog=["x1"], instruments=["z1", "z2"]), "y"),
    ],
)
def test_spatial_iv_one_role_per_variable(ring, roles, name):
    d, W = ring
    with pytest.raises(MethodIncompatibility, match=f"'{name}' is listed as"):
        sp.spatial_iv(d, y="y", W=W, **roles)


@pytest.mark.parametrize("lag", [True, False])
def test_spatial_iv_does_not_depend_on_units(ring, lag):
    d, W = ring
    d = d.assign(x1s=d["x1"] * 1e-9, z1s=d["z1"] * 1e7, ds=d["d"] * 1e7)
    kw = dict(y="y", W=W, include_WY=lag)
    base = sp.spatial_iv(d, endog=["d"], exog=["x1"], instruments=["z1", "z2"], **kw)
    res = sp.spatial_iv(d, endog=["ds"], exog=["x1s"], instruments=["z1s", "z2"], **kw)
    ref, got = (r.coefficients.set_index("variable") for r in (base, res))
    np.testing.assert_allclose(got["z"], ref["z"], rtol=1e-9)
    assert got.loc["ds", "coef"] * 1e7 == pytest.approx(ref.loc["d", "coef"], rel=1e-9)


@pytest.mark.parametrize("top", [2, 3])
def test_spatial_iv_powers_of_a_calendar_year(ring, top):
    d, W = ring
    yr = 1990.0 + np.random.default_rng(1).integers(0, 30, len(d))
    for p in (1, 2, 3):
        d = d.assign(**{f"yr{p}": yr**p, f"c{p}": ((yr - 2005) / 10) ** p})
    a, b = (
        sp.spatial_iv(
            d,
            y="y",
            endog=["d"],
            exog=["x1", *(f"{v}{p}" for p in range(1, top + 1))],
            W=W,
            instruments=["z1", "z2"],
        ).coefficients.set_index("variable")
        for v in ("yr", "c")
    )
    at = ["d", "rho (WY)", "x1"]
    np.testing.assert_allclose(a.loc[at, "coef"], b.loc[at, "coef"], rtol=1e-7)
    np.testing.assert_allclose(a.loc[at, "se"], b.loc[at, "se"], rtol=1e-7)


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


def test_largest_columns_of_equal_size_keeps_the_first():
    dm = np.r_[np.ones(20), np.zeros(33)]
    X = np.column_stack([dm, 1 - dm, np.ones(53)])
    keep, omitted = largest_columns(X, ["dm", "df", "_cons"])
    assert keep == [0, 2] and omitted[0]["variable"] == "df"
    keep, omitted = largest_columns(X[:, [1, 0, 2]], ["df", "dm", "_cons"])
    assert keep == [0, 2] and omitted[0]["variable"] == "dm"


def test_nearly_collinear_design_is_left_alone():
    """Only an exact dependence is acted on; Stata's 1e-9 rule is not used."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    X = np.column_stack([np.ones(200), x, x + 1e-5 * rng.normal(size=200)])
    assert largest_columns(X, ["_cons", "x", "x_near"]) == ([0, 1, 2], [])
    # an exact dependence elsewhere does not change that
    Z = np.column_stack([X, 5 * X[:, 1]])
    keep, omitted = largest_columns(Z, ["_cons", "x", "x_near", "x5"])
    assert keep[0] == 0 and 3 in keep and 2 in keep
    assert [o["variable"] for o in omitted] == ["x"]
