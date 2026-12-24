"""``sp.sdid(covariate_method='optimized')`` against R ``synthdid``.

Data: ``sp.california_prop99()`` with two deterministic covariates (states
numbered alphabetically from 1, ``t = year - 1970``)::

    x  = 50 + 10 sin(0.7 s + 0.3 t) + 0.5 t
    x2 = cos(1.3 s) t / 10 + sin(0.9 t + s)

written to a CSV with 17 significant digits and, in R ``synthdid`` 0.0.9::

    synthdid_estimate(Y, N0, T0, X = X)

Evidence tier. The estimate, ``beta`` and the weights agree with R to
1e-12: T2 against the implementation of the method's authors.

Stata ``sdid`` 2.0.2 runs the same iteration. Its default z-scores the
covariates first, which moves the result by 3e-4 because the iteration ends
at its cap of 10,000 steps and not at an optimum. That default is
``covariate_method='optimized_standardized'``; Stata's ``unstandardized``
option is ``'optimized'``. Both agree to the five decimals Stata stores
(``sdid_optimized_Stata.csv``, ``_generate_sdid_optimized_Stata.do``).
The ``projected`` method, a regression,
does not depend on the scale and agrees with Stata to the same digits.
"""

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    d = sp.california_prop99().copy()
    s = d["state"].astype("category").cat.codes.to_numpy() + 1
    t = d["year"] - 1970
    d["x"] = 50 + 10 * np.sin(s * 0.7 + t * 0.3) + 0.5 * t
    d["x2"] = np.cos(s * 1.3) * t / 10 + np.sin(t * 0.9 + s)
    return d


def _fit(df, covariates, **kwargs):
    kwargs.setdefault("covariate_method", "optimized")
    kwargs.setdefault("se_method", "noinference")
    return sp.sdid(
        df,
        "packspercapita",
        "state",
        "year",
        treat="treated",
        covariates=covariates,
        **kwargs,
    )


def test_one_covariate_matches_r(df):
    res = _fit(df, ["x"])
    assert res.estimate == pytest.approx(-17.561000491802, rel=1e-11)
    assert res.model_info["covariate_beta"]["x"] == pytest.approx(
        0.035107939459, rel=1e-9
    )
    lam = res.model_info["time_weights"].iloc[:, 0]
    np.testing.assert_allclose(
        lam.loc[[1986, 1987, 1988]],
        [0.1413804118, 0.3302253806, 0.5282451663],
        atol=2e-10,
    )
    omega = res.model_info["unit_weights"].iloc[:, 0]
    assert omega.max() == pytest.approx(0.0665355396, abs=2e-10)
    assert omega.sum() == pytest.approx(1.0, abs=1e-12)
    # the stopping rule never fires: the cap does
    assert res.model_info["covariate_iterations"] == 10000
    assert np.isnan(res.se)


def test_two_covariates_match_r(df):
    res = _fit(df, ["x", "x2"])
    assert res.estimate == pytest.approx(-17.543091268449, rel=1e-11)
    beta = res.model_info["covariate_beta"]
    assert beta["x"] == pytest.approx(0.035369041746, rel=1e-9)
    assert beta["x2"] == pytest.approx(0.090130263594, rel=1e-9)


@pytest.mark.parametrize("covariates", ["x", "x x2"])
@pytest.mark.parametrize(
    "scaling, method",
    [("zscore", "optimized_standardized"), ("none", "optimized")],
)
def test_optimized_matches_stata(df, covariates, scaling, method):
    path = pathlib.Path(__file__).parent / "_fixtures" / "sdid_optimized_Stata.csv"
    ref = pd.read_csv(path).set_index(["covariates", "scaling"])["estimate"]
    res = _fit(df, covariates.split(), covariate_method=method)
    # Stata keeps five decimals; the two scalings are 1e-3 or more apart
    assert res.estimate == pytest.approx(ref[covariates, scaling], abs=5.1e-6)
    assert abs(ref[covariates, "zscore"] - ref[covariates, "none"]) > 1e-3


@pytest.mark.parametrize(
    "option, method",
    [("", "optimized_standardized"), (" unstandardized", "optimized")],
)
def test_stata_line_translates_to_the_matching_method(option, method):
    line = "sdid y id t w, vce(noinference) covariates(x)" + option
    out = sp.from_stata(line)
    assert out["arguments"]["covariate_method"] == method
    assert out["complete"]


def test_standardized_does_not_depend_on_the_units(df):
    a = _fit(df, ["x"], covariate_method="optimized_standardized")
    b = _fit(
        df.assign(x=3.0 + df["x"] / 100.0),
        ["x"],
        covariate_method="optimized_standardized",
    )
    assert b.estimate == pytest.approx(a.estimate, rel=1e-10)
    beta = [r.model_info["covariate_beta"]["x"] for r in (a, b)]
    assert beta[1] == pytest.approx(100.0 * beta[0], rel=1e-9)


def test_projected_matches_stata(df):
    # ..., covariates(x, projected) -> -18.00969 ; (x x2, projected) -> -18.00677
    one = _fit(df, ["x"], covariate_method="projected").estimate
    two = _fit(df, ["x", "x2"], covariate_method="projected").estimate
    assert one == pytest.approx(-18.00969, abs=6e-6)
    assert two == pytest.approx(-18.00677, abs=6e-6)


def test_the_result_depends_on_the_scale_of_the_covariate(df):
    # an unconverged gradient iteration is not invariant to units
    rescaled = df.assign(x=df["x"] / 100.0)
    assert _fit(rescaled, ["x"]).estimate != pytest.approx(
        _fit(df, ["x"]).estimate, rel=1e-6
    )
    # the projected method is
    a = _fit(df, ["x"], covariate_method="projected").estimate
    b = _fit(rescaled, ["x"], covariate_method="projected").estimate
    assert a == pytest.approx(b, rel=1e-9)


def test_limits_are_stated(df):
    with pytest.raises(MethodIncompatibility, match="point estimate only"):
        _fit(df, ["x"], se_method="placebo")
    with pytest.raises(MethodIncompatibility, match="method='sdid'"):
        _fit(df, ["x"], method="sc")
    with pytest.raises(MethodIncompatibility, match="covariate_method="):
        _fit(df, ["x"], covariate_method=None)
    with pytest.raises(MethodIncompatibility, match="not one of"):
        _fit(df, ["x"], covariate_method="kranz")
    staggered = df.copy()
    nevada = (staggered["state"] == "Nevada") & (staggered["year"] >= 1992)
    staggered.loc[nevada, "treated"] = 1
    with pytest.raises(MethodIncompatibility, match="single adoption date"):
        _fit(staggered, ["x"])


def test_resampling_with_optimized_covariates_is_not_substituted():
    out = sp.from_stata(
        "sdid packspercapita sid year treated, vce(placebo) covariates(x)"
    )
    assert out["untranslated_options"] == ["covariates"]
    assert any("not implemented" in note for note in out["notes"])


@pytest.mark.parametrize("cm", ["optimized", "projected"])
def test_treated_unit_interface_runs_covariates(df, cm):
    """``treated_unit=`` / ``treatment_time=`` with covariates is the same
    block design as ``treat=``: one treated unit (California) here, so the
    optimized fit must reproduce R's number above."""
    a = _fit(df, ["x"], covariate_method=cm)
    b = sp.sdid(
        df,
        "packspercapita",
        "state",
        "year",
        treated_unit="California",
        treatment_time=1989,
        covariates=["x"],
        covariate_method=cm,
        se_method="noinference",
    )
    assert b.estimate == pytest.approx(a.estimate, rel=1e-13)
    if cm == "optimized":
        assert b.estimate == pytest.approx(-17.561000491802, rel=1e-11)
    assert b.model_info["treated_units"] == ["California"]


def test_treated_unit_covariates_need_a_method(df):
    with pytest.raises(MethodIncompatibility):
        sp.sdid(
            df,
            "packspercapita",
            "state",
            "year",
            treated_unit="California",
            treatment_time=1989,
            covariates=["x"],
        )
