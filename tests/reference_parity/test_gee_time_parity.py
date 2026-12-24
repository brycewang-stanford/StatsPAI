"""``sp.gee(time=, gaps=)`` on panels with late entry and gaps.

Stata 18 ``xtgee`` (``_generate_gee_time_Stata.do``) and R ``gee`` /
``geepack`` (``_generate_gee_time_R.R``) on the same bytes
(``gee_time_data.csv``). Through 1.62.0 ``time=`` was only sorted on, so a
unit entering in period 3 had its first row taken as period 1.
"""

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
NAMES = {"x": "x", "Intercept": "_cons"}


@lru_cache(maxsize=None)
def _tables():
    d = pd.read_csv(FIX / "gee_time_data.csv")
    s = pd.read_csv(FIX / "gee_time_Stata.csv", skipinitialspace=True, na_values=".")
    r = json.loads((FIX / "gee_time_R.json").read_text(encoding="utf-8"))
    return d, {k: g.set_index("name") for k, g in s.groupby("case")}, r


def _sample(name, min_rows=1):
    d = _tables()[0]
    d = d[d["sample"] == name]
    # shuffled: the rows need not arrive in time order
    d = d.sample(frac=1.0, random_state=0)
    return d[d.groupby("id").id.transform("size") >= min_rows]


def _fit(data, formula="y ~ x", vce="robust", **kw):
    opts = dict(id="id", time="t", tol=1e-13, maxiter=500, dof_correction=False)
    opts.update(kw)
    ssc = "stata" if vce == "robust" else "r"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.gee(formula, data, vce=vce, ssc=ssc, **opts)


def _against_stata(fit, case, check_r=True):
    ref = _tables()[1][case]
    for ours, theirs in NAMES.items():
        np.testing.assert_allclose(fit.params[ours], ref.b[theirs], rtol=1e-6)
        np.testing.assert_allclose(fit.std_errors[ours], ref.se[theirs], rtol=1e-6)
    assert fit.data_info["nobs"] == ref.b["N"]
    assert fit.model_info["n_clusters"] == ref.se["N"]
    R = fit.model_info["working_correlation"]
    cells = ref[ref.index.str.startswith("R_")].b
    assert len(cells) == len(R) * (len(R) - 1) / 2
    for name, value in cells.items():
        i, j = (int(v) - 1 for v in name.split("_")[1:])
        if np.isnan(R[i, j]):
            assert value == 0.0  # Stata prints 0 where it has no pair
        else:
            np.testing.assert_allclose(R[i, j], value, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "vce, theirs", [("robust", "robust"), ("model", "conventional")]
)
@pytest.mark.parametrize("sample", ["late", "biennial", "holes"])
def test_unstructured_is_aligned_by_time(sample, vce, theirs):
    fit = _fit(_sample(sample), vce=vce, corstr="unstructured")
    _against_stata(fit, f"{sample}_uns_{theirs}")
    pois = _fit(
        _sample(sample),
        "c ~ x",
        vce=vce,
        corstr="unstructured",
        family="poisson",
        scale=1.0,
    )
    _against_stata(pois, f"{sample}_uns_poisson_{theirs}")


@pytest.mark.parametrize(
    "vce, theirs", [("robust", "robust"), ("model", "conventional")]
)
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("sample", ["late", "biennial", "holes"])
def test_autoregressive_leaves_out_panels_with_gaps(sample, order, vce, theirs):
    # Stata also drops the panels with `order` rows or fewer; sp.gee keeps them
    data = _sample(sample, order + 1)
    fit = _fit(data, vce=vce, corstr=f"ar{order}", gaps="drop")
    _against_stata(fit, f"{sample}_ar{order}_{theirs}")


@pytest.mark.parametrize(
    "vce, theirs", [("robust", "robust"), ("model", "conventional")]
)
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("sample", ["late", "biennial", "holes"])
def test_position_is_stata_force(sample, order, vce, theirs):
    data = _sample(sample, order + 1)
    fit = _fit(data, vce=vce, corstr=f"ar{order}", gaps="position")
    _against_stata(fit, f"{sample}_ar{order}_force_{theirs}")


@pytest.mark.parametrize(
    "correct, case", [(True, "lag_corrected"), (False, "lag_plain")]
)
def test_lag_uses_the_distance_in_time(correct, case):
    ref = _tables()[2][case]
    fit = sp.gee(
        "y ~ x",
        _sample("late"),
        id="id",
        time="t",
        corstr="ar1",
        gaps="lag",
        dof_correction=correct,
        tol=1e-13,
        maxiter=500,
    )
    np.testing.assert_allclose(fit.params[["Intercept", "x"]], ref["b"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[["Intercept", "x"]], ref["se"], rtol=1e-6)
    np.testing.assert_allclose(fit.model_info["corr_alpha"], ref["alpha"], rtol=1e-6)
    np.testing.assert_allclose(fit.model_info["scale"], ref["scale"], rtol=1e-6)


def test_position_is_r_gee():
    ref = _tables()[2]["position_ar_m"]
    fit = sp.gee(
        "y ~ x",
        _sample("late", 2),
        id="id",
        time="t",
        corstr="ar-m",
        gaps="position",
        tol=1e-13,
        maxiter=500,
    )
    np.testing.assert_allclose(fit.params[["Intercept", "x"]], ref["b"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[["Intercept", "x"]], ref["se"], rtol=1e-6)
    np.testing.assert_allclose(fit.model_info["corr_alpha"], ref["alpha"], rtol=1e-6)
