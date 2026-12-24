"""``sp.factor(method="ml")`` in Heywood cases against R and Stata.

``lower=`` and the random starts against R ``factanal(control = list(lower =,
nstart = ))``; the solution without a bound against Stata ``factor, ml
protect(50)``. Two designs whose likelihood has several local maxima
(``factor_heywood_data.csv``).
"""

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
KEY = {0.005: "0.005", 0.05: "0.05", 1e-6: "0.000001"}


@lru_cache(maxsize=None)
def _tables():
    d = pd.read_csv(FIX / "factor_heywood_data.csv")
    r = json.loads((FIX / "factor_heywood_R.json").read_text(encoding="utf-8"))
    s = pd.read_csv(FIX / "factor_heywood_Stata.csv", skipinitialspace=True)
    return d, r, {k: g.set_index("name").value for k, g in s.groupby("design")}


def _x(design):
    d = _tables()[0]
    return d[d.design == design].drop(columns="design")


def _signed(loadings):
    L = np.asarray(loadings, dtype=float)
    return L * np.where(L.sum(axis=0) < 0, -1.0, 1.0)


def _discrepancy(fit):
    return -2.0 * fit.loglik / fit.n_obs


@pytest.mark.parametrize("lower", [0.005, 0.05])
@pytest.mark.parametrize("design", [61, 107])
def test_default_reaches_the_best_of_sixty_starts_of_factanal(design, lower):
    ref = _tables()[1][f"d{design}_lower{KEY[lower]}_n60"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = sp.factor(_x(design), method="ml", n_factors=3, lower=lower)
    assert fit.n_starts == 20 and fit.lower == lower and fit.heywood
    np.testing.assert_allclose(fit.uniqueness, ref["uniqueness"], rtol=1e-6)
    # what the loadings reproduce; column by column in the next test
    L = np.asarray(fit.loadings)
    R = np.asarray(ref["loadings"])
    np.testing.assert_allclose(L @ L.T, R @ R.T, rtol=1e-6)
    np.testing.assert_allclose(_discrepancy(fit), ref["criterion"], rtol=1e-6)


@pytest.mark.parametrize("lower", [0.005, 0.05])
@pytest.mark.parametrize("design", [61, 107])
def test_loadings_column_by_column(design, lower):
    """Absolute, on the correlation scale: one loading is -0.0007, and
    factanal's optimizer leaves 3e-9 in it."""
    ref = _tables()[1][f"d{design}_lower{KEY[lower]}_n60"]
    fit = sp.factor(_x(design), method="ml", n_factors=3, lower=lower)
    np.testing.assert_allclose(
        fit.loadings, _signed(ref["loadings"]), rtol=0, atol=1e-7
    )


@pytest.mark.parametrize("lower", [0.005, 0.05])
def test_one_start_is_factanal_default(lower):
    """R's own start ends at an inferior maximum here; so does n_starts=1,
    which says so."""
    ref = _tables()[1][f"d61_lower{KEY[lower]}_n1"]
    with pytest.warns(ConvergenceWarning, match="lower bound of"):
        fit = sp.factor(_x(61), method="ml", n_factors=3, lower=lower, n_starts=1)
    np.testing.assert_allclose(fit.uniqueness, ref["uniqueness"], rtol=1e-6)
    np.testing.assert_allclose(_discrepancy(fit), ref["criterion"], rtol=1e-6)
    best = sp.factor(_x(61), method="ml", n_factors=3, lower=lower)
    assert _discrepancy(best) < 0.7 * _discrepancy(fit)


def test_small_lower_bound_against_factanal():
    ref = _tables()[1]["d107_lower0.000001_n60"]
    fit = sp.factor(_x(107), method="ml", n_factors=3, lower=1e-6)
    assert fit.converged
    np.testing.assert_allclose(fit.uniqueness, ref["uniqueness"], rtol=1e-6)


@pytest.mark.parametrize("design", [61, 107])
def test_unbounded_solution_is_stata_factor_ml(design):
    """Stata's search walks towards a uniqueness of zero and stops at some
    1e-6. With the bound at that very number the fits are the same."""
    ref = _tables()[2][design]
    psi = ref[ref.index.str.startswith("psi_")].to_numpy()
    fit = sp.factor(
        _x(design), method="ml", n_factors=3, lower=float(psi.min()), order="stata"
    )
    np.testing.assert_allclose(fit.uniqueness, psi, rtol=1e-6)
    L = np.array([[ref[f"L_{i}_{j}"] for j in (1, 2, 3)] for i in range(1, 8)])
    np.testing.assert_allclose(fit.loadings, _signed(L), atol=1e-6)
    np.testing.assert_allclose(fit.loglik, ref["ll"], rtol=1e-6)
    np.testing.assert_allclose(fit.lr_factors["chi2"], ref["chi2_1"], rtol=1e-6)


def test_the_bound_is_approached_continuously():
    """The other uniquenesses settle as the bound goes to zero."""
    fits = [
        sp.factor(_x(61), method="ml", n_factors=3, lower=v)
        for v in (1e-6, 1e-8, 1e-10)
    ]
    free = fits[0].uniqueness > 1e-3
    assert free.sum() == 6 and all(f.converged for f in fits)
    a, b, c = (f.uniqueness[free].to_numpy() for f in fits)
    np.testing.assert_allclose(a, b, rtol=1e-5)
    np.testing.assert_allclose(b, c, rtol=1e-6)


def test_a_regular_fit_uses_one_start():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(800, 2))
    load = np.array(
        [[0.8, 0], [0.7, 0.1], [0.6, 0.2], [0, 0.8], [0.1, 0.7], [0.2, 0.6]]
    )
    d = pd.DataFrame(f @ load.T + rng.normal(scale=0.6, size=(800, 6)))
    d.columns = [f"v{j}" for j in d.columns]
    fit = sp.factor(d, method="ml", n_factors=2)
    assert fit.n_starts == 1 and not fit.heywood
    # interior: the bound does not matter
    other = sp.factor(d, method="ml", n_factors=2, lower=1e-6, n_starts=5)
    np.testing.assert_allclose(fit.uniqueness, other.uniqueness, rtol=1e-8)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_lower_must_be_inside_the_unit_interval(bad):
    with pytest.raises(MethodIncompatibility, match="lower"):
        sp.factor(_x(61), method="ml", n_factors=3, lower=bad)
