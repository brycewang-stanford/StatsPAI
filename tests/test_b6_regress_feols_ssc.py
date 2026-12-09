"""``sp.feols(ssc=...)`` on the native engine (no pyfixest needed).

Integer data built below; the CSV Stata and R read holds the same bytes.

Stata 18 MP (areg counts every absorbed level in ``(N - 1)/(N - K)``, even
when the effects are nested in the clusters, i.e. fixest's
``ssc(K.fixef = "full")``):

    import delimited using fe_fix.csv, clear
    areg y x1 x2, absorb(c) vce(cluster c)
    areg y x1 x2 [aw=w], absorb(c) vce(cluster c)

R fixest 0.14.0: ``feols(y ~ x1 + x2 | c + f, data = d, vcov = ...,
ssc = ssc(K.adj = ., K.fixef = ., G.adj = .))``; the 84 combinations of
formula x weights x vcov x switches agree to 3.3e-11 on standard errors
and 2.5e-9 relative on p-values (four are pinned here). Tolerance: 1e-9 on
standard errors; 1e-6 relative on p-values, which sit far in the t tail
(1e-18 to 1e-70) where the tail function itself is only that accurate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _make() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 500
    c = rng.integers(0, 40, n)
    f = rng.integers(0, 6, n)
    x1 = rng.integers(-10, 11, n)
    x2 = rng.integers(0, 50, n)
    w = rng.integers(1, 4, n)
    ec = rng.integers(-20, 21, 40)
    y = 2 * x1 - x2 + ec[c] + 3 * f + rng.integers(-25, 26, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c": c, "f": f, "w": w})


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    return _make()


def _native(m) -> None:
    assert m.model_info["backend"] == "statspai-native"


def test_k_fixef_full_matches_stata_areg_cluster(d) -> None:
    m = sp.feols(
        "y ~ x1 + x2 | c",
        d,
        vcov={"CRV1": "c"},
        ssc={"k_fixef": "full"},
        backend="native",
    )
    _native(m)
    np.testing.assert_allclose(
        m.params.to_numpy(), [1.8315345432378, -0.92382710909171], rtol=1e-9
    )
    np.testing.assert_allclose(
        m.std_errors.to_numpy(), [0.12032911576771, 0.045991048461278], rtol=1e-9
    )
    assert m.model_info["ssc"]["k_fixef"] == "full"
    # sp.ssc(...) output and cluster= reach the same native fit
    m2 = sp.feols("y ~ x1 + x2 | c", d, cluster="c", ssc=sp.ssc(k_fixef="full"))
    _native(m2)
    np.testing.assert_allclose(m2.std_errors, m.std_errors, rtol=1e-12)


def test_k_fixef_full_weighted_matches_stata_areg(d) -> None:
    m = sp.feols(
        "y ~ x1 + x2 | c",
        d,
        vcov={"CRV1": "c"},
        weights="w",
        ssc={"k_fixef": "full"},
        backend="native",
    )
    _native(m)
    np.testing.assert_allclose(
        m.std_errors.to_numpy(), [0.13431937346962, 0.044336551900701], rtol=1e-9
    )


@pytest.mark.parametrize(
    "vcov, ssc, se, pv",
    [
        (
            "iid",
            {"k_fixef": "none"},
            [0.108675608816566, 0.045028983195351],
            [1.43640519104018e-53, 2.85582353496716e-70],
        ),
        (
            "hetero",
            {"k_fixef": "full", "k_adj": False},
            [0.11019081263599, 0.0459765359152162],
            [1.89683918814809e-51, 1.44850717781139e-66],
        ),
        (
            {"CRV1": "c"},
            {"G_adj": False},
            [0.121534669836062, 0.0393286194232892],
            [2.31452244351041e-18, 6.04487451988434e-25],
        ),
        (
            {"CRV1": "c"},
            {"k_fixef": "full"},
            [0.128271841034869, 0.0415087680378766],
            [1.41029227914921e-17, 4.32077926923457e-24],
        ),
    ],
)
def test_ssc_switches_match_r_fixest(d, vcov, ssc, se, pv) -> None:
    m = sp.feols("y ~ x1 + x2 | c + f", d, vcov=vcov, ssc=ssc, backend="native")
    _native(m)
    np.testing.assert_allclose(m.std_errors.to_numpy(), se, rtol=1e-9)
    np.testing.assert_allclose(m.pvalues.to_numpy(), pv, rtol=1e-6)


def test_default_ssc_dict_is_the_default_fit(d) -> None:
    a = sp.feols("y ~ x1 + x2 | c", d, vcov={"CRV1": "c"}, backend="native")
    b = sp.feols(
        "y ~ x1 + x2 | c",
        d,
        vcov={"CRV1": "c"},
        backend="native",
        ssc={"k_adj": True, "k_fixef": "nonnested", "G_adj": True, "G_df": "min"},
    )
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-14)
    np.testing.assert_allclose(a.pvalues, b.pvalues, rtol=1e-12)


def test_ssc_runs_without_pyfixest(d) -> None:
    """Békés-Kézdi ch. 23: ``ssc=`` used to need pyfixest (MissingDependencyError)."""
    import sys
    from unittest import mock

    from statspai.exceptions import MissingDependencyError

    with mock.patch.dict(sys.modules, {"pyfixest": None}):
        m = sp.feols("y ~ x1 + x2 | c", d, vcov={"CRV1": "c"}, ssc=sp.ssc("areg"))
        _native(m)
        np.testing.assert_allclose(
            m.std_errors.to_numpy(), [0.12032911576771, 0.045991048461278], rtol=1e-9
        )
        # two-way clustering with ssc= is still pyfixest's
        with pytest.raises(MissingDependencyError):
            sp.feols("y ~ x1 + x2 | c", d, vcov={"CRV1": "c + f"}, ssc=sp.ssc("areg"))
