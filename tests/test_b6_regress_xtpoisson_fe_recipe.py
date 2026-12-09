"""The ``xtpoisson, fe`` recipe in ``sp.xtpoisson``'s docstring, against Stata 18.

``sp.fepois("y ~ x | id", vcov="iid", ssc=sp.ssc("xtpoisson"))`` and the
``vcov={"CRV1": "id"}`` variant. Integer data built below (the CSV Stata read
holds the same bytes):

    import delimited using xtp_fix.csv, clear
    xtset id
    xtpoisson y x1 x2, fe                 // 1 all-zero panel dropped: N 354
    xtpoisson y x1 x2, fe vce(robust)

Tolerance 1e-6 relative: Stata's ``xtpoisson, fe`` stops its Newton
iterations at its default ``tolerance(1e-6)`` / ``ltolerance(1e-7)``, which
leaves its coefficients 3e-9 and its standard errors 1e-7 from the optimum
that ``sp.fepois`` reaches (1e-10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _make() -> pd.DataFrame:
    rng = np.random.default_rng(2212)
    G, T = 60, 6
    idv = np.repeat(np.arange(G), T)
    x1 = rng.integers(0, 5, G * T)
    x2 = rng.integers(0, 2, G * T)
    a = rng.integers(-5, 6, G)[idv] / 5.0
    y = rng.poisson(np.exp(0.2 + 0.25 * x1 - 0.4 * x2 + a))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "id": idv})


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    return _make()


B = [0.23657921312064, -0.36827357870114]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_fepois_xtpoisson_preset_matches_xtpoisson_fe(d) -> None:
    m = sp.fepois("y ~ x1 + x2 | id", d, vcov="iid", ssc=sp.ssc("xtpoisson"))
    assert m.model_info["backend"] == "statspai-native"
    np.testing.assert_allclose(m.params.to_numpy(), B, rtol=1e-6)
    np.testing.assert_allclose(
        m.std_errors.to_numpy(), [0.031036550546054, 0.081233885898692], rtol=1e-6
    )
    # fixest's default counts the 59 panel effects: sqrt((N - 1)/(N - 61))
    m0 = sp.fepois("y ~ x1 + x2 | id", d, vcov="iid")
    np.testing.assert_allclose(
        m0.std_errors.to_numpy() / m.std_errors.to_numpy(),
        np.sqrt((354 - 1) / (354 - 61)),
        rtol=1e-12,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_fepois_xtpoisson_preset_matches_xtpoisson_fe_robust(d) -> None:
    m = sp.fepois("y ~ x1 + x2 | id", d, vcov={"CRV1": "id"}, ssc=sp.ssc("xtpoisson"))
    np.testing.assert_allclose(
        m.std_errors.to_numpy(), [0.03245675004113, 0.077991835328015], rtol=1e-6
    )


def test_xtpoisson_docstring_names_the_preset() -> None:
    doc = sp.xtpoisson.__doc__ or ""
    assert 'ssc=sp.ssc("xtpoisson")' in doc
