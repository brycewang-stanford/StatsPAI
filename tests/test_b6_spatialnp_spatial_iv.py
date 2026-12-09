"""sp.spatial_iv instrument sets vs Stata 18 ``spivregress`` and R ``sphet``.

Data: Cameron & Trivedi, *Microeconometrics Using Stata* 2e, ch. 26 (159
Georgia counties, homicide rate). ``W`` is the vertex-contiguity matrix of
the counties divided by its largest eigenvalue (Stata ``spmatrix create
contiguity``'s default spectral normalisation); ``Wr`` is it row-standardised.

Stata reference: ``_fixtures/_generate_b6_spatial_iv_stata.do`` ->
``_fixtures/b6_spatial_iv_stata.json`` (Stata 18 MP,
``spivregress hrate ln_population (poverty = gini), gs2sls dvarlag(W)
heteroskedastic``).

R reference (sphet 2.1.1), run on the same CSVs with ``Wr``::

    spreg(hrate ~ ln_population, data = d, listw = Wr, endog = ~poverty,
          instruments = ~gini, lag.instr = <FALSE|TRUE>, model = "lag",
          het = TRUE)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

FX = Path(__file__).parent / "reference_parity" / "_fixtures"
ORDER = ["poverty", "ln_population", "(Intercept)", "rho (WY)"]
# Same order: poverty, ln_population, (Intercept), lambda
SPHET_LAG_INSTR_FALSE = {
    "coef": [
        0.773368008615073,
        1.979438023066748,
        -17.512245076567069,
        -0.129023870650911,
    ],
    "se": [0.137898039428254, 0.625256825455536, 8.436833897038525, 0.492406695443601],
}
SPHET_LAG_INSTR_TRUE = {
    "coef": [
        0.769436398783940,
        1.973762182512225,
        -17.546263199509042,
        -0.116943616744777,
    ],
    "se": [0.118098819710557, 0.618646025819237, 7.082043871530096, 0.239312739568864],
}


@pytest.fixture(scope="module")
def georgia():
    d = pd.read_csv(FX / "b6_spatial_iv_georgia.csv")
    e = pd.read_csv(FX / "b6_spatial_iv_georgia_edges.csv")
    pos = {v: k for k, v in enumerate(d["_ID"])}
    B = np.zeros((len(d), len(d)))
    for i, j in zip(e["id_i"], e["id_j"]):
        B[pos[i], pos[j]] = B[pos[j], pos[i]] = 1.0
    W = B / np.max(np.abs(np.linalg.eigvalsh(B)))
    Wr = B / B.sum(axis=1, keepdims=True)
    ref = json.loads((FX / "b6_spatial_iv_stata.json").read_text(encoding="utf-8"))
    return d, W, Wr, ref


def _fit(d, W, **kw):
    r = sp.spatial_iv(
        d,
        "hrate",
        endog=["poverty"],
        exog=["ln_population"],
        W=W,
        instruments=["gini"],
        **kw,
    )
    tab = r.coefficients.set_index("variable").loc[ORDER]
    return r, tab["coef"].to_numpy(), tab["se"].to_numpy()


def test_spivregress_spectral_W_matches_stata(georgia):
    """Both lags on: Stata's instrument set with a non-row-standardised W."""
    d, W, _, ref = georgia
    r, b, se = _fit(d, W, lag_instruments=True, lag_constant=True)
    np.testing.assert_allclose(b, ref["het_W"]["coef"], rtol=1e-8)
    np.testing.assert_allclose(se, ref["het_W"]["se"], rtol=1e-8)
    assert r.rho == pytest.approx(-0.011889135614170598, rel=1e-8)
    assert r.detail["instruments"][-2:] == ["W*(Intercept)", "W2*(Intercept)"]


def test_spivregress_row_W_matches_stata_and_sphet_lag_instr(georgia):
    """Row-standardised W: W 1 = 1, so Stata = sphet ``lag.instr = TRUE``,
    and ``lag_constant`` adds nothing (the duplicate columns are dropped)."""
    d, _, Wr, ref = georgia
    for kw in (
        dict(lag_instruments=True),
        dict(lag_instruments=True, lag_constant=True),
    ):
        r, b, se = _fit(d, Wr, **kw)
        np.testing.assert_allclose(b, ref["het_Wr"]["coef"], rtol=1e-8)
        np.testing.assert_allclose(se, ref["het_Wr"]["se"], rtol=1e-8)
        np.testing.assert_allclose(b, SPHET_LAG_INSTR_TRUE["coef"], rtol=1e-8)
        np.testing.assert_allclose(se, SPHET_LAG_INSTR_TRUE["se"], rtol=1e-8)
        assert "W*(Intercept)" not in r.detail["instruments"]


def test_default_is_sphet_default(georgia):
    """Default instrument set = sphet's default (exogenous lags only)."""
    d, _, Wr, _ = georgia
    r, b, se = _fit(d, Wr)
    np.testing.assert_allclose(b, SPHET_LAG_INSTR_FALSE["coef"], rtol=1e-8)
    np.testing.assert_allclose(se, SPHET_LAG_INSTR_FALSE["se"], rtol=1e-8)
    assert r.detail["instruments"] == [
        "(Intercept)",
        "ln_population",
        "W*ln_population",
        "W2*ln_population",
        "gini",
    ]


def test_lag_instruments_without_instruments_is_noop(georgia):
    """No excluded instrument: there is nothing to lag (boundary)."""
    d, _, Wr, _ = georgia
    kw = dict(y="hrate", endog=[], exog=["ln_population", "poverty"], W=Wr)
    a = sp.spatial_iv(d, **kw).coefficients["coef"].to_numpy()
    b = sp.spatial_iv(d, lag_instruments=True, **kw).coefficients["coef"].to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-12)
