"""``sp.rreg`` standard errors against Stata 18 ``rreg`` on heavy-tailed data.

The data are integers (built below), so the CSV Stata read and the frame the
test builds hold the same bytes. Stata 18 MP, ``rreg.ado`` 3.5.1:

    import delimited using rreg_fix.csv, clear
    rreg y x1 x2 x3, genwt(w)

46 of the 400 observations get biweight 0, which exercises both the
``n_w`` count in the pseudovalue factor and the zero-weight rows of the
pseudovalue residuals. Before the fix every standard error was 4.75% below
Stata (the pseudovalue factor was not rreg.ado's); tolerance 1e-9 relative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _make() -> pd.DataFrame:
    rng = np.random.default_rng(20261209)
    n = 400
    x1 = rng.integers(0, 2, n)
    x2 = rng.integers(0, 6, n)
    x3 = rng.integers(20, 81, n)
    y = np.round(
        np.exp(6.0 + 0.3 * x1 + 0.25 * x2 + 0.01 * x3 + 1.2 * rng.standard_normal(n))
    )
    return pd.DataFrame({"y": y.astype(np.int64), "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture(scope="module")
def fit():
    return sp.rreg(_make(), formula="y ~ x1 + x2 + x3")


def test_rreg_heavy_tail_coefficients_match_stata(fit) -> None:
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [-30.719097678899, 156.33478390989, 10.761349942275, 497.80916812441],
        rtol=1e-9,
    )
    w = fit.data_info["weights"]
    assert float(w.sum()) == pytest.approx(315.77642575791, rel=1e-9)
    assert int((w < 1e-12).sum()) == 46


def test_rreg_heavy_tail_standard_errors_match_stata(fit) -> None:
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [136.50486005855, 40.069492195931, 3.8877952694641, 239.78253092176],
        rtol=1e-9,
    )
    # e(F) and e(rmse) of the pseudovalue regression
    assert fit.model_info["F"] == pytest.approx(7.1862570469767, rel=1e-9)
    assert fit.diagnostics["rmse"] == pytest.approx(1360.6927947755, rel=1e-9)


def test_rreg_mus_levels_match_stata() -> None:
    """MUS 2e section 3.7, ``rreg totexp ... if totexp > 0`` (Stata 18).

    Uses the cached Stata Press file when present (the book's data are not
    redistributed with the package).
    """
    from pathlib import Path

    path = Path.home() / ".cache" / "mus2-data" / "mus203mepsmedexp.dta"
    if not path.exists():
        pytest.skip("MUS 2e data not cached")
    df = pd.read_stata(path, convert_categoricals=False)
    x = "suppins + phylim + actlim + totchr + age + female + income"
    r = sp.rreg(df[df.totexp > 0], formula=f"totexp ~ {x}")
    np.testing.assert_allclose(
        r.std_errors.to_numpy(),
        [
            115.179890077,
            141.951378232,
            154.760593895,
            45.9029218691,
            9.10977531967,
            113.480052859,
            2.53997219373,
            689.588098125,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        r.params.to_numpy(),
        [
            725.80817414,
            638.809860986,
            673.175495474,
            823.271025602,
            17.4398225008,
            -77.9987054611,
            6.06819577412,
            -230.22684627,
        ],
        rtol=1e-9,
    )
