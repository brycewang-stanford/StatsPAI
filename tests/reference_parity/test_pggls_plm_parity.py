"""``sp.pggls`` against R ``plm::pggls`` (plm 2.6.7), Track: R black box.

Simulated balanced panel (40 units, 6 periods, AR(1) errors with rho 0.6
and a unit effect), written to CSV with 6 decimals and read by R:

    d <- read.csv("pg_bal.csv")
    r <- pggls(y ~ x1 + x2, d, index = c("id", "year"), model = m)
    coef(r); sqrt(diag(vcov(r)))
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(40):
        a = rng.normal()
        prev = 0.0
        for t in range(6):
            prev = 0.6 * prev + rng.normal()
            x1 = rng.normal() + 0.5 * a
            x2 = rng.normal()
            y = 1 + 0.8 * x1 - 0.5 * x2 + a + prev
            rows.append((i + 1, 2000 + t, round(y, 6), round(x1, 6), round(x2, 6)))
    return pd.DataFrame(rows, columns=["id", "year", "y", "x1", "x2"])


REF = {
    "pooling": (
        [0.523608354044, 0.880649041083, -0.507653526431],
        [0.165140953689, 0.0615203010223, 0.0642587534511],
    ),
    "within": ([0.756285455997, -0.518666557699], [0.0506492758595, 0.0535637737527]),
    "fd": (
        [-0.0716585607312, 0.762592872277, -0.513571367146],
        [0.0373428121246, 0.049835081073, 0.0531568168012],
    ),
}


@pytest.mark.parametrize("model", sorted(REF))
def test_pggls_matches_plm(model: str) -> None:
    fit = sp.pggls(_panel(), "y ~ x1 + x2", id="id", time="year", model=model)
    coef, se = REF[model]
    # 1e-9: plm's values are printed to 12 significant digits
    np.testing.assert_allclose(fit.params.to_numpy(), coef, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=1e-9)


@pytest.mark.parametrize("model", sorted(REF))
def test_a_collinear_regressor_is_omitted_with_a_warning(model: str) -> None:
    """Same numbers as plm without the column, and the omission is announced."""
    d = _panel().assign(x3=lambda q: 2.0 - 3.0 * q["x1"])
    with pytest.warns(UserWarning, match="x3.*omitted"):
        fit = sp.pggls(d, "y ~ x1 + x2 + x3", id="id", time="year", model=model)
    coef, se = REF[model]
    np.testing.assert_allclose(fit.params.to_numpy(), coef, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=1e-9)
