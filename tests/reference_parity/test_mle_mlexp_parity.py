"""``sp.mle`` against Stata 18 ``mlexp`` and ``streg``.

Data: ``tests/_book_dec05r2_ldv_data.make()`` (400 rows), exported to CSV
and read by Stata. Commands:

    mlexp (ln(normalden(y, {xb: x1 x2 _cons}, exp({lnsig})))), vce(opg)
    stset t
    streg x1, dist(weibull) nohr

Tolerance 1e-6 relative: Stata stops at nrtolerance(1e-5), about 1e-7 short
of the exact maximum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_mle_opg_matches_mlexp() -> None:
    d = make()

    def ll(th: np.ndarray, dd: pd.DataFrame) -> np.ndarray:
        xb = th[0] * dd["x1"].to_numpy() + th[1] * dd["x2"].to_numpy() + th[2]
        r = (dd["y"].to_numpy() - xb) / np.exp(th[3])
        return -0.5 * np.log(2 * np.pi) - th[3] - 0.5 * r**2

    fit = sp.mle(
        ll, {"x1": 0.0, "x2": 0.0, "_cons": 0.0, "lnsig": 0.0}, data=d, vce="opg"
    )
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.43222805589696, -0.41952701914065, 0.67833661549916, 0.77395774157006],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.10465763808825, 0.17833020784632, 0.21451629920201, 0.031852002560214],
        rtol=1e-6,
    )


def test_mle_weibull_matches_streg() -> None:
    d = make()

    def ll(th: np.ndarray, dd: pd.DataFrame) -> np.ndarray:
        t = dd["t"].to_numpy()
        xb = th[0] * dd["x1"].to_numpy() + th[1]
        p = np.exp(th[2])
        return xb + th[2] + (p - 1) * np.log(t) - np.exp(xb) * t**p

    fit = sp.mle(ll, {"x1": 0.0, "_cons": 0.0, "ln_p": 0.0}, data=d)
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [-0.43735659341604, -0.85187185600853, 0.45940461279315],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.050763019472547, 0.070620538555985, 0.039091651104141],
        rtol=1e-6,
    )
