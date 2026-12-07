"""``sp.tnbreg`` against Stata 18 ``tnbreg``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Command:

    tnbreg cnt x1 x2 if cnt > 0, ll(0)

Tolerance 1e-6 relative, plus 1e-7 absolute for the intercept (about 0.03,
where Stata's stopping point sits 5e-8 from the maximum).
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_tnbreg_matches_stata() -> None:
    d = make()
    fit = sp.tnbreg(d[d["cnt"] > 0], y="cnt", x=["x1", "x2"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.030583259202905, 0.58760585525492, -0.064577762823607, -0.73359408177688],
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.20888744329242, 0.097033639668821, 0.14943775771065, 0.50628501152303],
        rtol=1e-6,
    )
    # LR test of alpha = 0: chibar2(01) = 16.28
    assert fit.model_info["lr_alpha"]["chibar2"] == pytest.approx(
        16.277612282333, rel=1e-8
    )
