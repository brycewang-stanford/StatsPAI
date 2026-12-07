"""sp.huber_location against R's MASS::huber (MASS 7.3).

Reference values: ``MASS::huber(y, k, tol)`` printed with ``digits = 17``.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient

Y = [2.1, 3.4, 1.9, 5.6, 2.8, 3.1, 12.0, 2.5, 3.3, -4.0, 2.9, 3.0]

# MASS::chem (24 determinations of copper in wholemeal flour)
CHEM = [
    2.90, 3.10, 3.40, 3.40, 3.70, 3.70, 2.80, 2.50, 2.40, 2.40, 2.70, 2.20,
    5.28, 3.37, 3.03, 3.03, 28.95, 3.77, 3.40, 2.20, 3.50, 3.60, 3.70, 3.70,
]  # fmt: skip


@pytest.mark.parametrize(
    "y, kwargs, mu, s",
    [
        # huber(y)
        (Y, {}, 2.88897311174180738, 0.66716999999999993),
        # huber(y, k = 1)
        (Y, {"k": 1.0}, 2.90469051694926250, 0.66716999999999993),
        # huber(y, k = 2, tol = 1e-10)
        (Y, {"k": 2.0, "tol": 1e-10}, 2.92603777780009500, 0.66716999999999993),
        # huber(chem)
        (CHEM, {}, 3.20672412964351983, 0.52632299999999999),
    ],
)
def test_matches_mass_huber(y, kwargs, mu, s):
    res = sp.huber_location(y, **kwargs)
    # tolerance: same iteration as R; only floating-point summation order differs
    assert res.mu == pytest.approx(mu, rel=1e-13)
    assert res.s == pytest.approx(s, rel=1e-13)
    assert float(res) == res.mu


def test_symmetric_sample_is_centre():
    # Identity: for a sample symmetric about c the estimate is c.
    y = np.array([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0, 40.0, -40.0]) + 7.0
    assert sp.huber_location(y).mu == pytest.approx(7.0, abs=1e-12)


def test_zero_mad_raises_like_r():
    # R: huber(c(1, 1, 1, 2)) stops: "cannot estimate scale: MAD is zero"
    with pytest.raises(DataInsufficient, match="median absolute deviation is zero"):
        sp.huber_location([1.0, 1.0, 1.0, 2.0])


def test_missing_values_are_dropped_with_warning():
    with pytest.warns(UserWarning, match="dropped 1 missing"):
        res = sp.huber_location(Y + [np.nan])
    assert res.n_obs == len(Y)
    assert res.mu == pytest.approx(2.88897311174180738, rel=1e-13)
