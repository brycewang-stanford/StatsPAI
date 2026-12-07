"""``sp.hetregress`` against Stata 18 ``hetregress``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Commands:

    hetregress y x1 x2, het(z)
    hetregress y x1 x2, het(z) twostep

ML: 1e-6 relative (Stata's convergence rule). Two-step is closed form:
1e-8 relative.
"""

from __future__ import annotations

import numpy as np

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_hetregress_ml_matches_stata() -> None:
    fit = sp.hetregress(make(), y="y", x=["x1", "x2"], het=["z"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            0.48677057984979,
            -0.48508348411286,
            0.74860026257264,
            1.529150223286,
            0.64915159288113,
        ],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [
            0.098814142071804,
            0.16807848121541,
            0.19244904068254,
            0.22777308562319,
            0.13726333476881,
        ],
        rtol=1e-6,
    )


def test_hetregress_twostep_matches_stata() -> None:
    fit = sp.hetregress(make(), y="y", x=["x1", "x2"], het=["z"], method="twostep")
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            0.48571057815117,
            -0.48364764166743,
            0.74713310458143,
            1.4966572310108,
            0.67131311487036,
        ],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [
            0.09907508102674,
            0.16880010765854,
            0.19335216201019,
            0.36639363260501,
            0.21943574124609,
        ],
        rtol=1e-8,
    )
