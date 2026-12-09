"""sp.ivpoisson(errors="multiplicative") vs Stata ``ivpoisson gmm`` converged.

Croissant, Microeconometrics with R, section 12.4 reported that StatsPAI's
multiplicative-error GMM differs from Stata's by up to 4e-4 (one-step) and
1.2e-3 (two-step). That gap is Stata's default Gauss-Newton stopping rule:
with ``conv_vtol(1e-15) conv_ptol(1e-15) conv_maxiter(500)`` Stata moves to
StatsPAI's point (cigmales data: coefficients within 1.5e-7, SEs within
4e-8, J 7.46731389 vs 7.46731392; the default stops at J 7.46768750).

This file pins the same behaviour on a synthetic design with a large-scale
regressor (age^2). Stata 18 MP, on the CSV written from ``_data()``::

    ivpoisson gmm y age age2 educ (hab = z1 z2 z3), multiplicative <m> ///
        conv_vtol(1e-15) conv_ptol(1e-15) conv_maxiter(500)

Stata's default tolerances stop 2.1e-6 (one-step) and 1.1e-6 (two-step)
away from these values; StatsPAI is within 2e-9 of the converged ones.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# (coefficient, SE) in the order hab, age, age2, educ, _cons
STATA_TIGHT = {
    "onestep": (
        [
            (0.289920153942773, 0.0174793091577799),
            (0.0600058795066917, 0.00904895739162009),
            (-0.000711272697874494, 0.000100669253690552),
            (0.0256203240321796, 0.00620609388973227),
            (-1.09917538409647, 0.215002265852916),
        ],
        1.13934559451724,
    ),
    "twostep": (
        [
            (0.288513681332788, 0.0174246557789748),
            (0.060967564429448, 0.00898791338921876),
            (-0.000720994087995068, 0.000100133141529493),
            (0.0255851696795176, 0.00620669037683318),
            (-1.11666008761232, 0.213980685683705),
        ],
        0.97121369532215,
    ),
}


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(612)
    n = 1500
    age = rng.uniform(18, 70, n).round(0)
    educ = rng.integers(8, 19, n).astype(float)
    z1 = rng.normal(size=n).round(4)
    z2 = rng.normal(size=n).round(4)
    v = rng.normal(size=n)
    hab = (2.0 + z1 + 0.5 * z2 + 0.6 * v + 0.02 * age).round(4)
    mu = np.exp(-1.0 + 0.3 * hab + 0.05 * age - 0.0006 * age**2 + 0.02 * educ + 0.5 * v)
    y = rng.poisson(mu).astype(float)
    return pd.DataFrame(
        {
            "y": y,
            "hab": hab,
            "age": age,
            "age2": age**2,
            "educ": educ,
            "z1": z1,
            "z2": z2,
            "z3": (age * z1).round(4),
        }
    )


@pytest.mark.parametrize("method", ["onestep", "twostep"])
def test_multiplicative_gmm_matches_converged_stata(method):
    rows, j_ref = STATA_TIGHT[method]
    res = sp.ivpoisson(
        _data(),
        "y",
        x=["age", "age2", "educ"],
        endog="hab",
        instruments=["z1", "z2", "z3"],
        errors="multiplicative",
        method=method,
    )
    b_ref = np.array([b for b, _ in rows])
    se_ref = np.array([s for _, s in rows])
    np.testing.assert_allclose(res.params.to_numpy(), b_ref, rtol=1e-6)
    np.testing.assert_allclose(res.std_errors.to_numpy(), se_ref, rtol=1e-6)
    assert res.model_info["j_stat"] == pytest.approx(j_ref, rel=1e-6)
