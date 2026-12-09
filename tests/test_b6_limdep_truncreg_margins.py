"""``sp.margins(predict="e(0,.)")`` after ``sp.truncreg`` in the far tail
(MUS ch. 19, batch 6 H1).

Needs ``postestimation/_ldv_models._tobit_moments`` to use the log-scale
moments of ``regression/truncreg._normal_interval_moments``; before that the
average conditional mean was ``inf`` and every margin ``NaN``.

Reference: Stata 18 MP on the synthetic sample below (written with
``%.17g``), at the StatsPAI estimates ``B``::

    truncreg y x1 x2, ll(0) vce(robust) from(B, copy) iterate(0)
    margins, dydx(*) atmean predict(e(0,.))
    margins, dydx(*) predict(e(0,.))

At these estimates ``x'b / sigma`` runs from -17.8 to 0.6 (mean -7.9).
"""

import numpy as np
import pandas as pd

import statspai as sp


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    x1 = np.round(rng.normal(size=n), 6)
    x2 = (rng.uniform(size=n) < 0.4).astype(float)
    y = np.round(np.exp(6.5 + 0.3 * x1 + 0.3 * x2 + 0.85 * rng.normal(size=n)), 2)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# Stata r(table) rows b and se
MEM = {
    "x1": (286.00491982457862, 16.476042732147157),
    "x2": (259.11379772578601, 37.044766097330971),
}
AME = {
    "x1": (405.66798908525698, 31.449013911471017),
    "x2": (367.52575211690589, 63.413762421530201),
}


def _check(table: pd.DataFrame, ref: dict) -> None:
    for _, row in table.iterrows():
        b, se = ref[row["variable"]]
        # the estimates reproduce to ~1e-9 and both programs differentiate
        # numerically (Stata's own dy/dx is 4e-8 from the closed form)
        np.testing.assert_allclose(row["dy/dx"], b, rtol=1e-6)
        # delta-method SEs: both Jacobians are numerical; StatsPAI's
        # parameter step is 1e-4 |theta_j| in index units, small next to
        # sigma = 8383 here, which leaves ~1e-5 (Stata's is ~5e-6 from the
        # closed form on the MUS fit)
        np.testing.assert_allclose(row["se"], se, rtol=3e-5)


def test_truncreg_margins_e_at_means_matches_stata():
    d = _synthetic()
    fit = sp.truncreg(d, formula="y ~ x1 + x2", ll=0, robust="robust")
    out = sp.margins(fit, d, variables=["x1", "x2"], method="mem", predict="e(0,.)")
    assert np.all(np.isfinite(out[["dy/dx", "se"]].to_numpy()))
    _check(out, MEM)


def test_truncreg_margins_e_average_matches_stata():
    d = _synthetic()
    fit = sp.truncreg(d, formula="y ~ x1 + x2", ll=0, robust="robust")
    out = sp.margins(fit, d, variables=["x1", "x2"], method="ame", predict="e(0,.)")
    _check(out, AME)
