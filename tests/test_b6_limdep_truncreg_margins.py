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
from scipy import special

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
        # delta-method SEs: Stata's Jacobian is numerical and its SE of x1
        # is 1.2e-5 from the closed form (see the test below)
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


def test_truncreg_margins_se_matches_the_closed_form_jacobian():
    """``g_k = b_k (1 - lam (lam - a))`` with ``a = -x'b / sigma`` and
    ``lam = phi(a) / Phi(-a)``; its derivatives are written out below."""
    d = _synthetic()
    fit = sp.truncreg(d, formula="y ~ x1 + x2", ll=0, robust="robust")
    out = sp.margins(fit, d, variables=["x1", "x2"], method="mem", predict="e(0,.)")

    b = fit.params.to_numpy()[:3]
    sigma = float(np.exp(fit.params.to_numpy()[3]))
    x = np.array([1.0, d["x1"].mean(), d["x2"].mean()])
    a = -(x @ b) / sigma
    lam = np.exp(-0.5 * a * a - 0.5 * np.log(2 * np.pi) - special.log_ndtr(-a))
    d1 = lam * (lam - a)  # lam'
    d2 = d1 * (lam - a) + lam * (d1 - 1.0)  # lam''
    V = fit.vcov().to_numpy()
    for k, name in ((1, "x1"), (2, "x2")):
        # dg_k/da = -b_k lam''; da/db = -x / sigma; da/d(ln sigma) = -a
        J = np.append(b[k] * d2 * x / sigma, b[k] * d2 * a)
        J[k] += 1.0 - d1
        row = out.loc[out["variable"] == name].iloc[0]
        np.testing.assert_allclose(row["dy/dx"], b[k] * (1.0 - d1), rtol=1e-8)
        # J'VJ cancels about 1e3-fold here, so this is a 1e-9 Jacobian
        np.testing.assert_allclose(row["se"], np.sqrt(J @ V @ J), rtol=2e-6)
