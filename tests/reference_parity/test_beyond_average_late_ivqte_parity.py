"""``sp.beyond_average_late`` against Stata ``ivqte`` (Froelich and Melly).

``ivqte y (d = z)`` without covariates estimates the same complier quantile
effects from the same weighted distribution functions. The reference numbers
are those of ``_fixtures/_generate_decomp_qte_stata.do`` (Stata 18, ivqte
2.1.15) on ``dq_iv.csv``, frozen in ``decomp_qte_Stata.json``. Nothing here
calls Stata.

The two differ in one documented step, the inversion of a weighted
distribution function that need not be monotone (the weights of always- and
never-takers are negative):

* ``ivqte`` takes the largest outcome value whose raw function is at most
  ``tau``;
* ``sp.beyond_average_late`` first replaces the function by its running
  maximum and takes the smallest outcome value where it reaches ``tau``.

``convention="ivqte"`` applies the first rule and reproduces Stata exactly, in
``sp.beyond_average_late`` and, with covariates too, in ``sp.dist_iv``. The
default is the second; both are rebuilt below from StatsPAI's own weights. The
bootstrap standard errors are compared with ``ivqte``'s analytic ones as a screen only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.qte._core import abadie_kappa

FIX = Path(__file__).parent / "_fixtures"
_STATA = json.loads((FIX / "decomp_qte_Stata.json").read_text(encoding="utf-8"))
ST, ST_COV = _STATA["ivqte_nocov"], _STATA["ivqte_cov"]
IV = pd.read_csv(FIX / "dq_iv.csv")
TAUS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
Y, D, Z = (IV[c].to_numpy(float) for c in ("y", "d", "z"))


def weighted_cdfs():
    """Raw complier distribution functions on the sorted outcomes, from
    StatsPAI's Abadie weights."""
    k1, k0 = abadie_kappa(D, Z, np.full(Y.size, Z.mean()))
    order = np.argsort(Y, kind="mergesort")
    return Y[order], np.cumsum(k1[order]) / k1.sum(), np.cumsum(k0[order]) / k0.sum()


@pytest.fixture(scope="module")
def result():
    return sp.beyond_average_late(
        IV, y="y", treat="d", instrument="z", quantiles=TAUS, n_boot=200, seed=1
    )


def test_ivqte_rule_on_statspai_weights_reproduces_stata():
    ys, f1, f0 = weighted_cdfs()
    qte = [
        ys[max(0, np.sum(f1 <= t) - 1)] - ys[max(0, np.sum(f0 <= t) - 1)] for t in TAUS
    ]
    # order statistics of the same data: rounding only
    np.testing.assert_allclose(qte, ST["qte"], rtol=0, atol=1e-12)


def test_ivqte_convention_reproduces_stata():
    roles = dict(y="y", treat="d", instrument="z", quantiles=TAUS)
    mine = sp.beyond_average_late(IV, **roles, n_boot=2, convention="ivqte")
    np.testing.assert_allclose(mine.late_q, ST["qte"], rtol=0, atol=1e-12)
    plain = sp.dist_iv(IV, **roles, se="none", convention="ivqte")
    np.testing.assert_allclose(plain.late_q, ST["qte"], rtol=0, atol=1e-12)
    adjusted = sp.dist_iv(
        IV, **roles, covariates=["x1", "x2"], se="none", convention="ivqte"
    )
    np.testing.assert_allclose(adjusted.late_q, ST_COV["qte"], rtol=0, atol=1e-12)
    assert adjusted.model_info["n_trimmed"] == 0


def test_convention_is_checked():
    roles = dict(y="y", treat="d", instrument="z")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="convention"):
        sp.beyond_average_late(IV, **roles, convention="stata")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="convention"):
        sp.dist_iv(IV, **roles, method="aai", convention="ivqte")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="trim"):
        sp.dist_iv(IV, **roles, trim=0.01)


def test_estimate_is_the_monotone_inverse_of_the_same_functions(result):
    ys, f1, f0 = weighted_cdfs()
    m1, m0 = np.maximum.accumulate(f1), np.maximum.accumulate(f0)
    qte = [
        ys[np.searchsorted(m1, t, side="left")]
        - ys[np.searchsorted(m0, t, side="left")]
        for t in TAUS
    ]
    np.testing.assert_allclose(result.late_q, qte, rtol=0, atol=1e-12)
    # the two inversions bracket the crossing of tau, so each quantile of
    # one rule is at or just above that of the other rule on this sample
    assert np.abs(result.late_q - np.asarray(ST["qte"])).max() < 0.05


def test_complier_share_is_the_first_stage(result):
    k1, _ = abadie_kappa(D, Z, np.full(Y.size, Z.mean()))
    wald = D[Z == 1].mean() - D[Z == 0].mean()
    np.testing.assert_allclose(result.complier_share, wald, rtol=1e-13)
    np.testing.assert_allclose(k1.mean(), wald, rtol=1e-12)


def test_bootstrap_se_screen_against_ivqte_analytic_variance(result):
    # screen, not parity: 200 bootstrap draws against a kernel-based
    # analytic variance; observed ratios 0.90 to 1.19
    ratio = result.se_q / np.sqrt(ST["V_diag"])
    assert np.all((ratio > 0.7) & (ratio < 1.4))
