"""Reference parity: proximal causal inference family.

Estimators
----------
``sp.proximal`` (linear-bridge 2SLS), and the two-bridge estimators
``sp.proximal_regression`` and ``sp.fortified_pci`` on the same data.
``sp.bidirectional_pci`` estimates another quantity in another design; see
``test_dec20b_proximal_bridges_parity.py``.

Setting (proximal causal inference)
-----------------------------------
A back-door confounder ``U`` is *unmeasured*.  We observe two proxies of
``U``: a treatment-side proxy ``Z`` (``Z ⊥ Y | D, U, X``) and an
outcome-side proxy ``W`` (``W ⊥ D | U, X``).  With a **linear** outcome
bridge ``h(W, D, X) = γ0 + γ_D D + γ_W W + γ_X X`` the ATE ``γ_D`` is
identified by a 2SLS of ``Y`` on ``(D, W, X)`` instrumented by
``(D, Z, X)`` (Cui et al. 2024 linear case).  The naive OLS of ``Y`` on
``(D, X)`` omits ``U`` and is therefore confounded.

Anchors
-------
A. **Closed-form just-identified collapse** (closed_form).  With a
   single ``Z``, single ``W`` and no covariates the 2SLS system is
   square (instruments ``[1, D, Z]``, regressors ``[1, D, W]``), so the
   just-identified IV solution is exactly ``(Z'X)^{-1} Z'Y``.
   ``sp.proximal``'s ``estimate`` (coefficient on ``D``) must equal that
   hand-computed entry to machine precision (probed |diff| ~2e-16).
   Pins the estimate to an exact algebraic identity.
B. **Known-DGP recovery of GAMMA_D = 1.5** (recovery).  On the
   linear-Gaussian proximal DGP (correctly specified linear bridge),
   ``sp.proximal`` recovers ``GAMMA_D`` within 4 of its own reported SE
   on a single draw (probed z ~1.1), AND a 40-rep Monte-Carlo mean is
   within 4*SD/sqrt(R) of truth (probed MC mean 1.5004).
C. **Naive-bias contrast** (naive_bias).  The naive OLS slope of ``Y``
   on ``(D, X)`` is > 6 sigma biased high (probed ~1.98 vs truth 1.50,
   z ~30) because it omits ``U``; ``sp.proximal`` recovers truth within
   4 sigma AND lands strictly below the naive estimate by a margin,
   proving directional de-confounding rather than mere execution.
D. **Family consistency** (consistency).  With binary ``D`` and one proxy
   of each kind, ``proximal_regression`` and ``fortified_pci`` solve the
   same equations (1e-8), their outcome-bridge estimate is that of
   ``sp.proximal`` (1e-8), and all recover the truth within 4 SE while the
   difference in means does not.  Continuous ``D`` is refused by the
   two-bridge estimators, whose weights are defined for two arms.

Implementation facts the anchors rely on
----------------------------------------
- ``sp.proximal``: the exogenous block is ``[const, D, X]``, the excluded
  instrument is ``Z``, the endogenous regressor is ``W``, and the estimate
  is the coefficient on ``D``.
- With as many instruments as regressors, two-stage least squares is the IV
  estimator ``(Z'X)^{-1} Z'Y``, the identity anchor A uses.

References (bib keys verified present in paper.bib via grep)
------------------------------------------------------------
- Tchetgen Tchetgen, Ying, Cui, Shi & Miao (2020), "An Introduction to
  Proximal Causal Learning", arXiv:2009.10982. [@tchetgen2020introduction]
- Miao, Geng & Tchetgen Tchetgen (2018), Biometrika 105(4).
  [@miao2018identifying]
- Cui, Pu, Shi, Miao & Tchetgen Tchetgen (2024), JASA 119(546) — the
  linear-bridge 2SLS this estimator implements. [@cui2024semiparametric]
- Yu, Shi & Tchetgen Tchetgen (2025), arXiv:2506.13152 — fortified PCI.
  [@yu2025fortified]
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# Hand-set true treatment effect shared by every DGP below.
GAMMA_D = 1.5


def _within_n_se(est, truth, se, n_sigma=4.0):
    return abs(est - truth) <= n_sigma * se


# ---------------------------------------------------------------------------
# Deterministic DGP builders (every draw seeded via default_rng).
# ---------------------------------------------------------------------------


def _make_proximal_dgp(seed, n=4000, binary_d=False):
    """Linear-Gaussian proximal DGP with a known ATE = GAMMA_D.

    U is the unmeasured confounder.  Z = U + noise (treatment-side
    proxy), W = U + noise (outcome-side proxy); both satisfy the PCI
    proxy independencies by construction (Z, W are noisy copies of U,
    conditionally independent of the outcome / treatment shocks).  X is
    a measured covariate.  The outcome
        Y = GAMMA_D * D + 1.0 * U + 0.3 * X + noise
    means OLS of Y on (D, X) inherits U's confounding, while the
    proximal 2SLS using Z as an instrument for W removes it.
    """
    rng = np.random.default_rng(seed)
    U = rng.normal(size=n)
    Z = U + rng.normal(scale=1.0, size=n)
    W = U + rng.normal(scale=1.0, size=n)
    X = rng.normal(size=n)
    if binary_d:
        lin = 0.8 * U + 0.5 * X
        D = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-lin))).astype(float)
    else:
        D = 0.8 * U + 0.5 * X + rng.normal(scale=1.0, size=n)
    Y = GAMMA_D * D + 1.0 * U + 0.3 * X + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"y": Y, "d": D, "z": Z, "w": W, "x": X})


def _make_just_identified_dgp(seed, n=2000):
    """Single Z, single W, NO covariates -> square 2SLS system.

    With instruments [const, D, Z] and regressors [const, D, W] both
    3-wide, the proximal 2SLS reduces to the just-identified IV
    estimator (Z'X)^{-1} Z'Y, which anchor A computes by hand.
    """
    rng = np.random.default_rng(seed)
    U = rng.normal(size=n)
    Z = U + rng.normal(scale=1.0, size=n)
    W = U + rng.normal(scale=1.0, size=n)
    D = 0.8 * U + rng.normal(scale=1.0, size=n)
    Y = GAMMA_D * D + 1.0 * U + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"y": Y, "d": D, "z": Z, "w": W})


# ---------------------------------------------------------------------------
# Module fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def just_identified_data():
    return _make_just_identified_dgp(123)


@pytest.fixture(scope="module")
def continuous_d_data():
    return _make_proximal_dgp(2026, n=4000, binary_d=False)


@pytest.fixture(scope="module")
def binary_d_data():
    return _make_proximal_dgp(777, n=4000, binary_d=True)


def _proximal(df, covariates=None):
    # n_boot=0 -> closed-form 2SLS sandwich SE (deterministic, fast).
    with warnings.catch_warnings():
        # weak-instrument / first-stage F warnings are not under test here.
        warnings.simplefilter("ignore")
        return sp.proximal(
            df, y="y", treat="d", proxy_z=["z"], proxy_w=["w"], covariates=covariates
        )


# ---------------------------------------------------------------------------
# A. Closed-form just-identified collapse (machine precision).
# ---------------------------------------------------------------------------


class TestClosedFormCollapse:
    """proximal == hand-computed (Z'X)^{-1} Z'Y coefficient on D.

    Tolerance 1e-9: in exact arithmetic this is an algebraic identity
    (square 2SLS == just-identified IV).  The only slack is the
    difference between ``np.linalg.solve`` (anchor) and the pinv-based
    projection inside ``_linear_iv_fit`` (p2sls.py:368) on a
    well-conditioned 3x3 system; probed |diff| ~2e-16, so 1e-9 has ~7
    orders of headroom yet stays tighter than the 1e-8 machine-collapse
    bar.  An anchor that merely checked finiteness would pass for any
    number; this one pins the estimate to a specific hand-computed
    scalar.
    """

    TOL = 1e-9

    def test_proximal_equals_just_identified_iv(self, just_identified_data):
        df = just_identified_data
        r = _proximal(df)

        n = len(df)
        const = np.ones((n, 1))
        D = df["d"].values.reshape(-1, 1)
        Z = df["z"].values.reshape(-1, 1)
        W = df["w"].values.reshape(-1, 1)
        Y = df["y"].values
        Zmat = np.hstack([const, D, Z])  # instruments [1, D, Z]
        Xmat = np.hstack([const, D, W])  # regressors  [1, D, W]
        # Just-identified IV: beta = (Z'X)^{-1} Z'Y; coefficient on D is
        # at index 1 (right after the constant) — same slot p2sls.py:202
        # reads.
        beta_iv = np.linalg.solve(Zmat.T @ Xmat, Zmat.T @ Y)
        expected = float(beta_iv[1])

        assert abs(r.estimate - expected) < self.TOL, (
            f"proximal {r.estimate!r} != just-identified IV coef on D "
            f"{expected!r} (|diff|={abs(r.estimate - expected):.2e}); "
            f"the square-2SLS == (Z'X)^-1 Z'Y identity is broken."
        )


# ---------------------------------------------------------------------------
# B. Known-DGP recovery of GAMMA_D.
# ---------------------------------------------------------------------------


class TestRecovery:
    """proximal recovers the hand-set GAMMA_D = 1.5."""

    def test_single_draw_within_4_se(self, continuous_d_data):
        r = _proximal(continuous_d_data, covariates=["x"])
        # 4-sigma recovery (suite convention, REFERENCES.md; false-failure
        # 6.3e-5).  Observed z ~1.1.  A 20% bias (1.8) lands ~11 sigma
        # out and fails.
        assert _within_n_se(r.estimate, GAMMA_D, r.se, n_sigma=4.0), (
            f"proximal {r.estimate:.4f} (SE {r.se:.4f}) misses truth "
            f"{GAMMA_D} by {abs(r.estimate - GAMMA_D) / r.se:.1f} sigma."
        )

    def test_monte_carlo_mean_recovers(self):
        """40 independent draws; MC mean within 4*SD/sqrt(R) of truth.

        Averaging cancels the per-draw sampling noise, so the MC mean is
        a far tighter probe of *systematic* bias than any single draw.
        Probed MC mean 1.5004, SD ~0.039 -> band 4*0.039/sqrt(40) ~0.025
        around 1.50.  A 20% multiplicative bias would shift the mean to
        ~1.80, ~49 band-widths out.
        """
        reps = 40
        ests = []
        for s in range(reps):
            df = _make_proximal_dgp(10_000 + s, n=2000, binary_d=False)
            ests.append(_proximal(df, covariates=["x"]).estimate)
        ests = np.asarray(ests)
        mc_mean = float(ests.mean())
        mc_sd = float(ests.std(ddof=1))
        band = 4.0 * mc_sd / np.sqrt(reps)
        assert abs(mc_mean - GAMMA_D) <= band, (
            f"MC mean {mc_mean:.4f} drifted from truth {GAMMA_D} "
            f"(band {band:.4f}, SD {mc_sd:.4f}) over {reps} reps — "
            f"systematic bias in proximal."
        )


# ---------------------------------------------------------------------------
# C. Naive-bias contrast (proximal corrects the confounding).
# ---------------------------------------------------------------------------


class TestNaiveBiasContrast:
    """Naive OLS-on-D is biased high; proximal de-confounds."""

    def test_naive_biased_proximal_corrects(self, continuous_d_data):
        df = continuous_d_data
        # Naive OLS of Y on [1, D, X] — hand-rolled numpy, no statspai.
        Dx = np.column_stack([np.ones(len(df)), df["d"].values, df["x"].values])
        beta_ols = np.linalg.lstsq(Dx, df["y"].values, rcond=None)[0]
        resid = df["y"].values - Dx @ beta_ols
        sig2 = float(resid @ resid) / (len(df) - Dx.shape[1])
        xtx_inv = np.linalg.inv(Dx.T @ Dx)
        naive = float(beta_ols[1])
        se_naive = float(np.sqrt(sig2 * xtx_inv[1, 1]))

        # The naive estimator is provably confounded: > 6 sigma above
        # truth (probed z ~30).  If this fails the DGP lost its
        # confounding and the contrast is vacuous.
        assert naive - GAMMA_D > 6.0 * se_naive, (
            f"naive OLS {naive:.4f} should be > 6 sigma above truth "
            f"{GAMMA_D} (SE {se_naive:.4f}) — confounding vanished."
        )

        r = _proximal(df, covariates=["x"])
        # proximal recovers truth within 4 sigma...
        assert _within_n_se(r.estimate, GAMMA_D, r.se, n_sigma=4.0), (
            f"proximal {r.estimate:.4f} (SE {r.se:.4f}) failed to recover "
            f"truth {GAMMA_D}."
        )
        # ...AND lands strictly below naive by a real margin (directional
        # de-confounding).  Probed gap ~0.51 >> 0.10.  A +20% bias on
        # proximal (-> ~1.76) would erase this gap (naive ~1.98) while
        # also failing the recovery assert above.
        assert r.estimate < naive - 0.10, (
            f"proximal {r.estimate:.4f} did not de-confound below naive "
            f"{naive:.4f} by the required 0.10 margin."
        )


# ---------------------------------------------------------------------------
# D. Family consistency.
# ---------------------------------------------------------------------------


_COLS = dict(y="y", treat="d", proxy_z=["z"], proxy_w=["w"], covariates=["x"])


class TestFamilyConsistency:
    """One proxy of each kind: the members of the family coincide."""

    def test_two_bridge_estimators_recover_the_effect(self, binary_d_data):
        df = binary_d_data
        treated, control = df[df["d"] == 1]["y"], df[df["d"] == 0]["y"]
        naive = treated.mean() - control.mean()
        se_naive = np.sqrt(treated.var() / len(treated) + control.var() / len(control))
        assert naive - GAMMA_D > 6 * se_naive

        pdr = sp.proximal_regression(
            df, y="y", treat="d", z_proxy="z", w_proxy="w", covariates=["x"]
        )
        assert _within_n_se(pdr.ate, GAMMA_D, pdr.se)
        # and the gap to the confounded contrast is real
        assert naive - pdr.ate > 6 * pdr.se

        fortified = sp.fortified_pci(df, **_COLS)
        assert fortified.estimate == pytest.approx(pdr.ate, rel=1e-8)
        assert fortified.se == pytest.approx(pdr.se, rel=1e-8)

        tsls = _proximal(df, covariates=["x"])
        assert pdr.detail["por"] == pytest.approx(tsls.estimate, rel=1e-8)

    def test_continuous_treatment_is_refused(self, continuous_d_data):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="0/1"):
            sp.fortified_pci(continuous_d_data, **_COLS)
