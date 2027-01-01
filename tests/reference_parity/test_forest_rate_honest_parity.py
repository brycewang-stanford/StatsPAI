"""Known-truth anchors of ``sp.rate`` on a fitted ``sp.causal_forest``.

``sp.rate`` (Yadlowsky et al. 2025, rank-weighted average treatment effect)
    AUTOC measures whether the prioritisation score (the forest CATE)
    correctly orders the *true* heterogeneous effect. On a DGP with strong
    heterogeneity ``tau(x) = 1 + 2 x0`` the forest prioritises correctly, so
    AUTOC is positive and its CI excludes zero. On a constant-effect DGP
    there is nothing to prioritise, so AUTOC is ~0 and its CI contains zero.
    RATE/TOC values are not bit-portable across BLAS backends, so the anchor
    is the sign / null structure, not a pinned value.

Forests are seeded (``random_state``) so the test is deterministic.
"""

from __future__ import annotations

import numpy as np

import statspai as sp


def _sim_hte(n, seed, tau_const=None):
    """Heterogeneous (or, with tau_const, homogeneous) treatment DGP."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    tau = np.full(n, tau_const) if tau_const is not None else 1.0 + 2.0 * X[:, 0]
    T = rng.integers(0, 2, size=n)
    Y0 = X[:, 1] + rng.standard_normal(n) * 0.5
    Y = np.where(T == 1, Y0 + tau, Y0)
    return X, T, Y


def test_rate_autoc_positive_under_heterogeneity():
    X, T, Y = _sim_hte(n=1200, seed=5)  # tau = 1 + 2 x0, strong HTE
    cf = sp.causal_forest(Y=Y, T=T, X=X, n_estimators=200, random_state=0)
    out = sp.rate(cf, X=X, Y=Y, T=T, target="AUTOC")
    # Correct prioritisation ⇒ strictly positive AUTOC whose CI excludes 0.
    assert out["estimate"] > 0.0
    assert out["se"] > 0.0
    assert out["ci_low"] > 0.0


def test_rate_autoc_null_under_constant_effect():
    # No heterogeneity ⇒ no prioritisation value ⇒ AUTOC ~ 0, CI contains 0.
    X, T, Y = _sim_hte(n=1500, seed=2, tau_const=3.0)
    cf = sp.causal_forest(Y=Y, T=T, X=X, n_estimators=100, random_state=0)
    out = sp.rate(cf, X=X, Y=Y, T=T, target="AUTOC")
    assert out["ci_low"] <= 0.0 <= out["ci_high"]
