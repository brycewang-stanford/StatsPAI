"""The rigorous penalty and the instruments it keeps."""

import numpy as np
import pandas as pd
import pytest

import statspai.iv as iv
from statspai.iv.post_lasso import _lasso_with_loadings


@pytest.fixture
def high_dim_dgp():
    """n=500, p=100 candidate instruments, only 5 relevant."""
    rng = np.random.default_rng(2026)
    n, p = 500, 100
    Z = rng.normal(size=(n, p))
    eps = rng.normal(size=n)
    pi_true = np.zeros(p)
    pi_true[:5] = [0.5, 0.4, 0.35, 0.3, 0.25]
    d = Z @ pi_true + 0.4 * eps + rng.normal(size=n, scale=0.3)
    y = 1 + 2.0 * d + eps
    df = pd.DataFrame({"y": y, "d": d, **{f"z{j+1}": Z[:, j] for j in range(p)}})
    return df, [f"z{j+1}" for j in range(p)]


class TestBCHPostLasso:
    def test_lambda_formula(self):
        lam = iv.bch_lambda(n=1000, p=50, alpha=0.05, c=1.1)
        # Check monotonicity: λ ↑ in both n and p
        assert iv.bch_lambda(n=2000, p=50) > lam  # strictly increases with n
        assert iv.bch_lambda(n=1000, p=500) > lam  # increases with p

    def test_selected_keeps_the_strongest_instruments(self, high_dim_dgp):
        df, zs = high_dim_dgp
        sel, loadings, lam = iv.bch_selected(df["d"].to_numpy(), df[zs].to_numpy())
        # the three largest first-stage coefficients are 0.5, 0.4 and 0.35
        assert {0, 1, 2} <= set(sel) and len(sel) <= 10
        assert loadings.shape == (len(zs),) and lam > 0

    def test_the_solution_meets_the_optimality_conditions(self, high_dim_dgp):
        """Minimum of RSS + lam * sum(psi |b|): 2 x'r = lam psi sign(b)."""
        df, zs = high_dim_dgp
        X, y = df[zs].to_numpy(), df["d"].to_numpy()
        psi = np.sqrt((X**2).mean(axis=0))
        lam = iv.bch_lambda(*X.shape)
        b = _lasso_with_loadings(X, y, lam, psi, tol=1e-12)
        score = 2.0 * X.T @ (y - X @ b)
        kept = b != 0
        assert kept.any() and not kept.all()
        target = lam * psi[kept] * np.sign(b[kept])
        np.testing.assert_allclose(score[kept], target, rtol=1e-9)
        assert np.all(np.abs(score[~kept]) <= lam * psi[~kept])
