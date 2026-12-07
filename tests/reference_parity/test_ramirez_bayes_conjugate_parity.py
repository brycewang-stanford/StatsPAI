"""Reference parity for sp.conjugate_mvreg, sp.dirichlet_mle and
sp.dirichlet_multinomial (Ramirez-Hassan problem report, 2026-12-08).

* conjugate_mvreg: exact. The log marginal likelihood satisfies Chib's
  identity with scipy's matrix-normal and inverse-Wishart densities.
* dirichlet_mle: R 4.5.2, sirt::dirichlet.mle(x, eps = 0,
  convcrit = 1e-14, maxit = 10000).
* dirichlet_multinomial: scipy.stats.beta / dirichlet_multinomial closed
  forms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp


def test_conjugate_mvreg_chib_identity():
    rng = np.random.default_rng(12)
    n = 30
    df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    df["a"] = 0.5 + df["x"] + rng.normal(size=n)
    df["b"] = df["z"] - 0.3 * df["x"] + rng.normal(size=n)
    df["c"] = rng.normal(size=n)
    fit = sp.conjugate_mvreg(
        "a + b + c ~ x + z", df, prior_var=20, prior_df=6, prior_scale=0.5
    )
    X = np.column_stack([np.ones(n), df["x"], df["z"]])
    Y = df[["a", "b", "c"]].to_numpy()
    p, q = fit.prior, fit.posterior
    B = np.full((3, 3), 0.1)
    S = np.eye(3) + 0.2
    ll = stats.matrix_normal(mean=X @ B, rowcov=np.eye(n), colcov=S).logpdf(Y)
    lp = stats.matrix_normal(mean=p["B0"], rowcov=p["V0"], colcov=S).logpdf(B)
    lp += stats.invwishart(df=p["nu0"], scale=p["Psi0"]).logpdf(S)
    lq = stats.matrix_normal(mean=q["Bn"], rowcov=q["Vn"], colcov=S).logpdf(B)
    lq += stats.invwishart(df=q["nun"], scale=q["Psin"]).logpdf(S)
    # an identity: equal to rounding
    assert ll + lp - lq == pytest.approx(fit.log_marginal_likelihood, abs=1e-9)
    # posterior mean of Sigma is Psin / (nun - m - 1)
    np.testing.assert_allclose(
        fit.sigma.to_numpy(), q["Psin"] / (q["nun"] - 4), rtol=1e-12
    )


def test_dirichlet_mle_sirt():
    x = np.random.default_rng(3).dirichlet([2.0, 3.0, 5.0], size=40).round(6)
    x = x / x.sum(axis=1, keepdims=True)
    fit = sp.dirichlet_mle(x)
    # sirt::dirichlet.mle(x, eps = 0, convcrit = 1e-14, maxit = 10000)$alpha
    np.testing.assert_allclose(
        fit.alpha, [1.87032691262430, 2.92132114779613, 4.53725329403303], rtol=1e-9
    )


def test_dirichlet_multinomial_closed_form():
    fit = sp.dirichlet_multinomial([4, 0, 7, 1], prior=0.5, level=0.9)
    post = np.array([4.5, 0.5, 7.5, 1.5])
    beta = stats.beta(post, post.sum() - post)
    np.testing.assert_allclose(fit.table["lower"], beta.ppf(0.05), rtol=1e-12)
    np.testing.assert_allclose(fit.table["upper"], beta.ppf(0.95), rtol=1e-12)
    ref = stats.dirichlet_multinomial(post, 3).pmf([1, 1, 1, 0])
    assert fit.predictive([1, 1, 1, 0]) == pytest.approx(ref, rel=1e-12)
