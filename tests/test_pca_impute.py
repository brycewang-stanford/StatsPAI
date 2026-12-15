"""sp.pca_impute: exact recovery, optimality, choice of rank, refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _table(n=80, p=8, rank=2, noise=0.0, share=0.1, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, rank)) @ rng.normal(size=(rank, p))
    F = F + noise * rng.normal(size=F.shape)
    full = pd.DataFrame(F, columns=[f"v{j}" for j in range(p)])
    return full, full.mask(rng.random(F.shape) < share)


def test_exact_low_rank_table_is_recovered():
    # center=False: the table itself, not its deviations, has rank 2
    full, holes = _table()
    fit = sp.pca_impute(holes, n_components=2, center=False, tol=1e-12)
    np.testing.assert_allclose(fit.completed, full, atol=1e-7)
    assert fit.objective < 1e-14
    seen = holes.notna()
    pd.testing.assert_frame_equal(fit.completed.where(seen), holes)
    np.testing.assert_allclose(
        fit.scores @ fit.loadings.T * 1.0,
        fit.fitted / holes.std(),
        atol=1e-9,
    )


def test_recentred_means_recover_a_table_with_large_means():
    # mean per column plus rank 2: exact only when the means are estimated
    # together with the components
    full, holes = _table(share=0.2)
    full, holes = full + np.arange(8) * 50.0, holes + np.arange(8) * 50.0
    fit = sp.pca_impute(holes, n_components=2, recenter=True, tol=1e-12)
    np.testing.assert_allclose(fit.completed, full, atol=1e-6)
    np.testing.assert_allclose(fit.scores.mean(), 0.0, atol=1e-9)
    fixed = sp.pca_impute(holes, n_components=2)
    assert np.abs(fixed.completed - full).to_numpy().max() > 0.05


@pytest.mark.parametrize("shape", [(80, 8), (8, 80)])
def test_soft_impute_satisfies_the_optimality_conditions(shape):
    # M solves min 1/2 |P(Z - M)|^2 + lam |M|_* exactly when P(Z - M) equals
    # lam (U V' + W) with W orthogonal to U and V and spectral norm <= 1
    _, holes = _table(*shape, rank=3, noise=0.3)
    lam = 4.0
    fit = sp.pca_impute(
        holes, n_components=7, penalty=lam, center=False, scale=False, tol=1e-13
    )
    M = fit.fitted.to_numpy()
    G = np.where(holes.notna(), holes.to_numpy() - M, 0.0) / lam
    U, d, Vt = np.linalg.svd(M, full_matrices=False)
    k = int((d > 1e-8).sum())
    assert 1 <= k < 7
    U, Vt = U[:, :k], Vt[:k]
    np.testing.assert_allclose(U.T @ G @ Vt.T, np.eye(k), atol=1e-6)
    rest = G - U @ Vt
    assert np.abs(U.T @ rest).max() < 1e-6 and np.abs(rest @ Vt.T).max() < 1e-6
    assert np.linalg.norm(rest, 2) <= 1 + 1e-6


def test_held_out_cells_choose_the_rank():
    full, holes = _table(150, 10, rank=3, noise=0.2, seed=1)
    fit = sp.pca_impute(holes, n_components=[1, 2, 3, 4], n_folds=3)
    assert fit.n_components == 3
    assert fit.cv.cv_error.idxmin() == 2
    gap = holes.isna().to_numpy()
    error = (fit.completed - full).to_numpy()[gap]
    naive = (holes.fillna(holes.mean()) - full).to_numpy()[gap]
    assert np.sqrt(np.mean(error**2)) < 0.35 * np.sqrt(np.mean(naive**2))
    pen = sp.pca_impute(holes, n_components=8, penalty=[3.0, 200.0], n_folds=3)
    assert pen.penalty == 3.0


def test_units_do_not_matter_when_scaled():
    _, holes = _table(noise=0.2)
    one = sp.pca_impute(holes, n_components=2, tol=1e-10).completed
    two = sp.pca_impute(holes * 1000 + 7, n_components=2, tol=1e-10).completed
    np.testing.assert_allclose(two, one * 1000 + 7, rtol=1e-7, atol=1e-4)


def test_nothing_missing_changes_nothing():
    full, _ = _table(noise=0.1)
    fit = sp.pca_impute(full.assign(name="x"), n_components=2)
    pd.testing.assert_frame_equal(fit.completed, full)
    assert fit.n_imputed == 0
    assert "Cells imputed     : 0" in fit.summary()
    # the components are then those of the correlation matrix
    pc = np.linalg.eigh(full.corr())[1][:, ::-1][:, :2]
    np.testing.assert_allclose(np.abs(fit.loadings), np.abs(pc), atol=1e-8)


def test_refusals():
    _, holes = _table()
    with pytest.raises(MethodIncompatibility, match="between 1 and 7"):
        sp.pca_impute(holes, n_components=8)
    with pytest.raises(DataInsufficient, match="v0"):
        sp.pca_impute(holes.assign(v0=np.nan))
    with pytest.raises(MethodIncompatibility, match="do not vary"):
        sp.pca_impute(holes.assign(v0=1.0))
    with pytest.raises(MethodIncompatibility, match="not numeric"):
        sp.pca_impute(holes.assign(v0="a"), ["v0", "v1"])
    with pytest.raises(MethodIncompatibility, match="negative"):
        sp.pca_impute(holes, penalty=-1)
