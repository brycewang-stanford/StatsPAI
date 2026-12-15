"""Known-truth checks of ``sp.pggls`` on unbalanced panels."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, NumericalInstability
from statspai.panel.pggls import _centred_basis, _em_omega


def _panel(rng, N=60, T=5, p=0.8, drop=0.25, effect=1.0):
    u, t = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    e = np.zeros((N, T))
    e[:, 0] = rng.normal(size=N)
    for s in range(1, T):
        e[:, s] = p * e[:, s - 1] + rng.normal(size=N) * (0.5 + 0.2 * s)
    a = effect * rng.normal(size=N)
    x = rng.normal(size=N * T) + 0.5 * a[u]
    d = pd.DataFrame({"id": u, "t": t, "x": x, "y": 1 + x + a[u] + e.ravel()})
    return d[rng.uniform(size=len(d)) >= drop].reset_index(drop=True)


@pytest.mark.parametrize("within", [False, True])
def test_em_solves_the_likelihood_equations(within):
    """At the estimate the score of the residual likelihood in ``Omega`` is
    zero: sum B_i'(V_i^-1 - V_i^-1 w w'V_i^-1) B_i = 0."""
    rng = np.random.default_rng(1)
    d = _panel(rng)
    e = (d.y - d.y.mean()).to_numpy()
    pos = d.t.to_numpy()
    rows = [g.index.to_numpy() for _, g in d.groupby("id")]
    omega, _ = _em_omega(e, rows, pos, 5, within, tol=1e-13)
    H = _centred_basis(5) if within else np.eye(5)
    gamma = H.T @ omega @ H
    score = np.zeros_like(gamma)
    size = 0.0
    for r in rows:
        C = _centred_basis(len(r)).T if within else np.eye(len(r))
        if C.shape[0] == 0:
            continue
        B, w = C @ H[pos[r]], C @ e[r]
        Vi = np.linalg.inv(B @ gamma @ B.T)
        score += B.T @ (Vi - Vi @ np.outer(w, w) @ Vi) @ B
        size += np.linalg.norm(B.T @ Vi @ B)
    assert np.abs(score).max() < 1e-9 * size


@pytest.mark.parametrize("model", ["pooling", "within", "fd"])
def test_ml_equals_the_pairwise_mean_on_a_balanced_panel(model):
    d = _panel(np.random.default_rng(2), drop=0.0)
    a = sp.pggls(d, "y ~ x", id="id", time="t", model=model)
    assert a.model_info["balanced"]
    e = a.model_info["sigma"].to_numpy()
    rows = [g.index.to_numpy() for _, g in d.groupby("id")]
    if model == "within":
        w = d - d.groupby(d.id).transform("mean").assign(id=0, t=0)
        resid = (w.y - w.x * (w.x @ w.y) / (w.x @ w.x)).to_numpy()
        omega, _ = _em_omega(resid, rows, d.t.to_numpy(), 5, True)
        np.testing.assert_allclose(omega, e, atol=1e-9)
    b = sp.pggls(d, "y ~ x", id="id", time="t", model=model, omega="ml")
    np.testing.assert_allclose(b.params, a.params, rtol=1e-12)


def test_within_standard_errors_are_calibrated_and_beat_fixed_effects():
    """Unit effects correlated with x, strong serial correlation, a quarter
    of the rows missing: the estimator is centred, its standard error is the
    sampling standard deviation, and it is more precise than plain FE."""
    rng = np.random.default_rng(7)
    reps = 50
    b, se, fe = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        d = _panel(rng, N=80, T=4)
        fit = sp.pggls(d, "y ~ x", id="id", time="t", model="within")
        b[r], se[r] = fit.params["x"], fit.std_errors["x"]
        w = d[["y", "x"]] - d.groupby("id")[["y", "x"]].transform("mean")
        fe[r] = (w.x @ w.y) / (w.x @ w.x)
    sd = b.std(ddof=1)
    assert abs(b.mean() - 1) < 4 * sd / np.sqrt(reps)
    # the ratio of SE to SD has a Monte Carlo error of 1/sqrt(2 reps) = 10%
    assert 0.7 < se.mean() / sd < 1.3
    assert sd < 0.95 * fe.std(ddof=1)


def test_indefinite_pairwise_covariance_is_refused_or_replaced():
    d = _panel(np.random.default_rng(3))
    with pytest.raises(NumericalInstability, match="omega='pairwise'"):
        sp.pggls(d, "y ~ x", id="id", time="t", model="within", omega="pairwise")
    few = _panel(np.random.default_rng(4), N=80, p=0.98, drop=0.5)
    assert _pairwise_min_eigenvalue(few) < 0
    with pytest.warns(UserWarning, match="maximum likelihood estimate"):
        fit = sp.pggls(few, "y ~ x", id="id", time="t")
    assert fit.model_info["omega"] == "ml"
    assert np.linalg.eigvalsh(fit.model_info["sigma"])[0] > 0


def test_too_few_units_for_the_likelihood():
    d = _panel(np.random.default_rng(4), N=11, p=0.98, drop=0.4)
    assert _pairwise_min_eigenvalue(d) < 0
    with pytest.raises(DataInsufficient, match="more units than periods"):
        with pytest.warns(UserWarning):
            sp.pggls(d, "y ~ x", id="id", time="t")


def _pairwise_min_eigenvalue(d):
    X = np.column_stack([np.ones(len(d)), d.x])
    e = d.y - X @ np.linalg.lstsq(X, d.y, rcond=None)[0]
    E = (
        e.to_frame("e")
        .assign(id=d.id, t=d.t)
        .pivot(index="id", columns="t", values="e")
    )
    M = E.notna().to_numpy().astype(float)
    Z = E.fillna(0.0).to_numpy()
    return np.linalg.eigvalsh(Z.T @ Z / (M.T @ M))[0]


def test_periods_never_seen_together_are_refused():
    d = _panel(np.random.default_rng(5), drop=0.0)
    d = d[((d.id < 30) & (d.t < 3)) | ((d.id >= 30) & (d.t >= 2))]
    with pytest.raises(DataInsufficient, match="observed in both periods"):
        sp.pggls(d, "y ~ x", id="id", time="t")


def test_first_differences_do_not_cross_gaps():
    d = _panel(np.random.default_rng(6))
    fit = sp.pggls(d, "y ~ x", id="id", time="t", model="fd")
    steps = d.groupby("id").t.diff()
    assert fit.data_info["nobs"] == int((steps == 1).sum()) < int(steps.notna().sum())
