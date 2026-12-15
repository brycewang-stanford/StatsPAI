"""sp.keane_runkle: unbalanced panels, inference and refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


def _panel(rng, n=120, m=5, missing=0.0):
    """AR(1) errors, a regressor that reacts to the current shock, and a
    valid instrument w; the true slope is 0.5."""
    e, x = np.zeros((n, m)), np.zeros((n, m))
    w = rng.normal(size=(n, m))
    for t in range(m):
        shock = rng.normal(size=n)
        e[:, t] = shock + (0.7 * e[:, t - 1] if t else 0.0)
        x[:, t] = rng.normal(size=n) + w[:, t] + 0.5 * shock
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), m),
            "t": np.tile(np.arange(m), n),
            "y": (1 + 0.5 * x + e).ravel(),
            "x": x.ravel(),
            "w": w.ravel(),
        }
    )
    return d[rng.uniform(size=len(d)) >= missing] if missing else d


KR = dict(y="y", endog="x", instruments="w", id="id", time="t")


def test_unbalanced_filter_by_hand():
    """Each unit is filtered with the block of S for its own periods."""
    d = _panel(np.random.default_rng(1), missing=0.2)
    fit = sp.keane_runkle(d, **KR)
    S = fit.model_info["omega"].to_numpy()
    d = d.sort_values(["id", "t"])
    ys, Ws = [], []
    for _, g in d.groupby("id"):
        p = g["t"].to_numpy()
        P = np.linalg.cholesky(np.linalg.inv(S[np.ix_(p, p)])).T
        ys.append(P @ g["y"])
        Ws.append(P @ np.column_stack([g["x"], np.ones(len(g))]))
    ys, Ws = np.concatenate(ys), np.vstack(Ws)
    Z = np.column_stack([d["w"], np.ones(len(d))])
    np.testing.assert_allclose(
        fit.params, np.linalg.solve(Z.T @ Ws, Z.T @ ys), rtol=1e-9
    )


def test_row_order_and_labels_do_not_matter():
    d = _panel(np.random.default_rng(2), missing=0.1)
    fit = sp.keane_runkle(d, **KR)
    shuffled = d.sample(frac=1, random_state=0).assign(t=lambda q: 1990 + q["t"])
    again = sp.keane_runkle(shuffled, **KR)
    np.testing.assert_allclose(fit.params, again.params, rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors, again.std_errors, rtol=1e-10)


def test_without_endogenous_regressors_first_step_is_ols():
    d = _panel(np.random.default_rng(3))
    fit = sp.keane_runkle(d, y="y", x="w", id="id", time="t")
    W = np.column_stack([d["w"], np.ones(len(d))])
    np.testing.assert_allclose(
        fit.model_info["first_step"],
        np.linalg.lstsq(W, d["y"], rcond=None)[0],
        rtol=1e-10,
    )


def test_standard_errors_are_calibrated():
    """Both covariances against the sampling standard deviation."""
    rng = np.random.default_rng(5)
    reps = 120
    b, se, robust = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        d = _panel(rng, missing=0.15)
        fit = sp.keane_runkle(d, **KR)
        b[r], se[r] = fit.params["x"], fit.std_errors["x"]
        robust[r] = sp.keane_runkle(d, vce="robust", **KR).std_errors["x"]
    sd = b.std(ddof=1)
    assert abs(b.mean() - 0.5) < 4 * sd / np.sqrt(reps)
    # Monte Carlo error of the ratio: 1/sqrt(2 reps) = 6.5%
    assert 0.8 < se.mean() / sd < 1.2
    assert 0.8 < robust.mean() / sd < 1.2


def test_refusals():
    d = _panel(np.random.default_rng(4))
    with pytest.raises(IdentificationFailure, match="excluded instruments"):
        sp.keane_runkle(d, y="y", endog="x", id="id", time="t")
    with pytest.raises(IdentificationFailure, match="rank deficient"):
        sp.keane_runkle(d.assign(x2=d["x"]), x="x2", **KR)
    with pytest.raises(DataInsufficient, match="singular"):
        sp.keane_runkle(d[d["id"] < 4], **KR)
    with pytest.raises(MethodIncompatibility, match="several rows"):
        sp.keane_runkle(pd.concat([d, d.head(1)]), **KR)
    with pytest.raises(MethodIncompatibility, match="no regressor"):
        sp.keane_runkle(d, y="y", id="id", time="t")
