"""Spatial panels with serial correlation: R ``splm::spreml`` / ``rwtest``.

Fixture: ``_fixtures/_generate_spatial_panel_serial_R.R`` (splm 1.6.5, plm
2.6.7, R 4.5.2). 30 units on a 5 x 6 rook grid, 8 periods, simulated with
unit effects, a spatial lag, a spatial error and serial correlation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "spatial_panel_serial_R.json").read_text(encoding="utf-8"))
F = "y ~ x1 + x2"

# spreml name -> (model, effects, serial, unit_effects)
MODELS = {
    "semsrre": ("sem", "re", "ar1", "independent"),
    "semsr": ("sem", "pooled", "ar1", "independent"),
    "srre": ("linear", "re", "ar1", "independent"),
    "semre": ("sem", "re", None, "independent"),
    "re": ("linear", "re", None, "independent"),
    "sr": ("linear", "pooled", "ar1", "independent"),
    "sem": ("sem", "pooled", None, "independent"),
    "ols": ("linear", "pooled", None, "independent"),
    "sem2srre": ("sem", "re", "ar1", "kkp"),
    "sem2re": ("sem", "re", None, "kkp"),
    "semgre": ("sem", "re", None, "general"),
}


def _grid_weights(nr=5, nc=6):
    W = np.zeros((nr * nc, nr * nc))
    for i in range(nr):
        for j in range(nc):
            a = i * nc + j
            if j < nc - 1:
                W[a, a + 1] = W[a + 1, a] = 1
            if i < nr - 1:
                W[a, a + nc] = W[a + nc, a] = 1
    return W


W = _grid_weights()


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "spatial_panel_serial.csv")


def _fit(panel, name, lag=False, **kw):
    model, effects, serial, unit = MODELS[name]
    if lag:
        model = {"sem": "sac", "linear": "sar"}[model]
    return sp.spatial_panel(
        panel,
        F,
        entity="id",
        time="year",
        W=W,
        model=model,
        effects=effects,
        serial=serial,
        unit_effects=unit,
        vce="gls",
        **kw,
    )


def _check(res, ref, name):
    # nlminb leaves splm at most 4e-9 below the maximum, about 3e-6 from it
    # in the parameters; StatsPAI solves the analytic score
    assert res.log_likelihood == pytest.approx(ref["ll"], abs=1e-8)
    np.testing.assert_allclose(res.params.iloc[:3], ref["b"], atol=3e-6)
    np.testing.assert_allclose(res.std_errors.iloc[:3], ref["vb"], rtol=5e-6)
    general = name == "semgre"
    ours = {
        "rho": res.params.get("lambda"),
        "rho2": res.params.get("lambda"),
        "rho1": res.params.get("lambda_u"),
        "psi": res.params.get("psi"),
        "phi": res.variance_components.get("phi"),
    }
    ours_se = {
        "rho": res.std_errors.get("lambda"),
        "rho2": res.std_errors.get("lambda"),
        "rho1": res.std_errors.get("lambda_u"),
        "psi": res.std_errors.get("psi"),
        "phi": res.variance_components.get("se_phi"),
    }
    for key, val in (ref["err"] or {}).items():
        assert ours[key] == pytest.approx(val, abs=5e-6), key
        # splm differentiates its concentrated likelihood with forward
        # differences; at the maximum of that likelihood, with extrapolated
        # derivatives, all of these agree to 2e-6
        # (test_ts_spatial_tight_parity.py)
        assert ours_se[key] == pytest.approx(
            ref["err_se"][key], rel=0.013 if name == "sem" else 5e-3
        ), key
    if ref["ar"] is not None:
        assert res.params["rho"] == pytest.approx(ref["ar"], abs=5e-6)
        assert res.std_errors["rho"] == pytest.approx(
            ref["ar_se"], rel=0.01 if name == "sem" else 2e-3
        )
    if not general:
        s2 = np.ravel(ref["s2"]["idios"])[0]
        assert res.sigma2 == pytest.approx(s2, rel=1e-5)


@pytest.mark.parametrize("lag", [False, True])
@pytest.mark.parametrize("name", list(MODELS))
def test_spreml(panel, name, lag):
    _check(_fit(panel, name, lag), R[("lag_" if lag else "") + name], name)


def test_second_weights_matrix(panel):
    Wr = W / W.sum(1, keepdims=True)
    W2 = ((Wr @ Wr) > 0).astype(float)
    np.fill_diagonal(W2, 0.0)
    _check(_fit(panel, "semsrre", lag=True, W_error=W2), R["w2_semsrre"], "semsrre")


def test_observed_information_is_the_hessian(panel):
    """Standard errors against a likelihood written with the NT x NT matrix."""
    res = sp.spatial_panel(
        panel,
        F,
        entity="id",
        time="year",
        W=W,
        model="sac",
        effects="re",
        serial="ar1",
    )
    Wr = W / W.sum(1, keepdims=True)
    N, T = 30, 8
    Y = panel["y"].to_numpy().reshape(N, T)
    X = np.stack(
        [np.ones((N, T))] + [panel[v].to_numpy().reshape(N, T) for v in ("x1", "x2")], 2
    )
    lagT = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))

    def loglik(p):
        b, (rho, lam, psi, phi, s2) = p[:3], p[3:]
        e = (Y - rho * Wr @ Y - X @ b).T.ravel()  # period by period
        B = np.eye(N) - lam * Wr
        V = psi**lagT / (1 - psi**2)
        S = s2 * (
            np.kron(np.full((T, T), phi), np.eye(N))
            + np.kron(V, np.linalg.inv(B.T @ B))
        )
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, e)
        return (
            -0.5 * N * T * np.log(2 * np.pi)
            - np.log(np.diag(L)).sum()
            + T * np.linalg.slogdet(np.eye(N) - rho * Wr)[1]
            - 0.5 * z @ z
        )

    p = np.concatenate(
        [res.params.to_numpy(), [res.variance_components["phi"], res.sigma2]]
    )
    assert loglik(p) == pytest.approx(res.log_likelihood, abs=1e-9)
    h = 1e-3 * np.maximum(np.abs(p), 0.1)
    m = p.size
    H = np.zeros((m, m))
    for i in range(m):
        for j in range(i, m):
            di, dj = np.eye(m)[i] * h[i], np.eye(m)[j] * h[j]
            H[i, j] = H[j, i] = (
                loglik(p + di + dj)
                - loglik(p + di - dj)
                - loglik(p - di + dj)
                + loglik(p - di - dj)
            ) / (4 * h[i] * h[j])
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    # central differences with a step of 1e-3: truncation error about 1e-5
    np.testing.assert_allclose(res.std_errors, se[:6], rtol=1e-4)
    assert res.variance_components["se_phi"] == pytest.approx(se[6], rel=1e-4)


@pytest.mark.parametrize("test", ["rho", "cd", "sclm"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize(
    "ours, theirs",
    [("two-sided", "twosided"), ("greater", "onesided"), ("symmetric", "symmetric")],
)
def test_rwtest(panel, test, order, ours, theirs):
    out = sp.rwtest(
        panel,
        "e",
        id="id",
        time="year",
        w=W,
        test=test,
        order=order,
        alternative=ours,
        permutations=4999,
        seed=1,
    )
    p = R[f"rw_{test}_{order}_{theirs}"]
    k = 2 if ours == "two-sided" else 1
    se = k * np.sqrt((p / k) * (1 - p / k) * (1 / 4999 + 1 / 19999))
    assert abs(out["p_value"] - p) < 4 * se


@pytest.mark.parametrize("test", ["rho", "cd", "sclm"])
def test_rwtest_observed_statistic_is_plms_local_cd_statistic(panel, test):
    # splm does not return it; only the permutations are random
    kw = dict(id="id", time="year", w=W, test=test, permutations=9, seed=1)
    u = panel.drop(index=[2, 3, 49, 119, 120, 121])
    for data, key in ((panel, "pcd_"), (u, "pcd_unbal_")):
        got = sp.rwtest(data, "e", **kw)["statistic"]
        assert got == pytest.approx(R[key + test], rel=1e-12)


def test_rwtest_unbalanced_and_unit_regressions(panel):
    u = panel.drop(index=[2, 3, 49, 119, 120, 121])
    kw = dict(
        id="id", time="year", w=W, alternative="greater", permutations=4999, seed=2
    )
    a = sp.rwtest(u, "e", **kw)["p_value"]
    b = sp.rwtest(panel, formula="e ~ x1 + x2", **kw)["p_value"]
    se = np.sqrt(0.25 * (1 / 4999 + 1 / 19999))
    assert abs(a - R["rw_unbal"]) < 4 * se
    assert abs(b - R["rw_het"]) < 4 * se
