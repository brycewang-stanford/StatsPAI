"""``sp.rdit(inference='ar1')`` and the coverage warning, against known truth.

No package offers this reference distribution, so the checks are: the moments
it is built from, by direct computation; coverage under errors drawn from a
known process; and agreement with ``rdit_coverage.json``, the 4,000-sample
table quoted in the docstring (``_generate_rdit_coverage.py``).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility
from statspai.rd._rdit_hac import ar1_reference

FX = pathlib.Path(__file__).parent / "_fixtures"
TABLE = json.loads((FX / "rdit_coverage.json").read_text(encoding="utf-8"))


def _series(rng, n, rho):
    e = np.zeros(n + 50)
    z = rng.normal(size=n + 50)
    for t in range(1, n + 50):
        e[t] = rho * e[t - 1] + z[t]
    return pd.DataFrame({"t": np.arange(n) - n / 2 + 0.5, "y": e[50:]})


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.rdit(df, y="y", time="t", cutoff=0, h=len(df) / 2, **kw)


def test_reference_moments_by_direct_computation():
    """scale = Var(b) / E(V) and df = 2 E(V)^2 / Var(V), V = e'Qe."""
    rng = np.random.default_rng(3)
    n, lag = 40, 4
    x = np.arange(n) - n / 2 + 0.5
    D = (x >= 0).astype(float)
    X = np.column_stack([np.ones(n), D, x, x * D])
    w = 1 - np.abs(x) / (n / 2 + 0.5)
    G = np.linalg.inv(X.T @ np.diag(w) @ X) @ X.T @ np.diag(w)
    e = _series(rng, n, 0.6)["y"].to_numpy()
    resid = e - X @ (G @ e)
    ref = ar1_reference(X, w, resid, 1, lag)

    S = np.array([[ref.rho ** abs(i - j) for j in range(n)] for i in range(n)])
    M = np.eye(n) - X @ G
    K = np.array(
        [[max(0.0, 1 - abs(i - j) / (lag + 1)) for j in range(n)] for i in range(n)]
    )
    Q = M.T @ np.diag(G[1]) @ K @ np.diag(G[1]) @ M
    mean, var = np.trace(Q @ S), 2 * np.trace(Q @ S @ Q @ S)
    assert ref.scale == pytest.approx(G[1] @ S @ G[1] / mean, rel=1e-9)
    assert ref.df == pytest.approx(2 * mean**2 / var, rel=1e-9)
    # rho solves the moment equation for the residual autocorrelation
    R = M @ S @ M.T
    lag_one = np.trace(R[1:, :-1])
    assert lag_one / np.trace(R) == pytest.approx(
        resid[1:] @ resid[:-1] / (resid @ resid), abs=1e-8
    )


def test_interval_is_the_rescaled_newey_west_interval():
    df = _series(np.random.default_rng(5), 80, 0.5)
    res = _fit(df, inference="ar1")
    same_lag = _fit(df, max_lag=res.model_info["max_lag_hac"])
    assert res.estimate == pytest.approx(same_lag.estimate, rel=1e-12)
    assert res.model_info["se_hac"] == pytest.approx(same_lag.se, rel=1e-12)
    half = stats.t.ppf(0.975, res.model_info["df_inference"]) * res.se
    np.testing.assert_allclose(
        res.ci, (res.estimate - half, res.estimate + half), rtol=1e-10
    )
    assert res.pvalue == pytest.approx(
        2 * stats.t.sf(abs(res.estimate) / res.se, res.model_info["df_inference"]),
        rel=1e-10,
    )


def test_max_lag_zero_is_the_hc0_sandwich():
    df = _series(np.random.default_rng(6), 60, 0.3)
    res = _fit(df, max_lag=0, kernel="uniform")
    x = df["t"].to_numpy()
    D = (x >= 0).astype(float)
    X = np.column_stack([np.ones(60), D, x, x * D])
    B = np.linalg.inv(X.T @ X)
    e = df["y"].to_numpy() - X @ (B @ (X.T @ df["y"].to_numpy()))
    V = B @ (X.T * e**2) @ X @ B
    assert res.se == pytest.approx(np.sqrt(V[1, 1]), rel=1e-10)


def test_coverage_at_sixty_observations():
    """Nominal 95%: 'normal' covers about 74%, 'ar1' about 97% (4,000 samples).

    400 samples here; four Monte Carlo standard errors of slack. The coverage
    that the default announces is the one it has.
    """
    cell = next(c for c in TABLE["cells"] if (c["n"], c["process"]) == (60, "ar1_05"))
    rng = np.random.default_rng(11)
    reps, hits, announced = 400, {"normal": 0, "ar1": 0}, 0.0
    for _ in range(reps):
        df = _series(rng, 60, 0.5)
        for how in hits:
            res = _fit(df, inference=how)
            hits[how] += res.ci[0] <= 0 <= res.ci[1]
            if how == "normal":
                announced += res.model_info["approx_coverage"] / reps
    for how, count in hits.items():
        p = cell[f"coverage_{how}"]
        assert abs(count / reps - p) <= 4 * np.sqrt(p * (1 - p) / reps)
    assert abs(announced - cell["coverage_normal"]) <= 0.05


def test_committed_table_supports_the_docstring():
    """'ar1' is within 5 points of nominal in every cell; under AR(1) errors
    the announced coverage is within 5 points of the simulated one."""
    for cell in TABLE["cells"]:
        assert abs(cell["coverage_ar1"] - 0.95) <= 0.05, cell
        if not cell["process"].startswith("ar2"):
            gap = cell["announced_normal"] - cell["coverage_normal"]
            assert abs(gap) <= 0.05, cell


def test_warning_reads_the_window_and_the_autocorrelation():
    rng = np.random.default_rng(8)
    with pytest.warns(AssumptionWarning, match="inference='ar1'"):
        sp.rdit(_series(rng, 200, 0.8), y="y", time="t", cutoff=0, h=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssumptionWarning)
        res = sp.rdit(_series(rng, 800, 0.0), y="y", time="t", cutoff=0, h=400)
    assert res.model_info["approx_coverage"] > 0.90


def test_rejects_unusable_combinations():
    df = _series(np.random.default_rng(9), 60, 0.0).assign(g=np.arange(60) // 6)
    with pytest.raises(MethodIncompatibility, match="cluster"):
        _fit(df, inference="ar1", cluster="g")
    with pytest.raises(MethodIncompatibility, match="unknown inference"):
        _fit(df, inference="fixed-b")
    with pytest.raises(MethodIncompatibility, match="max_lag"):
        _fit(df, max_lag=-1)
