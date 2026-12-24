"""The spatial functions against Stata; R is the first reference.

Fixture: ``side_s1_spatial_Stata.json``, written by
``_generate_side_s1_spatial.do`` from the data the R tests use.

Conventions met on the way
--------------------------
* Pisati's ``spatwmat, standardize`` keeps the row-standardised weights in
  single precision (3e-8 per weight), so the do-file writes the double
  precision values into the matrix it made.
* ``spatdiag``'s variance of the residual Moran's I has one trace term wrong
  (z off by 3e-6); see ``test_moran_residuals_and_spatdiag``.
* ``sp.geary`` signs z as spdep does (positive for positive
  autocorrelation); Stata reports ``(C - 1) / sd``. The p-values agree.
* ``spatlsa`` takes the moments of local Moran under total randomisation,
  ``sp.moran_local(conditional=False)``.
* ``sp.spatial_did`` counts the slopes only in its small-sample factor;
  ``reghdfe`` also counts the absorbed effects (all time effects, and the
  unit effects unless they are nested in the clusters), ``parity="stata"``.
* ``sp.spautolm`` gives coefficient errors at fixed lambda, as spatialreg;
  ``spregress`` inverts the whole information matrix.
* ``gwr`` (STB sg95) weights by ``exp(-(d/b)^2)``, ``sp.gwr`` by
  ``exp(-(d/b)^2 / 2)``: its bandwidth is ours times sqrt(2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._side_s1_util import FIX, close, load

S = load("side_s1_spatial_Stata.json")
FORMULA = "y ~ x1 + x2"


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FIX / "spdep_data.csv")


@pytest.fixture(scope="module")
def A(d):
    r, c = d["grid_row"].to_numpy(), d["grid_col"].to_numpy()
    return ((np.abs(r[:, None] - r) + np.abs(c[:, None] - c)) == 1).astype(float)


@pytest.fixture(scope="module")
def pts():
    return pd.read_csv(FIX / "spdep_points.csv")[["cx", "cy"]].to_numpy()


def _w(A, style="R"):
    w = sp.W({i: [int(j) for j in np.flatnonzero(row)] for i, row in enumerate(A)})
    if style == "R":
        w.transform = "R"
    return w


# ---------------------------------------------------------------- global tests
@pytest.mark.parametrize(
    "run, key, col, style, sign",
    [
        (lambda x, w: sp.moran(x, w, permutations=0), "gsa_moran", "y", "R", 1),
        (lambda x, w: sp.geary(x, w, permutations=0), "gsa_geary", "y", "R", -1),
        (lambda x, w: sp.getis_ord_g(x, w, permutations=0), "gsa_go", "pos", "B", 1),
    ],
    ids=["moran", "geary", "getis_ord_g"],
)
def test_global_statistics_match_spatgsa(d, A, run, key, col, style, sign):
    res = run(d[col].to_numpy(), _w(A, style))
    got = [res.value, res.expectation, np.sqrt(res.variance), sign * res.z_score]
    close(got + [res.p_norm], S[key][0])


def test_local_moran_matches_spatlsa(d, A):
    out = sp.moran_local(d["y"].to_numpy(), _w(A), permutations=0, conditional=False)
    got = [out["Is"], out["E_Is"], np.sqrt(out["Var_Is"]), out["Z_Is"], out["p_norm"]]
    close(np.column_stack(got), S["lsa_moran"])


@pytest.mark.parametrize("star, key", [(False, "lsa_g1"), (True, "lsa_g2")])
def test_local_g_matches_spatlsa(d, A, star, key):
    out = sp.getis_ord_local(d["pos"].to_numpy(), _w(A, "B"), star=star, permutations=0)
    got = np.column_stack([out["G"], out["EG"], np.sqrt(out["VG"]), out["z"]])
    close(got, np.array(S[key])[:, :4])


def test_lm_tests_match_spatdiag_and_estat_moran(d, A):
    out = sp.lm_tests(FORMULA, d, A)
    ref = np.array(S["spatdiag"])
    for name, row in zip(
        ("LM_err", "Robust_LM_err", "LM_lag", "Robust_LM_lag"), ref[1:]
    ):
        close(out[name], row[[0, 2]])
    # estat moran's chi-squared statistic is the LM test for a spatial error
    close(out["LM_err"], [S["estat_moran_chi2"], S["estat_moran_p"]], rtol=1e-10)


def test_moran_residuals_and_spatdiag(d, A):
    """Var(I) needs tr(M W M W') and tr(M W M W).

    With ``Q = (X'X)^-1 X'W X``, the first contains ``tr(Q (X'X)^-1 X'W'X)``;
    ``spatdiag`` puts ``tr(Q Q)`` there. Doing the same reproduces its z and
    p-value to rounding, and spdep agrees with the unmodified variance
    (``test_spdep_parity.py``). Without regressors the terms coincide.
    """
    X = np.column_stack([np.ones(len(d)), d["x1"], d["x2"]])
    e = np.asarray(sp.regress(FORMULA, d).residuals())
    out = sp.moran_residuals(e, A, X=X, details=True)
    z_ref, _, p_ref = S["spatdiag"][0]
    close(out.z_score, z_ref, rtol=1e-5)
    W = A / A.sum(axis=1, keepdims=True)
    n, k = X.shape
    XX = np.linalg.inv(X.T @ X)
    Q, Qt = XX @ X.T @ W @ X, XX @ X.T @ W.T @ X
    shift = (np.trace(Q @ Q) - np.trace(Q @ Qt)) / ((n - k) * (n - k + 2))
    z = (out.value - out.expectation) / np.sqrt(out.variance + shift)
    close(z, z_ref, rtol=1e-10)
    close(2 * stats.norm.sf(z), p_ref, rtol=1e-9, atol=0)


@pytest.mark.parametrize("method, sign", [("I", 1), ("C", -1)])
@pytest.mark.parametrize("layout", ["lattice", "line"])
def test_correlogram_matches_spatcorr(d, A, method, sign, layout):
    """Distance bands that coincide with contiguity orders.

    On the lattice the band (1, 2] holds exactly the second-order rook
    neighbours; on a line the band (k - 1, k] is order k.
    """
    y, W, order = d["y"].to_numpy(), A, 2
    if layout == "line":
        y, order = y[:40], 5
        W = np.eye(40, k=1) + np.eye(40, k=-1)
    tab = sp.spatial_correlogram(y, _w(W), order=order, method=method)
    ref = np.array(S[f"corr_{layout}_{method}"])[:, 2:]
    got = np.column_stack(
        [
            tab[method],
            tab["expectation"],
            np.sqrt(tab["variance"]),
            sign * tab["z"],
            tab["p_value"],
        ]
    )
    close(got, ref)


# ----------------------------------------------------------- spatial regressions
def test_impacts_match_estat_impact(d, A):
    assert S["sar_conv"] == 1
    fit = sp.sar(A, d, FORMULA)
    close(fit.params[["x1", "x2", "const", "rho"]], S["sar_b"][0][:4], rtol=1e-7)
    out = sp.impacts(fit, n_sim=0)
    for col in ("Direct", "Indirect", "Total"):
        close(out.loc[["x1", "x2"], col], S[f"impact_{col.lower()}"][0])


def test_spautolm_matches_spregress_errorlag(d, A):
    assert S["sem_conv"] == 1
    fit = sp.spautolm(A, d, FORMULA, row_normalize=True, information="observed")
    names = ["x1", "x2", "const", "lambda"]
    close(fit.params[names], S["sem_b"][0][:4])
    close(fit.diagnostics["sigma2"], S["sem_b"][0][4])
    close(fit.diagnostics["Log-Likelihood"], S["sem_ll"], rtol=1e-12)
    V = np.array(S["sem_V"])
    close(fit.std_errors[names], np.sqrt(np.diag(V)[:4]))
    # the default, as spatialreg, inverts the coefficients' own block
    block = np.linalg.inv(np.linalg.inv(V)[:3, :3])
    fit = sp.spautolm(A, d, FORMULA, row_normalize=True)
    close(fit.std_errors[names[:3]], np.sqrt(np.diag(block)))
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="information"):
        sp.spautolm(A, d, FORMULA, information="expected")


def test_slx_matches_regress_on_lagged_regressors(d, A):
    fit = sp.slx(A, d, FORMULA)
    names = ["x1", "x2", "W_x1", "W_x2", "const"]
    close(fit.params[names], S["slx_b"][0], rtol=1e-10)
    close(fit.std_errors[names], np.sqrt(np.diag(S["slx_V"])), rtol=1e-10)


@pytest.mark.parametrize(
    "model, kw, key",
    [
        ("sar", {}, "bp_lag"),
        ("sar", {"studentize": False}, "bp_lag_raw"),
        ("sem", {}, "bp_error_filtered"),
        ("sem", {"variables": ["x1", "x2"]}, "bp_error"),
        ("sem", {"variables": ["x1", "x2"], "studentize": False}, "bp_error_raw"),
    ],
)
def test_hettest_matches_the_auxiliary_regression(d, A, model, kw, key):
    """No post-estimation command exists; composed from spregress + regress."""
    out = sp.spatial_hettest(getattr(sp, model)(A, d, FORMULA), **kw)
    close(out["statistic"], S[key])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("cluster", {}),
        ("robust", {"se_type": "robust"}),
        ("region", {"covariates": ["x"], "cluster": "region"}),
    ],
)
def test_spatial_did_matches_reghdfe(key, kw):
    df = pd.read_csv(FIX / "dec20_spatial_did.csv")
    W = pd.read_csv(FIX / "dec20_spatial_did_W.csv").to_numpy(dtype=float)
    kw = dict(kw, W=W, y="y", treat="d", unit="unit", time="time")
    tab = sp.spatial_did(df, parity="stata", **kw).coefficients
    k = len(tab)
    b = np.array(S[f"did_{key}_b"][0][:k])
    se = np.sqrt(np.diag(S[f"did_{key}_V"]))[:k]
    close(tab["coef"], b, rtol=1e-10)
    close(tab["se"], se, rtol=1e-10)
    dof = S[f"did_{key}_dfr"]
    close(tab["pvalue"], 2 * stats.t.sf(np.abs(b / se), dof), rtol=1e-8)
    half = stats.t.ppf(0.975, dof) * se
    close(tab["ci_lower"], b - half, rtol=1e-9)
    close(tab["ci_upper"], b + half, rtol=1e-9)
    # the default factor counts the slopes only
    assert np.all(sp.spatial_did(df, **kw).coefficients["se"] < tab["se"])


# ------------------------------------------------------------------ weights
def test_knn_weights_match_spwmatrix(pts):
    np.testing.assert_array_equal(sp.knn_weights(pts, 4).full(), S["knn4"])


def test_distance_band_matches_spatwmat_and_spmatrix(pts):
    np.testing.assert_array_equal(sp.distance_band(pts, 0.25).full(), S["band_binary"])
    # vtruncate(4) sets inverse distances below 4 to zero: d <= 0.25
    close(
        sp.distance_band(pts, 0.25, binary=False).full(),
        S["band_inverse"],
        rtol=1e-12,
    )


def _rings():
    v = pd.read_csv(FIX / "side_s1_columbus_shp.csv")
    return [g[["_X", "_Y"]].dropna().to_numpy() for _, g in v.groupby("_ID")]


def test_queen_weights_match_spmatrix_contiguity():
    np.testing.assert_array_equal(sp.queen_weights(_rings()).full(), S["queen"])


def test_rook_weights_match_spmatrix_contiguity():
    got = sp.rook_weights(_rings()).full()
    np.testing.assert_array_equal(got, S["rook"])
    assert got.sum() < np.sum(S["queen"])


@pytest.mark.parametrize(
    "ours, theirs, const",
    [
        ("gaussian", "gaussian", np.sqrt(2 * np.pi)),
        ("bisquare", "biweight", 16 / 15),
        ("triangular", "triangle", 1.0),
    ],
)
def test_kernel_weights_match_kdensity_kernels(ours, theirs, const):
    """``kdensity`` at one point gives K(d / h) / h; the weights are scaled
    to K(0) = 1."""
    for i, q in enumerate((0.1, 0.45, 0.8, 0.95)):
        w = sp.kernel_weights(np.array([[0, 0], [2 * q, 0]]), 2.0, kernel=ours)
        close(w.full()[0, 1], const * S[f"k_{theirs}_{i}"], rtol=1e-12)


def test_read_gal_matches_spwmatrix_import():
    w = sp.read_gal(FIX / "dec20_spatial_lat.gal")
    np.testing.assert_array_equal(w.full(), S["gal"])


def test_read_gwt_reads_what_spwmatrix_writes(tmp_path):
    """The records are Stata's (seven digits); it leaves out GeoDa's header."""
    text = (FIX / "side_s1_inverse.gwt").read_text(encoding="utf-8")
    f = tmp_path / "w.gwt"
    f.write_text("0 120 points id\n" + text, encoding="utf-8")
    close(sp.read_gwt(f).full(), S["gwt"], atol=0)
    with pytest.raises(ValueError, match="header"):
        sp.read_gwt(FIX / "side_s1_inverse.gwt")


# ----------------------------------------------------------------------- GWR
@pytest.fixture(scope="module")
def georgia():
    g = pd.read_csv(FIX / "spatial_survey_georgia.csv")
    return g[["X", "Y"]].to_numpy() / 1000, g["PctBach"], g[["PctRural", "PctPov"]]


def test_gwr_matches_gwr(georgia):
    xy, y, X = georgia
    fit = sp.gwr(xy, y, X, bw=100, kernel="gaussian_unscaled", fixed=True)
    ref = pd.DataFrame(
        {k: S[f"gwr100_{k}"] for k in ("east", "north", "cons", "PctRural", "PctPov")}
    )
    at = [
        int(np.argmin((xy[:, 0] - e) ** 2 + (xy[:, 1] - n) ** 2))
        for e, n in zip(ref["east"], ref["north"])
    ]
    assert len(set(at)) == len(xy)
    close(np.asarray(fit.params)[at], ref[["cons", "PctRural", "PctPov"]], rtol=1e-10)


def test_gwr_bandwidth_matches_the_minimum_of_the_cv_score(georgia):
    """``gwr``'s own search stops early; the score itself agrees."""
    xy, y, X = georgia
    kw = dict(kernel="gaussian_unscaled", fixed=True)
    bw = sp.gwr_bandwidth(xy, y, X, criterion="CV", tol=1e-9, **kw)
    close(bw, S["gwr_opt_bw"])

    def loo(b):
        return float(sp.gwr(xy, y, X, bw=b, **kw).cv)

    n = len(y)
    ours = np.array([loo(b) for b in (S["gwr_opt_bw"], S["gwr_search_bw"], 162.11681)])
    ref = np.array([S["gwr_opt_cv"], S["gwr_search_cv"], S["gwr_cv_162"]])
    close(ours, ref, rtol=1e-10)
    # the value gwr displays at its first trial bandwidth
    assert np.sqrt(S["gwr_cv_162"] / n) == pytest.approx(4.1977721, abs=1e-7)
    # and where it stops, the score is above the minimum
    assert S["gwr_search_cv"] > S["gwr_opt_cv"] * 1.001
