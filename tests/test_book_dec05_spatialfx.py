"""Book problem reports of 2026-12-05: spatial ML, Getis-Ord, contiguity,
sp.feols / sp.fepois.

Reference numbers come from Stata 18 (``spregress``, ``reghdfe``,
``xtpoisson``), R ``spdep`` 1.4.2 and R ``fixest`` 0.14.0, run on the data
the helpers below simulate (written to CSV with 17 significant digits).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import statspai as sp
from statspai.spatial.models import _gtraces, ml
from statspai.spatial.models._logdet import log_det_lu

_FIX = pathlib.Path(__file__).parent / "reference_parity" / "_fixtures"


# ---------------------------------------------------------------------------
# sp.sar / sp.sem: exact log-determinant for an asymmetric W
# ---------------------------------------------------------------------------


def _knn300():
    """300 random points, 5 nearest neighbours, row-standardised (an
    asymmetric W: 158 of its eigenvalues are complex)."""
    n, k = 300, 5
    rng = np.random.default_rng(11)
    xy = rng.random((n, 2))
    d = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, axis=1)[:, :k]
    W = np.zeros((n, n))
    W[np.repeat(np.arange(n), k), nb.ravel()] = 1.0 / k
    x = rng.normal(size=n)
    y = np.linalg.solve(np.eye(n) - 0.5 * W, 1 + x + rng.normal(size=n))
    u = np.linalg.solve(np.eye(n) - 0.6 * W, rng.normal(size=n))
    return W, pd.DataFrame({"y": y, "y2": 1 + x + u, "x": x})


# Stata 18: spmatrix fromdata Wk = w1-w300, normalize(none)
#   spregress y x, ml dvarlag(Wk)      /  spregress y2 x, ml errorlag(Wk)
STATA_SAR = dict(
    rho=0.5023690343,
    se_rho=0.0489441969,
    se_cons=0.1165267860,
    x=0.9529862725,
    se_x=0.0562570965,
    ll=-442.171074,
)
STATA_SEM = dict(
    lam=0.5960503047,
    se_lam=0.0572867728,
    se_cons=0.1436675644,
    x=0.8399568858,
    se_x=0.0514334013,
    ll=-437.752438,
)


def test_sar_ml_asymmetric_w_matches_stata_spregress():
    W, df = _knn300()
    r = sp.sar(W, data=df, formula="y ~ x", vce="oim")
    # rel 1e-6: the bounded line search stops at xatol 1e-10 on rho and
    # Stata's ml at its own tolerance; the log-likelihood is printed to 6 dp.
    assert r.params["rho"] == pytest.approx(STATA_SAR["rho"], rel=1e-6)
    assert r.params["x"] == pytest.approx(STATA_SAR["x"], rel=1e-6)
    assert r.std_errors["rho"] == pytest.approx(STATA_SAR["se_rho"], rel=1e-5)
    assert r.std_errors["const"] == pytest.approx(STATA_SAR["se_cons"], rel=1e-5)
    assert r.std_errors["x"] == pytest.approx(STATA_SAR["se_x"], rel=1e-5)
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(STATA_SAR["ll"], abs=1e-4)
    assert r.model_info["logdet_method"] == "eigenvalues"


def test_sem_ml_asymmetric_w_matches_stata_spregress():
    W, df = _knn300()
    r = sp.sem(W, data=df, formula="y2 ~ x", vce="oim")
    assert r.params["lambda"] == pytest.approx(STATA_SEM["lam"], rel=1e-6)
    assert r.params["x"] == pytest.approx(STATA_SEM["x"], rel=1e-6)
    assert r.std_errors["lambda"] == pytest.approx(STATA_SEM["se_lam"], rel=1e-5)
    assert r.std_errors["const"] == pytest.approx(STATA_SEM["se_cons"], rel=1e-5)
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(STATA_SEM["ll"], abs=1e-4)


def test_log_det_lu_is_the_exact_log_determinant():
    W, _ = _knn300()
    for rho in (-0.7, 0.3, 0.95):
        ref = np.linalg.slogdet(np.eye(300) - rho * W)[1]
        assert log_det_lu(sparse.csr_matrix(W), rho) == pytest.approx(ref, rel=1e-11)


@pytest.mark.parametrize(
    "fn, fml, kw",
    [
        (sp.sar, "y ~ x", {"vce": "eim"}),
        (sp.sar, "y ~ x", {"vce": "oim"}),
        (sp.sem, "y2 ~ x", {"vce": "eim"}),
        (sp.sem, "y2 ~ x", {"vce": "oim"}),
        (sp.sdm, "y ~ x", {}),
    ],
)
def test_large_n_path_reproduces_the_dense_path(monkeypatch, fn, fml, kw):
    """Above n = 5000 the fits use a sparse LU log-determinant and LU traces.

    Forcing that path on the 300-unit W must give the dense answer: through
    1.47 it used a stochastic log-determinant and, for 'eim', dropped the
    beta-rho cross terms (se(rho) 0.0011 against Stata's 0.0132 on 6110
    Airbnb listings)."""
    W, df = _knn300()
    dense = fn(W, data=df, formula=fml, **kw)
    monkeypatch.setattr(ml, "_EXACT_LOGDET_MAX_N", 100)
    big = fn(W, data=df, formula=fml, **kw)
    assert big.model_info["logdet_method"] == "sparse_lu"
    assert big.model_info["trace_method"] == "sparse_lu"
    # The large-n search starts from the (-0.999, 0.999) bracket, not the
    # eigenvalue bracket. A search on function values finds rho to about
    # sqrt(machine eps) only, whatever its xatol, so the two stop some 3e-8
    # apart and the coefficients follow: up to 4e-7 of a standard error in
    # 30 fits with the data moved by 1e-15, and on Windows. Hence the bound
    # in standard errors; W_x is 0.04 with a standard error of 0.15, where a
    # relative 1e-6 is below that noise.
    gap = (big.params - dense.params).abs() / dense.std_errors
    assert gap.max() < 2e-6
    np.testing.assert_allclose(big.std_errors, dense.std_errors, rtol=1e-6)
    assert big.diagnostics["Log-Likelihood"] == pytest.approx(
        dense.diagnostics["Log-Likelihood"], abs=1e-6
    )


def test_stochastic_traces_are_announced(monkeypatch):
    W, df = _knn300()
    monkeypatch.setattr(ml, "_EXACT_LOGDET_MAX_N", 100)
    monkeypatch.setattr(_gtraces, "EXACT_TRACE_MAX_N", 50)
    with pytest.warns(UserWarning, match="Hutchinson"):
        r = sp.sar(W, data=df, formula="y ~ x")
    assert r.model_info["trace_method"] == "hutchinson"


# ---------------------------------------------------------------------------
# Getis-Ord
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lattice():
    d = pd.read_csv(_FIX / "spdep_data.csv")
    gr, gc = d["grid_row"].to_numpy(), d["grid_col"].to_numpy()
    A = (np.abs(gr[:, None] - gr[None, :]) + np.abs(gc[:, None] - gc[None, :])) == 1
    w = sp.W({i: [int(j) for j in np.flatnonzero(A[i])] for i in range(len(d))})
    return d, w


def test_global_g_analytic_variance_matches_spdep(lattice):
    d, w = lattice
    rj = json.loads((_FIX / "spdep_R.json").read_text(encoding="utf-8"))["getis_g"]
    # spdep::globalG.test(d$pos, nb2listw(nb, style = "B"))
    for perms in (0, 99):
        g = sp.getis_ord_g(d["pos"].to_numpy(), w, permutations=perms, seed=1)
        assert g.variance == pytest.approx(rj["V"], rel=1e-10)
        assert g.z_score == pytest.approx(rj["z"][0][0], rel=1e-10)
    # the permutation moments are kept separately
    assert set(g.extras) == {"EG_sim", "VG_sim", "z_sim", "p_z_sim"}


def test_global_g_variance_asymmetric_knn_matches_spdep():
    rng = np.random.default_rng(7)
    xy = rng.random((25, 2))
    v = rng.gamma(2.0, size=25)
    g = sp.getis_ord_g(v, sp.knn_weights(xy, k=3), permutations=0)
    # spdep: globalG.test(v, nb2listw(knn2nb(knearneigh(xy, k = 3)), style = "B"))
    assert g.value == pytest.approx(0.15067712472429376, rel=1e-12)
    assert g.expectation == pytest.approx(0.125, rel=1e-12)
    assert g.variance == pytest.approx(0.00012980592727815377, rel=1e-10)
    assert g.z_score == pytest.approx(2.2537156925265478, rel=1e-10)


def test_local_g_ratio_and_moments_match_spdep_internals(lattice):
    d, w = lattice
    y = d["pos"].to_numpy()
    out = sp.getis_ord_local(y, w, star=False, permutations=0)
    # attr(localG(d$pos, lw_B, return_internals = TRUE), "internals")[1:3, ]
    np.testing.assert_allclose(
        out["G"][:3],
        [0.030399454856964752, 0.024390856795811714, 0.03210763935977437],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        out["EG"][:3],
        [0.020202020202020204, 0.0303030303030303, 0.030303030303030304],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        out["VG"][:3],
        [3.8927058631579831e-05, 5.7270063702197995e-05, 5.6812871580456283e-05],
        rtol=1e-10,
    )
    # Gs keeps its meaning (the z statistic)
    assert np.allclose(out["Gs"], out["z"])


def test_local_gstar_ratio_follows_getis_ord_definition(lattice):
    d, w = lattice
    y = d["pos"].to_numpy()
    out = sp.getis_ord_local(y, w, star=True, permutations=0)
    A = w.sparse.toarray() + np.eye(len(y))
    np.testing.assert_allclose(out["G"], A @ y / y.sum(), rtol=1e-12)
    np.testing.assert_allclose(out["EG"], A.sum(1) / len(y), rtol=1e-12)
    # identity: z = (G - E G) / sqrt(V G)
    np.testing.assert_allclose(
        (out["G"] - out["EG"]) / np.sqrt(out["VG"]), out["z"], rtol=1e-10
    )


# ---------------------------------------------------------------------------
# contiguity from coordinate rings
# ---------------------------------------------------------------------------


def _sq(x, y):
    return [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1), (x, y)]


def test_contiguity_from_rings_on_a_grid():
    cells = [_sq(x, y) for y in range(3) for x in range(3)]
    q = sp.queen_weights(cells).neighbors
    r = sp.rook_weights(cells).neighbors
    # 3 x 3 grid: centre has 8 queen / 4 rook neighbours, a corner 3 / 2
    assert sorted(q[4]) == [0, 1, 2, 3, 5, 6, 7, 8]
    assert sorted(r[4]) == [1, 3, 5, 7]
    assert sorted(q[0]) == [1, 3, 4] and sorted(r[0]) == [1, 3]
    # arrays, and units given as lists of rings (multipolygon with a hole)
    arr = [np.asarray(c, float) for c in cells]
    assert sp.queen_weights(arr).neighbors == q
    hole = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6), (0.4, 0.4)]
    multi = [[_sq(0, 0), hole], [_sq(5, 5)], [_sq(1, 0)], [_sq(5, 6)]]
    assert sp.rook_weights(multi).neighbors == {0: [2], 1: [3], 2: [0], 3: [1]}


def test_contiguity_rejects_non_polygons():
    with pytest.raises(TypeError, match="polygons"):
        sp.queen_weights(5)
    with pytest.raises(TypeError, match="not a polygon"):
        sp.rook_weights([[1.0, 2.0, 3.0]])


# ---------------------------------------------------------------------------
# sp.feols / sp.fepois
# ---------------------------------------------------------------------------


def _fx300():
    r = np.random.default_rng(42)
    n = 300
    st = r.integers(0, 10, n)
    g = r.integers(0, 15, n)
    hp = r.uniform(50, 300, n)
    z = r.normal(size=n)
    mpg = np.exp(
        3.0
        - 0.2 * np.log(hp)
        + 0.05 * st / 10
        + 0.03 * g / 15
        + r.normal(scale=0.2, size=n)
    )
    return pd.DataFrame({"mpg": mpg, "hp": hp, "z": z, "st": st, "g": g})


def test_feols_twoway_is_fixest_twoway_clustering():
    d = _fx300()
    r = sp.feols("mpg ~ hp | st + g", d, vcov="twoway")
    # R fixest 0.14.0: feols(mpg ~ hp | st + g, d, vcov = "twoway")
    assert r.params["hp"] == pytest.approx(-0.010606179998884227, rel=1e-8)
    # 1e-6: the native demeaning stops at its tolerance
    assert r.std_errors["hp"] == pytest.approx(0.00079753458841295879, rel=1e-6)


def test_feols_twoway_needs_two_fixed_effects():
    with pytest.raises(sp.MethodIncompatibility, match="CRV1"):
        sp.feols("mpg ~ hp | st", _fx300(), vcov="twoway")


def test_feols_function_terms_without_pyfixest(monkeypatch):
    from statspai.fixest import wrapper

    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    d = _fx300()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.feols("np.log(mpg) ~ np.log(hp) | st", d)
    # Stata 18: reghdfe lmpg lhp, absorb(st)  (lmpg = ln(mpg), lhp = ln(hp))
    assert r.params["np.log(hp)"] == pytest.approx(-0.208854221850498, rel=1e-8)
    assert r.std_errors["np.log(hp)"] == pytest.approx(0.024588760380131, rel=1e-6)
    assert r.model_info["backend"] == "statspai-native"
    assert r.model_info["formula"] == "np.log(mpg) ~ np.log(hp) | st"
    # np.log(0) is -inf: the row is dropped, as fixest drops it
    d.loc[0, "hp"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = sp.feols("mpg ~ np.log(hp) | st", d)
    assert int(r0.data_info["nobs"]) == 299


def test_feols_hc2_without_pyfixest_points_to_regress(monkeypatch):
    from statspai.fixest import wrapper

    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    from statspai.exceptions import MissingDependencyError

    with pytest.raises(MissingDependencyError, match="HC2") as ei:
        sp.feols("mpg ~ hp", _fx300(), vcov="HC2")
    assert "sp.regress" in str(ei.value)


def test_fepois_ssc_k_adj_false_is_xtpoisson_fe():
    pytest.importorskip("pyfixest")
    r = np.random.default_rng(7)
    G, T = 40, 8
    pid = np.repeat(np.arange(G), T)
    a = r.normal(scale=0.5, size=G)[pid]
    x1 = r.normal(size=G * T)
    x2 = r.normal(size=G * T)
    y = r.poisson(np.exp(0.2 + 0.4 * x1 - 0.3 * x2 + a))
    d = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pid": pid})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.fepois(
            "y ~ x1 + x2 | pid", d, vcov="iid", ssc={"k_adj": False}, iwls_tol=1e-12
        )
    # Stata 18: xtset pid; xtpoisson y x1 x2, fe
    # rel 1e-7: IRLS run to iwls_tol 1e-12 (the default 1e-8 leaves the SE
    # 2e-6 off); Stata's ml stops at its own tolerance.
    assert fit.params["x1"] == pytest.approx(0.431273526515502, rel=1e-7)
    assert fit.std_errors["x1"] == pytest.approx(0.060388551322663, rel=1e-7)
    assert fit.std_errors["x2"] == pytest.approx(0.059698430733784, rel=1e-7)


@pytest.mark.parametrize("term", ["np.load(x)", "np.lib.npyio.load(x)"])
def test_native_feols_terms_refuse_non_ufunc_numpy_calls(term):
    # A formula term is evaluated by StatsPAI, so it may call numpy ufuncs
    # (np.log, np.exp, ...) but nothing that reaches files or modules.
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"y": rng.normal(size=60), "x": rng.uniform(1, 3, 60), "g": np.arange(60) % 4}
    )
    with pytest.raises(sp.MethodIncompatibility, match="cannot contain"):
        sp.feols(f"y ~ {term} | g", data=df, backend="native")
