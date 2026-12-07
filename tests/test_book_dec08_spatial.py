"""Bivand, Pebesma & Gomez-Rubio, *Applied Spatial Data Analysis with R*
(2nd ed.), problem report items #2-#8 (spatial ML precision and vce,
Moran options, GAL / GWT readers, subset, neighbour lags, correlogram).

Data: a 7 x 8 rook lattice (56 units) and a SAC process simulated with
``np.random.default_rng(20261208)``. The same CSV and binary W were given to
R 4 (spdep 1.4.2, spatialreg) and Stata 18; the reference numbers below
carry the command that produced them.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

F = "y ~ x1 + x2"


def _lattice(r: int, c: int) -> np.ndarray:
    n = r * c
    Wb = np.zeros((n, n))
    for i in range(r):
        for j in range(c):
            a = i * c + j
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < r and 0 <= jj < c:
                    Wb[a, ii * c + jj] = 1
    return Wb


@pytest.fixture(scope="module")
def lat():
    Wb = _lattice(7, 8)
    n = 56
    Wr = Wb / Wb.sum(1, keepdims=True)
    rng = np.random.default_rng(20261208)
    x1 = rng.normal(size=n)
    x2 = rng.uniform(size=n)
    u = np.linalg.solve(np.eye(n) - 0.4 * Wr, rng.normal(size=n))
    y = np.linalg.solve(
        np.eye(n) - 0.3 * Wr, 1 + 0.8 * x1 - 0.5 * x2 + 0.4 * Wr @ x1 + u
    )
    d = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    nb = {i: np.flatnonzero(Wb[i]).tolist() for i in range(n)}
    return d, Wb, nb


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


# --------------------------------------------------------------------- #
#  #2  full-precision log-likelihood
# --------------------------------------------------------------------- #


def test_loglik_full_precision_matches_stata_and_r(lat):
    d, Wb, _ = lat
    # Stata 18: spregress y x1 x2, ml dvarlag(Wm) ivarlag(Wm: x1 x2)
    # (Wm = spfrommata of the lattice, normalize(row)); display e(ll)
    ll_sdm = sp.sdm(Wb, d, F).diagnostics["Log-Likelihood"]
    # R: logLik(lagsarlm(y ~ x1 + x2, d, nb2listw(nb, style = "W")))
    ll_sar = sp.sar(Wb, d, F).diagnostics["Log-Likelihood"]
    # 1e-10: optimiser tolerance on rho; 4-decimal rounding would be ~1e-7.
    assert _rel(ll_sdm, -84.5727918720786) < 1e-10
    assert _rel(ll_sar, -85.5017328085571) < 1e-10
    # The LR statistic SDM vs SAR keeps its digits.
    assert abs(2 * (ll_sdm - ll_sar) - 1.8578818729570) < 1e-8


def test_sigma2_is_unrounded_identity(lat):
    d, Wb, _ = lat
    r = sp.sdm(Wb, d, F)
    e = np.asarray(r.data_info["residuals"])
    assert r.diagnostics["sigma2"] == pytest.approx(float(e @ e) / len(e), rel=1e-14)


# --------------------------------------------------------------------- #
#  #3  vce= on sdm / sdem / sac / gns
# --------------------------------------------------------------------- #


def test_sdm_oim_matches_stata(lat):
    d, Wb, _ = lat
    r = sp.sdm(Wb, d, F, vce="oim")
    # Stata 18: spregress y x1 x2, ml dvarlag(Wm) ivarlag(Wm: x1 x2);
    # sqrt(diagonal(e(V))) in the order const, x1, x2, W_x1, W_x2, rho.
    ref = [
        0.657205142029223,
        0.173748617960929,
        0.543350714059872,
        0.342073152141101,
        0.897569159565606,
        0.162385070085728,
    ]
    # 1e-6: Stata's and our optimisers stop 1e-8 apart in rho.
    assert _rel(r.std_errors.values, ref) < 1e-6
    assert r.diagnostics["vce"] == "oim"


def test_sdm_eim_default_matches_spatialreg(lat):
    d, Wb, _ = lat
    r = sp.sdm(Wb, d, F)
    # R: summary(lagsarlm(f, d, lw, Durbin = TRUE)) Std. Error and rho.se
    ref = [
        0.630810186303679,
        0.173907534429574,
        0.543329876630201,
        0.341025184325762,
        0.881534508775640,
        0.149160975537624,
    ]
    assert _rel(r.std_errors.values, ref) < 1e-6


def test_sdem_eim_matches_spatialreg_and_default_stays_oim(lat):
    d, Wb, _ = lat
    r = sp.sdem(Wb, d, F, vce="eim")
    # R: summary(errorsarlm(f, d, lw, Durbin = TRUE)) Std. Error, lambda.se
    ref = [
        0.662268643363977,
        0.187389263385261,
        0.593516782843939,
        0.320566729835116,
        0.869071194908099,
        0.153334350116852,
    ]
    assert _rel(r.std_errors.values, ref) < 1e-6
    assert r.diagnostics["vce"] == "eim"
    # EIM: lambda is information-orthogonal to the coefficients.
    V = r.model_info["vcov"]
    assert np.allclose(V.loc["lambda"].drop("lambda").values, 0.0, atol=1e-14)
    o = sp.sdem(Wb, d, F)
    assert o.diagnostics["vce"] == "oim"
    np.testing.assert_allclose(o.params.values, r.params.values, rtol=1e-12)


def test_sac_and_gns_eim_match_sacsarlm(lat):
    d, Wb, _ = lat
    # R: summary(sacsarlm(f, d, lw)) Std. Error, rho.se, lambda.se
    sac_ref = [
        0.483405697866564,
        0.160353501387753,
        0.518479654674068,
        0.252876325842983,
        0.335606912303923,
    ]
    # R: summary(sacsarlm(f, d, lw, Durbin = TRUE))
    gns_ref = [
        1.476384879599250,
        0.208241346121941,
        0.557506911606815,
        0.636146921361907,
        1.149685172822592,
        0.7126063126317,
        0.775257560409597,
    ]
    assert _rel(sp.sac(Wb, d, F, vce="eim").std_errors.values, sac_ref) < 1e-6
    assert _rel(sp.gns(Wb, d, F, vce="eim").std_errors.values, gns_ref) < 1e-6


@pytest.mark.parametrize("fn", ["sdm", "sdem", "sac", "gns"])
def test_vce_bad_value_refused(lat, fn):
    d, Wb, _ = lat
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        getattr(sp, fn)(Wb, d, F, vce="robust")


# --------------------------------------------------------------------- #
#  #4  moran(assumption=)
# --------------------------------------------------------------------- #


def test_moran_normality_matches_spdep(lat):
    d, _, nb = lat
    w = sp.W(nb)
    w.transform = "R"
    r = sp.moran(d.y.values, w, permutations=0, assumption="normality")
    # R: moran.test(d$y, nb2listw(nb, style = "W"), randomisation = FALSE)
    assert r.value == pytest.approx(0.20965292541375671, rel=1e-12)
    assert r.variance == pytest.approx(0.00996520513865008, rel=1e-12)
    # randomisation (default) is unchanged: moran.test(d$y, lwW)
    r2 = sp.moran(d.y.values, w, permutations=0)
    assert r2.variance == pytest.approx(0.00976438122404818, rel=1e-12)
    # moran.test(d$y, nb2listw(nb, style = "B"), randomisation = FALSE,
    #            alternative = "two.sided")$p.value
    rb = sp.moran(d.y.values, sp.W(nb), permutations=0, assumption="normality")
    assert rb.p_norm == pytest.approx(0.0352305166352037, rel=1e-10)


def test_moran_assumption_refused(lat):
    d, _, nb = lat
    with pytest.raises(ValueError, match="assumption"):
        sp.moran(d.y.values, sp.W(nb), assumption="normal")


# --------------------------------------------------------------------- #
#  #5  moran_residuals(alternative=, details=)
# --------------------------------------------------------------------- #


def test_moran_residuals_details_match_lm_morantest(lat):
    d, _, nb = lat
    X = np.column_stack([np.ones(56), d.x1, d.x2])
    e = d.y.values - X @ np.linalg.lstsq(X, d.y.values, rcond=None)[0]
    s = sp.moran_residuals(
        e, sp.W(nb), row_normalize=False, X=X, alternative="greater", details=True
    )
    # R: lm.morantest(lm(y ~ x1 + x2, d), nb2listw(nb, style = "B"))
    assert s.value == pytest.approx(0.17383519213180748, rel=1e-12)
    assert s.expectation == pytest.approx(-0.01212125545119891, rel=1e-12)
    assert s.variance == pytest.approx(0.00956160013453046, rel=1e-12)
    assert s.p_norm == pytest.approx(0.0286040629097965, rel=1e-10)
    # alternative = "less" with style "W"
    s2 = sp.moran_residuals(e, sp.W(nb), X=X, alternative="less", details=True)
    assert s2.p_norm == pytest.approx(0.984186402663404, rel=1e-10)
    # default stays the (I, two-sided p) tuple: two-sided = 2 * one-sided
    I, p = sp.moran_residuals(e, sp.W(nb), row_normalize=False, X=X)
    assert I == s.value
    assert p == pytest.approx(2 * 0.0286040629097965, rel=1e-10)


def test_moran_residuals_alternative_refused(lat):
    d, _, nb = lat
    with pytest.raises(ValueError, match="alternative"):
        sp.moran_residuals(d.y.values, sp.W(nb), alternative="upper")


# --------------------------------------------------------------------- #
#  #6  moran_local analytic moments
# --------------------------------------------------------------------- #


def test_moran_local_conditional_moments_match_localmoran(lat):
    d, _, nb = lat
    w = sp.W(nb)
    w.transform = "R"
    out = sp.moran_local(d.y.values, w, permutations=0)
    idx = [0, 1, 9, 55]
    # R: localmoran(d$y, nb2listw(nb, style = "W"))[c(1, 2, 10, 56), ]
    ref = {
        "Is": [0.0660924990907249, -0.1119823289760748,
               0.3841675512592743, -0.2349332658201381],
        "E_Is": [-0.00032648562432147, -0.01587825338211718,
                 -0.00302728991037315, -0.01381344285725359],
        "Var_Is": [0.00896937930897286, 0.28088458964942070,
                   0.03990632507938145, 0.37437009951973232],
        "Z_Is": [0.701311624334505, -0.181333418617790,
                 1.938245098109186, -0.361390806738276],
        "p_norm": [0.4831085608827666, 0.8561058765491212,
                   0.0525933270496843, 0.7178073194545613],
    }  # fmt: skip
    for k, v in ref.items():
        assert _rel(out[k][idx], v) < 1e-10, k
    assert out["p_sim"] is None


def test_moran_local_unconditional_greater_matches_localmoran(lat):
    d, _, nb = lat
    out = sp.moran_local(
        d.y.values, sp.W(nb), permutations=0, conditional=False, alternative="greater"
    )
    idx = [0, 1, 9, 55]
    # R: localmoran(d$y, nb2listw(nb, style = "B"), conditional = FALSE,
    #               alternative = "greater")[c(1, 2, 10, 56), ]
    ref_var = [1.85987248976322, 2.74018163455200, 3.58740604594557, 1.85987248976322]
    ref_p = [0.450819919146577, 0.567493063259435, 0.197741907022540, 0.624708468064040]
    assert _rel(out["Var_Is"][idx], ref_var) < 1e-10
    assert _rel(out["p_norm"][idx], ref_p) < 1e-10
    # unconditional E[I_i] = -W_i / (n - 1)
    np.testing.assert_allclose(
        out["E_Is"], -np.array([len(nb[i]) for i in range(56)]) / 55
    )


def test_moran_local_island_warns(lat):
    d, _, nb = lat
    nb2 = {i: list(v) for i, v in nb.items()}
    for j in nb2.pop(0):
        nb2[j].remove(0)
    nb2[0] = []
    with pytest.warns(UserWarning, match="no positive analytic variance"):
        out = sp.moran_local(d.y.values, sp.W(nb2), permutations=0)
    assert np.isnan(out["Z_Is"][0]) and np.isfinite(out["Z_Is"][1:]).all()


# --------------------------------------------------------------------- #
#  #7  read_gal / read_gwt / W.subset
# --------------------------------------------------------------------- #


def _gal_text(nb):
    lines = [str(len(nb))]
    for i in range(len(nb)):
        lines.append(f"{i + 1} {len(nb[i])}")
        lines.append(" ".join(str(j + 1) for j in nb[i]))
    return "\n".join(lines) + "\n"


def test_read_gal_round_trip(lat, tmp_path):
    _, Wb, nb = lat
    # Same layout as spdep::write.nb.gal (header "56", 1-based ids).
    f = tmp_path / "lat.gal"
    f.write_text(_gal_text(nb), encoding="utf-8")
    w = sp.read_gal(f)
    assert w.n == 56 and w.transform == "O"
    np.testing.assert_array_equal(w.full(), Wb)


def test_read_gal_geoda_header_island_and_errors(tmp_path):
    f = tmp_path / "g.gal"
    # GeoDa header, an island (no neighbour line), string ids
    f.write_text("0 3 shp NAME\nA 1\nB\nB 1\nA\nC 0\n", encoding="utf-8")
    w = sp.read_gal(f)
    assert w.neighbors == {"A": ["B"], "B": ["A"], "C": []}
    assert w.islands == ["C"]
    f.write_text("0 4 shp NAME\nA 1\nB\nB 1\nA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header gives 4"):
        sp.read_gal(f)
    f.write_text("2\n1 1\n3\n2 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without a record"):
        sp.read_gal(f)


def test_read_gwt_default_order_and_values(tmp_path):
    f = tmp_path / "g.gwt"
    # links out of order, unit 4 has none (an island): ids 1..n -> rows 1..n
    f.write_text("0 4 shp id\n3 2 2.5\n1 2 1.0\n2 3 2.5\n2 1 1.0\n", encoding="utf-8")
    w = sp.read_gwt(f)
    M = np.zeros((4, 4))
    M[0, 1] = M[1, 0] = 1.0
    M[1, 2] = M[2, 1] = 2.5
    np.testing.assert_array_equal(w.full(), M)
    assert w.islands == [4]
    f.write_text("0 2 shp id\n1 2 1\n1 2 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        sp.read_gwt(f)


def test_subset_matches_subset_nb(lat):
    d, _, nb = lat
    keep = d.x1.values > -0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no kept unit loses all neighbours
        ws = sp.W(nb).subset(keep)
    # R: card(subset(nb, d$x1 > -0.5))
    card = [1, 1, 3, 2, 1, 2, 2, 2, 3, 3, 2, 1, 3, 3, 3, 2, 1, 4, 4, 3, 3,
            3, 2, 3, 4, 3, 3, 4, 4, 2, 1, 4, 3, 3, 3, 3, 2, 3, 2, 2, 2, 1]  # fmt: skip
    assert [len(v) for v in ws.neighbors.values()] == card
    ws.transform = "R"
    r = sp.moran(d.y.values[keep], ws, permutations=0)
    # R: moran.test(d$y[s], nb2listw(subset(nb, s), style = "W"))$estimate
    assert r.value == pytest.approx(0.364062331875922, rel=1e-12)
    assert r.variance == pytest.approx(0.018752138508162, rel=1e-12)


def test_subset_keeps_transform_and_validates():
    w = sp.W({0: [1, 2], 1: [0, 2], 2: [0, 1], 3: []})
    w.transform = "R"
    s = w.subset([0, 1])
    assert s.transform == "R"
    np.testing.assert_allclose(s.full(), [[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="length n"):
        w.subset([True, False])
    with pytest.raises(KeyError):
        w.subset([0, 9])
    with pytest.warns(UserWarning, match="lost all"):
        w.subset([0, 3])


# --------------------------------------------------------------------- #
#  #8  W.lag_order and spatial_correlogram
# --------------------------------------------------------------------- #


def test_lag_order_matches_nblag(lat):
    _, _, nb = lat
    l3 = sp.W(nb).lag_order(3)
    # R: lg <- nblag(nb, 3); lg[[3]][[1]], lg[[3]][[10]] (1-based),
    #    sum(card(lg[[3]]))
    assert l3.neighbors[0] == [3, 10, 17, 24]
    assert l3.neighbors[9] == [3, 12, 19, 24, 26, 33]
    assert int(l3.full().sum()) == 418
    # cumulative = union of orders 1..3
    cum = sp.W(nb).lag_order(3, cumulative=True).full()
    parts = sum(sp.W(nb).lag_order(k).full() for k in (1, 2, 3))
    np.testing.assert_array_equal(cum, parts)
    with pytest.raises(ValueError):
        sp.W(nb).lag_order(0)


def test_spatial_correlogram_with_islands_matches_sp_correlogram(lat):
    d, _, nb = lat
    tab = sp.spatial_correlogram(d.y.values, sp.W(nb), order=11)
    # R: sp.correlogram(nb, d$y, order = 11, method = "I",
    #                   zero.policy = TRUE)$res  (style "W", randomisation)
    I_ref = [0.20965292541375671, -0.01731561109741711, -0.08207519871083782,
             -0.08934538909128997, -0.00481105055852062, 0.07252930887406535,
             0.04132428718064272, -0.00442688824190626, -0.05522834814769093,
             -0.23280734106028456, -0.13808939754252397]  # fmt: skip
    V_ref = [0.00976438122404818, 0.00559177813374184, 0.00425514284140024,
             0.00374418073976334, 0.00373857669553545, 0.00422970790084138,
             0.00566848788159598, 0.00897879287861930, 0.01411202164271763,
             0.02327119431216087, 0.04317014959070859]  # fmt: skip
    assert _rel(tab["I"], I_ref) < 1e-10
    assert _rel(tab["variance"], V_ref) < 1e-10
    # units with neighbours at each order (cardnos); E[I] = -1 / (n_k - 1)
    assert tab["n"].tolist() == [56] * 7 + [54, 48, 38, 24]
    np.testing.assert_allclose(tab["expectation"], -1.0 / (tab["n"] - 1))


def test_spatial_correlogram_binary_normality_and_corr(lat):
    d, _, nb = lat
    tab = sp.spatial_correlogram(
        d.y.values, sp.W(nb), order=4, transform="B", assumption="normality"
    )
    # R: sp.correlogram(nb, d$y, order = 4, method = "I", style = "B",
    #                   randomisation = FALSE)$res
    I_ref = [0.18836328611058417, -0.00883722229684542,
             -0.09531291945791701, -0.09018869731845802]  # fmt: skip
    V_ref = [0.00962137796891858, 0.00528329914615936,
             0.00402136600984950, 0.00365298065413375]  # fmt: skip
    assert _rel(tab["I"], I_ref) < 1e-10
    assert _rel(tab["variance"], V_ref) < 1e-10
    co = sp.spatial_correlogram(d.y.values, sp.W(nb), order=5, method="corr")
    # R: sp.correlogram(nb, d$y, order = 5, method = "corr")$res
    ref = [0.3922687148050636, -0.0463775990031383, -0.2187709184556349,
           -0.2703672529358536, -0.0169236144384065]  # fmt: skip
    assert _rel(co["corr"], ref) < 1e-10


def test_spatial_correlogram_refuses_too_high_order():
    nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 6] for i in range(6)}
    y = np.arange(6.0) ** 2
    with pytest.raises(ValueError, match="reduce order"):
        sp.spatial_correlogram(y, sp.W(nb), order=5)
    with pytest.raises(ValueError, match="method"):
        sp.spatial_correlogram(y, sp.W(nb), order=1, method="C")
