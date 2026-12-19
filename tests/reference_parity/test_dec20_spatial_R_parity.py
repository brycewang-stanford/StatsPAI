"""Spatial functions against R (parity closure round, 2026-12-20).

References are frozen in ``_fixtures/dec20_spatial_R.json``, written by
``_generate_dec20_spatial_R.R`` from the files of
``_generate_dec20_spatial_data.py``; package versions are in the fixture's
``meta``. No R is needed to run the tests.

What each comparison depends on
-------------------------------
* ``sp.read_gal`` / ``sp.read_gwt``: ``spdep::read.gal`` and
  ``read.gwt2nb`` on the same two files. spdep sorts each neighbour list
  by id; the comparison is by link.
* ``sp.spatial_did``: the two-way fixed-effects regression of ``y`` on the
  treatment and its row-standardised spatial lag is ``fixest::feols(y ~ d
  + wd | unit + time)``. StatsPAI's small-sample factor counts the slopes
  only, which is ``ssc(K.fixef = "none")`` in fixest (fixest's default
  also counts the time effects: its standard errors are 0.85% larger
  here, recorded in the fixture). p-values use the normal distribution
  (fixest: t with G - 1 degrees of freedom), so the t statistics are
  compared, not the p-values. Conley errors: ``conleyreg`` with
  ``lag_cutoff = 0`` (spatial dependence within a period only) applies no
  small-sample factor; StatsPAI multiplies the variance by ``n / (n -
  k)``. conleyreg's great-circle distances use an earth radius of 6371.01
  km, StatsPAI's 6371.0. The event-study path is not compared.
* ``sp.centrography``: ``aspace`` (mean centre, median centre, standard
  distance, standard deviational ellipse) and ``pracma::geo_median``.
  aspace follows CrimeStat: the standard distance divides by ``n - 2``
  (StatsPAI and pointpats: ``n``), the ellipse angle is measured clockwise
  from north (StatsPAI: counter-clockwise from the x axis), and the
  weighted ellipse uses the sum of the weights in the ``n / (n - 2)``
  correction (StatsPAI: the number of points).
* ``sp.quadrat_test``: ``spatstat.explore::quadrat.test(alternative =
  "clustered")``, whose p-value is the upper tail StatsPAI reports;
  spatstat's default is two-sided.
* ``sp.ripley``: ``Gest`` / ``Kest`` / ``Lest`` with ``correction =
  "none"``. spatstat's uncorrected K divides by ``n (n - 1)``, StatsPAI
  and pointpats by ``n^2``. The F function is not compared (spatstat
  evaluates it on a pixel grid, StatsPAI at random locations), nor are the
  simulation envelopes.
* ``sp.spatial_gini``: ``lctools::spGini`` with binary weights. The
  permutation p-values are not compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "dec20_spatial_R.json").read_text(encoding="utf-8"))
# Closed forms and exact least squares on both sides: rounding only.
TIGHT = 1e-10


def _csv(name):
    """Read a fixture CSV with correctly rounded doubles on every pandas.

    The fast C parser of older pandas is off by one ulp on some values and
    ``float_precision="round_trip"`` is deprecated in pandas 3; converting
    the text with ``float`` is exact on both.
    """
    df = pd.read_csv(FX / name, dtype=str)
    for col in df.columns:
        try:
            df[col] = df[col].astype("int64")
        except ValueError:
            try:
                df[col] = df[col].map(float)
            except ValueError:
                pass
    return df


def test_fixture_records_versions():
    assert R["meta"]["spdep"] and R["meta"]["fixest"] and R["meta"]["aspace"]


# --------------------------------------------------------------------------
# GeoDa weights files
# --------------------------------------------------------------------------
def test_read_gal_matches_spdep():
    w = sp.read_gal(FX / "dec20_spatial_lat.gal")
    ids = R["gal"]["region_id"]
    assert w.n == len(ids)
    for i, nbrs in zip(ids, R["gal"]["neighbours"]):
        assert sorted(w.neighbors[i]) == sorted(ids[j - 1] for j in nbrs)
    assert set(np.unique(w.full())) == {0.0, 1.0}


def test_read_gwt_matches_spdep():
    w = sp.read_gwt(FX / "dec20_spatial_knn.gwt")
    ids = R["gwt"]["region_id"]
    full = w.full()
    assert full.shape == (len(ids), len(ids))
    ref = np.zeros_like(full)
    for i, (nbrs, dist) in enumerate(zip(R["gwt"]["neighbours"], R["gwt"]["dist"])):
        ref[i, np.asarray(nbrs) - 1] = dist
    # the distances are read from the same text: exact
    np.testing.assert_array_equal(full, ref)


# --------------------------------------------------------------------------
# spatial_did
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def did():
    return _csv("dec20_spatial_did.csv"), _csv("dec20_spatial_did_W.csv").to_numpy(
        dtype=float
    )


_DID = dict(y="y", treat="d", unit="unit", time="time")


@pytest.mark.parametrize(
    "key, kw",
    [
        ("cluster", {}),
        ("robust", {"se_type": "robust"}),
        ("cov_cluster_region", {"covariates": ["x"], "cluster": "region"}),
    ],
)
def test_spatial_did_matches_feols(did, key, kw):
    df, W = did
    res = sp.spatial_did(df, W=W, **_DID, **kw)
    ref = R["spatial_did"][key]
    names = {"d": "d", "W_d": "wd", "x": "x"}
    tab = res.coefficients.set_index("variable")
    for ours, theirs in names.items():
        if theirs not in ref["coef"]:
            continue
        assert tab.loc[ours, "coef"] == pytest.approx(ref["coef"][theirs], rel=TIGHT)
        assert tab.loc[ours, "se"] == pytest.approx(ref["se"][theirs], rel=TIGHT)
        assert tab.loc[ours, "statistic"] == pytest.approx(ref["t"][theirs], rel=TIGHT)
    assert res.direct_effect == pytest.approx(ref["coef"]["d"], rel=TIGHT)
    assert res.spillover_effect == pytest.approx(ref["coef"]["wd"], rel=TIGHT)
    V = np.asarray(ref["vcov"])
    assert res.total_effect == pytest.approx(
        ref["coef"]["d"] + ref["coef"]["wd"], rel=TIGHT
    )
    assert res.se_total == pytest.approx(
        np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1]), rel=TIGHT
    )


def test_spatial_did_default_factor_differs_from_fixest_default(did):
    """The convention, pinned: fixest's default also counts the T time
    effects in K, so its cluster variance is ``(n - 2) / (n - 2 - T)``
    times StatsPAI's."""
    df, W = did
    res = sp.spatial_did(df, W=W, **_DID)
    n, n_time = len(df), df["time"].nunique()
    factor = np.sqrt((n - 2) / (n - 2 - n_time))
    ref = R["spatial_did"]["cluster_fixest_default"]["se"]
    assert res.se_direct * factor == pytest.approx(ref["d"], rel=TIGHT)
    assert res.se_spillover * factor == pytest.approx(ref["wd"], rel=TIGHT)


@pytest.mark.parametrize(
    "kernel, rtol",
    [
        # 0/1 weights: identical whenever the same pairs are inside 100 km
        ("uniform", TIGHT),
        # the weight 1 - dist / cutoff carries the distance itself, and
        # conleyreg's earth radius is 6371.01 km where ours is 6371.0
        # (observed 2.5e-7; the next test removes the difference)
        ("bartlett", 1e-6),
    ],
)
def test_spatial_did_conley_matches_conleyreg(did, kernel, rtol):
    df, W = did
    res = sp.spatial_did(
        df,
        W=W,
        **_DID,
        se_type="conley",
        coords=("lat", "lon"),
        conley_cutoff=100.0,
        conley_kernel=kernel,
    )
    ref = R["spatial_did"][f"conley_{kernel}"]
    n, k = len(df), 2
    # conleyreg applies no small-sample factor; StatsPAI uses n / (n - k)
    unscale = np.sqrt((n - k) / n)
    assert res.direct_effect == pytest.approx(ref["coef"]["d"], rel=TIGHT)
    assert res.se_direct * unscale == pytest.approx(ref["se"]["d"], rel=rtol)
    assert res.se_spillover * unscale == pytest.approx(ref["se"]["wd"], rel=rtol)


def test_spatial_did_conley_bartlett_with_conleyreg_radius(did):
    """The 2.5e-7 of the Bartlett comparison is the earth radius: with
    haversine distances on a sphere of 6371.01 km the two agree to
    rounding."""
    df, W = did
    u = df.drop_duplicates("unit").sort_values("unit")
    lat, lon = np.radians(u["lat"].to_numpy()), np.radians(u["lon"].to_numpy())
    a = (
        np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
    )
    dist = 2 * 6371.01 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
    res = sp.spatial_did(
        df,
        W=W,
        **_DID,
        se_type="conley",
        distance_matrix=dist,
        conley_cutoff=100.0,
        conley_kernel="bartlett",
    )
    ref = R["spatial_did"]["conley_bartlett"]
    unscale = np.sqrt((len(df) - 2) / len(df))
    assert res.se_direct * unscale == pytest.approx(ref["se"]["d"], rel=TIGHT)
    assert res.se_spillover * unscale == pytest.approx(ref["se"]["wd"], rel=TIGHT)


# --------------------------------------------------------------------------
# point patterns
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pts():
    return _csv("dec20_spatial_points.csv")


BOX = (0.0, 0.0, 1000.0, 1000.0)


def test_centrography_matches_aspace_and_pracma(pts):
    xy = pts[["x", "y"]].to_numpy()
    ref = R["centrography"]
    n = ref["n"]
    c = sp.centrography(xy)
    np.testing.assert_allclose(c.mean_center, ref["mean_center"], rtol=TIGHT)
    np.testing.assert_allclose(c.manhattan_median, ref["median_center"], rtol=TIGHT)
    # Weiszfeld to a 1e-12 relative step on our side, 1e-14 in pracma
    np.testing.assert_allclose(c.euclidean_median, ref["geo_median"], rtol=1e-9)
    # CrimeStat divides the standard distance by n - 2
    assert c.std_distance * np.sqrt(n / (n - 2)) == pytest.approx(
        ref["sdd_radius"], rel=TIGHT
    )
    sde = ref["sde"]
    assert c.ellipse_major == pytest.approx(
        max(sde["sigma_x"], sde["sigma_y"]), rel=TIGHT
    )
    assert c.ellipse_minor == pytest.approx(
        min(sde["sigma_x"], sde["sigma_y"]), rel=TIGHT
    )
    # aspace: clockwise from north; ours: counter-clockwise from the x axis
    assert 90.0 - np.degrees(c.ellipse_rotation) == pytest.approx(
        sde["theta_deg"], rel=TIGHT
    )


def test_weighted_centrography_matches_aspace(pts):
    xy = pts[["x", "y"]].to_numpy()
    ref = R["centrography"]
    c = sp.centrography(xy, weights=pts["w"], ellipse_correction="none")
    np.testing.assert_allclose(c.mean_center, ref["weighted_mean_center"], rtol=TIGHT)
    sde, sw = ref["sde_weighted"], ref["sum_w"]
    # aspace's correction uses the sum of the weights where pointpats and
    # StatsPAI use the number of points; without any correction the axes are
    # the same weighted standard deviations
    factor = np.sqrt(2.0) * np.sqrt(sw / (sw - 2.0))
    assert c.ellipse_major * factor == pytest.approx(
        max(sde["sigma_x"], sde["sigma_y"]), rel=TIGHT
    )
    assert c.ellipse_minor * factor == pytest.approx(
        min(sde["sigma_x"], sde["sigma_y"]), rel=TIGHT
    )
    assert 90.0 - np.degrees(c.ellipse_rotation) == pytest.approx(
        sde["theta_deg"], rel=TIGHT
    )
    # no R reference for the weighted Euclidean median: first-order
    # condition of the weighted sum of distances (a zero gradient)
    diff = xy - c.euclidean_median
    grad = pts["w"].to_numpy()[:, None] * diff / np.linalg.norm(diff, axis=1)[:, None]
    assert np.abs(grad.sum(axis=0)).max() <= 1e-8 * pts["w"].sum()


@pytest.mark.parametrize("case", R["quadrat"], ids=lambda c: f"{c['nx']}x{c['ny']}")
def test_quadrat_matches_spatstat(pts, case):
    q = sp.quadrat_test(pts[["x", "y"]].to_numpy(), case["nx"], case["ny"], bbox=BOX)
    # spatstat lists the rows from the top of the window down
    assert q.counts[::-1].tolist() == case["counts_top_down"]
    assert q.df == case["df"]
    assert q.chi2 == pytest.approx(case["chi2"], rel=TIGHT)
    assert q.pvalue == pytest.approx(case["p_clustered"], rel=1e-9)
    # spatstat's default two-sided p-value doubles the smaller tail
    assert 2 * min(q.pvalue, 1 - q.pvalue) == pytest.approx(
        case["p_two_sided"], rel=1e-9
    )


def test_ripley_g_k_l_match_spatstat(pts):
    xy = pts[["x", "y"]].to_numpy()
    ref = R["ripley"]
    r, n = np.asarray(ref["r"], dtype=float), ref["n"]
    kw = dict(support=r, n_simulations=0, bbox=BOX)
    np.testing.assert_allclose(
        sp.ripley(xy, "G", **kw).statistic, ref["G_raw"], rtol=TIGHT
    )
    # spatstat's uncorrected K divides by n (n - 1), ours by n^2
    k = sp.ripley(xy, "K", **kw).statistic
    np.testing.assert_allclose(k * n / (n - 1), ref["K_un"], rtol=TIGHT)
    lf = sp.ripley(xy, "L", **kw).statistic
    np.testing.assert_allclose(lf * np.sqrt(n / (n - 1)), ref["L_un"], rtol=TIGHT)


@pytest.mark.parametrize("case", R["spatial_gini"], ids=lambda c: f"k{c['k']}")
def test_spatial_gini_matches_lctools(pts, case):
    w = sp.knn_weights(pts[["x", "y"]].to_numpy(), k=case["k"])
    g = sp.spatial_gini(pts["income"].to_numpy(), w, permutations=0)
    assert g.gini == pytest.approx(case["Gini"], rel=TIGHT)
    assert g.near_diffs == pytest.approx(case["gwGini"], rel=TIGHT)
    assert g.far_diffs == pytest.approx(case["nsGini"], rel=TIGHT)
    assert g.far_diffs / g.gini == pytest.approx(case["nsGini.frac"], rel=TIGHT)
