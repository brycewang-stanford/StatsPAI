"""Round-2 fixes from the December 2026 textbook reports (agent ``misc``).

* becketti-time-series-stata C6: ``sp.unitroot(test="dfgls", lags=
  "maic" | "sic" | "seqt")``, the lag rules of Stata's ``dfgls``;
* rey-geographic-data-science 8 / 9: edge cases of ``sp.spatial_gini``,
  ``sp.centrography``, ``sp.quadrat_test`` and ``sp.ripley`` (the PySAL
  parity is in ``tests/reference_parity/test_spatial_gini_pointpattern_parity.py``);
* practical-introduction-rd A3: ``sp.rdwinselect`` stops a symmetric
  sequence when a side has ``wobs`` or fewer observations left (Stata
  rdlocrand 3.0);
* practical-introduction-rd C5: reading the ambiguous ``row["se"]`` of an
  ``rdmc`` / ``rdms`` robust row warns (deprecation).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

# ---------------------------------------------------------------------------
# DF-GLS lag rules (Stata 18 dfgls)
# ---------------------------------------------------------------------------


def _dfgls_series() -> pd.DataFrame:
    # Written to CSV with 6 decimals and read by Stata with
    # ``import delimited ..., asdouble``; the same rounding is applied here.
    rng = np.random.default_rng(20261205)
    T = 120
    e = rng.standard_normal(T + 50)
    u = np.zeros(T + 50)
    for t in range(2, T + 50):
        u[t] = 0.5 * u[t - 1] - 0.3 * u[t - 2] + e[t]
    y = np.cumsum(u)[50:] + 0.05 * np.arange(T)
    return pd.DataFrame({"y": np.round(y, 6)})


# Stata 18: dfgls y, maxlag(8)            -> r(optlag)=1 r(siclag)=1 r(maiclag)=4
#           dfgls y, maxlag(8) notrend    -> r(optlag)=4 r(siclag)=1 r(maiclag)=4
#           r(results) DFGLS column (rows k = 4 and 1), r(N) = 111
@pytest.mark.parametrize(
    "trend, rule, lag, stat",
    [
        ("ct", "maic", 4, -1.72625546030764),
        ("ct", "sic", 1, -2.9286104003886),
        ("ct", "seqt", 1, -2.9286104003886),
        ("c", "maic", 4, -1.33515838801347),
        ("c", "sic", 1, -2.35983558194178),
        ("c", "seqt", 4, -1.33515838801347),
    ],
)
def test_dfgls_stata_lag_rules(trend: str, rule: str, lag: int, stat: float) -> None:
    res = sp.unitroot(
        _dfgls_series(),
        "y",
        test="dfgls",
        trend=trend,
        lags=rule,
        max_lags=8,
        common_sample=True,
    )
    assert res.lags == lag
    assert res.n_obs == 111
    # Stata prints the statistic to %20.15g; 1e-9 covers that rounding
    assert res.statistic == pytest.approx(stat, rel=1e-9)
    assert res.ic_table is not None and list(res.ic_table.index) == list(range(9))


def test_dfgls_maic_default_maxlag_matches_stata() -> None:
    # Stata 18: dfgls y  -> r(maxlag)=12, r(maiclag)=4, r(maicmin)=.1970970082117475,
    # row k=4 of r(results): DFGLS -1.709433114506827, r(N)=107
    res = sp.unitroot(
        _dfgls_series(), "y", test="dfgls", trend="ct", lags="maic", common_sample=True
    )
    assert res.lags == 4 and res.n_obs == 107
    assert res.statistic == pytest.approx(-1.709433114506827, rel=1e-9)
    assert res.ic_table.loc[4, "maic"] == pytest.approx(0.1970970082117475, rel=1e-9)
    assert res.lag_selection == "MAIC"


def test_dfgls_seqt_falls_back_to_zero_when_no_lag_qualifies() -> None:
    # Stata 18 on this random walk: dfgls w0, maxlag(6) -> r(optlag) = -1
    # (no order passes the 10% test), r(siclag) = 1, r(maiclag) = 1.
    rng = np.random.default_rng(7)
    w0 = np.round(np.cumsum(rng.standard_normal(80)), 6)
    df = pd.DataFrame({"w0": w0})
    seq = sp.unitroot(df, "w0", test="dfgls", trend="ct", lags="seqt", max_lags=6)
    assert seq.lags == 0
    assert np.all(seq.ic_table.loc[1:, "last_lag_pvalue"] >= 0.10)
    assert sp.unitroot(df, "w0", test="dfgls", lags="sic", max_lags=6).lags == 1
    assert sp.unitroot(df, "w0", test="dfgls", lags="maic", max_lags=6).lags == 1


def test_dfgls_lag_rules_refused_for_adf() -> None:
    with pytest.raises(MethodIncompatibility, match="lag rule of Stata's dfgls"):
        sp.unitroot(_dfgls_series(), "y", test="adf", lags="maic")


# ---------------------------------------------------------------------------
# Spatial Gini: identities and edge cases
# ---------------------------------------------------------------------------


def _chain(n: int) -> sp.W:
    return sp.W({i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)})


def test_spatial_gini_decomposition_identity_and_plugin_gini() -> None:
    rng = np.random.default_rng(3)
    y = rng.lognormal(3.0, 0.6, 40)
    res = sp.spatial_gini(y, _chain(40), permutations=0)
    # near + far is the Gini (identity) and the Gini is the plug-in one
    assert res.near_diffs + res.far_diffs == pytest.approx(res.gini, rel=1e-12)
    plug_in = np.abs(y[:, None] - y[None, :]).sum() / (2 * 40**2 * y.mean())
    assert res.gini == pytest.approx(plug_in, rel=1e-12)
    # sp.inequality_index reports the n / (n - 1) bias-corrected Gini
    assert sp.inequality_index(y, "gini") == pytest.approx(
        res.gini * 40 / 39, rel=1e-10
    )
    assert res.p_sim is None and res.simulations is None


def test_spatial_gini_expected_wcg_closed_form_matches_permutations() -> None:
    rng = np.random.default_rng(4)
    y = rng.gamma(2.0, 5.0, 30)
    res = sp.spatial_gini(y, _chain(30), permutations=4000, seed=11)
    # E[wcg] under random permutation has a closed form; the permutation mean
    # estimates it with Monte Carlo SE s_wcg / sqrt(P): allow 4 SE
    assert abs(res.e_wcg - res.expected_wcg) < 4 * res.s_wcg / np.sqrt(4000)


def test_spatial_gini_uses_only_the_neighbour_structure() -> None:
    rng = np.random.default_rng(5)
    y = rng.uniform(1, 9, 25)
    w = _chain(25)
    binary = sp.spatial_gini(y, w, permutations=0)
    w.transform = "R"
    assert sp.spatial_gini(y, w, permutations=0).wg == pytest.approx(binary.wg)


def test_spatial_gini_refuses_bad_input() -> None:
    w = _chain(5)
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        sp.spatial_gini([1.0, -2.0, 3.0, 4.0, 5.0], w)
    with pytest.raises(MethodIncompatibility, match="has 4 values"):
        sp.spatial_gini([1.0, 2.0, 3.0, 4.0], w)
    with pytest.raises(DataInsufficient, match="zero mean"):
        sp.spatial_gini([0.0] * 5, w)
    full = sp.W({i: [j for j in range(4) if j != i] for i in range(4)})
    with pytest.raises(DataInsufficient, match="every pair"):
        sp.spatial_gini([1.0, 2.0, 3.0, 4.0], full)


# ---------------------------------------------------------------------------
# Point patterns: identities and edge cases
# ---------------------------------------------------------------------------


def test_euclidean_median_first_order_condition() -> None:
    rng = np.random.default_rng(6)
    xy = rng.normal(0, 1, (200, 2)) * [3.0, 1.0]
    med = sp.centrography(xy).euclidean_median
    d = xy - med
    unit = d / np.linalg.norm(d, axis=1)[:, None]
    # at the Weber point the unit vectors to the points sum to zero
    assert np.abs(unit.sum(axis=0)).max() < 1e-8


def test_centrography_closed_forms() -> None:
    xy = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 2.0], [4.0, 2.0]])
    c = sp.centrography(xy, ellipse_correction="none")
    assert c.mean_center.tolist() == [2.0, 1.0]
    assert c.std_distance == pytest.approx(np.sqrt(5.0), rel=1e-12)
    # axis-aligned rectangle: plain SDs along the axes are 2 and 1
    assert (c.ellipse_major, c.ellipse_minor) == pytest.approx((2.0, 1.0), rel=1e-12)
    np.testing.assert_allclose(c.euclidean_median, [2.0, 1.0], atol=1e-9)


def test_quadrat_lattice_and_edges() -> None:
    g = (np.arange(6) + 0.5) / 6
    xy = np.array([(a, b) for a in g for b in g])
    q = sp.quadrat_test(xy, bbox=(0, 0, 1, 1))
    assert q.chi2 == 0.0 and q.pvalue == 1.0 and q.df == 8
    # a point on the top-right corner of the window falls in the last cell
    q2 = sp.quadrat_test(np.vstack([xy, [1.0, 1.0]]), bbox=(0, 0, 1, 1))
    assert q2.counts[-1, -1] == 5 and q2.counts.sum() == 37
    with pytest.raises(MethodIncompatibility, match="outside bbox"):
        sp.quadrat_test(xy, bbox=(0, 0, 0.5, 0.5))
    with pytest.raises(MethodIncompatibility, match="at least two cells"):
        sp.quadrat_test(xy, nx=1, ny=1)


def test_ripley_identities_and_clustered_pvalues() -> None:
    rng = np.random.default_rng(8)
    centres = rng.uniform(0, 100, (5, 2))
    xy = np.vstack([c + rng.normal(0, 2, (40, 2)) for c in centres])
    sup = np.linspace(0, 6, 13)
    k = sp.ripley(xy, "K", support=sup, n_simulations=0)
    lin = sp.ripley(xy, "L", support=sup, n_simulations=0, linearized=True)
    np.testing.assert_allclose(lin.statistic, np.sqrt(k.statistic / np.pi) - sup)
    g = sp.ripley(xy, "G", support=sup, n_simulations=99, seed=1)
    nnd = np.sort(np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(200) * 1e9, 1)
    np.testing.assert_allclose(g.statistic, [(nnd[:, 0] <= d).mean() for d in sup])
    # far above every CSR simulation: the smallest attainable p-value
    assert g.pvalue[4] == pytest.approx(1 / 100)
    upper = np.rint(g.p_upper * 100 - 1)
    np.testing.assert_allclose(g.pvalue, (np.minimum(upper, 99 - upper) + 1) / 100)


def test_ripley_refuses_bad_options() -> None:
    xy = np.random.default_rng(9).uniform(size=(30, 2))
    with pytest.raises(MethodIncompatibility, match="unknown function"):
        sp.ripley(xy, "Z")
    with pytest.raises(MethodIncompatibility, match="L function only"):
        sp.ripley(xy, "G", linearized=True)
    with pytest.raises(MethodIncompatibility, match="increasing"):
        sp.ripley(xy, "G", support=[0.3, 0.1])
    with pytest.raises(DataInsufficient, match="zero area"):
        sp.ripley(np.column_stack([np.arange(5.0), np.zeros(5)]), "K")


# ---------------------------------------------------------------------------
# rdwinselect: where a symmetric sequence stops (Stata rdlocrand 3.0)
# ---------------------------------------------------------------------------


def test_rdwinselect_stops_when_wobs_observations_remain() -> None:
    # Stata 18, rdlocrand 3.0:
    #   gen x = cond(_n<=30, -_n/10 - 0.013*_n^1.1, (_n-30)/10 + 0.007*(_n-30)^1.2)
    #   rdwinselect x z, nwindows(10) wobs(5)
    # r(results): 4 windows, last w_right 2.9484121 with 25 / 25 observations
    # (5 remain on each side, so rdlocrand stops).
    n = np.arange(1, 61)
    m = np.clip(n - 30, 0, None)
    x = np.where(n <= 30, -n / 10 - 0.013 * n**1.1, m / 10 + 0.007 * m**1.2)
    z = np.random.default_rng(0).normal(size=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = sp.rdwinselect(
            pd.DataFrame({"x": x, "z": z}), "x", covs=["z"], wobs=5, n_perms=20
        )
    assert len(tab) == 4
    assert tab["window_right"].iloc[-1] == pytest.approx(2.9484121, abs=5e-8)
    assert tab[["n_left", "n_right"]].iloc[-1].tolist() == [25, 25]


def test_rdwinselect_tied_score_sequence_matches_stata() -> None:
    # Stata 18, rdlocrand 3.0: rdwinselect x z, nwindows(15) wobs(7) obsmin(10)
    # on this score (value, count): windows 29, 45, 60 with 12/16, 19/26,
    # 26/37 observations, then it stops (7 left of the cutoff remain).
    runs = [
        (-78, 1), (-72, 1), (-71, 1), (-68, 1), (-67, 1), (-65, 1), (-63, 1),
        (-60, 1), (-59, 1), (-54, 1), (-51, 1), (-50, 1), (-47, 1), (-46, 1),
        (-45, 1), (-43, 1), (-41, 1), (-39, 1), (-35, 1), (-34, 1), (-33, 1),
        (-28, 1), (-26, 1), (-25, 1), (-23, 1), (-21, 1), (-20, 1), (-18, 1),
        (-15, 1), (-14, 1), (-13, 1), (-11, 1), (-2, 1), (0, 2), (8, 2),
        (10, 3), (16, 2), (29, 7), (32, 7), (35, 3), (47, 4), (56, 4), (57, 3),
        (70, 4), (72, 1), (74, 5), (75, 2), (78, 1),
    ]  # fmt: skip
    x = np.repeat([float(v) for v, _ in runs], [k for _, k in runs])
    z = np.random.default_rng(1).normal(size=x.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = sp.rdwinselect(
            pd.DataFrame({"x": x, "z": z}),
            "x",
            covs=["z"],
            nwindows=15,
            wobs=7,
            obsmin=10,
            n_perms=20,
        )
    assert tab["window_right"].tolist() == [29.0, 45.0, 60.0]
    assert tab["n_left"].tolist() == [12, 19, 26]
    assert tab["n_right"].tolist() == [16, 26, 37]


# ---------------------------------------------------------------------------
# rdmc / rdms: row["se"] goes with row["estimate"]
# ---------------------------------------------------------------------------


def _rdmc_unit_cutoffs() -> sp.RDMultiResult:
    rng = np.random.default_rng(12)
    n = 1200
    c = rng.choice([30.0, 60.0], n)
    x = rng.uniform(0, 100, n)
    y = 1 + 0.02 * x + 2.0 * (x >= c) + rng.normal(0, 1, n)
    df = pd.DataFrame({"y": y, "x": x, "c": c})
    return sp.rdmc(df, y="y", x="x", cutoff_var="c")


def test_rdmc_row_se_is_the_se_of_row_estimate() -> None:
    """``se`` pairs with ``estimate`` in every row, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        res = _rdmc_unit_cutoffs()
        res.summary()
        rows = [*res.cutoff_results, res.normalized]
        for row in rows:
            assert row["se"] == row["se_conventional"] == row.get("se")
            assert row["estimate"] == row["estimate_conventional"]
            z = stats.norm.ppf(0.975)
            lo, hi = row["ci_conventional"]
            assert lo == pytest.approx(row["estimate"] - z * row["se"], rel=1e-12)
            assert hi == pytest.approx(row["estimate"] + z * row["se"], rel=1e-12)
    # effective-sample-size weights: the two pooled standard errors
    w = np.array([r["weight"] for r in res.cutoff_results])
    for key, pooled in (
        ("se_conventional", res.pooled_se_conventional),
        ("se_robust", res.pooled_se),
    ):
        se = np.array([r[key] for r in res.cutoff_results])
        assert pooled == pytest.approx(np.sqrt(np.sum((w * se) ** 2)), rel=1e-12)


def test_rdms_rows_carry_conventional_se() -> None:
    rng = np.random.default_rng(13)
    n = 1500
    x1, x2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    treat = (x1 >= 0).astype(int)
    y = 0.5 * x1 + 0.3 * x2 + 1.0 * treat + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "t": treat})
    res = sp.rdms(df, y="y", x1="x1", x2="x2", cutoff1=[0.0, 0.0],
                  cutoff2=[-0.4, 0.4], treat="t")  # fmt: skip
    one = sp.rdms(df, y="y", x1="x1", x2="x2", cutoff1=0.0, cutoff2=-0.4, treat="t")
    row = res.cutoff_results[0]
    # the conventional SE of the point fit, now in the row
    assert row["se_conventional"] == pytest.approx(
        float(one.model_info["conventional"]["se"]), rel=1e-12
    )
