"""``sp.regress`` kernel HAC and CR0 options against R ``sandwich`` 3.1.1.

Book reports heiss-r C2, hanck C1 / C2, colonescu C3 / C5 and
kleiber-zeileis C6 (2026-12-05). The kernel options are
:func:`statspai.lrvar` on the scores ``x_t u_t`` with the intercept's
score left out of the automatic bandwidth, R's convention.

Simulated data: ``_ar_frame()`` below, written with ``%.17g`` to a CSV that
R read back, so both sides see the same doubles. R calls::

    m <- lm(y ~ x + z, data = d)
    vcovHAC(m); kernHAC(m); NeweyWest(m, prewhite = FALSE); NeweyWest(m)
    kernHAC(m, kernel = "Bartlett", bw = bwNeweyWest, prewhite = FALSE)
    kernHAC(m, kernel = "Parzen", prewhite = FALSE)
    kernHAC(m, bw = 2.5, prewhite = FALSE, adjust = FALSE)
    bwAndrews(m, prewhite = 0); bwNeweyWest(m, prewhite = 0)
    vcovCL(m, cluster = ~g, type = "HC0", cadjust = FALSE)

Tolerance: ``rtol=1e-9``, R printed 15 significant digits and both sides
take the same deterministic sums.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _ar_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 150
    x = np.zeros(n)
    e = np.zeros(n)
    z = rng.normal(size=n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + rng.normal()
        e[t] = 0.5 * e[t - 1] + rng.normal()
    d = pd.DataFrame({"x": x, "z": z, "y": 1 + 0.5 * x - 0.3 * z + e})
    d["g"] = np.repeat(np.arange(15), 10)
    return d


def _se(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.regress("y ~ x + z", data=_ar_frame(), **kw)
    return r, r.std_errors.to_numpy()


# (sp.regress options, R sandwich standard errors of Intercept, x, z)
CASES = [
    (
        # vcovHAC(m): QS, bwAndrews, no prewhitening, adjust = TRUE
        dict(hac_kernel="qs", hac_bandwidth="andrews", hac_small=True),
        [0.11148976685233, 0.0824991545218621, 0.0967499495384291],
    ),
    (
        # kernHAC(m): the same with prewhite = 1
        dict(hac_kernel="qs", hac_bandwidth="andrews", hac_small=True, hac_prewhite=1),
        [0.129499369824426, 0.0906841602843716, 0.0994419156906198],
    ),
    (
        # NeweyWest(m, prewhite = FALSE): lag floor(bwNeweyWest), adjust FALSE
        dict(hac_lags="nw1994"),
        [0.109492835139468, 0.0781365532228109, 0.0804171639540467],
    ),
    (
        # NeweyWest(m): R's default prewhitens
        dict(hac_lags="nw1994", hac_prewhite=1),
        [0.117247168232993, 0.0817959769707185, 0.0839095701748352],
    ),
    (
        dict(hac_kernel="bartlett", hac_bandwidth="nw1994", hac_small=True),
        [0.109918347620111, 0.0787712752106533, 0.0838635376096508],
    ),
    (
        dict(hac_kernel="parzen", hac_bandwidth="andrews", hac_small=True),
        [0.111746653610379, 0.081574184832102, 0.0929212955157544],
    ),
    (
        dict(hac_kernel="qs", hac_bandwidth=2.5),
        [0.111274519004174, 0.0829455260876559, 0.0971997776988282],
    ),
]


@pytest.mark.parametrize("options, expected", CASES)
def test_kernel_hac_matches_sandwich(options, expected):
    _, se = _se(robust="hac", **options)
    np.testing.assert_allclose(se, expected, rtol=1e-9)


def test_automatic_bandwidths_match_sandwich():
    r, _ = _se(robust="hac", hac_kernel="qs", hac_bandwidth="andrews")
    assert r.model_info["hac_bandwidth"] == pytest.approx(3.43724445118428, rel=1e-12)
    assert r.model_info["hac_lags"] is None  # QS is not truncated
    r, _ = _se(robust="hac", hac_bandwidth="nw1994")
    assert r.model_info["hac_bandwidth"] == pytest.approx(7.44586118118369, rel=1e-12)
    r, _ = _se(robust="hac", hac_lags="nw1994")
    assert r.model_info["hac_lags"] == 7  # floor(7.4458...)


def test_bartlett_bandwidth_is_lags_plus_one():
    # identity: the classic path with L lags equals sp.lrvar with S = L + 1
    _, classic = _se(robust="hac", hac_lags=3)
    _, kernel = _se(robust="hac", hac_bandwidth=4.0)
    np.testing.assert_allclose(kernel, classic, rtol=1e-12)


def test_default_hac_path_is_unchanged():
    r, _ = _se(robust="hac")
    assert "hac_kernel" not in r.model_info
    assert r.model_info["hac_lags"] == int(np.floor(4 * (150 / 100) ** (2 / 9)))


def test_cr0_matches_vcovcl_hc0_without_adjustment():
    expected = [0.107509702302938, 0.0896306915076854, 0.0737326833502929]
    r, se = _se(vce="cr0", cluster="g")
    np.testing.assert_allclose(se, expected, rtol=1e-9)
    _, se_dict = _se(vcov={"CR0": "g"})
    np.testing.assert_array_equal(se_dict, se)
    # identity: CR1 = CR0 * sqrt(G/(G-1) * (N-1)/(N-K))
    _, cr1 = _se(cluster="g")
    np.testing.assert_allclose(cr1, se * np.sqrt(15 / 14 * 149 / 147), rtol=1e-12)
    assert r.model_info["vcov_type"].startswith("CR0")
    assert r.data_info["df_inference"] == 14


def test_prminwge_example_12_7_matches_vcovhac():
    # Wooldridge prminwge (R package wooldridge; float32 values), heiss-r
    # Example 12.7: coeftest(m, vcovHAC) with
    # m <- lm(log(prepop) ~ log(mincov) + log(prgnp) + log(usgnp) + t)
    cols = {
        name: np.array([float(v) for v in text.split(",")], dtype=np.float32).astype(
            float
        )
        for name, text in {
            "prepop": _PREPOP,
            "mincov": _MINCOV,
            "prgnp": _PRGNP,
            "usgnp": _USGNP,
        }.items()
    }
    d = pd.DataFrame({k: np.log(v) for k, v in cols.items()})
    d["t"] = np.arange(1, len(d) + 1, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.regress(
            "prepop ~ mincov + prgnp + usgnp + t",
            data=d,
            robust="hac",
            hac_kernel="qs",
            hac_bandwidth="andrews",
            hac_small=True,
        )
    expected = [
        1.68568854972877,
        0.04606836020699,
        0.10349009399000,
        0.31089397516165,
        0.00543007929026,
    ]
    np.testing.assert_allclose(r.std_errors.to_numpy(), expected, rtol=1e-9)


@pytest.mark.parametrize(
    "options, match",
    [
        (dict(robust="hac", hac_lags=2, hac_bandwidth=3.0), "not both"),
        (dict(robust="hac", hac_kernel="qs", hac_lags=2), "Bartlett"),
        (dict(robust="hac", hac_kernel="tukey"), "not known"),
        (dict(robust="hac", hac_bandwidth=-1.0), "positive"),
        (dict(robust="hac", hac_lags="andrews"), "nw1994"),
        (dict(robust="hc1", hac_kernel="qs"), "only apply to robust='hac'"),
        (dict(robust="hac", hac_kernel="qs", hac_panel=("g", "x")), "hac_panel"),
        (dict(vce="cr0", cluster=["g", "x"]), "one-way"),
    ],
)
def test_bad_options_are_refused(options, match):
    with pytest.raises(MethodIncompatibility, match=match):
        _se(**options)


_PREPOP = """0.469999999, 0.449000001, 0.433999985, 0.428000003, 0.414999992,
0.419, 0.412, 0.412, 0.397000015, 0.393999994, 0.402999997, 0.397000015,
0.38499999, 0.395000011, 0.395999998, 0.400999993, 0.398999989, 0.398999989,
0.402999997, 0.398999989, 0.428000003, 0.423000008, 0.423000008, 0.421000004,
0.405000001, 0.368000001, 0.363999993, 0.35800001, 0.361999989, 0.360000014,
0.358999997, 0.342999995, 0.317999989, 0.32100001, 0.333999991, 0.331,
0.351000011, 0.368999988"""
_MINCOV = """0.0999949798, 0.105519518, 0.120783843, 0.149668753, 0.138015747,
0.159202918, 0.182221293, 0.173827738, 0.184483245, 0.193764254, 0.198000014,
0.18691656, 0.211418018, 0.194707528, 0.21681495, 0.214173451, 0.294391304,
0.317292482, 0.332222223, 0.313614279, 0.298341602, 0.281089425, 0.26324299,
0.250076294, 0.372946203, 0.433791548, 0.446099192, 0.428984433, 0.45000425,
0.45811978, 0.45460546, 0.458255887, 0.44775939, 0.438296676, 0.436438411,
0.424895912, 0.411925912, 0.399610549"""
_PRGNP = """878.700012, 925, 1015.90002, 1081.30005, 1104.40002, 1138.5,
1185.09998, 1221.80005, 1258.40002, 1363.59998, 1473.19995, 1562.80005,
1683.90002, 1820.69995, 1916.80005, 2083, 2223.19995, 2328.3999, 2455.30005,
2684, 2901.3999, 3075.6001, 3215.8999, 3450.30005, 3493.6001, 3424.69995,
3461.6001, 3623.5, 3817.3999, 4025, 4076.80005, 4127, 3976.5, 3894.80005,
4048.3999, 4172.7998, 4281.6001, 4496.7002"""
_USGNP = """1203.69995, 1328.19995, 1380, 1435.30005, 1416.19995, 1494.90002,
1525.59998, 1551.09998, 1539.19995, 1629.09998, 1665.30005, 1708.69995,
1799.40002, 1873.30005, 1973.30005, 2087.6001, 2208.30005, 2271.3999,
2365.6001, 2423.30005, 2416.19995, 2484.80005, 2608.5, 2744.1001, 2729.30005,
2695, 2826.69995, 2958.6001, 3115.19995, 3192.3999, 3187.1001, 3248.80005,
3166, 3279.1001, 3501.3999, 3607.5, 3713.30005, 3819.6001"""
