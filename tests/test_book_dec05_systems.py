"""Book problem reports, 2026-12-05 round: IV, system estimators, rlasso.

Reference numbers come from Stata 18 (``ivregress``, ``sureg``, ``reg3``,
lassopack ``rlasso``) and R systemfit, run on the data embedded below
(imported with ``import delimited ..., asdouble``). Each test names the
command that produced its numbers.
"""

import io
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

# Reference values are printed by Stata with %20.15g; 1e-9 relative covers
# the last printed digits and the different order of summation.
RTOL = 1e-9

HAC_CSV = """\
t,y,x,z1,z2,w
1,1.635,1.122,1.349,-0.364,0.377
2,-0.213,-2.27,-2.494,-0.632,0.261
3,2.923,0.896,-1.586,0.331,0.301
4,1.493,-0.057,-1.567,-1.211,-0.168
5,-0.316,0.407,1.038,-1.371,-0.991
6,-1.068,-0.65,-0.425,0.883,-1.223
7,1.099,0.817,0.964,-2.201,-0.723
8,-1.014,-1.016,0.758,-0.726,0.337
9,2.015,0.384,-0.159,-1.441,0.089
10,-0.549,-2.521,-0.855,-1.731,-1.861
11,2.548,0.565,-0.031,-0.699,-1.117
12,3.625,1.993,0.966,1.754,-0.813
13,0.91,0.442,1.747,-0.125,1.642
14,5.657,4.182,1.464,1.545,-0.143
15,1.572,0.772,-0.389,-0.966,1.359
16,1.779,-0.715,0.479,-0.588,-0.379
17,-0.345,0.889,0.807,0.371,-0.663
18,-2.533,-1.023,0.328,-1.102,0.589
19,0.501,0.712,-0.081,1.649,0.071
20,0.843,-2.667,-1.084,1.026,0.028
21,3.794,1.279,1.573,-0.128,-0.005
22,2.625,0.993,0.599,0.028,-0.195
23,3.363,1.916,0.773,1.094,1.052
24,0.072,-1.457,-0.821,-1.243,0.658
25,2.229,-1.563,-0.798,-1.236,-1.328
26,0.565,0.264,-1.427,0.509,0.952
27,-0.915,-2.639,-0.68,-1.873,-1.43
28,2.374,0.014,0.873,0.324,-0.554
29,1.65,-0.531,-0.939,-0.784,-0.479
30,1.211,0.75,-1.193,2.336,0.087
31,1.92,1.812,2.35,-1.072,0.787
32,-2.894,-2.965,-1.944,0.814,0.11
33,-2.356,-0.83,0.693,1.345,-0.801
34,-3.999,-2.369,0.048,-0.227,0.818
35,-3.615,-2.124,-0.776,-0.867,-1.435
36,0.758,0.75,0.615,0.29,0.899
37,-3.477,-2.981,-0.6,-1.381,0.21
38,1.384,-0.26,-0.226,0.869,-1.179
39,1.651,1.128,-0.561,0.373,0.108
40,-0.467,-0.339,-1.281,-0.109,-1.057
41,-1.302,-2.117,-0.972,-0.505,0.68
42,3.207,2.102,0.296,1.387,0.817
43,-0.945,-0.608,-0.301,0.807,-0.615
44,0.924,0.416,0.7,-0.863,0.512
45,1.936,3.038,1.135,0.801,0.281
46,0.872,-1.935,-2.794,-0.756,-1.613
47,-0.367,0.689,0.443,-0.28,0.688
48,-3.83,-3.458,-1.798,-0.891,0.548
49,-2.472,-0.46,1.093,-0.401,1.395
50,-0.854,0.212,0.378,1.43,-0.645
51,-0.211,0.369,0.968,-1.301,0.653
52,-0.925,-1.152,-1.327,-0.899,-1.22
53,2.933,0.539,0.362,0.846,-0.215
54,-0.831,-2.466,-2.108,0.579,0.881
55,-0.866,-1.693,-0.637,-0.372,-1.019
56,-0.32,-0.443,0.057,0.445,-0.824
57,0.653,0.445,0.332,-1.28,0.689
58,1.784,0.966,0.25,1.815,-0.847
59,3.106,1.806,1.172,1.139,0.741
60,5.653,2.706,2.644,0.781,-0.067
"""

SUR_CSV = """\
y1,y2,y3,x1,x2,x3,q,p
0.077,-1.87,0.918,-0.332,-0.417,0.03,0.394,0.787
2.103,-1.731,1.894,0.104,-0.335,-0.757,1.268,0.601
1.243,0.334,-1.694,-0.113,-1.537,2.012,1.589,-1.48
-0.292,-4.491,-0.465,-2.655,-0.481,-0.31,-0.843,1.032
0.162,-1.147,-2.151,-0.903,-0.737,0.493,0.331,0.117
2.549,1.509,-0.689,1.312,0.966,1.121,1.048,2.893
2.343,0.041,-0.353,0.684,-0.198,-0.769,0.433,1.148
0.691,-2.533,1.363,-2.099,-0.153,0.694,0.401,0.764
0.212,-0.64,0.222,-0.928,0.618,1.604,-0.167,-2.352
0.425,-3.697,0.505,-1.273,-0.212,-2.183,-0.626,-0.087
0.056,-1.047,2.147,-0.232,2.011,1.662,0.876,0.563
0.75,-0.01,-0.25,0.646,0.87,-0.102,0.661,0.218
-0.456,-2.364,0.27,0.067,1.618,0.119,1.394,0.201
1.01,0.121,-1.976,1.272,-1.256,0.225,2.344,-0.31
-1.325,-1.36,0.079,-1.325,0.66,0.912,-0.202,0.028
4.627,3.953,0.223,2.247,-1.335,-1.336,2.674,0.74
1.073,0.197,0.65,-0.182,1.054,0.195,0.614,0.27
-0.06,-2.383,0.827,-0.648,-0.106,0.159,-0.3,-1.439
1.804,1.647,-0.915,1.255,-1.842,-0.887,1.006,0.539
-0.389,-1.614,1.466,-1.005,1.241,0.837,0.567,1.297
2.073,0.313,2.299,0.33,0.36,-0.245,-0.445,0.327
-1.187,-0.354,-0.668,-0.952,-0.364,1.657,0.544,0.677
0.054,0.945,1.483,-1.35,0.449,1.485,0.876,-0.879
-0.625,-1.134,0.06,-0.909,1.372,0.336,-0.007,3.471
0.371,0.45,0.368,1.245,0.212,-0.685,1.097,0.972
1.614,-0.865,-1.578,-0.717,-0.943,0.017,0.378,1.669
-0.869,-1.532,-0.68,1.862,1.558,-1.026,0.379,1.766
-1.527,-1.965,-0.545,-0.953,-0.164,1.159,0.791,0.434
-1.216,-2.965,0.645,-1.352,1.873,-1.415,-0.248,2.834
1.04,0.856,1.459,1.145,-0.484,-0.202,0.013,1.476
"""

TZ_CSV = """\
y,x1,x2,x3,x4,x5,x6
0.075489,0.001,0.299,-0.274,-0.891,-0.455,-0.992
-0.510004,0.06,1.34,-0.492,-0.62,0.49,0.357
-0.590606,0.105,-0.93,-0.029,0.695,-1.344,-0.458
1.958376,-1.901,-1.29,-1.842,-0.235,-1.267,0.271
0.832666,0.157,-0.187,-2.517,-0.539,-0.049,0.113
1.523876,-1.53,-0.478,-0.979,-0.809,1.061,-0.808
2.099495,-0.033,0.884,-0.584,-0.112,0.11,0.064
0.153491,-1.225,0.076,1.359,-1.547,0.859,0.119
-3.394872,-0.641,2.0,0.762,-1.199,0.075,0.577
-0.733283,-0.189,0.683,-0.067,0.667,1.439,-0.676
0.282088,0.203,-0.463,0.127,-1.187,-0.579,-0.196
-0.136905,0.899,1.145,-1.324,-0.795,0.647,-1.992
1.085622,-0.463,-0.097,1.257,0.689,-0.327,-0.369
-2.848211,-0.25,1.524,-0.428,-0.304,0.353,-0.121
2.066639,-0.197,-1.114,-0.012,-0.444,1.166,0.653
-1.187297,-0.024,0.668,-0.34,1.052,-0.005,0.583
-0.580524,-1.291,0.347,-1.688,-2.035,-0.304,-0.9
-0.996901,0.164,2.245,-0.832,-0.624,0.205,0.493
0.856123,-0.176,-0.206,0.702,0.52,-1.034,-0.079
1.881356,0.035,-1.054,0.26,-0.858,0.972,0.193
0.962486,0.089,-0.591,-0.119,-1.998,-1.131,0.363
-3.588736,-2.129,0.847,-1.746,0.757,-0.845,0.779
0.938248,0.131,-1.537,1.249,1.442,-0.066,-0.274
1.914135,-0.16,-0.975,1.099,-0.543,-0.051,-0.793
4.192422,-0.626,-1.278,1.257,-0.154,0.966,0.013
3.069417,-0.694,-0.327,-0.56,0.008,-0.375,-0.3
2.990434,-1.379,-0.807,1.654,-0.671,-1.054,0.337
4.710178,1.407,-1.454,-0.209,-0.632,-1.761,0.735
0.01304,-0.023,0.071,-0.752,0.455,-0.539,-0.143
3.503266,-1.108,-1.216,1.336,-0.507,0.292,-0.034
1.083356,-0.441,-0.508,0.63,-0.302,-0.151,0.022
1.636857,1.177,0.681,0.383,-0.564,-1.382,0.95
1.807642,0.966,-0.141,0.542,0.781,0.831,0.921
-0.925054,-0.456,1.515,-1.247,0.862,0.494,0.874
0.508015,1.879,1.484,-1.145,-1.689,0.817,-1.015
-0.255866,-0.012,0.84,-1.644,-2.11,0.259,0.044
-0.750707,-0.246,0.039,-0.861,-1.513,-0.167,-0.972
-1.746902,-1.643,0.506,-0.061,0.407,-0.989,-0.658
4.188467,-0.999,-0.887,0.195,-0.783,0.356,0.34
4.262919,2.025,-1.393,0.888,-0.089,-0.014,-1.45
-0.372734,-0.46,0.743,-0.082,0.081,-0.291,1.155
3.071645,-0.021,-2.2,-0.692,-1.969,-3.251,-0.53
3.128305,1.334,0.047,-1.173,-0.941,1.131,0.158
-0.038323,0.048,-0.053,0.038,0.805,0.553,0.216
-0.969781,-1.043,0.511,-0.684,1.094,-1.271,-0.138
3.485013,-0.007,-1.325,1.722,1.46,-0.464,0.772
3.865389,0.379,-2.614,0.25,-0.061,0.083,-1.077
1.363946,-0.269,-0.178,1.188,0.334,-0.006,1.529
2.201995,-0.555,-0.389,-1.817,1.569,0.964,0.917
0.740802,0.669,0.11,0.215,-0.252,-0.204,0.054
2.194988,1.512,0.556,-0.058,-0.579,-0.635,1.603
0.697923,0.507,0.068,-0.346,-1.109,-0.067,0.874
2.506017,-0.393,-0.227,-0.221,0.11,-1.593,-0.235
-3.575799,-0.854,0.885,-0.771,0.577,1.524,-0.314
-0.627394,-0.602,0.191,-0.002,-0.994,0.461,2.016
-0.00271,-0.258,-0.203,-1.045,0.319,-1.247,-1.107
4.412793,1.28,-0.905,1.081,1.524,0.259,0.553
4.131624,1.952,-0.197,-0.593,-1.353,0.042,1.479
4.524874,0.96,-0.942,-0.855,-0.504,0.292,-0.205
-0.85433,0.214,0.297,-0.299,-0.04,0.207,-0.084
1.122879,0.504,1.871,0.592,0.056,-1.686,0.388
-0.145074,-1.947,-1.409,0.855,0.706,-0.15,-1.71
0.572233,-0.371,-0.679,0.637,2.258,0.217,-0.779
0.676274,-1.171,-0.056,-0.177,-1.152,0.116,-1.151
0.15158,1.112,1.063,1.085,-0.474,0.515,-0.132
-1.984582,-0.389,-0.339,-1.3,-1.444,0.794,-0.191
-0.509878,0.216,1.002,-1.733,-0.784,0.175,0.392
-1.917881,-0.377,1.029,0.21,-1.213,-0.931,0.805
2.584227,0.464,-1.899,1.348,0.598,1.343,-0.384
2.784669,-0.296,-1.126,2.537,-0.175,1.588,-0.647
2.725143,0.164,-1.671,-0.383,0.984,-1.252,1.072
3.877229,0.337,-1.044,-0.502,-0.459,-0.05,-0.536
-0.169768,-0.827,-0.305,-1.027,-1.29,-0.048,0.883
-3.431091,-1.529,0.004,-0.65,-0.977,0.853,-0.518
1.914844,1.498,-0.78,0.387,-0.227,-0.754,0.588
-0.642348,-0.155,0.603,-0.047,-1.086,-0.102,0.052
0.870227,0.958,-0.906,-0.039,-1.722,0.651,-1.081
0.398412,-1.806,-0.059,1.106,-1.524,-1.088,-0.743
-1.680682,-1.129,0.379,-0.807,-0.722,0.583,-0.756
-0.554868,0.433,-0.971,-1.212,-1.835,1.861,-0.32
2.098281,0.244,-0.031,0.16,0.05,1.908,-1.039
-0.341569,-1.557,-1.012,-1.335,0.747,0.82,-0.961
0.911787,-1.39,-0.355,1.391,-2.82,0.527,-1.076
2.978825,1.04,-1.078,-0.285,-1.506,-0.977,1.386
2.775422,0.821,-0.402,-0.87,-1.894,-0.394,-0.031
0.69824,-0.084,-0.094,-1.122,-0.066,-0.039,1.291
5.139285,1.867,-0.137,-0.766,-0.065,-0.608,-0.742
2.393234,-0.059,-1.043,0.606,-0.104,0.25,-0.183
1.496069,-0.727,-0.948,-0.237,-0.549,0.234,-0.004
-0.125143,-1.362,0.067,-1.343,-0.616,-0.294,-2.075
-0.599687,0.092,0.151,-0.158,-0.424,-0.374,-0.977
1.012702,-0.27,-0.553,0.092,-1.204,0.236,0.143
1.095009,-0.142,-0.439,0.552,-1.665,0.46,0.243
1.019522,0.283,0.383,-0.654,-0.259,0.637,0.431
1.078855,0.207,-1.514,0.538,1.169,1.01,0.234
1.550977,-1.558,0.943,-0.147,-2.533,0.377,-1.492
0.76177,-1.296,-0.635,1.273,-0.371,0.271,1.748
0.427585,1.594,-0.103,-0.242,-1.261,-0.694,0.425
-0.443728,0.396,0.11,0.995,-0.772,-0.056,0.731
0.482012,0.584,1.071,0.397,-0.309,0.362,-1.003
-1.283122,-1.639,0.581,-0.055,0.308,-1.698,-0.365
-0.511984,-0.6,-0.864,-2.255,-0.335,0.897,0.381
0.755644,-0.601,-0.015,0.757,-2.76,-0.125,0.543
-0.201982,0.682,1.701,1.135,0.313,0.302,0.787
1.461861,-0.539,-0.04,0.906,1.957,-0.159,-0.048
-0.681303,0.198,1.343,-0.03,1.469,-0.967,-0.186
0.44051,-0.198,0.787,1.045,-1.509,-0.915,0.337
3.167632,-0.659,-1.522,1.038,0.494,0.493,-0.475
6.441244,1.029,-0.24,1.096,-0.912,-0.854,0.205
-1.525844,-0.702,0.675,0.26,-0.923,0.073,-0.351
1.615124,0.916,-0.633,-0.439,1.211,2.239,1.999
0.476727,0.063,0.219,1.533,-0.124,-0.976,0.117
2.58874,0.452,-0.829,-1.646,-1.437,0.665,-0.758
-0.356708,-0.141,0.213,0.619,-0.335,0.499,-0.89
1.221128,-0.362,-1.024,1.132,-0.027,-0.739,-0.352
-0.289422,-0.222,0.701,-1.596,-1.037,-0.378,2.532
0.81009,0.956,-0.111,0.712,2.057,-0.234,-0.366
0.478923,1.212,0.494,0.671,-0.508,1.924,1.71
-0.192724,0.566,0.684,-2.027,0.638,-0.194,0.434
-1.363717,0.682,-0.341,-1.69,0.368,-0.741,-0.33
"""


def _frame(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text))


# ---------------------------------------------------------------------------
# timeseries:becketti:C8 -- sp.iv(method='gmm', wmatrix='hac')
# ---------------------------------------------------------------------------

HAC_FORMULA = "y ~ w + (x ~ z1 + z2)"


def _hac(**kw):
    return sp.iv(HAC_FORMULA, data=_frame(HAC_CSV), method="gmm", wmatrix="hac", **kw)


def test_gmm_hac_bartlett_matches_ivregress_large_sample():
    # tsset t; ivregress gmm y w (x = z1 z2), wmatrix(hac bartlett 2)
    r = _hac(hac_lags=2, small=False)
    assert r.params["x"] == pytest.approx(0.884745301495588, rel=RTOL)
    assert r.params["w"] == pytest.approx(-0.316573011172357, rel=RTOL)
    assert r.params["Intercept"] == pytest.approx(0.68338982066228, rel=RTOL)
    assert r.std_errors["x"] == pytest.approx(0.164469037684692, rel=RTOL)
    assert r.std_errors["w"] == pytest.approx(0.206175668198132, rel=RTOL)
    assert r.std_errors["Intercept"] == pytest.approx(0.234389001262591, rel=RTOL)
    # estat overid: Hansen's J chi2(1)
    assert r.diagnostics["Hansen J statistic"] == pytest.approx(
        0.75474750728344, rel=1e-9
    )
    assert r.model_info["gmm_wmatrix"] == "hac"
    assert r.model_info["gmm_hac_lags"] == 2


def test_gmm_hac_small_matches_ivregress_small():
    # ivregress gmm y w (x = z1 z2), wmatrix(hac bartlett 2) small
    r = _hac(hac_lags=2)
    assert r.std_errors["x"] == pytest.approx(0.168741672252772, rel=RTOL)
    assert r.std_errors["w"] == pytest.approx(0.211531772297975, rel=RTOL)
    assert r.std_errors["Intercept"] == pytest.approx(0.240478041262278, rel=RTOL)


@pytest.mark.parametrize(
    "kernel, b, se",
    [
        # ivregress gmm y w (x = z1 z2), wmatrix(hac parzen 3)
        ("parzen", 0.885758360900477, 0.164876498953026),
        # ivregress gmm y w (x = z1 z2), wmatrix(hac quadraticspectral 3)
        ("quadraticspectral", 0.909644287047813, 0.15157867150338),
    ],
)
def test_gmm_hac_other_kernels_match_ivregress(kernel, b, se):
    r = _hac(hac_lags=3, hac_kernel=kernel, small=False)
    assert r.params["x"] == pytest.approx(b, rel=RTOL)
    assert r.std_errors["x"] == pytest.approx(se, rel=RTOL)


@pytest.mark.parametrize(
    "kw",
    [
        dict(wmatrix="hac"),  # no hac_lags
        dict(wmatrix="hac", hac_lags=0),  # Stata: invalid lag specification
        dict(wmatrix="hac", hac_lags=1.5),
        dict(wmatrix="hac", hac_lags=2, hac_kernel="triangle"),
        dict(wmatrix="hac", hac_lags=2, cluster="t"),
        dict(wmatrix="robust", hac_lags=2),  # hac_lags without hac
    ],
)
def test_gmm_hac_bad_options_are_refused(kw):
    with pytest.raises(MethodIncompatibility):
        sp.iv(HAC_FORMULA, data=_frame(HAC_CSV), method="gmm", **kw)


# ---------------------------------------------------------------------------
# intro:hanck:B2 -- exact first stage
# ---------------------------------------------------------------------------


def _exact_first_stage_data():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.standard_normal(200)})
    d["y"] = d.x + rng.standard_normal(200)
    d["D"] = (d.x > 0).astype(float)
    d["P"] = 0.8 * d.D  # the endogenous regressor IS the instrument, rescaled
    return d


def test_exact_first_stage_warns_and_reports_infinite_f():
    d = _exact_first_stage_data()
    with pytest.warns(AssumptionWarning, match="fits exactly"):
        r = sp.ivreg("y ~ x + (P ~ D)", data=d)
    assert np.isposinf(r.diagnostics["First-stage F (P)"])
    assert r.diagnostics["First-stage F p-value (P)"] == 0.0
    assert np.isposinf(r.diagnostics["KP rk Wald F"])
    assert np.isposinf(r.diagnostics["Olea-Pflueger effective F"])
    # P lies in the instrument space, so 2SLS is OLS (identity); 1e-10
    # absorbs the QR / lstsq rounding of the two paths
    ols = sp.regress("y ~ x + P", data=d)
    for name in ("Intercept", "x", "P"):
        assert r.params[name] == pytest.approx(ols.params[name], abs=1e-10)


def test_near_exact_but_genuine_first_stage_is_untouched():
    d = _exact_first_stage_data()
    rng = np.random.default_rng(1)
    d["P"] = d["P"] + 1e-3 * rng.standard_normal(len(d))
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssumptionWarning)
        r = sp.iv("y ~ x + (P ~ D)", data=d)
    f = r.diagnostics["First-stage F (P)"]
    assert np.isfinite(f) and f > 1e5


# ---------------------------------------------------------------------------
# panel:croissant-millo-panel-data-r:A2 -- C(t) - 1 keeps every level
# ---------------------------------------------------------------------------


def test_iv_factor_without_intercept_keeps_all_levels():
    rng = np.random.default_rng(3)
    n = 240
    d = pd.DataFrame({"t": np.repeat([1, 2, 3, 4], n // 4)})
    d["z"] = rng.standard_normal(n)
    d["x"] = 0.7 * d.z + rng.standard_normal(n)
    d["y"] = 0.5 * d.t + 1.5 * d.x + rng.standard_normal(n)
    with_const = sp.iv("y ~ C(t) + (x ~ z)", data=d)
    for f in ("y ~ C(t) - 1 + (x ~ z)", "y ~ 0 + C(t) + (x ~ z)"):
        r = sp.iv(f, data=d)
        # four level dummies + x: the same column space as intercept + 3
        # dummies, hence the same IV fit (identity; 1e-10 for rounding)
        assert len(r.params) == 5
        assert "Intercept" not in r.params.index
        assert r.params["x"] == pytest.approx(with_const.params["x"], abs=1e-10)
        assert r.std_errors["x"] == pytest.approx(with_const.std_errors["x"], abs=1e-10)


# ---------------------------------------------------------------------------
# sp.sureg / sp.three_sls: Breusch-Pagan, dfk=, small=
# (baum A4, heiss-r C3, colonescu C4, kleiber-zeileis C2)
# ---------------------------------------------------------------------------

SUR_EQS = {
    "y1": ("y1", ["x1", "x2"]),
    "y2": ("y2", ["x1", "x3"]),
    "y3": ("y3", ["x2"]),
}
REG3_EQS = {"q": ("q", ["x1"], ["p"]), "p": ("p", ["x2", "x3"], ["q"])}


def test_sureg_breusch_pagan_uses_ols_residuals():
    # sureg (y1 x1 x2) (y2 x1 x3) (y3 x2), corr  ->  e(chi2_bp), e(df_bp)
    r = sp.sureg(SUR_EQS, _frame(SUR_CSV))
    assert r.breusch_pagan["chi2"] == pytest.approx(12.5741788803265, rel=RTOL)
    assert r.breusch_pagan["df"] == 3
    # ... , dfk corr: the divisor does not change correlations
    rd = sp.sureg(SUR_EQS, _frame(SUR_CSV), dfk=True)
    assert rd.breusch_pagan["chi2"] == pytest.approx(12.5741788803265, rel=RTOL)


def test_sureg_iterated_breusch_pagan_matches_isure():
    # sureg ..., isure corr: 15.6600529476381. Stata stops on its own
    # coefficient tolerance (1e-6), so the two iterates agree to ~1e-6.
    r = sp.sureg(SUR_EQS, _frame(SUR_CSV), method="iterative")
    assert r.breusch_pagan["chi2"] == pytest.approx(15.6600529476381, rel=1e-5)


def test_sureg_default_unchanged_matches_stata():
    # sureg (y1 x1 x2) (y2 x1 x3) (y3 x2)
    r = sp.sureg(SUR_EQS, _frame(SUR_CSV))
    assert r.params["y1:x1"] == pytest.approx(0.640275010834511, rel=RTOL)
    assert r.std_errors["y1:x1"] == pytest.approx(0.140088073895861, rel=RTOL)
    assert r.std_errors["y3:Intercept"] == pytest.approx(0.192682303885022, rel=RTOL)
    assert not r.small and not r.dfk


def test_sureg_dfk_matches_stata_and_systemfit():
    # sureg ..., dfk  (= R systemfit(..., "SUR") defaults, methodResidCov
    # "geomean": y1_x1 0.640766944093138 / 0.1476657955123)
    r = sp.sureg(SUR_EQS, _frame(SUR_CSV), dfk=True)
    assert r.params["y1:x1"] == pytest.approx(0.640766944093138, rel=RTOL)
    assert r.params["y2:x3"] == pytest.approx(0.664512909401753, rel=RTOL)
    assert r.params["y3:Intercept"] == pytest.approx(0.0796816078562135, rel=RTOL)
    assert r.std_errors["y1:x1"] == pytest.approx(0.1476657955123, rel=RTOL)
    assert r.std_errors["y1:Intercept"] == pytest.approx(0.188847564554864, rel=RTOL)
    assert r.std_errors["y2:x3"] == pytest.approx(0.182459345572778, rel=RTOL)
    assert r.std_errors["y3:x2"] == pytest.approx(0.18952345504473, rel=RTOL)
    # e(Sigma)[1,1], [3,2]
    assert r.sigma.iloc[0, 0] == pytest.approx(1.03425325228883, rel=RTOL)
    assert r.sigma.iloc[2, 1] == pytest.approx(0.268191672253659, rel=RTOL)


def test_sureg_small_uses_t_with_system_df():
    # sureg ..., dfk small: e(df_r) = 82 = 3*30 - 8;
    # test [y1]x1 = 0 -> F(1, 82) = 18.829569, p = .000040471286265142
    base = sp.sureg(SUR_EQS, _frame(SUR_CSV), dfk=True)
    r = sp.sureg(SUR_EQS, _frame(SUR_CSV), dfk=True, small=True)
    assert r.df_resid == 82
    pd.testing.assert_series_equal(r.params, base.params)
    pd.testing.assert_series_equal(r.std_errors, base.std_errors)
    assert r.tvalues["y1:x1"] ** 2 == pytest.approx(18.829569017, rel=1e-8)
    assert r.pvalues["y1:x1"] == pytest.approx(0.000040471286265142, rel=1e-8)
    # interval = b -/+ t(0.975, 82) se
    half = r.conf_int_upper["y1:x1"] - r.params["y1:x1"]
    assert half == pytest.approx(1.9893185 * r.std_errors["y1:x1"], rel=1e-7)


def test_three_sls_dfk_and_small_match_reg3():
    d = _frame(SUR_CSV)
    kw = dict(instruments=["x1", "x2", "x3"])
    # reg3 (q p x1) (p q x2 x3)
    r = sp.three_sls(REG3_EQS, d, **kw)
    assert r.params["p:q"] == pytest.approx(0.148433662425471, rel=RTOL)
    assert r.std_errors["q:p"] == pytest.approx(0.246425784357315, rel=RTOL)
    assert r.std_errors["p:x3"] == pytest.approx(0.18430111214609, rel=RTOL)
    # reg3 ..., dfk  (= systemfit 3SLS defaults: p_q se 0.410599765123643)
    r = sp.three_sls(REG3_EQS, d, dfk=True, **kw)
    assert r.params["q:p"] == pytest.approx(-0.506771126911835, rel=RTOL)
    assert r.params["p:q"] == pytest.approx(0.147724440028107, rel=RTOL)
    assert r.params["p:Intercept"] == pytest.approx(0.54515990948579, rel=RTOL)
    assert r.std_errors["q:p"] == pytest.approx(0.259755584254202, rel=RTOL)
    assert r.std_errors["q:Intercept"] == pytest.approx(0.224250711411712, rel=RTOL)
    assert r.std_errors["p:q"] == pytest.approx(0.410599765123643, rel=RTOL)
    assert r.std_errors["p:x3"] == pytest.approx(0.197971151564737, rel=RTOL)
    # reg3 ..., small: e(df_r) = 53 = 2*30 - 7; test [q]p = 0 F = 4.22913385606917
    r = sp.three_sls(REG3_EQS, d, small=True, **kw)
    assert r.df_resid == 53
    assert r.tvalues["q:p"] ** 2 == pytest.approx(4.22913385606917, rel=1e-9)


def test_system_constant_is_intercept_as_in_regress():
    # heiss-using-julia report: the system estimators called the constant
    # _cons while sp.regress / sp.ivreg call it Intercept. Equation-by-
    # equation OLS is sp.regress on each equation, label for label.
    d = _frame(SUR_CSV)
    r = sp.sureg(SUR_EQS, d, method="ols")
    ols = sp.regress("y1 ~ x1 + x2", data=d)
    assert r.params["y1:Intercept"] == pytest.approx(ols.params["Intercept"], rel=1e-12)
    assert list(r.equations["y3"]["params"].index) == ["Intercept", "x2"]
    r3 = sp.three_sls(REG3_EQS, d, instruments=["x1", "x2", "x3"])
    assert list(r3.params.index) == [
        "q:Intercept",
        "q:x1",
        "q:p",
        "p:Intercept",
        "p:x2",
        "p:x3",
        "p:q",
    ]
    assert list(r3.vcov.index) == list(r3.params.index)


def test_system_retired_cons_label_still_answers_with_warning():
    r = sp.three_sls(REG3_EQS, _frame(SUR_CSV), instruments=["x1", "x2", "x3"])
    for series in (r.params, r.std_errors, r.tvalues, r.pvalues):
        with pytest.warns(DeprecationWarning, match="'p:Intercept'"):
            assert series["p:_cons"] == series["p:Intercept"]
    with pytest.warns(DeprecationWarning, match="'Intercept'"):
        assert r.equations["p"]["params"]["_cons"] == r.params["p:Intercept"]
    with pytest.warns(DeprecationWarning):
        assert "q:_cons" in r.std_errors


def test_system_stata_cons_spelling_in_nlcom_and_test():
    # Stata's _b[p:_cons] / [p]_cons name the equation's constant
    r = sp.three_sls(REG3_EQS, _frame(SUR_CSV), instruments=["x1", "x2", "x3"])
    ref = sp.nlcom(r, "_b[p:Intercept] / _b[p:q]")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for expr in ("_b[p:_cons] / _b[p:q]", "[p]_cons / [p]q"):
            out = sp.nlcom(r, expr)
            assert out["estimate"] == ref["estimate"]
            assert out["se"] == ref["se"]
    wald = sp.test(r, "p:Intercept = 0")
    assert wald["statistic"] == pytest.approx(
        (r.params["p:Intercept"] / r.std_errors["p:Intercept"]) ** 2, rel=1e-10
    )


def test_system_options_refuse_non_bool():
    with pytest.raises(MethodIncompatibility):
        sp.sureg(SUR_EQS, _frame(SUR_CSV), dfk="yes")
    with pytest.raises(MethodIncompatibility):
        sp.three_sls(REG3_EQS, _frame(SUR_CSV), instruments=["x1"], small=1)


# ---------------------------------------------------------------------------
# rlasso: tolzero (causalml-book B2), lassopsi (gaillac-lhour C2)
# ---------------------------------------------------------------------------


def _tz():
    d = _frame(TZ_CSV)
    return d.iloc[:, 1:].to_numpy(), d["y"].to_numpy()


LP = {"iteration": "lassopack"}
# The coordinate-descent stopping rules differ from lassopack's, so Lasso
# coefficients agree to ~1e-8; post-Lasso (OLS) ones to rounding.
LASSO_TOL = 1e-6


def test_rlasso_lassopack_tolzero_default_matches_stata():
    X, y = _tz()
    # rlasso y x*, robust maxpsiiter(1): selects x1 x2;
    # e(betaOLS) = .833999192125 -1.23471858524 _cons .778572849503
    r = sp.rlasso(X, y, post=True, control={**LP, "numIter": 1})
    assert list(np.flatnonzero(r.index)) == [0, 1]
    np.testing.assert_allclose(r.beta[:2], [0.833999192125, -1.23471858524], rtol=1e-9)
    assert r.intercept == pytest.approx(0.778572849503, rel=1e-9)
    # rlasso y x*, robust maxpsiiter(1) tolzero(1e-12): x1 x2 x3,
    # e(betaOLS) = .831599420125 -1.16820391288 .300495263692
    r = sp.rlasso(X, y, post=True, control={**LP, "numIter": 1, "tolzero": None})
    assert list(np.flatnonzero(r.index)) == [0, 1, 2]
    np.testing.assert_allclose(
        r.beta[:3], [0.831599420125, -1.16820391288, 0.300495263692], rtol=1e-9
    )
    # Stata keeps x3 at tolzero(3e-5) and drops it at tolzero(6e-5): its
    # standardised Lasso coefficient is in between
    for tz, kept in ((3e-5, True), (6e-5, False)):
        r = sp.rlasso(X, y, post=True, control={**LP, "numIter": 1, "tolzero": tz})
        assert bool(r.index[2]) is kept


def test_rlasso_hdm_scheme_has_no_tolzero_by_default():
    X, y = _tz()
    a = sp.rlasso(X, y)
    b = sp.rlasso(X, y, control={"tolzero": None})
    np.testing.assert_array_equal(a.beta, b.beta)


def test_rlasso_lassopsi_false_gives_stata_default_lasso_coefficients():
    X, y = _tz()
    # rlasso y x*, robust  ->  e(beta) = .348152278589 -.845872452609
    # _cons .791053852851 (loadings from post-Lasso residuals)
    r = sp.rlasso(X, y, post=False, control={**LP, "lassopsi": False})
    np.testing.assert_allclose(
        r.beta[:2], [0.348152278589, -0.845872452609], rtol=LASSO_TOL
    )
    assert r.intercept == pytest.approx(0.791053852851, rel=LASSO_TOL)
    # rlasso y x*, robust lassopsi  ->  e(beta) = .250188916997 -.809247848622
    # (what post=False has always done under the lassopack scheme)
    r = sp.rlasso(X, y, post=False, control=LP)
    np.testing.assert_allclose(
        r.beta[:2], [0.250188916997, -0.809247848622], rtol=LASSO_TOL
    )


@pytest.mark.parametrize(
    "control",
    [
        {"iteration": "lassopack", "tolzero": -1.0},
        {"iteration": "lassopack", "tolzero": "1e-4"},
        {"iteration": "lassopack", "lassopsi": "yes"},
        {"lassopsi": False},  # lassopsi without the lassopack iteration
    ],
)
def test_rlasso_bad_control_is_refused(control):
    X, y = _tz()
    with pytest.raises(MethodIncompatibility):
        sp.rlasso(X, y, control=control)


# ---------------------------------------------------------------------------
# other:gaillac-lhour:A1 -- rlasso_iv with no instrument selected
# ---------------------------------------------------------------------------


def test_rlasso_iv_double_selection_without_instrument_is_nan():
    rng = np.random.default_rng(11)
    n = 300
    x = rng.standard_normal((n, 5))
    z = rng.standard_normal((n, 3))  # irrelevant instruments
    d = 2.0 * x[:, 0] + rng.standard_normal(n)
    y = d + x[:, 1] + rng.standard_normal(n)
    with pytest.warns(UserWarning, match="no instrument was selected"):
        r = sp.rlasso_iv(y=y, d=d, z=z, x=x, select_Z=True, select_X=True)
    assert np.isnan(r.coef[0]) and np.isnan(r.se[0])
    assert r.selection["n_selected_Z"] == 0
    assert r.selection["n_selected_X_first_stage"] >= 1


def test_rlasso_iv_double_selection_counts_instruments_only():
    rng = np.random.default_rng(12)
    n = 400
    x = rng.standard_normal((n, 5))
    z = rng.standard_normal((n, 3))
    d = 1.5 * z[:, 0] + 2.0 * x[:, 0] + rng.standard_normal(n)
    y = d + x[:, 1] + rng.standard_normal(n)
    r = sp.rlasso_iv(y=y, d=d, z=z, x=x, select_Z=True, select_X=True)
    sel = r.selection
    assert 1 <= sel["n_selected_Z"] <= 3
    assert sel["n_selected_X_first_stage"] >= 1
    assert np.isfinite(r.coef[0])
