"""RD problems found replicating Cattaneo, Idrobo and Titiunik.

Found running the Stata code of *A Practical Introduction to Regression
Discontinuity Designs* (Foundations and Extensions) against Stata 18 MP
with rdrobust 11.1.1 and rdlocrand 3.0:

* the pilot bandwidth of ``sp.rdbwselect`` used a type-1 quantile for the
  interquartile range where R rdrobust 4.0.0 uses type 2 (they differ when
  ``N`` is a multiple of four and the IQR is the binding scale);
* ``sp.rdrobust`` / ``sp.rdbwselect`` lacked ``scaleregul``, ``stdvars``,
  ``bwcheck``, ``bwrestrict`` and ``nnmatch``;
* ``sp.rdrandinf(fuzzy_stat='tsls')`` always used an HC1 standard error
  and ignored ``vce=`` (R rdlocrand reports HC1, Stata rdlocrand HC0);
* ``sp.rdwinselect`` ignored ties in the score when it built its windows;
* ``sp.rdplot`` lacked ``support=``;
* ``ci=(alpha, grid)`` in ``sp.rdrandinf`` died inside NumPy, and the rows
  of ``sp.rdmc`` did not say which fields are conventional and which are
  robust.

Every dataset is synthetic and generated here from a fixed seed (or with
no randomness at all). The reference numbers come from the same rows
written to CSV with 17 significant digits; the command that produced each
block is quoted next to it. R numbers are R 4.5.2 with rdrobust 4.0.0, the
release the Track A goldens were recorded with, and are printed to 12
significant digits, hence the relative tolerance of 1e-9.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.rd._rdplot_numbers import rdplot_numbers

RTOL = 1e-9  # the references carry 12 significant digits


# --------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------- #


def _heavy_tails() -> pd.DataFrame:
    """N = 1000 with a t(3) score: the IQR binds in the pilot bandwidth."""
    rng = np.random.default_rng(20261202)
    n = 1000
    x = rng.standard_t(3, n) * 0.5
    y = 0.5 * x + 1.0 * (x >= 0) + 0.8 * np.sin(2 * x) + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": y, "x": x})


def _mass_and_small() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A score on a grid of 1.5 (N = 1200) and a small sample (N = 80)."""
    rng = np.random.default_rng(20261203)
    n = 1200
    x = np.round(rng.normal(0.1, 1.0, n) * 20) / 20 * 30
    x = np.where(x == 0, 1.5, x)
    y = 50 + 0.5 * x + 12.0 * (x >= 0) + 0.01 * x**2 + rng.normal(0, 8, n)
    mass = pd.DataFrame({"y": y, "x": x})
    n = 80
    x = rng.uniform(-1, 1, n)
    y = x + 0.5 * (x >= 0) + rng.normal(0, 0.5, n)
    return mass, pd.DataFrame({"y": y, "x": x})


def _linear() -> pd.DataFrame:
    """A linear outcome: the curvature is tiny, so regularisation matters."""
    rng = np.random.default_rng(20261204)
    n = 400
    x = rng.uniform(-1, 1.5, n)
    y = 1 + 2 * x + 0.7 * (x >= 0) + rng.normal(0, 1.0, n)
    return pd.DataFrame({"y": y, "x": x})


def _fuzzy() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 400
    x = np.round(rng.uniform(-1, 1, n), 6)
    z = (x >= 0).astype(float)
    d = (rng.uniform(size=n) < 0.2 + 0.6 * z).astype(float)
    y = np.round(1 + 0.8 * d + 0.3 * x + rng.normal(0, 1, n), 6)
    return pd.DataFrame({"y": y, "x": x, "d": d})


#: Sizes of the tie runs at distances 1, 2, 3, ... to the right of 0.
_RUNS = [6, 1, 6, 4, 3, 4, 6, 3, 1, 4, 2, 2, 1, 1, 6, 2, 1, 1, 2, 2, 2, 6, 6, 3, 6]

#: A longer pattern, used with a left side that never limits the window.
_RUNS_MIX = [
    1, 3, 2, 2, 3, 3, 1, 1, 3, 2, 7, 6, 5, 3, 1, 1, 1, 1,
    1, 5, 6, 5, 4, 5, 1, 3, 2, 2, 1, 4, 1, 1, 6, 2, 2, 3,
]  # fmt: skip


def _ties() -> pd.DataFrame:
    """No ties on the left (30 rows at -(i + 0.25)), tie runs on the right."""
    right = np.repeat(np.arange(1, len(_RUNS) + 1, dtype=float), _RUNS)
    left = -(np.arange(1, 31, dtype=float) + 0.25)
    return pd.DataFrame({"x": np.r_[left, right]})


def _ties_mix() -> pd.DataFrame:
    right = np.repeat(np.arange(1, len(_RUNS_MIX) + 1, dtype=float), _RUNS_MIX)
    left = -np.arange(1, 8001, dtype=float) * 0.01
    return pd.DataFrame({"x": np.r_[left, right]})


def _bw(df: pd.DataFrame, **kw) -> list[float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = sp.rdbwselect(df, y="y", x="x", **kw).iloc[0]
    return [float(o.h_left), float(o.h_right), float(o.b_left), float(o.b_right)]


def _rd(df: pd.DataFrame, **kw) -> list[float]:
    """h, b, conventional and robust estimate, conventional and robust SE."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.rdrobust(df, y="y", x="x", manipulation_test=False, **kw)
    mi = fit.model_info
    return [
        float(np.ravel(mi["bandwidth_h"])[0]),
        float(np.ravel(mi["bandwidth_b"])[0]),
        float(mi["conventional"]["estimate"]),
        float(mi["robust"]["estimate"]),
        float(mi["conventional"]["se"]),
        float(mi["robust"]["se"]),
    ]


# --------------------------------------------------------------------- #
# A2: type-2 quantile in the pilot bandwidth
# --------------------------------------------------------------------- #


def test_pilot_bandwidth_uses_type2_iqr() -> None:
    """R: ``r <- rdbwselect(d$y, d$x); sprintf("%.12g", r$bws)``.

    With N = 1000 the quartiles fall between two order statistics, and the
    t(3) score makes IQR / 1.349 smaller than the standard deviation, so
    the quantile definition reaches the bandwidth. A type-1 quantile gave
    h = 0.3599680301 here (4.8e-6 away).
    """
    got = _bw(_heavy_tails())
    np.testing.assert_allclose(
        got,
        [0.359969748627, 0.359969748627, 0.844062910232, 0.844062910232],
        rtol=RTOL,
    )


# --------------------------------------------------------------------- #
# C2: scaleregul / stdvars / bwcheck / bwrestrict / nnmatch
# --------------------------------------------------------------------- #

# R: f <- function(...) sprintf("%.12g", c(rdbwselect(d$y, d$x, ...)$bws))
# Order below is h_left, h_right, b_left, b_right.
_R_BW = {
    "heavy": {
        "scaleregul=0": (
            {"scaleregul": 0},
            [0.37013865573, 0.37013865573, 0.853452844731, 0.853452844731],
        ),
        "scaleregul=2": (
            {"scaleregul": 2},
            [0.333043217946, 0.333043217946, 0.820081303618, 0.820081303618],
        ),
        "nnmatch=5": (
            {"nnmatch": 5},
            [0.356974252014, 0.356974252014, 0.837670863367, 0.837670863367],
        ),
        "nnmatch=1": (
            {"nnmatch": 1},
            [0.363525594054, 0.363525594054, 0.850881957705, 0.850881957705],
        ),
        "bwselect='msetwo'": (
            {"bwselect": "msetwo"},
            [0.398024046037, 0.401509062431, 0.892544027906, 0.874336727457],
        ),
    },
    "mass": {
        "scaleregul=0": (
            {"scaleregul": 0},
            [34.7007951797, 34.7007951797, 35.3277323473, 35.3277323473],
        ),
        "bwcheck=40": (
            {"bwcheck": 40},
            [25.2084916977, 25.2084916977, 35.844658464, 35.844658464],
        ),
        "bwcheck=45": (
            {"bwcheck": 45},
            [28.8989075682, 28.8989075682, 39.9662144242, 39.9662144242],
        ),
        "bwcheck=55": (
            {"bwcheck": 55},
            [47.2384190812, 47.2384190812, 57.6615486187, 57.6615486187],
        ),
        "bwcheck=45, bwselect='msetwo'": (
            {"bwcheck": 45, "bwselect": "msetwo"},
            [26.2879783491, 22.9434111701, 43.4705958415, 40.4895404074],
        ),
        "nnmatch=5": (
            {"nnmatch": 5},
            [19.8479177362, 19.8479177362, 31.5109968478, 31.5109968478],
        ),
    },
    "small": {
        "bwcheck=30": (
            {"bwcheck": 30},
            [0.351243960926, 0.351243960926, 0.486089724635, 0.486089724635],
        ),
        "bwcheck=36": (
            {"bwcheck": 36},
            [0.370212732907, 0.370212732907, 0.510526773198, 0.510526773198],
        ),
        "bwcheck=40": (
            {"bwcheck": 40},
            [0.415002141614, 0.415002141614, 0.567900603935, 0.567900603935],
        ),
        "bwcheck=38, bwselect='msetwo'": (
            {"bwcheck": 38, "bwselect": "msetwo"},
            [0.425065434628, 0.267439311641, 0.583018591255, 0.436266998611],
        ),
        "bwcheck=36, bwselect='msecomb2'": (
            {"bwcheck": 36, "bwselect": "msecomb2"},
            [0.370212732907, 0.327974630246, 0.510526773198, 0.492937663271],
        ),
        "bwcheck=38, bwselect='cerrd'": (
            {"bwcheck": 38, "bwselect": "cerrd"},
            [0.313689039883, 0.313689039883, 0.532169288401, 0.532169288401],
        ),
        "scaleregul=0": (
            {"scaleregul": 0},
            [0.66440207935, 0.66440207935, 0.627205028854, 0.627205028854],
        ),
        "nnmatch=1": (
            {"nnmatch": 1},
            [0.359000339448, 0.359000339448, 0.485522016444, 0.485522016444],
        ),
    },
}


@pytest.mark.parametrize(
    "data,case",
    [(d, c) for d, cases in _R_BW.items() for c in cases],
)
def test_bandwidth_options_match_r(data: str, case: str) -> None:
    """R rdrobust 4.0.0: ``rdbwselect(d$y, d$x, <case>)$bws``."""
    mass, small = _mass_and_small()
    df = {"heavy": _heavy_tails(), "mass": mass, "small": small}[data]
    kw, ref = _R_BW[data][case]
    np.testing.assert_allclose(_bw(df, **kw), ref, rtol=RTOL)


def test_bwrestrict_binds_only_past_the_support() -> None:
    """R: ``rdbwselect(d$y, d$x, bwselect="msetwo", scaleregul=0,
    bwrestrict=<TRUE|FALSE>)$bws``.

    The score runs from -0.98998 to 1.4997. Without regularisation the
    left bandwidth wants 2.439, and ``bwrestrict`` cuts it (and its bias
    bandwidth) to the range of the score on that side.
    """
    df = _linear()
    on = _bw(df, bwselect="msetwo", scaleregul=0, bwrestrict=True)
    off = _bw(df, bwselect="msetwo", scaleregul=0, bwrestrict=False)
    np.testing.assert_allclose(
        on,
        [0.989978301597, 0.483479564268, 0.989978301597, 0.710504933655],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        off,
        [2.43935279536, 0.483479564268, 1.28882192963, 0.710504933655],
        rtol=RTOL,
    )


# R: r <- rdrobust(d$y, d$x, ...); sprintf("%.12g", c(r$bws, r$coef, r$se))
# Kept: h, b, coef[1] (conventional), coef[3] (robust), se[1], se[3].
_R_RD = {
    "heavy scaleregul=0": (
        "heavy",
        {"scaleregul": 0},
        [0.37013865573, 0.853452844731, 1.06701444768, 1.03741738379,
         0.0592502390858, 0.0647810824172],
    ),
    "heavy nnmatch=5": (
        "heavy",
        {"nnmatch": 5},
        [0.356974252014, 0.837670863367, 1.06613911797, 1.03938017907,
         0.0584864790522, 0.0637244494227],
    ),
    "mass bwcheck=40": (
        "mass",
        {"bwcheck": 40},
        [25.2084916977, 35.844658464, 12.1662362379, 12.5342244685,
         1.36062200146, 1.71832225839],
    ),
    "small bwcheck=40": (
        "small",
        {"bwcheck": 40},
        [0.415002141614, 0.567900603935, 0.720546839883, 0.586794506588,
         0.379242354922, 0.413179216817],
    ),
    "small nnmatch=5": (
        "small",
        {"nnmatch": 5},
        [0.424356654383, 0.571743938976, 0.72586604325, 0.590607397815,
         0.405792017982, 0.461390278931],
    ),
    "linear bwrestrict=False scaleregul=0": (
        "linear",
        {"bwrestrict": False, "scaleregul": 0},
        [0.347791561788, 0.512686394758, 1.29191417388, 1.48577453682,
         0.344060615731, 0.385214632734],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_R_RD))
def test_rdrobust_options_match_r(case: str) -> None:
    """R rdrobust 4.0.0: ``rdrobust(d$y, d$x, <case>)``."""
    mass, small = _mass_and_small()
    frames = {"heavy": _heavy_tails(), "mass": mass, "small": small}
    name, kw, ref = _R_RD[case]
    df = _linear() if name == "linear" else frames[name]
    np.testing.assert_allclose(_rd(df, **kw), ref, rtol=RTOL)


def test_nnmatch_reaches_the_variance_at_a_fixed_bandwidth() -> None:
    """R: ``rdrobust(d$y, d$x, nnmatch=5, h=0.4*diff(range(d$x))/2)``."""
    _, small = _mass_and_small()
    h = 0.4 * float(small.x.max() - small.x.min()) / 2
    got = _rd(small, nnmatch=5, h=h)
    np.testing.assert_allclose(
        got,
        [0.39062998813, 0.39062998813, 0.701530154455, 0.406933126425,
         0.415125021516, 0.536696181061],
        rtol=RTOL,
    )  # fmt: skip


def test_stdvars_leaves_the_bandwidths_unchanged() -> None:
    """R: ``rdbwselect(d$y, d$x, stdvars=TRUE)$bws`` equals the default.

    Standardising the score and the outcome and scaling the bandwidths
    back is an identity for these selectors; R 4.0.0 returns the default
    numbers to 12 digits on all three samples.
    """
    mass, small = _mass_and_small()
    for df in (_heavy_tails(), mass, small):
        np.testing.assert_allclose(_bw(df, stdvars=True), _bw(df), rtol=1e-9)


def test_explicit_defaults_change_nothing() -> None:
    """Spelling the defaults out is the same call."""
    mass, small = _mass_and_small()
    spelled = dict(
        nnmatch=3,
        scaleregul=1.0,
        bwcheck=None,
        bwrestrict=True,
        stdvars=False,
        rdrobust_version="4.0.0",
    )
    for df in (mass, small):
        assert _bw(df, **spelled) == _bw(df)
        assert _rd(df, **spelled) == _rd(df)


def test_default_bandwidths_are_rdrobust_4_0_0() -> None:
    """R 4.0.0: ``rdbwselect(d$y, d$x)$bws`` on the grid and small samples."""
    mass, small = _mass_and_small()
    np.testing.assert_allclose(
        _bw(mass),
        [19.8480716092, 19.8480716092, 31.5111872878, 31.5111872878],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        _bw(small),
        [0.419661256612, 0.419661256612, 0.552933180737, 0.552933180737],
        rtol=RTOL,
    )


def test_rdrobust_version_4_1_1_matches_stata_11_1_1() -> None:
    """Stata rdrobust 11.1.1: ``rdbwselect y x, stdvars(off)`` then
    ``di %18.12g e(h_mserd) " " %18.12g e(b_mserd)``.

    The October 2026 releases pad the preliminary bandwidth and the
    ``bwcheck`` floor by ``1 + sqrt(machine epsilon)``. The numbers move
    in the eighth digit, which is why the default stays on 4.0.0.
    """
    mass, small = _mass_and_small()
    ref = {
        "heavy": (0.359969786296, 0.844062681632),
        "mass": (19.8480716883, 31.5111873857),
        "small": (0.419661266778, 0.552933196503),
    }
    for name, df in (("heavy", _heavy_tails()), ("mass", mass), ("small", small)):
        got = _bw(df, rdrobust_version="4.1.1")
        np.testing.assert_allclose([got[0], got[2]], ref[name], rtol=RTOL)
        # The Stata and Python release numbers name the same conventions.
        assert _bw(df, rdrobust_version="11.1.1") == got
        assert _bw(df, rdrobust_version="2.1.1") == got


def test_bandwidth_options_are_validated() -> None:
    df = _heavy_tails()
    with pytest.raises(MethodIncompatibility):
        sp.rdbwselect(df, y="y", x="x", nnmatch=0)
    with pytest.raises(MethodIncompatibility):
        sp.rdbwselect(df, y="y", x="x", scaleregul=-1)
    with pytest.raises(MethodIncompatibility):
        sp.rdbwselect(df, y="y", x="x", rdrobust_version="3.0.0")
    with pytest.raises(MethodIncompatibility):
        sp.rdrobust(df, y="y", x="x", bwcheck=0, manipulation_test=False)


# --------------------------------------------------------------------- #
# A4: standard error of the fuzzy TSLS statistic
# --------------------------------------------------------------------- #


def test_rdrandinf_tsls_vce_hc0_is_stata() -> None:
    """Stata rdlocrand 3.0: ``rdrandinf y x, wl(-.3) wr(.3) fuzzy(d tsls)``
    gives ``r(obs_stat) = .603283829391`` and ``r(asy_pval) =
    .0206017561897``; ``ivregress 2sls y (d = z) if abs(x) <= .3,
    vce(robust)`` gives the standard error ``.260574775011``.
    """
    r = sp.rdrandinf(
        _fuzzy(),
        y="y",
        x="x",
        c=0,
        wl=-0.3,
        wr=0.3,
        fuzzy="d",
        fuzzy_stat="tsls",
        vce="hc0",
        n_perms=10,
    )
    np.testing.assert_allclose(r.estimate, 0.603283829391, rtol=RTOL)
    np.testing.assert_allclose(r.se, 0.260574775011, rtol=RTOL)
    np.testing.assert_allclose(r.pvalue, 0.0206017561897, rtol=RTOL)
    assert r.model_info["tsls_vce"] == "hc0"


def test_rdrandinf_tsls_default_is_r_hc1() -> None:
    """R rdlocrand 2.0: ``r <- rdrandinf(d$y, d$x, wl=-0.3, wr=0.3,
    fuzzy=c(d$d, "tsls")); sprintf("%.12g", c(r$obs.stat, r$asy.pvalue))``
    gives ``0.603283829391 0.0215923731111``. Stata: ``ivregress 2sls y
    (d = z) if abs(x) <= .3, vce(robust) small`` gives the standard error
    ``.262586965317``. R and Stata rdlocrand differ here (HC1 against
    HC0; the 3.0 changelog keeps "the existing variance defaults" at
    ``p = 0``, and the committed R 3.0 golden on the Senate data is HC1
    too); the default follows R.
    """
    kw = dict(
        y="y",
        x="x",
        c=0,
        wl=-0.3,
        wr=0.3,
        fuzzy="d",
        fuzzy_stat="tsls",
        n_perms=10,
    )
    df = _fuzzy()
    r = sp.rdrandinf(df, **kw)
    np.testing.assert_allclose(r.se, 0.262586965317, rtol=RTOL)
    np.testing.assert_allclose(r.pvalue, 0.0215923731111, rtol=RTOL)
    assert r.model_info["tsls_vce"] == "hc1"
    explicit = sp.rdrandinf(df, vce="hc1", **kw)
    assert explicit.se == r.se


def test_rdrandinf_tsls_vce_is_honoured() -> None:
    """HC2 and HC3 have no rdlocrand or ``ivregress`` counterpart at
    ``p = 0``; they are checked against what the leverage corrections
    imply when every leverage lies in (0, 1): HC0 < HC2 < HC3, and HC1 is
    HC0 scaled by ``sqrt(n / (n - 2))`` with the 131 rows of the window.
    """
    kw = dict(
        y="y",
        x="x",
        c=0,
        wl=-0.3,
        wr=0.3,
        fuzzy="d",
        fuzzy_stat="tsls",
        n_perms=10,
    )
    df = _fuzzy()
    se = {
        v: float(sp.rdrandinf(df, vce=v, **kw).se) for v in ("hc0", "hc1", "hc2", "hc3")
    }
    assert se["hc0"] < se["hc2"] < se["hc3"]
    assert se["hc0"] < se["hc1"] < se["hc3"]
    np.testing.assert_allclose(se["hc1"] / se["hc0"], np.sqrt(131 / 129), rtol=1e-12)


# --------------------------------------------------------------------- #
# A3: windows on a score with ties
# --------------------------------------------------------------------- #


def _windows(df: pd.DataFrame, **kw) -> list[tuple[float, float, int, int]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = sp.rdwinselect(df, x="x", c=0.0, **kw)
    return [
        (float(a), float(b), int(nl), int(nr))
        for a, b, nl, nr in zip(
            tab.window_left, tab.window_right, tab.n_left, tab.n_right
        )
    ]


def test_first_window_with_ties() -> None:
    """Stata rdlocrand 3.0: ``rdwinselect x, nwindows(1) obsmin(k)`` for
    ``k = 1..24``; column 4 of ``r(results)`` (observations at or above
    the cutoff).

    The tie runs to the right end at 1, 4, 6, 8, 11, 14, 15, 16, 19, 21,
    28, 34. The window ends with the run holding the k-th observation when
    that observation opens the run or the run alone has k observations
    (k = 3), and with the next run otherwise (k = 5 gives 6, not 4).
    """
    df = _ties_mix()
    ref = [1, 4, 4, 6, 6, 8, 8, 11, 11, 14, 14, 14,
           15, 15, 15, 16, 19, 21, 21, 21, 28, 28, 34, 34]  # fmt: skip
    got = [_windows(df, nwindows=1, obsmin=k)[0][3] for k in range(1, 25)]
    assert got == ref


@pytest.mark.parametrize(
    "kw,ref",
    [
        (dict(obsmin=1, wobs=3), [1, 4, 8, 11, 14, 19, 28, 34]),
        (dict(obsmin=5, wobs=7), [6, 15, 28, 39, 46, 58, 72, 80]),
        (dict(obsmin=10, wobs=5), [14, 21, 28, 34, 39, 44, 52, 58]),
    ],
)
def test_asymmetric_windows_with_ties(kw: dict, ref: list[int]) -> None:
    """Stata: ``rdwinselect x, nwindows(8) obsmin() wobs() wasymmetric``;
    column 4 of ``r(results)``.
    """
    got = [w[3] for w in _windows(_ties_mix(), nwindows=8, wasymmetric=True, **kw)]
    assert got == ref


# Stata: rdwinselect x, nwindows(8) <options>; r(wlist_left),
# r(wlist_right) and columns 3-4 of r(results).
_STATA_WINDOWS = {
    "obsmin(1) wobs(1)": (
        dict(obsmin=1, wobs=1),
        [(-1.25, 1.25, 1, 6), (-2.25, 2.25, 2, 7), (-3.25, 3.25, 3, 13),
         (-5.0, 5.0, 4, 20), (-6.0, 6.0, 5, 24), (-7.0, 7.0, 6, 30),
         (-8.0, 8.0, 7, 33), (-10.0, 10.0, 9, 38)],
    ),
    "obsmin(3) wobs(1)": (
        dict(obsmin=3, wobs=1),
        [(-3.25, 3.25, 3, 13), (-4.25, 4.25, 4, 17), (-6.0, 6.0, 5, 24),
         (-7.0, 7.0, 6, 30), (-8.0, 8.0, 7, 33), (-9.0, 9.0, 8, 34),
         (-10.0, 10.0, 9, 38), (-11.0, 11.0, 10, 40)],
    ),
    "obsmin(2) wobs(3)": (
        dict(obsmin=2, wobs=3),
        [(-2.25, 2.25, 2, 7), (-5.25, 5.25, 5, 20), (-8.25, 8.25, 8, 33),
         (-11.25, 11.25, 11, 40), (-14.25, 14.25, 14, 44),
         (-17.25, 17.25, 17, 53), (-20.25, 20.25, 20, 58),
         (-23.25, 23.25, 23, 72)],
    ),
    "obsmin(1) wobs(1) wasymmetric": (
        dict(obsmin=1, wobs=1, wasymmetric=True),
        [(-1.25, 1.0, 1, 6), (-2.25, 2.0, 2, 7), (-3.25, 3.0, 3, 13),
         (-4.25, 4.0, 4, 17), (-5.25, 5.0, 5, 20), (-6.25, 6.0, 6, 24),
         (-7.25, 7.0, 7, 30), (-8.25, 8.0, 8, 33)],
    ),
    "obsmin(4) wobs(3) wasymmetric": (
        dict(obsmin=4, wobs=3, wasymmetric=True),
        [(-4.25, 1.0, 4, 6), (-7.25, 3.0, 7, 13), (-10.25, 4.0, 10, 17),
         (-13.25, 5.0, 13, 20), (-16.25, 6.0, 16, 24), (-19.25, 7.0, 19, 30),
         (-22.25, 8.0, 22, 33), (-25.25, 10.0, 25, 38)],
    ),
    # The left side has 30 rows: it runs out at the fifth window and stays
    # there while the right side keeps growing.
    "wasymmetric": (
        dict(wasymmetric=True),
        [(-10.25, 4.0, 10, 17), (-15.25, 7.0, 15, 30), (-20.25, 10.0, 20, 38),
         (-25.25, 13.0, 25, 43), (-30.25, 15.0, 30, 50), (-30.25, 19.0, 30, 56),
         (-30.25, 22.0, 30, 66), (-30.25, 23.0, 30, 72)],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_STATA_WINDOWS))
def test_windows_with_ties_match_rdlocrand(case: str) -> None:
    """Stata rdlocrand 3.0 on the tie-run score, option string = ``case``.

    In the symmetric sequences the window jumps from 3.25 to 5.0 (and from
    8.0 to 10.0) although 4.25 would already add an observation on each
    side: rdlocrand's position on the right-hand side has moved past the
    run that the previous window ended in.
    """
    kw, ref = _STATA_WINDOWS[case]
    assert _windows(_ties(), nwindows=8, **kw) == ref


def test_windows_without_ties_are_the_kth_observation() -> None:
    """Without ties the rule is the textbook one: the first window holds
    ``obsmin`` observations on the binding side, each step adds ``wobs``.
    """
    rng = np.random.default_rng(20261206)
    x = np.r_[-rng.uniform(0.001, 1, 150), rng.uniform(0.001, 1, 150)]
    df = pd.DataFrame({"x": x})
    dist_l, dist_r = np.sort(-x[x < 0]), np.sort(x[x >= 0])
    w = max(dist_l[9], dist_r[9])
    expect = []
    for _ in range(5):
        expect.append(w)
        w = max(
            dist_l[np.searchsorted(dist_l, w, side="right") + 4],
            dist_r[np.searchsorted(dist_r, w, side="right") + 4],
        )
    got = [b for _, b, _, _ in _windows(df, nwindows=5)]
    np.testing.assert_allclose(got, expect, rtol=0, atol=0)


# --------------------------------------------------------------------- #
# C1: rdplot(support=)
# --------------------------------------------------------------------- #

# R: r <- rdplot(d$y, d$x, hide=TRUE, ...) on the heavy-tailed sample,
# whose score runs from -6.11941885217 to 5.81405383613.


def _plot(**kw) -> dict:
    df = _heavy_tails()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rdplot_numbers(df.y.to_numpy(), df.x.to_numpy(), **kw)


def test_rdplot_support_extends_the_bins() -> None:
    """R: ``rdplot(..., support=c(-5, 6))``: ``J = (9, 49)`` (47 without),
    last bin ends at ``5.87755102041 = 48 * 6 / 49``; the polynomial is
    drawn to 6 and its coefficients are those of the plain call.
    """
    base, sup = _plot(), _plot(support=(-5, 6))
    assert base["J"] == (9, 47)
    assert sup["J"] == (9, 49)
    assert sup["J_IMSE"] == (26, 47)
    vb = sup["vars_bins"]
    np.testing.assert_allclose(vb["rdplot_min_bin"][0], -6.11941885217, rtol=RTOL)
    np.testing.assert_allclose(vb["rdplot_max_bin"][-1], 5.87755102041, rtol=RTOL)
    assert int(vb["rdplot_N"].sum()) == 1000
    # Same uniform-kernel fit on the same rows; only the span used to scale
    # the design differs, so the coefficients agree to rounding.
    np.testing.assert_allclose(sup["coef"], base["coef"], rtol=1e-12)
    np.testing.assert_allclose(sup["vars_poly"]["rdplot_x"].max(), 6.0)
    # R: vars_poly$rdplot_y[1000] = 2.23921908117 (the fit extrapolated to 6)
    np.testing.assert_allclose(
        sup["vars_poly"]["rdplot_y"][-1], 2.23921908117, rtol=RTOL
    )


def test_rdplot_support_with_fixed_bins_gives_even_widths() -> None:
    """R: ``rdplot(..., nbins=c(20, 20), support=c(-5, 6))``: 25 non-empty
    bins, the last ending at 6. The right-hand bins are 6 / 20 wide.
    """
    out = _plot(nbins=(20, 20), support=(-5, 6))
    vb = out["vars_bins"]
    assert out["J"] == (20, 20)
    assert len(vb["rdplot_N"]) == 25
    np.testing.assert_allclose(vb["rdplot_max_bin"][-1], 6.0, rtol=RTOL)
    right = vb["rdplot_min_bin"] >= 0
    np.testing.assert_allclose(
        vb["rdplot_max_bin"][right] - vb["rdplot_min_bin"][right], 0.3, rtol=1e-12
    )
    assert out["support"] == (pytest.approx(-6.11941885217, rel=RTOL), 6.0)


def test_rdplot_support_inside_the_data_is_ignored() -> None:
    """R: ``rdplot(..., support=c(-0.5, 0.5))`` returns the plain result."""
    base, inside = _plot(), _plot(support=(-0.5, 0.5))
    assert inside["J"] == base["J"]
    np.testing.assert_array_equal(
        inside["vars_bins"]["rdplot_mean_y"], base["vars_bins"]["rdplot_mean_y"]
    )
    np.testing.assert_array_equal(
        inside["vars_poly"]["rdplot_y"], base["vars_poly"]["rdplot_y"]
    )


def test_rdplot_support_with_a_kernel_changes_the_fit() -> None:
    """R: ``rdplot(..., kernel="triangular", support=c(-7, 6))``:
    ``J = (10, 49)`` and ``coef[1, ] = (0.110036721879, 0.921153410048)``.
    The triangular weights are taken over the extended span.
    """
    out = _plot(kernel="triangular", support=(-7, 6))
    assert out["J"] == (10, 49)
    np.testing.assert_allclose(
        out["coef"][0], [0.110036721879, 0.921153410048], rtol=RTOL
    )


def test_rdplot_support_is_validated_and_reaches_sp_rdplot() -> None:
    with pytest.raises(MethodIncompatibility):
        _plot(support=(1,))
    with pytest.raises(MethodIncompatibility):
        _plot(support=(3, -3))
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, _ = sp.rdplot(
            _heavy_tails(), y="y", x="x", nbins=(20, 20), support=(-5, 6)
        )
    try:
        assert fig.rdplot_data["J"] == (20, 20)
        assert fig.rdplot_data["support"][1] == 6.0
    finally:
        plt.close(fig)


# --------------------------------------------------------------------- #
# C5 / C4: interface
# --------------------------------------------------------------------- #


def test_rdrandinf_refuses_a_nested_ci_argument() -> None:
    """rdlocrand writes ``ci(alpha tlist)``; here the level is ``alpha=``."""
    df = _fuzzy()
    grid = np.arange(-1.0, 1.01, 0.5)
    with pytest.raises(MethodIncompatibility, match="flat sequence"):
        sp.rdrandinf(df, y="y", x="x", wl=-0.3, wr=0.3, ci=(0.05, grid), n_perms=10)
    r = sp.rdrandinf(df, y="y", x="x", wl=-0.3, wr=0.3, ci=grid, alpha=0.05, n_perms=50)
    assert np.isfinite(r.estimate)


def test_rdmc_rows_name_conventional_and_robust_fields() -> None:
    rng = np.random.default_rng(20261207)
    n = 1200
    cut = rng.choice([30.0, 60.0], n)
    x = cut + rng.uniform(-20, 20, n)
    y = 1 + 0.02 * x + 2.0 * (x >= cut) + rng.normal(0, 1, n)
    df = pd.DataFrame({"y": y, "x": x, "cut": cut})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.rdmc(df, y="y", x="x", cutoff_var="cut")
    for row in res.cutoff_results:
        assert row["inference"] == "robust"
        # The legacy fields keep their values: conventional point estimate,
        # robust standard error and interval.
        assert row["estimate"] == row["estimate_conventional"]
        with pytest.warns(DeprecationWarning, match="se_robust"):
            legacy_se = row["se"]
        assert legacy_se == row["se_robust"]
        assert row["ci_robust"] == (row["ci_lower"], row["ci_upper"])
        # Each named pair is coherent: an interval centred on its estimate.
        lo, hi = row["ci_robust"]
        np.testing.assert_allclose((lo + hi) / 2, row["estimate_robust"], rtol=1e-12)
        lo, hi = row["ci_conventional"]
        np.testing.assert_allclose(
            (lo + hi) / 2, row["estimate_conventional"], rtol=1e-12
        )
        np.testing.assert_allclose(
            (hi - lo) / 2, 1.959963984540054 * row["se_conventional"], rtol=1e-12
        )


def test_rdrobust_headline_is_the_bias_corrected_estimate() -> None:
    """``.estimate`` is the robust row; the conventional one is in
    ``model_info['conventional']`` (R 4.0.0 on the small sample:
    ``coef = 0.723297485378, 0.579941642249``).
    """
    _, small = _mass_and_small()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.rdrobust(small, y="y", x="x", manipulation_test=False)
    np.testing.assert_allclose(fit.estimate, 0.579941642249, rtol=RTOL)
    np.testing.assert_allclose(
        fit.model_info["conventional"]["estimate"], 0.723297485378, rtol=RTOL
    )
    assert fit.estimate == fit.model_info["robust"]["estimate"]
