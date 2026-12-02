"""``sp.panel_fgls`` against Stata 18 ``xtgls``.

Written for the defects found while replicating Cameron and Trivedi,
*Microeconometrics Using Stata*, section 8.10 (``mus209cigar``):

* ``panels="correlated"`` was fitted as ``"heteroskedastic"``;
* with AR(1) errors the panel variances came from the untransformed OLS
  residuals instead of the Prais-Winsten-transformed ones;
* ``corr="ar1"`` / ``corr="psar1"`` were named the wrong way round;
* ``panels=`` / ``corr=`` accepted any string;
* rho was not reported.

Every reference number below is Stata 18 MP output on the same data. The
synthetic panels are built by :func:`_make_panel` and rounded to six
decimals, so the CSV Stata read holds exactly the doubles used here::

    import delimited "fgls_<name>.csv", clear asdouble
    xtset id t
    xtgls y x1 x2, panels(<iid|hetero|corr>) corr(<indep|ar1|psar1>) [igls]
    file write ... %24.16e (_b[x1]) (_se[x1]) ... `e(rho)'

Each tuple is ``([b_x1, b_x2, b_cons], [se_x1, se_x2, se_cons])``.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

RTOL = 1e-9  # two-step estimates: closed form, agreement is at 1e-13
RTOL_IGLS = 1e-6  # iterated: Stata stops at its own tolerance(1e-7)
NAMES = ["x1", "x2", "_cons"]


def _make_panel(n_units=5, n_periods=24, seed=20261202, explosive=False):
    """AR(1) errors with a common shock and panel-specific scales."""
    rng = np.random.default_rng(seed)
    rows = []
    common = rng.standard_normal(n_periods)
    for i in range(n_units):
        scale = 0.5 + 0.4 * i
        u = np.zeros(n_periods)
        prev = 0.0
        for t in range(n_periods):
            shock = scale * (0.6 * common[t] + rng.standard_normal())
            prev = (0.3 + 0.1 * i) * prev + shock
            u[t] = prev
        if explosive and i == 1:
            u = u + 0.05 * 1.25 ** np.arange(n_periods)
        x1 = rng.standard_normal(n_periods) + 0.05 * np.arange(n_periods)
        x2 = rng.standard_normal(n_periods)
        y = 1.0 + 2.0 * x1 - 1.0 * x2 + u
        for t in range(n_periods):
            rows.append((i + 1, 2001 + t, y[t], x1[t], x2[t]))
    df = pd.DataFrame(rows, columns=["id", "t", "y", "x1", "x2"])
    return df.round({"y": 6, "x1": 6, "x2": 6})


@pytest.fixture(scope="module")
def bal():
    """Balanced, 5 panels x 24 periods (fgls_bal.csv)."""
    return _make_panel()


@pytest.fixture(scope="module")
def expl():
    """As ``bal`` but panel 2 has an explosive error, rho_2 = 1.208."""
    return _make_panel(explosive=True)


@pytest.fixture(scope="module")
def unb():
    """Unbalanced without gaps: panel i starts 2(i-1) periods late."""
    u = _make_panel(n_units=6, seed=7)
    return u[u["t"] >= 2001 + 2 * (u["id"] - 1)].reset_index(drop=True)


def _fit(df, panels, corr, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        return sp.panel_fgls(
            df, "y", ["x1", "x2"], id="id", time="t", panels=panels, corr=corr, **kw
        )


def _check(res, ref, names=NAMES, rtol=RTOL):
    b, se = ref
    np.testing.assert_allclose(res.params[names].to_numpy(), b, rtol=rtol)
    np.testing.assert_allclose(res.std_errors[names].to_numpy(), se, rtol=rtol)


# Stata 18 MP reference values (see module docstring) ----------------------

_BAL = {
    ("homoskedastic", "independent"): (
        [1.8046467054358364, -1.1303642829907412, 0.37889505785174427],
        [0.18827883893432415, 0.20549743405918716, 0.22562405129827418],
    ),
    ("homoskedastic", "ar1"): (
        [1.7488332350081703, -1.1941054352937857, 0.5632080730409856],
        [0.1196378940564662, 0.1333494996846982, 0.3461063949450562],
    ),
    ("homoskedastic", "psar1"): (
        [1.7262759864734631, -1.169503097923957, 0.8235996464838689],
        [0.11500280500334827, 0.1287412380539226, 0.31659930534359076],
    ),
    ("heteroskedastic", "independent"): (
        [1.82442960022432, -1.1342141002778552, 0.8595342718700276],
        [0.12059371989958746, 0.1380635038327587, 0.14667031067487485],
    ),
    ("heteroskedastic", "ar1"): (
        [1.8624723033179085, -1.2205378303722934, 0.9109021001460226],
        [0.0796581874387987, 0.09796607778552097, 0.2442718873691421],
    ),
    ("heteroskedastic", "psar1"): (
        [1.8674305771708368, -1.2096774670627843, 0.9056115186715954],
        [0.07803083890998608, 0.09657503543720744, 0.22696970123416368],
    ),
    ("correlated", "independent"): (
        [1.9255790926354606, -1.122573834358987, 0.8760294031335254],
        [0.11250108399393656, 0.1235462225929558, 0.17030575124073846],
    ),
    ("correlated", "ar1"): (
        [1.8335337457262209, -1.1742489287568425, 1.1222290024315411],
        [0.07217340348541162, 0.09065466003662465, 0.24434445717507536],
    ),
    ("correlated", "psar1"): (
        [1.8341473032962519, -1.1338226149381962, 1.0451590952894751],
        [0.06520768104382235, 0.08273096764393423, 0.19055549108542427],
    ),
}
_EXPL = {
    ("homoskedastic", "psar1"): (
        [1.7119632453596256, -1.1750930066347405, 0.7566057409563478],
        [0.10581252733561396, 0.12034768046649416, 0.3704560218842656],
    ),
    ("heteroskedastic", "psar1"): (
        [1.8292096298884364, -1.2068876361808951, 0.9710115744522667],
        [0.07835634964614482, 0.09592231233719767, 0.24762568884252545],
    ),
    ("correlated", "psar1"): (
        [1.795198847970978, -1.1437270339348926, 1.0462090490400073],
        [0.06433333950864806, 0.08190572094571676, 0.24886010325672836],
    ),
}
_UNB = {
    ("homoskedastic", "ar1"): (
        [1.9963675769390434, -1.0022095277889471, -0.6496103523716843],
        [0.11881332038719356, 0.14850757899122938, 0.4686053908725983],
    ),
    ("homoskedastic", "psar1"): (
        [2.0041130477866904, -1.0210533900968304, -0.3514543860992563],
        [0.11736072815544994, 0.14635465190030283, 0.4338828151098313],
    ),
    ("heteroskedastic", "ar1"): (
        [2.015743808697395, -1.0203149265683462, 0.22462409183230725],
        [0.08235466597104554, 0.10777129910002348, 0.3289009291534508],
    ),
    ("heteroskedastic", "psar1"): (
        [2.0251242871152195, -1.0392715402231918, 0.10397300518809893],
        [0.07444769097745191, 0.0984636898620316, 0.32542920262732017],
    ),
}
_BAL_IGLS = {
    ("heteroskedastic", "independent"): (
        [1.8730313986970895, -1.1596136401204542, 0.9516807963398295],
        [0.09126808194677972, 0.10684666409980166, 0.11056244125324131],
    ),
    ("heteroskedastic", "ar1"): (
        [1.8840039578020857, -1.2304927815810092, 0.947684299890478],
        [0.07207049570015824, 0.08999840595662444, 0.2211001050236572],
    ),
    ("heteroskedastic", "psar1"): (
        [1.8865283665533177, -1.2211553875735441, 0.9186401987011923],
        [0.07176443106266002, 0.08990751831990514, 0.21514352742155576],
    ),
    ("correlated", "independent"): (
        [1.8197256414371379, -1.213655682347215, 1.2685319781106459],
        [0.0645998673791495, 0.07568523397296979, 0.0774509146788914],
    ),
    ("correlated", "ar1"): (
        [1.8402411089332724, -1.1666226921483243, 1.236888647322699],
        [0.06137369951390419, 0.0786253283871453, 0.20760061388074583],
    ),
    ("correlated", "psar1"): (
        [1.8590006806346016, -1.1045478579694339, 1.0633261678164128],
        [0.060410695843331454, 0.07680413865914645, 0.18618048082628272],
    ),
}
_CIGAR = {
    ("homoskedastic", "independent"): (
        [
            -0.583460351695976,
            0.36543047987169075,
            -0.027154541058507675,
            -0.033177915687922166,
            6.9299384011201255,
        ],
        [
            0.1278772271509393,
            0.048148133043306694,
            0.12697544273395767,
            0.0038977502529933196,
            0.35009036291742784,
        ],
    ),
    ("homoskedastic", "ar1"): (
        [
            -0.2635938185927724,
            0.39735799346158274,
            0.07044815534889182,
            -0.03770980139549884,
            5.0999363158392725,
        ],
        [
            0.04888575643313957,
            0.09434133971564285,
            0.05857457741762539,
            0.007311066772918555,
            0.4136473710629124,
        ],
    ),
    ("homoskedastic", "psar1"): (
        [
            -0.2721681635158646,
            0.5056862422193547,
            0.07945632962875493,
            -0.04695399109861498,
            4.843786678283095,
        ],
        [
            0.048850030265427606,
            0.08843424805126883,
            0.05838440426956018,
            0.006983240826352747,
            0.37979847912952985,
        ],
    ),
    ("heteroskedastic", "independent"): (
        [
            -0.34979499740290976,
            0.28022647891691577,
            -0.19075245548549447,
            -0.02443662353422482,
            6.646132564271284,
        ],
        [
            0.10434001918763053,
            0.03862414165390119,
            0.1055869329680752,
            0.0031083346042794476,
            0.26001139482210806,
        ],
    ),
    ("heteroskedastic", "ar1"): (
        [
            -0.28130109463386077,
            0.4078525838046829,
            0.07433700426355472,
            -0.03595411547254734,
            4.933120047619241,
        ],
        [
            0.038763623579804514,
            0.08218346385951218,
            0.04584579045473205,
            0.00636572433323299,
            0.3441323322054574,
        ],
    ),
    ("heteroskedastic", "psar1"): (
        [
            -0.27726523885184307,
            0.46136729099177387,
            0.0705779775173454,
            -0.04061906751371325,
            4.803149791277974,
        ],
        [
            0.03741876214927872,
            0.07956004042141619,
            0.04486919207862392,
            0.006269407866229676,
            0.3230597200915343,
        ],
    ),
    ("correlated", "independent"): (
        [
            -0.5494120041404571,
            0.3593483604888945,
            -0.03677591076680642,
            -0.032839922730024895,
            6.8428787206783,
        ],
        [
            0.01889887955571564,
            0.0168298998164926,
            0.020366520051161848,
            0.0014382480862947617,
            0.09857869391915801,
        ],
    ),
    ("correlated", "ar1"): (
        [
            -0.329505586587584,
            0.4067698807793292,
            0.036326801340766934,
            -0.03668131386031348,
            5.392760977485693,
        ],
        [
            0.025845886416700325,
            0.08003355324336761,
            0.0337802662742602,
            0.006447917133501503,
            0.3611838358206569,
        ],
    ),
    ("correlated", "psar1"): (
        [
            -0.3260682913541615,
            0.4646236449087837,
            0.01747587308908294,
            -0.039766572287890156,
            5.157994373905922,
        ],
        [
            0.021821410226612638,
            0.06451485717657096,
            0.02749632595741672,
            0.005243142733039489,
            0.27530018234441694,
        ],
    ),
}
RHO = {
    "bal_ar1": [0.5776270903283637],
    "bal_psar1": [
        0.6583652407064381,
        0.3724732250595348,
        0.5863686704485848,
        0.4441901804366266,
        0.8267381349906345,
    ],
    "expl_psar1": [
        0.5114735329323121,
        1.208439892000349,
        0.6072928557796312,
        0.4501565554960166,
        0.8260775801314719,
    ],
    "unb_ar1": [0.7199230035164148],
}


# -- balanced panel: all nine structures -----------------------------------


@pytest.mark.parametrize("panels,corr", list(_BAL))
def test_two_step_matches_xtgls(bal, panels, corr):
    """``xtgls y x1 x2, panels() corr()``, coefficients and SEs."""
    _check(_fit(bal, panels, corr), _BAL[(panels, corr)])


def test_fixture_is_the_data_stata_read(bal):
    """Pooled OLS is ``panels(iid) corr(indep)``; guards the generator."""
    X = np.column_stack([bal["x1"], bal["x2"], np.ones(len(bal))])
    beta = np.linalg.lstsq(X, bal["y"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(
        beta, _BAL[("homoskedastic", "independent")][0], rtol=1e-10
    )


@pytest.mark.parametrize("panels,corr", list(_BAL_IGLS))
def test_igls_matches_xtgls_igls(bal, panels, corr):
    """``xtgls ..., igls``: Sigma iterated, rho held at its OLS value."""
    res = _fit(bal, panels, corr, igls=True, tol=1e-10, maxiter=500)
    assert res.model_info["converged"] is True
    _check(res, _BAL_IGLS[(panels, corr)], rtol=RTOL_IGLS)


# -- naming and rho ---------------------------------------------------------


def test_ar1_is_the_common_rho(bal):
    """Stata ``corr(ar1)``: one rho, ``e(rho)`` a scalar."""
    res = _fit(bal, "homoskedastic", "ar1")
    rho = res.model_info["rho"]
    assert isinstance(rho, float)
    assert rho == pytest.approx(RHO["bal_ar1"][0], rel=1e-12)


def test_psar1_is_panel_specific(bal):
    """Stata ``corr(psar1)``: ``e(rho)`` lists one value per panel."""
    res = _fit(bal, "homoskedastic", "psar1")
    rho = res.model_info["rho"]
    assert list(rho) == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(list(rho.values()), RHO["bal_psar1"], rtol=1e-12)


def test_common_rho_is_the_mean_of_panel_rhos_when_balanced(bal):
    common = _fit(bal, "heteroskedastic", "ar1").model_info["rho"]
    each = _fit(bal, "heteroskedastic", "psar1").model_info["rho"]
    assert common == pytest.approx(np.mean(list(each.values())), rel=1e-12)


def test_independent_reports_no_rho(bal):
    assert _fit(bal, "heteroskedastic", "independent").model_info["rho"] is None


def test_stata_abbreviations_are_the_same_estimator(bal):
    """``iid`` / ``hetero`` are aliases, not different models."""
    for alias, full in [("iid", "homoskedastic"), ("hetero", "heteroskedastic")]:
        a = _fit(bal, alias, "ar1")
        b = _fit(bal, full, "ar1")
        np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())
        assert a.model_info["panels"] == full


# -- |rho_i| > 1: Stata drops that panel's first observation ----------------


@pytest.mark.parametrize("panels,corr", list(_EXPL))
def test_explosive_panel_matches_xtgls(expl, panels, corr):
    res = _fit(expl, panels, corr)
    _check(res, _EXPL[(panels, corr)])
    np.testing.assert_allclose(
        list(res.model_info["rho"].values()), RHO["expl_psar1"], rtol=1e-12
    )
    assert res.model_info["n_dropped_first_obs"] == 1


def test_explosive_panel_warns(expl):
    with pytest.warns(AssumptionWarning, match=r"\|rho\| > 1"):
        sp.panel_fgls(expl, "y", ["x1", "x2"], id="id", time="t", corr="psar1")


# -- unbalanced panels ------------------------------------------------------


@pytest.mark.parametrize("panels,corr", list(_UNB))
def test_unbalanced_matches_xtgls(unb, panels, corr):
    _check(_fit(unb, panels, corr), _UNB[(panels, corr)])


def test_unbalanced_common_rho_is_weighted_by_panel_length(unb):
    res = _fit(unb, "homoskedastic", "ar1")
    assert res.model_info["rho"] == pytest.approx(RHO["unb_ar1"][0], rel=1e-12)
    each = _fit(unb, "homoskedastic", "psar1").model_info["rho"]
    t_i = unb.groupby("id").size()
    weighted = sum(each[i] * t_i[i] for i in each) / t_i.sum()
    assert res.model_info["rho"] == pytest.approx(weighted, rel=1e-12)


def test_correlated_refuses_an_unbalanced_panel(unb):
    """Stata: ``xtgls ..., panels(correlated)`` exits with r(459)."""
    with pytest.raises(MethodIncompatibility, match="balanced"):
        _fit(unb, "correlated", "independent")


# -- refusals ---------------------------------------------------------------


def test_unknown_panels_is_refused(bal):
    with pytest.raises(MethodIncompatibility, match="panels='nonsense'") as exc:
        _fit(bal, "nonsense", "independent")
    assert "correlated" in exc.value.recovery_hint
    assert isinstance(exc.value, ValueError)


def test_unknown_corr_is_refused(bal):
    with pytest.raises(MethodIncompatibility, match="corr='nonsense'") as exc:
        _fit(bal, "heteroskedastic", "nonsense")
    assert "psar1" in exc.value.recovery_hint


def test_unequal_spacing_warns_under_ar1(bal):
    """Stata needs ``force`` here; we proceed the same way, and say so."""
    gappy = bal[bal["t"] != 2010]
    with pytest.warns(AssumptionWarning, match="not equally spaced"):
        sp.panel_fgls(gappy, "y", ["x1", "x2"], id="id", time="t", corr="ar1")


def test_singular_sigma_warns(bal):
    """Fewer periods than panels: the Parks covariance is singular."""
    short = bal[bal["t"] <= 2004]
    with pytest.warns(AssumptionWarning, match="singular"):
        sp.panel_fgls(short, "y", ["x1", "x2"], id="id", time="t", panels="correlated")


# -- the book's example -----------------------------------------------------

_CIGAR_PATH = pathlib.Path.home() / ".cache" / "mus2-data" / "mus209cigar.dta"
_CIGAR_X = ["lnp", "lny", "lnpmin", "year", "_cons"]


@pytest.fixture(scope="module")
def cigar():
    if not _CIGAR_PATH.exists():
        pytest.skip("mus209cigar.dta not in ~/.cache/mus2-data")
    df = pd.read_stata(_CIGAR_PATH, convert_categoricals=False, convert_dates=False)
    return df.astype(float)


@pytest.mark.parametrize("panels,corr", list(_CIGAR))
def test_cigar_matches_xtgls(cigar, panels, corr):
    """``xtgls lnc lnp lny lnpmin year, panels() corr()`` on mus209cigar.

    Panel 3 has rho = 1.0996 under ``corr(psar1)``. Tolerance 1e-8: the
    variables are stored as float and ``year`` is nearly collinear with the
    constant, which costs a few digits in both programs.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        res = sp.panel_fgls(
            cigar,
            "lnc",
            _CIGAR_X[:-1],
            id="state",
            time="year",
            panels=panels,
            corr=corr,
        )
    _check(res, _CIGAR[(panels, corr)], names=_CIGAR_X, rtol=1e-8)
