"""Dynamic random-effects probit and RE robust SEs against Stata 18.

Two findings from textbook replications (batch 6, 2026-12-09).

**Dynamic RE probit did not converge** (Jones, Rice, Bago d'Uva and Balia,
*Applied Health Economics*, 2nd ed., ch. 9). ``sp.panel_probit`` on the
BHPS panel with the lagged outcome ``hprobt_1`` stopped after 200 Newton
iterations at log likelihood -14531.57; Stata's ``xtprobit y $xvard,
intp(24)`` reaches -14391.137 in five. The Newton iteration started from the
pooled probit with ``sigma_u = 1``; the first step landed on the ridge
between state dependence and ``sigma_u`` where the likelihood is convex in
one direction, and the fallback (the gradient cut to unit length) crawled.
Now the start is Stata's (pooled coefficients, ``rho`` stepped through 0.1,
0.2, ... while the likelihood rises) and a non-concave Hessian gets an
eigenvalue-modified Newton step.

**Robust SEs at 12 nodes** (Cameron and Trivedi, *Microeconometrics Using
Stata*, 2nd ed., sec. 22.4). ``xtlogit, re vce(robust)`` differs from
``sp.panel_logit(method="re", robust="robust")`` by up to 2.2e-4 (2.3e-3 for
``lnsig2u``) while the model-based SEs agree to 4e-7. Not a StatsPAI error:
Stata's ``_xt_robust.ado`` recomputes the variance with ``melogit ... ,
from(b) iter(0) vce(robust)`` (``meprobit`` for ``xtprobit``), and that
command's quadrature Hessian is not the one behind ``xtlogit``'s own
model-based SEs (``melogit, iter(0) vce(oim)`` differs from ``xtlogit, re``
by 1.1e-4 in the ``lcoins`` SE on the same estimates). The gap is
quadrature error and closes with more nodes: 9.6e-6 at 24, 7.7e-7 at 48.

Reference numbers, Stata 18.0 MP:

* synthetic panel (``_synthetic_panel``, written with ``%.17g`` and read
  with ``import delimited ..., asdouble``)::

      xtset id t
      xtprobit y ylag x1 d1 age age2 age3, re nrtolerance(1e-12) ///
          ltolerance(1e-13) tolerance(1e-13)

  Stata's log: pooled ``Log likelihood = -3369.8999``; ``rho = 0.1``
  -3352.5256, ``rho = 0.2`` -3358.1643; Newton from ``rho = 0.1``.
* BHPS (``AHE_2ed_Ch_2.dta``; sample of ``ahe_panel.py`` in the book's
  replication repository)::

      xtprobit y $xvard, intp(24)                              // bhps_dyn
      xtprobit y $xvardb if allwavesm==1 & armed!=1, intp(24)  // bhps_dyn_bal

  ``$xvardb`` is ``$xvard`` without ``armed`` (it predicts failure in the
  balanced panel).
* RAND HIE (``mus218rhie.dta``)::

      xtlogit dmdu $x, re intp(24) vce(robust)                 // rhie_q24
      xtlogit dmdu $x, re intp(48) vce(robust)                 // rhie_q48
"""

import importlib
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

rq = importlib.import_module("statspai.panel._re_quadrature")


# ── the modified Newton step ─────────────────────────────────────────────


def test_ascent_direction_is_newton_where_concave():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 5))
    H = -(a @ a.T + 5 * np.eye(5))
    g = rng.standard_normal(5)
    np.testing.assert_allclose(
        rq._ascent_direction(H, g), np.linalg.solve(-H, g), rtol=1e-12
    )


def test_ascent_direction_flips_negative_curvature():
    """Diagonal H: the step is g_i / |H_ii| along every coordinate."""
    H = np.diag([-2.0, 3.0, -0.5])
    g = np.array([1.0, 1.0, -2.0])
    np.testing.assert_allclose(
        rq._ascent_direction(H, g), g / np.abs(np.diag(H)), rtol=1e-12
    )


def test_ascent_direction_ascends_on_indefinite_hessian():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    H = q @ np.diag([-5.0, -1.0, -0.2, 0.3, 2.0, -40.0]) @ q.T
    for _ in range(20):
        g = rng.standard_normal(6)
        d = rq._ascent_direction(H, g)
        assert float(g @ d) > 0.0  # an ascent direction for every gradient


# ── synthetic dynamic panel ──────────────────────────────────────────────


def _synthetic_panel() -> pd.DataFrame:
    """Dynamic probit: 1000 people, 8 periods, initial condition on alpha."""
    n, t_len = 1000, 8
    rng = np.random.default_rng(2)
    alpha = rng.standard_normal(n)
    age0 = rng.integers(18, 80, n)
    d1 = (rng.random(n) < 0.3).astype(float)
    yprev = (2.0 * alpha + rng.standard_normal(n) > 1.0).astype(float)
    frames = []
    for t in range(t_len):
        age = age0 + t
        x1 = rng.standard_normal(n)
        eta = -1.0 + yprev + 0.3 * x1 - 0.4 * d1 + 0.02 * (age - 50) + alpha
        y = (eta + rng.standard_normal(n) > 0).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "id": np.arange(1, n + 1),
                    "t": t + 1,
                    "y": y,
                    "ylag": yprev,
                    "x1": x1,
                    "d1": d1,
                    "age": age.astype(float),
                    "age2": age**2 / 100,
                    "age3": age**3 / 10000,
                }
            )
        )
        yprev = y
    return pd.concat(frames, ignore_index=True)


_SYN_X = ["ylag", "x1", "d1", "age", "age2", "age3"]
_SYN_TIGHT = {  # term: (b, se)
    "ylag": (1.143469309116362, 0.05985716640732621),
    "x1": (0.31911601003079054, 0.021254458566000507),
    "d1": (-0.313022797907766, 0.07991105730370486),
    "age": (-0.04281838950695601, 0.04632247242901183),
    "age2": (0.10335244524554286, 0.09268742157822024),
    "age3": (-0.057503142348579214, 0.058239482145714644),
    "_cons": (-0.8253519407574553, 0.7192921189813812),
    "lnsig2u": (-0.1864870474493595, 0.1301457605855614),
}
_SYN_LL = -3286.525770518253


@pytest.fixture(scope="module")
def syn() -> pd.DataFrame:
    return _synthetic_panel()


def _re_data(df, x, y="y", id_col="id"):
    X = np.column_stack([np.ones(len(df))] + [df[v].to_numpy(float) for v in x])
    codes, _ = pd.factorize(df[id_col], sort=True)
    return rq._REData(X, df[y].to_numpy(float), codes)


def _gaps(res, ref):
    """Largest coefficient gap (in units of max(|b|, se)) and SE gap (relative)."""
    mi = res.model_info
    b_gap, se_gap = 0.0, 0.0
    for name, (b, se) in ref.items():
        if name == "lnsig2u":
            ours_b, ours_se = mi["lnsig2u"], mi["se_lnsig2u"]
        else:
            ours_b, ours_se = res.params[name], res.std_errors[name]
        b_gap = max(b_gap, abs(float(ours_b) - b) / max(abs(b), se))
        se_gap = max(se_gap, abs(float(ours_se) - se) / se)
    return b_gap, se_gap


def test_start_is_statas_rho_search(syn):
    """Pooled probit, then rho = 0.1 (Stata's log: -3352.5256, 0.2 lower)."""
    d = _re_data(syn, _SYN_X)
    pooled = rq._re_start(d, "probit")
    ll_pooled = float(np.sum(rq._log_cdf(d.sign * (d.X @ pooled[:-1]), "probit")))
    assert ll_pooled == pytest.approx(-3369.8999, abs=1e-4)
    rule = rq._Rule(12)
    start = rq._rho_grid_start(pooled, d, rule, "probit", True)
    np.testing.assert_array_equal(start[:-1], pooled[:-1])
    assert start[-1] == pytest.approx(0.5 * np.log(0.1 / 0.9), rel=1e-14)
    probe = rq._Rule(12)
    rq._adapt_rule(start, d, probe, "probit", np.zeros(d.n_units), np.ones(d.n_units))
    assert rq._re_total_ll(start, d, probe, "probit") == pytest.approx(
        -3352.5256, abs=1e-4
    )


def test_dynamic_probit_matches_stata(syn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no convergence / quadrature warning
        res = sp.panel_probit(syn, "y", _SYN_X, id="id", time="t", method="re")
    assert res.model_info["converged"]
    b_gap, se_gap = _gaps(res, _SYN_TIGHT)
    # Where Stata stops re-adapting its nodes (test_book_mus_panel_binary's
    # module docstring) leaves a few 1e-7 here.
    assert b_gap < 2e-6
    assert se_gap < 2e-6
    assert res.model_info["log_likelihood"] == pytest.approx(_SYN_LL, abs=1e-5)


def test_converges_from_a_nonconcave_start(syn):
    """From a point where -H is not positive definite, to Stata's maximum."""
    d = _re_data(syn, _SYN_X)
    start = rq._re_start(d, "probit")
    start[1] *= 1.6  # ylag
    start[-1] = -0.5  # lnsig2u = -1
    rule = rq._Rule(12)
    rq._adapt_rule(start, d, rule, "probit", np.zeros(d.n_units), np.ones(d.n_units))
    _, _, H = rq._re_derivatives(start, d, rule, "probit")
    assert np.max(np.linalg.eigvalsh(H)) > 1.0  # the start is non-concave
    theta, ll, _, _, converged, _ = rq._maximise_re(
        d, 12, "probit", "mvaghermite", 30, 1e-8, start=start
    )
    assert converged
    assert ll == pytest.approx(_SYN_LL, abs=1e-5)
    assert theta[1] == pytest.approx(_SYN_TIGHT["ylag"][0], rel=1e-5)
    assert 2 * theta[-1] == pytest.approx(_SYN_TIGHT["lnsig2u"][0], abs=1e-5)


# ── the book: BHPS dynamic RE probit (Jones et al., ch. 9) ───────────────

_AHE = (
    Path(os.environ.get("AHE_CACHE") or Path.home() / ".cache" / "ahe-data")
    / "AHE_2ed_Ch_2.dta"
)
_XV = (
    "male widowed nvrmar divsep deghdeg hndalev ocse hhsize nch04 nch511 "
    "nch1218 age age2 age3 nonwhite prof mantech skillmn ptskill unskill armed"
).split()
_XVARD = ["hprobt_1"] + _XV + ["lninc"]
_XVARW = ["hprobt_1"] + _XV + ["lninc", "hprobt1", "mlninc"]

_BHPS = {
    "bhps_dyn": {
        "ll": -14391.1371138624,
        "n": 52904,
        "ref": {
            "hprobt_1": (1.06714875694737, 0.0353999693220597),
            "male": (0.00327368819785701, 0.033106781728163),
            "widowed": (-0.0815558572109149, 0.0543628139345176),
            "nvrmar": (0.100488433628825, 0.0501003061074787),
            "divsep": (0.162409237050482, 0.0535599987539001),
            "deghdeg": (-0.40879350251556, 0.0663184654495957),
            "hndalev": (-0.310357474937811, 0.048208429742266),
            "ocse": (-0.352360807496487, 0.0435072395641616),
            "hhsize": (-0.0124182683079239, 0.0169184110688182),
            "nch04": (-0.0886438568451707, 0.0384509588524976),
            "nch511": (-0.0404235347434008, 0.0287943727672361),
            "nch1218": (0.00127529416896857, 0.0330418691584051),
            "age": (0.0985132542281784, 0.0202051843740376),
            "age2": (-0.173166181597897, 0.0395942035263818),
            "age3": (0.113667435592899, 0.0242931700848285),
            "nonwhite": (0.454646958359948, 0.0723125361013002),
            "prof": (-0.565784851654346, 0.0912206356029925),
            "mantech": (-0.499202172454654, 0.0440075648664418),
            "skillmn": (-0.629874742712596, 0.0496825510109832),
            "ptskill": (-0.45568631945206, 0.049479213888503),
            "unskill": (-0.404698628763907, 0.0785978408355668),
            "armed": (-1.14673477127567, 0.744481228983445),
            "lninc": (-0.140828516600388, 0.0209300892503689),
            "_cons": (-2.0312819182096, 0.360055104454008),
            "lnsig2u": (-0.0422308088272462, 0.0688658986181454),
        },
    },
    "bhps_dyn_bal": {
        "ll": -11014.398125611,
        "n": 42475,
        "ref": {
            "hprobt_1": (0.932205201966219, 0.0385675392624936),
            "male": (-0.0413475123673215, 0.043191894694288),
            "widowed": (-0.162799606953794, 0.0702284824838413),
            "nvrmar": (0.129597801628666, 0.0628558335031307),
            "divsep": (0.135792822521364, 0.0663324492732188),
            "deghdeg": (-0.468550535794752, 0.0839029514016219),
            "hndalev": (-0.3140100783505, 0.0613701457757461),
            "ocse": (-0.375474004856202, 0.0559825588630208),
            "hhsize": (-0.0294795705575963, 0.0209504518407578),
            "nch04": (-0.104811942773254, 0.0456557642741287),
            "nch511": (-0.0859477976682658, 0.0354159928749268),
            "nch1218": (-0.00282053462560937, 0.039207848458507),
            "age": (0.120552988027244, 0.0265153862263438),
            "age2": (-0.225112283586561, 0.0525453122615293),
            "age3": (0.1480128173085, 0.0326803849477848),
            "nonwhite": (0.522013681042068, 0.109501539281344),
            "prof": (-0.632912676671549, 0.111434474782553),
            "mantech": (-0.500435845725004, 0.0516518304228515),
            "skillmn": (-0.613962987847566, 0.0585043168619188),
            "ptskill": (-0.468077634531437, 0.0586136921245155),
            "unskill": (-0.338726127181117, 0.089167923448054),
            "lninc": (-0.178038188153097, 0.02617210686168),
            "_cons": (-1.92748230604992, 0.46432532887057),
            "lnsig2u": (0.226205445267369, 0.0694092634400843),
        },
    },
    "bhps_wool": {
        "ll": -13548.2112426037,
        "n": 52873,
        "ref": {
            "hprobt_1": (0.6974312614761, 0.0309369995356757),
            "male": (0.0255973097624891, 0.0346093300356322),
            "widowed": (-0.132398131403476, 0.0569914890518131),
            "nvrmar": (0.078966257046221, 0.0519396930360799),
            "divsep": (0.105899672801307, 0.0558889752946337),
            "deghdeg": (-0.186232388263044, 0.0700717009983901),
            "hndalev": (-0.165395262999404, 0.0510582948565776),
            "ocse": (-0.194883148599527, 0.0454736257379746),
            "hhsize": (-0.00959424156769774, 0.0175606206790689),
            "nch04": (-0.0881622818719546, 0.0395568970233023),
            "nch511": (-0.0521964117274566, 0.0300720724671587),
            "nch1218": (-0.00180071476512625, 0.0342216825596281),
            "age": (0.11715140668474, 0.0211811686135625),
            "age2": (-0.21012531747774, 0.041490177429791),
            "age3": (0.133324733493443, 0.0254211987565248),
            "nonwhite": (0.303662319943195, 0.0756772834172814),
            "lninc": (-0.0190591117162556, 0.0270133207600773),
            "prof": (-0.519257478652221, 0.0952191682757688),
            "mantech": (-0.418869584139363, 0.0455480339299741),
            "skillmn": (-0.558578002181067, 0.0509710211578606),
            "ptskill": (-0.385737818812766, 0.0505055764406023),
            "unskill": (-0.317309482829871, 0.0807160017386336),
            "armed": (-1.12912950953558, 0.864424590887198),
            "hprobt1": (1.80431098509134, 0.056723106601756),
            "mlninc": (-0.295868818460067, 0.0451845147399735),
            "_cons": (-0.978959184404845, 0.441485274342873),
            "lnsig2u": (0.00310268132099857, 0.0548073187598183),
        },
    },
    "bhps_woolbal": {
        "ll": -10413.8468973615,
        "n": 42475,
        "ref": {
            "hprobt_1": (0.714883078750029, 0.0345073587477899),
            "male": (0.00784936636940856, 0.0410548346851525),
            "widowed": (-0.190040292703776, 0.0686975868511538),
            "nvrmar": (0.100070966872004, 0.0608057879168302),
            "divsep": (0.0685341123861824, 0.0651510676331001),
            "deghdeg": (-0.164973857886902, 0.0811772429404365),
            "hndalev": (-0.122353739805301, 0.0593798554697034),
            "ocse": (-0.172611948835245, 0.0533925099298348),
            "hhsize": (-0.0283824114124248, 0.0206536871811999),
            "nch04": (-0.103139060321768, 0.0451149801138571),
            "nch511": (-0.0911378396606548, 0.0351258291999334),
            "nch1218": (0.00284891878708341, 0.0388529899275685),
            "age": (0.135342496820441, 0.0258213471792746),
            "age2": (-0.256869956703966, 0.0511140174386767),
            "age3": (0.165090518804257, 0.0317192213919232),
            "nonwhite": (0.265425679856568, 0.103717724766514),
            "lninc": (-0.049226600117378, 0.0317063158705283),
            "prof": (-0.562998022636018, 0.11104848782663),
            "mantech": (-0.401594964102201, 0.0510138306240221),
            "skillmn": (-0.529027309072817, 0.0574009640069658),
            "ptskill": (-0.392143957515005, 0.0575671432882012),
            "unskill": (-0.263606428098619, 0.0884862672039302),
            "hprobt1": (1.85311722494229, 0.0664551150021881),
            "mlninc": (-0.333724796418614, 0.0543905772545241),
            "_cons": (-0.466725891778722, 0.536750017688125),
            "lnsig2u": (0.0239108011556412, 0.0611236962560087),
        },
    },
}


@pytest.fixture(scope="module")
def bhps() -> pd.DataFrame:
    """The opening block of the book's AHE_2ed_Ch_9.do (lagged hprob)."""
    if not _AHE.exists():
        pytest.skip(f"{_AHE} not available (Applied Health Economics data)")
    d = pd.read_stata(_AHE, convert_categoricals=False)
    d = d.sort_values(["pid", "wavenum"]).reset_index(drop=True)
    d["y"] = d["hllt"].replace({-9: np.nan, -1: np.nan, 2: 0})
    insamp = d[["y"] + _XV + ["lninc"]].notna().all(axis=1).astype(int)
    ti = insamp.groupby(d["pid"]).transform("sum")
    d["allwavesm"] = ((ti == 8) & (insamp == 1)).astype(int)
    g = d.groupby("pid")
    d["hprobt_1"] = g["y"].shift(1)
    # Wooldridge's initial condition: the first wave's outcome (mlninc, the
    # individual mean of log income, ships with the data)
    d["hprobt1"] = d["y"].where(g.cumcount() == 0).groupby(d["pid"]).transform("max")
    return d


@pytest.mark.parametrize(
    "tag",
    [
        "bhps_dyn",
        "bhps_dyn_bal",
        pytest.param("bhps_wool", marks=pytest.mark.slow),
        pytest.param("bhps_woolbal", marks=pytest.mark.slow),
    ],
)
def test_book_dynamic_re_probit_matches_xtprobit(bhps, tag):
    case = _BHPS[tag]
    xs = [v for v in (_XVARW if "wool" in tag else _XVARD) if v in case["ref"]]
    data = bhps
    if tag.endswith("bal"):
        data = bhps[(bhps["allwavesm"] == 1) & (bhps["armed"] != 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no convergence / quadrature warning
        res = sp.panel_probit(data, "y", xs, id="pid", time="wavenum", n_quadrature=24)
    assert res.data_info["n_obs"] == case["n"]
    assert res.model_info["converged"]
    b_gap, se_gap = _gaps(res, case["ref"])
    # Stata stops at its default nrtolerance(1e-5): observed 1e-6 (b, in
    # units of max(|b|, se)) and 3.7e-7 (se). Before the fix: ll -14531.57.
    assert b_gap < 1e-5
    assert se_gap < 2e-6
    assert res.model_info["log_likelihood"] == pytest.approx(case["ll"], abs=1e-4)


# ── MUS sec. 22.4: robust SEs converge to Stata's with the node count ────

_RHIE = (
    Path(os.environ.get("MUS2_CACHE", Path.home() / ".cache" / "mus2-data"))
    / "mus218rhie.dta"
)
_RHIE_X = ["lcoins", "ndisease", "female", "age", "lfam", "child"]
_RHIE_ROBUST = {
    24: {
        "lcoins": (-0.2404184157413737, 0.016333774000369183),
        "ndisease": (0.07816795165030643, 0.00574309762810737),
        "female": (0.46317216017491714, 0.06687231328998007),
        "age": (0.007347947399172157, 0.0031782880684226265),
        "lfam": (-0.3022120308496377, 0.06763671381541132),
        "child": (0.19353198721725665, 0.10136780836242038),
        "_cons": (0.8627897209457279, 0.15994503350675296),
        "lnsig2u": (1.2257911665634111, 0.04948609281650718),
    },
    48: {
        "lcoins": (-0.2404183882453131, 0.016333833605997508),
        "ndisease": (0.07816800725072819, 0.0057431053942288484),
        "female": (0.4631722686208805, 0.06687251332419582),
        "age": (0.007347962271279614, 0.0031783008652608033),
        "lfam": (-0.3022121417289183, 0.06763694475182565),
        "child": (0.19353195305979462, 0.10136807640978036),
        "_cons": (0.8627884256499719, 0.1599454543765104),
        "lnsig2u": (1.2257911446460106, 0.04948585885850001),
    },
}


@pytest.fixture(scope="module")
def rhie() -> pd.DataFrame:
    if not _RHIE.exists():
        pytest.skip(f"{_RHIE} not available (Stata Press mus2 data)")
    df = pd.read_stata(_RHIE, convert_categoricals=False, convert_dates=False)
    return df[["id", "year", "dmdu"] + _RHIE_X].astype(float)


@pytest.mark.parametrize("n_quad,se_tol", [(24, 2e-5), (48, 2e-6)])
def test_book_robust_se_converges_to_xtlogit(rhie, n_quad, se_tol):
    """12 nodes: 2.2e-4 (2.3e-3 for lnsig2u); 24: 9.6e-6; 48: 7.7e-7."""
    res = sp.panel_logit(
        rhie,
        "dmdu",
        _RHIE_X,
        id="id",
        time="year",
        method="re",
        robust="robust",
        n_quadrature=n_quad,
    )
    b_gap, se_gap = _gaps(res, _RHIE_ROBUST[n_quad])
    assert b_gap < 1e-5  # Stata's default nrtolerance(1e-5)
    assert se_gap < se_tol
