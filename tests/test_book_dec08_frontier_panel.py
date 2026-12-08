"""Book-report fixes of 2026-12-08: frontier Hessian, efficiency scores, RE
variance components, ``xtreg, sa``, ``fepois`` small-sample switches and
``panel_probit(formula=)``.

Every reference number below was produced by Stata 18 (or R fixest 0.14)
on the same bytes as the test builds; the command sits next to the number.
The simulated data are rebuilt from fixed seeds; the CSV handed to Stata
was written from exactly these frames (``float_format='%.17g'`` or pandas'
round-trip repr).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.frontier import _core as fc

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

# Bogetoft & Otto (2011), Benchmarking package dataset milkProd:
# (milk, energy, vet, cows) for 108 farms.
_MILK = [
    (862533, 117894, 21186, 121),
    (605764, 72049, 43910, 80),
    (865658, 158466, 54583, 95),
    (662331, 66783, 45469, 87),
    (1003444, 101714, 81625, 125),
    (923512, 252408, 96807, 135),
    (563685, 131025, 51901, 87),
    (1247312, 154591, 38164, 171),
    (992729, 187575, 82810, 165),
    (1209692, 251479, 72818, 154),
    (575313, 71678, 43034, 79),
    (494145, 123044, 13743, 99),
    (962390, 188050, 51897, 107),
    (889904, 160004, 50729, 111),
    (1493202, 335961, 40479, 196),
    (1041920, 123878, 62653, 133),
    (529246, 96749, 48489, 79),
    (1153076, 110201, 91842, 132),
    (655203, 95837, 73460, 93),
    (722228, 107473, 44058, 96),
    (1237837, 216102, 81282, 155),
    (935153, 146657, 70010, 120),
    (851469, 219861, 25179, 154),
    (751310, 86185, 71552, 91),
    (597157, 84704, 30057, 86),
    (651113, 97623, 46495, 88),
    (945643, 75221, 120521, 155),
    (1510578, 132574, 67460, 186),
    (163413, 12977, 6390, 25),
    (887097, 108778, 67646, 121),
    (1593729, 295293, 27419, 208),
    (1149521, 177074, 65327, 141),
    (989964, 87601, 34990, 146),
    (1049369, 129586, 31427, 113),
    (261795, 68490, 22821, 52),
    (557805, 103485, 30000, 80),
    (364975, 56276, 25086, 54),
    (683575, 121530, 31662, 96),
    (543277, 76820, 45130, 82),
    (744681, 50116, 44894, 106),
    (139625, 35400, 4421, 34),
    (751292, 112151, 59460, 105),
    (1247409, 204472, 86450, 169),
    (1101321, 124452, 89135, 149),
    (702507, 117935, 68007, 92),
    (731246, 155390, 56664, 137),
    (611823, 68801, 103226, 79),
    (554570, 106841, 65929, 77),
    (483198, 66999, 17102, 69),
    (986515, 141035, 116905, 115),
    (873100, 113294, 61777, 111),
    (523624, 111243, 7548, 69),
    (125574, 24570, 10521, 21),
    (801977, 137498, 55470, 110),
    (503982, 77989, 55015, 97),
    (1144855, 205242, 58282, 164),
    (868317, 126092, 44166, 127),
    (348958, 66228, 7156, 44),
    (408782, 59263, 7721, 61),
    (855654, 97964, 107462, 110),
    (877160, 174860, 64943, 105),
    (997954, 137021, 76767, 132),
    (1120067, 193124, 75860, 135),
    (894082, 107865, 65704, 111),
    (406904, 99075, 19160, 79),
    (791920, 97377, 48291, 88),
    (529967, 62740, 35413, 82),
    (608970, 123999, 79464, 82),
    (926933, 126548, 69051, 113),
    (661690, 161899, 53260, 88),
    (354532, 54682, 37420, 48),
    (564456, 102271, 59124, 71),
    (965119, 165220, 29770, 114),
    (996852, 138487, 81515, 135),
    (493540, 97523, 26028, 80),
    (659716, 80353, 45669, 94),
    (559728, 78590, 44483, 70),
    (465213, 66506, 47319, 74),
    (891886, 128964, 51573, 109),
    (573431, 93166, 23293, 90),
    (867275, 84425, 72895, 101),
    (973988, 145678, 77904, 111),
    (578494, 85415, 13969, 66),
    (636342, 137193, 20353, 78),
    (282491, 61701, 9712, 49),
    (361620, 58554, 14272, 74),
    (963544, 234715, 109654, 194),
    (750463, 73797, 32496, 109),
    (433043, 94296, 44851, 58),
    (799765, 111386, 21374, 105),
    (178039, 14582, 27058, 34),
    (823233, 134097, 70874, 152),
    (1048629, 129644, 95131, 115),
    (730206, 115743, 50786, 88),
    (1068747, 163608, 68044, 140),
    (958127, 190158, 83585, 116),
    (1180026, 124998, 58576, 157),
    (627704, 117625, 74905, 110),
    (512459, 56162, 40291, 64),
    (569737, 47471, 44808, 72),
    (393383, 59946, 32418, 52),
    (413086, 30397, 18053, 71),
    (441835, 73450, 35536, 61),
    (342816, 56077, 18511, 45),
    (1047603, 75114, 73498, 126),
    (894828, 142008, 66516, 116),
    (983645, 190440, 73142, 116),
    (738916, 156109, 115209, 92),
]


def _milk() -> pd.DataFrame:
    d = pd.DataFrame(_MILK, columns=["milk", "energy", "vet", "cows"], dtype=float)
    for v in ["milk", "energy", "vet", "cows"]:
        d["l" + v] = np.log(d[v])
    return d


def _cost_panel(seed: int = 7, N: int = 30, T: int = 8) -> pd.DataFrame:
    """Cost panel with log regressors near 13 / 11 and sigma_v = 0.06: the
    shape (Greene's Swiss railroads) where an absolute Hessian step of 1e-3
    is far outside the quadratic range."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(1, N + 1), T)
    year = np.tile(np.arange(1, T + 1), N)
    a = rng.normal(0, 0.8, N)[unit - 1]
    lq = np.round(13 + a + rng.normal(0, 0.15, N * T), 6)
    lp = np.round(11 + 0.5 * a + rng.normal(0, 0.2, N * T), 6)
    u = np.abs(rng.normal(0, 0.6, N))[unit - 1]
    lc = np.round(-4 + 0.7 * lq + 0.4 * lp + rng.normal(0, 0.06, N * T) + u, 6)
    return pd.DataFrame({"unit": unit, "year": year, "lc": lc, "lq": lq, "lp": lp})


def _unbalanced(seed: int = 11, N: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        Ti = int(rng.integers(2, 9))
        a = rng.normal(0, 1.0)
        z = rng.normal()
        for t in range(Ti):
            rows.append(
                (i + 1, t + 1, 0.5 * a + rng.normal(), rng.normal() + 0.3 * t, z)
            )
    d = pd.DataFrame(rows, columns=["id", "t", "x1", "x2", "z"]).round(8)
    a = rng.normal(0, 1.0, N)[d.id - 1]
    d["y"] = (
        1 + 0.5 * d.x1 - 0.3 * d.x2 + 0.4 * d.z + a + rng.normal(0, 0.8, len(d))
    ).round(8)
    d["mx1"] = d.groupby("id").x1.transform("mean")
    d["dx1"] = d.x1 - d.mx1  # panel means are rounding noise (~1e-16)
    return d


def _count_panel(seed: int = 3, N: int = 40, T: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(1, N + 1), T)
    t = np.tile(np.arange(1, T + 1), N)
    a = rng.normal(0, 0.7, N)[g - 1]
    x1 = rng.normal(size=N * T) + 0.3 * a
    x2 = rng.normal(size=N * T)
    y = rng.poisson(np.exp(0.5 + 0.4 * x1 - 0.2 * x2 + a))
    return pd.DataFrame(
        {"g": g, "t": t, "ind": (g % 4) + 1, "x1": np.round(x1, 8),
         "x2": np.round(x2, 8), "y": y}
    )  # fmt: skip


def _probit_panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        a = rng.normal()
        g = i % 3
        for t in range(5):
            x = rng.normal()
            p = norm.cdf(0.7 * x + 0.3 * g + a - 0.2)
            rows.append(
                {"id": i, "time": t, "y": int(rng.uniform() < p), "x": x, "g": g}
            )
    d = pd.DataFrame(rows)
    d["z"] = (d.time % 2).astype(float)
    return d


# ---------------------------------------------------------------------------
# frontier: Hessian (Greene A1, Bogetoft-Otto A1)
# ---------------------------------------------------------------------------


def test_frontier_milk_se_match_stata_analytic_hessian():
    # Stata 18: frontier lmilk lenergy lvet lcows, nrtolerance(1e-12)
    #   e(ll) = 67.8255656301008
    ref = {
        "lenergy": (0.12141686094269365, 0.035522342955661944),
        "lvet": (0.06275534571088284, 0.02230052303670127),
        "lcows": (0.8791090149910209, 0.05683801424287408),
        "Intercept": (7.52099396259085, 0.3140467969752743),
    }
    fit = sp.frontier(_milk(), "lmilk", ["lenergy", "lvet", "lcows"])
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        67.8255656301008, abs=1e-9
    )
    for term, (b, se) in ref.items():
        # optimiser stop: Stata and the Newton finish agree to ~2e-9
        assert fit.params[term] == pytest.approx(b, rel=1e-7)
        # analytic (Stata) vs finite-difference Hessian: 3e-9 measured,
        # 1e-6 leaves room for a one-ulp libm difference in np.log
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-6)
    # Stata's /lnsig2v, /lnsig2u SEs are twice those of ln sigma
    assert 2 * fit.std_errors["ln_sigma_v"] == pytest.approx(
        0.4179005090234034, rel=1e-6
    )
    assert 2 * fit.std_errors["ln_sigma_u"] == pytest.approx(
        0.20303168166222246, rel=1e-6
    )


def test_xtfrontier_ti_cost_se_match_stata():
    # Stata 18: constraint 1 [mu]_cons = 0
    #   xtfrontier lc lq lp, ti cost constraints(1) nrtolerance(1e-12)
    #   e(ll) = 268.351285023422. The old absolute step gave lq SE .020155
    #   (25% low).
    ref = {
        "lq": (0.711579047822761, 0.0268682504062765),
        "lp": (0.393733412077145, 0.0200251552749),
        "Intercept": (-4.10456934182732, 0.400301734199788),
    }
    fit = sp.xtfrontier(
        _cost_panel(), "lc", ["lq", "lp"], id="unit", time="year", model="ti", cost=True
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        268.351285023422, abs=1e-8
    )
    for term, (b, se) in ref.items():
        assert fit.params[term] == pytest.approx(b, rel=1e-7)  # optimiser stop
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-6)  # 3e-8 measured


def test_richardson_hessian_recovers_badly_scaled_closed_form():
    # f = 0.5 d'Ad + 1e3 (cosh(k e) - 1 - (k e)^2 / 2), d = t - theta0,
    # e = d_1 + 11 d_2: the second term has a zero Hessian at theta0 but
    # large higher derivatives, so the Hessian there is exactly A. A is the
    # information of a regression on a constant and a regressor near 11
    # (correlation 0.995), the shape that defeated the old fixed step
    # (66% error in the SEs with h = 1e-3 at k = 30).
    xbar, sd, n = 11.0, 0.5, 100.0
    A = n * np.array([[1.0, xbar], [xbar, xbar**2 + sd**2]]) / 0.05**2
    theta0 = np.array([7.5, 0.12])
    k = 30.0

    def f(t: np.ndarray) -> float:
        d = t - theta0
        e = d[0] + xbar * d[1]
        return float(0.5 * d @ A @ d + 1e3 * (np.cosh(k * e) - 1 - (k * e) ** 2 / 2))

    H = fc.richardson_hessian(f, theta0)
    V, V0 = np.linalg.inv(H), np.linalg.inv(A)
    # 6e-12 measured; the bound is the SE-level accuracy the frontier needs
    np.testing.assert_allclose(np.sqrt(np.diag(V)), np.sqrt(np.diag(V0)), rtol=1e-8)


def test_frontier_boundary_fit_keeps_finite_slope_ses():
    # Cost-generated data fitted as a production frontier: sigma_u goes to
    # the boundary. The whitened second pass must fall back to the pilot
    # Hessian instead of returning a singular matrix.
    rng = np.random.default_rng(7)
    x = rng.normal(size=2000)
    y = 1.0 + 0.5 * x + rng.normal(0, 0.15, 2000) + np.abs(rng.normal(0, 0.4, 2000))
    fit = sp.frontier(pd.DataFrame({"y": y, "x1": x}), y="y", x=["x1"])
    assert fit.params["ln_sigma_u"] < -4  # at the boundary
    assert np.isfinite(fit.std_errors[["Intercept", "x1"]]).all()


# ---------------------------------------------------------------------------
# frontier: efficiency scores (Bogetoft-Otto B1 / C2), collinear regressor
# ---------------------------------------------------------------------------


def test_frontier_mode_matches_stata_predict_m():
    # Stata 18 after the milk frontier above: predict m, m / predict te, te /
    # predict u, u (rows 1-4)
    fit = sp.frontier(_milk(), "lmilk", ["lenergy", "lvet", "lcows"])
    m_ref = [0.104293455791308, 0.0816293996866072, 0.0, 0.0606873996259206]
    te_ref = [0.8987275616551, 0.915415506505786, 0.960102670462413, 0.929055645595483]
    u_ref = [
        0.108085467306333,
        0.0895365403294476,
        0.0412157685069633,
        0.0745811448589446,
    ]
    # point estimates agree to 2e-9; the scores inherit it
    np.testing.assert_allclose(
        fit.inefficiency("mode")[:4], m_ref, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        fit.efficiency("mode")[:4], np.exp(-np.array(m_ref)), rtol=1e-6
    )
    np.testing.assert_allclose(fit.inefficiency("jlms")[:4], u_ref, rtol=1e-6)
    np.testing.assert_allclose(fit.efficiency("bc")[:4], te_ref, rtol=1e-6)
    # production frontier: Stata's te is the Battese-Coelli score itself
    np.testing.assert_array_equal(fit.efficiency("bc_stata"), fit.efficiency("bc"))


def test_cost_frontier_bc_stata_and_collinear_omission_match_stata():
    # Stata 18: gen double k = 2
    #   frontier lc lq lp k, cost nrtolerance(1e-12)  (k omitted, e(ll) =
    #   -38.9995026620587); predict m, m / te, te / u, u (rows 1-3)
    d = _cost_panel()
    d["k"] = 2.0
    with pytest.warns(UserWarning, match="k omitted because of collinearity"):
        fit = sp.frontier(d, "lc", ["lq", "lp", "k"], cost=True)
    assert "k" not in fit.params.index
    assert fit.model_info["omitted_collinear"][0]["variable"] == "k"
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        -38.9995026620587, abs=1e-8
    )
    for term, (b, se) in {
        "lq": (0.669721108394965, 0.0379180636843985),
        "lp": (0.353169897384147, 0.0639061753494248),
        "Intercept": (-3.16625263898021, 0.454864922474577),
    }.items():
        assert fit.params[term] == pytest.approx(b, rel=1e-7)
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-6)
    te = [1.13312535660365, 1.12886767154811, 1.13715228271594]
    m = [0.122885045456736, 0.118930773038993, 0.126582967589408]
    u = [0.123806225960886, 0.12005167512055, 0.127345507265108]
    np.testing.assert_allclose(fit.efficiency("bc_stata")[:3], te, rtol=1e-6)
    np.testing.assert_allclose(fit.inefficiency("mode")[:3], m, rtol=1e-6)
    np.testing.assert_allclose(fit.inefficiency()[:3], u, rtol=1e-6)
    # the default stays the cost efficiency E[exp(-u)|e] <= 1
    assert (fit.efficiency("bc") <= 1).all() and (fit.efficiency("bc_stata") >= 1).all()


def test_xtfrontier_ti_cost_mode_and_stata_te():
    # Stata 18 after the ti cost xtfrontier above: predict m, m / te, te /
    # u, u at rows 1, 9, 17 (units 1, 2, 3)
    fit = sp.xtfrontier(
        _cost_panel(), "lc", ["lq", "lp"], id="unit", time="year", model="ti", cost=True
    )
    rows = [0, 8, 16]
    np.testing.assert_allclose(
        fit.inefficiency("mode").to_numpy()[rows],
        [0.0550410374164032, 0.0593823620003964, 0.708017224570351],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        fit.efficiency("bc_stata").to_numpy()[rows],
        [1.05701169720045, 1.06151434502721, 2.03037999820594],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        fit.inefficiency("jlms").to_numpy()[rows],
        [0.0552455918705215, 0.0594940381187227, 0.708017224570351],
        rtol=1e-6,
    )


def test_frontier_unknown_score_methods_raise():
    fit = sp.frontier(_milk(), "lmilk", ["lenergy", "lvet", "lcows"])
    with pytest.raises(MethodIncompatibility, match="bc_stata"):
        fit.efficiency("median")
    with pytest.raises(MethodIncompatibility, match="mode"):
        fit.inefficiency("bc")


# ---------------------------------------------------------------------------
# panel RE components (Jones A2, Baltagi C1) and between nobs (B5 / B1)
# ---------------------------------------------------------------------------


def test_re_components_ignore_zero_mean_deviation_columns():
    # Stata 18: xtreg y mx1 dx1 x2 z, re (dx1 = x1 - panel mean, whose panel
    # means are rounding noise; Stata leaves it out of the between rank)
    fit = sp.panel(
        _unbalanced(), "y ~ mx1 + dx1 + x2 + z", entity="id", time="t", method="re"
    )
    assert fit.model_info["sigma_u"] == pytest.approx(1.08413554463355, rel=1e-10)
    for term, (b, se) in {
        "mx1": (0.39242280195146, 0.389071412518745),
        "dx1": (0.397590917666338, 0.087805490583617),
        "x2": (-0.350906055620301, 0.075891939783279),
        "z": (0.00454452930253271, 0.353408871785321),
    }.items():
        assert fit.params[term] == pytest.approx(b, rel=1e-9)  # 1e-13 measured
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-9)


def test_re_sa_matches_stata_unbalanced():
    # Stata 18: xtreg y x1 x2 z, re sa
    fit = sp.panel(
        _unbalanced(), "y ~ x1 + x2 + z", entity="id", time="t", method="re",
        random_method="sa",
    )  # fmt: skip
    assert fit.model_info["sigma_u"] == pytest.approx(0.956387553818462, rel=1e-10)
    assert fit.model_info["sigma_e"] == pytest.approx(0.798327433885917, rel=1e-10)
    assert fit.model_info["re_reference"] == "Stata xtreg, re sa"
    for term, (b, se) in {
        "x1": (0.396834752687995, 0.0869136972462845),
        "x2": (-0.350399788652551, 0.0766316658568193),
        "z": (0.00284010646894808, 0.321415591507911),
        "Intercept": (1.18032511021089, 0.229871817718287),
    }.items():
        assert fit.params[term] == pytest.approx(b, rel=1e-9)
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-9)
    # plm's Swamy-Arora is a different estimator on an unbalanced panel
    swar = sp.panel(
        _unbalanced(), "y ~ x1 + x2 + z", entity="id", time="t", method="re",
        random_method="swar",
    )  # fmt: skip
    assert swar.model_info["sigma_u"] == pytest.approx(0.9466189313262898, rel=1e-6)


def test_re_sa_equals_swar_on_a_balanced_panel():
    # Stata 18: keep if t <= 2; xtreg y x1 x2 z, re sa -> sigma_u
    # 1.04560922640938, x1 .398940483867517 (.13138526466147)
    d = _unbalanced()
    d = d[d.t <= 2]
    sa = sp.panel(
        d, "y ~ x1 + x2 + z", entity="id", time="t", method="re", random_method="sa"
    )
    sw = sp.panel(
        d, "y ~ x1 + x2 + z", entity="id", time="t", method="re", random_method="swar"
    )
    assert sa.model_info["sigma_u"] == pytest.approx(1.04560922640938, rel=1e-10)
    assert sa.params["x1"] == pytest.approx(0.398940483867517, rel=1e-10)
    assert sa.std_errors["x1"] == pytest.approx(0.13138526466147, rel=1e-9)
    assert sw.model_info["sigma_u"] == pytest.approx(
        sa.model_info["sigma_u"], rel=1e-12
    )


def test_re_sa_refuses_two_way():
    d = _unbalanced()
    d = d[d.t <= 2]
    with pytest.raises(MethodIncompatibility, match="one-way"):
        sp.panel(
            d, "y ~ x1 + x2", entity="id", time="t", method="re",
            random_method="sa", effect="twoways",
        )  # fmt: skip


def test_between_nobs_is_groups_and_summary_says_so():
    d = _unbalanced()
    fit = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="be")
    assert fit.nobs == d.id.nunique() == fit.model_info["n_groups"]
    assert fit.model_info["n_rows"] == len(d)
    text = fit.summary()
    assert f"nobs = {d.id.nunique()} is the number of groups" in text
    assert f"e(N) = {len(d)} rows" in text
    assert (
        "note"
        not in sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="fe")
        .summary()
        .split("Sample:")[0]
        .lower()
    )


# ---------------------------------------------------------------------------
# fepois small-sample switches (Greene B1, Baltagi B3)
# ---------------------------------------------------------------------------


def _native_fepois_se(d: pd.DataFrame, vcov, ssc) -> np.ndarray:
    from statspai.fixest import _native

    p = _native.plan(
        "y ~ x1 + x2 | g", d, vcov=vcov, cluster=None, weights=None, ssc=ssc,
        fixef_rm="none", extra={}, poisson=True, multiway_ok=True, ssc_ok=True,
    )  # fmt: skip
    assert isinstance(p, _native.Plan), p
    fit = _native.fit_fepois(p, "y ~ x1 + x2 | g", tol=1e-10, maxiter=100)
    return fit.std_errors.to_numpy()


@pytest.mark.parametrize(
    "vcov, ssc, ref",
    [
        # R fixest 0.14: se(fepois(y ~ x1 + x2 | g, d, vcov = v, ssc = ssc(...)))
        ("iid", {"k_adj": False}, [0.0524795085298054, 0.0508600208227449]),
        ("iid", {"k_fixef": "full"}, [0.0589020301621769, 0.0570843470999513]),
        ("iid", {"k_fixef": "none"}, [0.0526152901501008, 0.0509916122996667]),
        ("hetero", {"k_adj": False}, [0.0437840786538773, 0.0439471099754336]),
        ("hetero", {"G_adj": False}, [0.0492689334030575, 0.0494523877447115]),
        ({"CRV1": "g"}, {"k_adj": False}, [0.0458674191499585, 0.0538043911431253]),
        ({"CRV1": "g"}, {"k_fixef": "full"}, [0.0514807432828313, 0.0603890539136816]),
        ({"CRV1": "ind"}, {"G_adj": False}, [0.0726664431357785, 0.0378188360762128]),
        (
            {"CRV1": "ind"},
            {"k_fixef": "none"},
            [0.0836903205120284, 0.0435561502122255],
        ),
        ({"CRV1": "g"}, {}, [0.0461056930605922, 0.0540838963545484]),
    ],
)
def test_native_fepois_ssc_matches_fixest(vcov, ssc, ref):
    # fixest's IRLS stop vs ours: 2e-9 measured
    np.testing.assert_allclose(
        _native_fepois_se(_count_panel(), vcov, ssc), ref, rtol=1e-7
    )


def test_native_fepois_xtpoisson_preset_matches_stata(monkeypatch):
    from statspai.core import ssc_presets

    monkeypatch.setattr(ssc_presets, "_pyfixest_available", lambda: False)
    preset = sp.ssc("xtpoisson")
    assert preset == {
        "k_adj": False,
        "k_fixef": "nonnested",
        "G_adj": False,
        "G_df": "min",
    }
    d = _count_panel()
    # Stata 18: xtset g t; xtpoisson y x1 x2, fe -> .0524795087823824
    # .0508600210243088; ..., fe vce(robust) -> .0452755571358115
    # .0531101122801915 (Stata stops at 5e-9 from fixest's optimum)
    np.testing.assert_allclose(
        _native_fepois_se(d, "iid", preset),
        [0.0524795087823824, 0.0508600210243088],
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        _native_fepois_se(d, {"CRV1": "g"}, preset),
        [0.0452755571358115, 0.0531101122801915],
        rtol=1e-7,
    )


def test_native_fepois_ssc_refusals():
    from statspai.fixest import _native

    d = _count_panel()
    kw = dict(
        cluster=None,
        weights=None,
        fixef_rm="none",
        extra={},
        poisson=True,
        multiway_ok=True,
    )
    # without ssc_ok the call still goes to pyfixest
    assert isinstance(
        _native.plan("y ~ x1 | g", d, vcov="iid", ssc={"k_adj": False}, **kw), str
    )
    bad = _native.plan(
        "y ~ x1 | g", d, vcov="iid", ssc={"k_adj": "no"}, ssc_ok=True, **kw
    )
    assert isinstance(bad, str) and "k_adj" in bad
    two = _native.plan(
        "y ~ x1 | g", d, vcov={"CRV1": "g + t"}, ssc={}, ssc_ok=True, **kw
    )
    assert isinstance(two, str) and "two-way" in two


# ---------------------------------------------------------------------------
# panel_probit(formula=) and pu0 margins (Jones A5)
# ---------------------------------------------------------------------------


def test_panel_probit_formula_and_pu0_margins_match_stata():
    # Stata 18: xtprobit y x i.g c.x#c.z, re   (12-point mvaghermite)
    #           margins, dydx(*) predict(pu0)
    d = _probit_panel()
    fit = sp.panel_probit(d, formula="y ~ x + C(g) + x:z", id="id", time="time")
    for term, (b, se) in {
        "x": (0.720877533104539, 0.135805207238968),
        "C(g)[T.1]": (0.397940858140973, 0.337311134209404),
        "C(g)[T.2]": (0.85236343586069, 0.345410360872721),
        "x:z": (-0.119319800868675, 0.182874083706522),
        "_cons": (-0.534275097325, 0.240700898960667),
    }.items():
        # same 12-node adaptive rule; Stata's ml stop leaves ~1e-7
        assert fit.params[term] == pytest.approx(b, rel=1e-6)
        assert fit.std_errors[term] == pytest.approx(se, rel=1e-5)
    m = sp.margins(fit, data=d).set_index("variable")
    for var, (b, se) in {
        "x": (0.216891218820961, 0.0244252891503512),
        "1.g": (0.126333489458437, 0.106048739070371),
        "2.g": (0.276441817013183, 0.106151890316467),
        "z": (-0.0012026984132139, 0.00277097316789792),
    }.items():
        assert m.loc[var, "dy/dx"] == pytest.approx(b, rel=1e-5)
        assert m.loc[var, "se"] == pytest.approx(se, rel=1e-5)
    # predict(pu0) names that same scale
    pu0 = sp.margins(fit, data=d, predict="pu0").set_index("variable")
    pd.testing.assert_frame_equal(pu0, m)
    with pytest.raises(MethodIncompatibility, match="predict="):
        sp.margins(fit, data=d, predict="pr")


def test_pu0_is_refused_outside_random_effects_binary_panels():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.normal(size=200)})
    df["y"] = (df["x"] + rng.normal(size=200) > 0).astype(int)
    fit = sp.probit("y ~ x", data=df)
    with pytest.raises(MethodIncompatibility, match="predict="):
        sp.margins(fit, data=df, predict="pu0")


def test_panel_probit_formula_equals_list_interface():
    d = _probit_panel()
    a = sp.panel_probit(d, formula="y ~ x + g", id="id", time="time")
    b = sp.panel_probit(d, y="y", x=["x", "g"], id="id", time="time")
    np.testing.assert_allclose(
        a.params[["x", "g", "_cons"]], b.params[["x", "g", "_cons"]], rtol=1e-12
    )


def test_panel_probit_formula_input_errors():
    d = _probit_panel()
    with pytest.raises(MethodIncompatibility, match="not both"):
        sp.panel_probit(d, y="y", formula="y ~ x", id="id", time="time")
    with pytest.raises(MethodIncompatibility, match="intercept"):
        sp.panel_probit(d, formula="y ~ x - 1", id="id", time="time")
    with pytest.raises(MethodIncompatibility, match="formula="):
        sp.panel_probit(d, id="id", time="time")


def test_fepois_ssc_runs_natively_and_matches_pyfixest():
    pytest.importorskip("pyfixest")
    df = sp.dgp_panel(n_units=40, n_periods=6, seed=1)
    df["c"] = np.random.default_rng(0).poisson(np.exp(0.3 * df.x))
    kw = dict(data=df, vcov={"CRV1": "unit"}, ssc=sp.ssc("xtpoisson"))
    nat = sp.fepois("c ~ x | unit", **kw)
    assert nat.model_info["backend"] == "statspai-native"
    ref = sp.fepois("c ~ x | unit", backend="pyfixest", **kw)
    # same IRLS solution to the demeaning tolerance
    assert nat.std_errors["x"] == pytest.approx(ref.std_errors["x"], rel=1e-5)
