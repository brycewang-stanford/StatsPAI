"""Count-model fixes from the 2026-12 textbook problem reports (round 3).

Every reference number comes from Stata 18 or R on the same data, with the
command in the comment next to it. The data are simulated here with fixed
seeds (and written to CSV with ``float_format='%.17g'`` for the reference
runs, so both sides read the same bytes) or embedded.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def _offset_data() -> pd.DataFrame:
    """150 NB2 counts with an exposure (offs.csv of the reference runs)."""
    rng = np.random.default_rng(8)
    n = 150
    x = np.round(rng.normal(size=n), 3)
    expo = np.round(rng.uniform(0.5, 20, n), 3)
    mu = expo * np.exp(-1 + 0.4 * x)
    y = rng.negative_binomial(2, 2 / (2 + mu))
    d = pd.DataFrame({"y": y, "x": x, "expo": expo})
    d["lexpo"] = np.log(d["expo"])
    return d


def _fmm_like(seed: int = 2, n: int = 200) -> pd.DataFrame:
    """Three-component NB mixture, Hardin-Hilbe ``alternate.do`` design."""
    rng = np.random.default_rng(seed)
    n1, n2 = rng.standard_normal(n), rng.standard_normal(n)
    b1 = (rng.uniform(size=n) < 0.4).astype(int)
    b2 = (rng.uniform(size=n) < 0.6).astype(int)
    e1 = np.exp(2.0 + 1.5 * n1 - 0.5 * n2 + 3.0 * b1 - 4.0 * b2)
    e2 = np.exp(1.0 + 1.0 * n1 + 1.0 * b1 - 2.0 * b2)
    e3 = np.exp(1.0 - 1.0 * n1 + 1.25 * n2)
    y1 = rng.poisson(rng.gamma(1 / 0.66, 0.66, n) * e1)
    y2 = rng.poisson(rng.gamma(1 / 0.25, 0.25, n) * e2)
    y3 = rng.poisson(rng.gamma(1 / 0.33, 0.33, n) * e3)
    mix = rng.uniform(size=n)
    y = (mix > 0.40) * y1 + (mix < 0.25) * y2 + ((mix > 0.25) & (mix < 0.40)) * y3
    return pd.DataFrame({"n1": n1, "n2": n2, "b1": b1, "b2": b2, "y": y})


def _polyp() -> pd.DataFrame:
    """Thompson (Bayesian analysis with Stata) polyp counts, as frequencies."""
    f = [251, 85, 26, 17, 8, 2, 0, 0, 1, 0, 434, 178, 87, 40, 23, 12, 7, 4, 1, 3]
    return pd.DataFrame(
        {
            "gender": ["Female"] * 10 + ["Male"] * 10,
            "y": list(range(1, 11)) * 2,
            "f": f,
        }
    )


def _panel() -> pd.DataFrame:
    """60 clusters x 4 periods of Poisson counts with exposure (gee.csv)."""
    rng = np.random.default_rng(11)
    G, T = 60, 4
    g = np.repeat(np.arange(G), T)
    t = np.tile(np.arange(T), G)
    u = rng.normal(0, 0.5, G)[g]
    x = np.round(rng.normal(size=G * T), 3)
    e = np.round(rng.uniform(1, 10, G * T), 2)
    y = rng.poisson(e * np.exp(-1 + 0.3 * x + u))
    d = pd.DataFrame({"g": g, "t": t, "x": x, "e": e, "y": y})
    d["le"] = np.log(d["e"])
    return d


def _zero_inflated() -> pd.DataFrame:
    """300 Poisson counts with 25% extra zeros (zi.csv)."""
    rng = np.random.default_rng(3)
    n = 300
    x = np.round(rng.normal(size=n), 3)
    y = rng.poisson(np.exp(0.8 + 0.4 * x)) * (rng.uniform(size=n) > 0.25)
    return pd.DataFrame({"y": y, "x": x})


# ---------------------------------------------------------------------------
# gen_b:bivand #1 -- the null model keeps the offset
# ---------------------------------------------------------------------------


def test_poisson_null_loglik_keeps_exposure():
    d = _offset_data()
    r = sp.poisson("y ~ x", data=d, exposure="expo")
    # Stata 18: poisson y x, exposure(expo) -> e(ll) -410.665761929,
    # e(ll_0) -425.522502084, e(r2_p) .0349141116688
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(-410.665761929, rel=1e-9)
    assert r.diagnostics["Log-Lik (null)"] == pytest.approx(-425.522502084, rel=1e-9)
    assert r.diagnostics["Pseudo R2"] == pytest.approx(0.0349141116688, rel=1e-7)
    # offset= log(exposure) is the same model
    r2 = sp.poisson("y ~ x", data=d, offset="lexpo")
    assert r2.model_info["ll_null"] == pytest.approx(r.model_info["ll_null"], rel=1e-12)


def test_poisson_null_deviance_matches_r_glm():
    # The null fitted means give R's null deviance:
    # R 4.x: glm(y ~ x + offset(lexpo), family = poisson)$null.deviance
    from statspai.regression._count_null import poisson_null_mu

    d = _offset_data()
    y = d["y"].to_numpy(float)
    mu0 = poisson_null_mu(y, d["lexpo"].to_numpy(), None)
    # closed form: the constant-only score equation sum(y - mu0) = 0
    assert np.sum(y - mu0) == pytest.approx(0.0, abs=1e-9)
    assert mu0 / d["expo"].to_numpy() == pytest.approx(
        np.full(len(y), y.sum() / d["expo"].sum()), rel=1e-12
    )


def test_poisson_null_without_offset_unchanged():
    d = _offset_data()
    r = sp.poisson("y ~ x", data=d)
    y = d["y"].to_numpy(float)
    mu = np.full(len(y), y.mean())
    from scipy.special import gammaln

    want = float(np.sum(y * np.log(mu) - mu - gammaln(y + 1)))
    assert r.model_info["ll_null"] == pytest.approx(want, rel=1e-13)


@pytest.mark.parametrize(
    "dispersion, ll, ll0",
    [
        # Stata 18: nbreg y x, exposure(expo)
        ("mean", -346.90220051, -351.951296859),
        # Stata 18: nbreg y x, exposure(expo) dispersion(constant)
        ("constant", -348.336501381, -353.261409199),
    ],
)
def test_nbreg_null_loglik_keeps_exposure(dispersion, ll, ll0):
    d = _offset_data()
    r = sp.nbreg("y ~ x", data=d, exposure="expo", dispersion=dispersion)
    # 1e-8: Stata's ml stops at its own tolerance
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(ll, rel=1e-8)
    assert r.diagnostics["Log-Lik (null)"] == pytest.approx(ll0, rel=1e-8)


def test_nbreg_null_without_offset_nb1():
    # Stata 18: nbreg y x, dispersion(constant) -> e(ll_0) -380.497311877
    r = sp.nbreg("y ~ x", data=_offset_data(), dispersion="constant")
    assert r.diagnostics["Log-Lik (null)"] == pytest.approx(-380.497311877, rel=1e-8)


# ---------------------------------------------------------------------------
# micro:hardin-hilbe-glm:A5 -- nbreg on extreme overdispersion
# ---------------------------------------------------------------------------


def test_nbreg_extreme_overdispersion_converges():
    d = _fmm_like()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = sp.nbreg("y ~ n1 + n2 + b1 + b2", data=d)
    # Stata 18: nbreg y n1 n2 b1 b2 -> e(ll) -498.358352145,
    # e(alpha) 3.80631156377, _b[n1] .485536054335, _se[n1] .140573007679,
    # _b[_cons] 2.57791830409, e(ll_0) -554.094886803
    # (1e-7: Stata's ml convergence tolerance)
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(-498.358352145, rel=1e-9)
    assert r.model_info["dispersion"] == pytest.approx(3.80631156377, rel=1e-7)
    assert r.params["n1"] == pytest.approx(0.485536054335, rel=1e-7)
    assert r.std_errors["n1"] == pytest.approx(0.140573007679, rel=1e-6)
    assert r.params["Intercept"] == pytest.approx(2.57791830409, rel=1e-7)
    assert r.diagnostics["Log-Lik (null)"] == pytest.approx(-554.094886803, rel=1e-9)


# ---------------------------------------------------------------------------
# mlbayes:thompson-bayesian-stata:B2 -- alpha at its boundary 0
# ---------------------------------------------------------------------------


def test_nbreg_boundary_alpha_is_poisson():
    p = _polyp()
    expanded = p.loc[p.index.repeat(p["f"])].reset_index(drop=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sp.nbreg("y ~ 1", data=expanded)
    msgs = [str(w.message) for w in caught]
    assert not any("invalid value encountered" in m for m in msgs)
    assert any("lower boundary 0" in m for m in msgs)
    # Stata 18: nbreg y [fw=f] -> _b[_cons] .598939022653,
    # _se[_cons] .0215866445888, e(ll) -1840.12564904, /lnalpha SE missing
    assert r.params["Intercept"] == pytest.approx(0.598939022653, rel=1e-9)
    assert r.std_errors["Intercept"] == pytest.approx(0.0215866445888, rel=1e-8)
    assert r.diagnostics["Log-Likelihood"] == pytest.approx(-1840.12564904, rel=1e-10)
    assert np.isnan(r.model_info["se_lnalpha"])
    assert r.model_info["dispersion_at_boundary"] is True
    V = r.data_info["var_cov_full"]
    assert np.isnan(V.loc["ln_alpha", "ln_alpha"])
    # the LR test against Poisson is zero at the boundary
    assert r.diagnostics["LR test vs Poisson (chi2)"] == pytest.approx(0.0, abs=1e-9)


def test_nbreg_boundary_frequency_weights_robust():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.nbreg(
            "y ~ 1",
            data=_polyp(),
            weights="f",
            weights_as="frequency",
            robust="robust",
        )
    # Stata 18: nbreg y [fw=f], vce(robust) -> _se[_cons] .0213624831259
    assert r.std_errors["Intercept"] == pytest.approx(0.0213624831259, rel=1e-8)
    assert np.isnan(r.model_info["se_lnalpha"])


def test_nbreg_interior_fit_not_flagged():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.nbreg("y ~ x", data=_offset_data())
    assert r.model_info["dispersion_at_boundary"] is False
    assert np.isfinite(r.model_info["se_lnalpha"])


# ---------------------------------------------------------------------------
# micro:hardin-hilbe-glm:C6 -- offset / exposure in sp.gee and sp.ppmlhdfe
# ---------------------------------------------------------------------------


def test_gee_exposure_matches_xtgee():
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.gee(
            "y ~ x",
            d,
            id="g",
            time="t",
            family="poisson",
            corstr="exchangeable",
            exposure="e",
            dof_correction=False,
            ssc="stata",
            scale=1,
        )
    # Stata 18: xtset g t; xtgee y x, family(poisson) link(log)
    #   corr(exchangeable) exposure(e) vce(robust)
    # -> _b[x] .34706159018 (.0497424439516), _b[_cons] -1.01111805918
    #   (.076365759757), e(R)[1,2] .406986988975
    # (1e-7: xtgee's convergence tolerance)
    assert r.params["x"] == pytest.approx(0.34706159018, rel=1e-7)
    assert r.std_errors["x"] == pytest.approx(0.0497424439516, rel=1e-6)
    assert r.params["Intercept"] == pytest.approx(-1.01111805918, rel=1e-7)
    assert r.std_errors["Intercept"] == pytest.approx(0.076365759757, rel=1e-6)
    assert r.model_info["corr_alpha"] == pytest.approx(0.406986988975, rel=1e-6)
    # Same, without vce(robust): _se[x] .0418610553523, _se[_cons] .0651848336675
    assert r.model_info["se_model"]["x"] == pytest.approx(0.0418610553523, rel=1e-6)


def test_gee_offset_matches_r_gee():
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.gee(
            "y ~ x",
            d,
            id="g",
            time="t",
            family="poisson",
            corstr="exchangeable",
            offset="le",
        )
    # R gee 4.13: gee(y ~ x + offset(le), id = g, family = poisson,
    #   corstr = "exchangeable", tol = 1e-10) on rows ordered by g, t
    assert r.params["Intercept"] == pytest.approx(-1.010939761398954, rel=1e-9)
    assert r.params["x"] == pytest.approx(0.347006014955979, rel=1e-9)
    assert r.std_errors["Intercept"] == pytest.approx(0.0756942312252542, rel=1e-8)
    assert r.std_errors["x"] == pytest.approx(0.0493190999656223, rel=1e-8)
    assert r.model_info["corr_alpha"] == pytest.approx(0.405827833124411, rel=1e-8)


def test_gee_offset_independence_qic_matches_geepack():
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.gee("y ~ x", d, id="g", time="t", family="poisson", offset="le")
    # R geepack: QIC(geeglm(y ~ x + offset(le), id = g, family = poisson,
    #   corstr = "independence"))
    assert r.diagnostics["QIC"] == pytest.approx(58.92744362476950, rel=1e-10)
    assert r.diagnostics["Quasi-likelihood"] == pytest.approx(
        -26.05861215177626, rel=1e-10
    )


def test_gee_offset_plus_exposure_add_up():
    d = _panel()
    d["half"] = -np.log(2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.gee("y ~ x", d, id="g", family="poisson", exposure="e", offset="half")
        b = sp.gee("y ~ x", d, id="g", family="poisson", offset="le")
    # log(e) - log 2 only moves the intercept, by -log 2... with the sign
    # of the offset: the intercept rises by log 2
    assert a.params["x"] == pytest.approx(b.params["x"], rel=1e-10)
    assert a.params["Intercept"] - b.params["Intercept"] == pytest.approx(
        np.log(2.0), rel=1e-9
    )


def test_gee_nonpositive_exposure_refused():
    d = _panel()
    d.loc[3, "e"] = 0.0
    with pytest.raises(sp.exceptions.DataInsufficient, match="exposure"):
        sp.gee("y ~ x", d, id="g", family="poisson", exposure="e")


@pytest.mark.parametrize(
    "kw, b, se",
    [
        # Stata 18 (ppmlhdfe 2.3.0): ppmlhdfe y x, absorb(g) exposure(e)
        (dict(absorb="g", exposure="e"), 0.349796914788, 0.0434858665293),
        # ppmlhdfe y x, absorb(g) offset(le) vce(cluster g)
        (dict(absorb="g", offset="le", cluster="g"), 0.349796914788, 0.0541732605553),
        # ppmlhdfe y x, offset(le)
        (dict(offset="le"), 0.322942394028, 0.0525021093787),
        # ppmlhdfe y x, absorb(g t) exposure(e)
        (dict(absorb="g + t", exposure="e"), 0.340812920397, 0.0426186695463),
    ],
)
def test_ppmlhdfe_offset_matches_stata(kw, b, se):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.ppmlhdfe("y ~ x", data=_panel(), **kw)
    # 1e-8: ppmlhdfe's tolerance
    assert r.params["x"] == pytest.approx(b, rel=1e-8)
    assert r.std_errors["x"] == pytest.approx(se, rel=1e-7)


def test_ppmlhdfe_offset_loglik_and_null():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.ppmlhdfe("y ~ x", data=_panel(), absorb="g", exposure="e")
    # Stata 18: ppmlhdfe y x, absorb(g) exposure(e) -> e(ll) -339.376677365,
    # e(ll_0) -503.475790212 (ppmlhdfe's constant-only model has no offset)
    assert r.model_info["ll"] == pytest.approx(-339.376677365, rel=1e-9)
    assert r.model_info["ll_null"] == pytest.approx(-503.475790212, rel=1e-9)


def test_ppmlhdfe_offset_refused_with_wild():
    with pytest.raises(MethodIncompatibility, match="offset"):
        sp.ppmlhdfe(
            "y ~ x", data=_panel(), absorb="g", offset="le", cluster="g", vce="wild"
        )


# ---------------------------------------------------------------------------
# micro:cameron-trivedi-count-data:A2 -- separation behind a robust SE
# ---------------------------------------------------------------------------


def _separated() -> pd.DataFrame:
    """s == 1 rows are never zero (sep.csv)."""
    rng = np.random.default_rng(5)
    n = 200
    x = np.round(rng.normal(size=n), 3)
    s = (rng.uniform(size=n) < 0.3).astype(int)
    y = np.where(
        s == 1,
        1 + rng.poisson(np.exp(0.5 + 0.3 * x)),
        rng.poisson(np.exp(0.2 + 0.3 * x)),
    )
    return pd.DataFrame({"y": y, "x": x, "s": s})


def test_hurdle_robust_warns_on_separation():
    d = _separated()
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="hurdle:s"):
        h = sp.hurdle("y ~ x + s", data=d, robust="robust")
    # the robust SE alone looks harmless
    assert h.std_errors["hurdle:s"] < 10
    # Stata 18: gen pos = y > 0; logit pos x s -> "s != 0 predicts success
    # perfectly; s omitted and 68 obs not used"; _b[x] .2082881,
    # _b[_cons] .5112268 on the rest. The separated rows add nothing to the
    # hurdle likelihood, so the other hurdle coefficients are those.
    # (5e-6: Stata's displayed precision)
    assert h.params["hurdle:x"] == pytest.approx(0.2082881, abs=5e-7)
    assert h.params["hurdle:Intercept"] == pytest.approx(0.5112268, abs=5e-7)


# ---------------------------------------------------------------------------
# micro:cameron-trivedi-count-data:D2 -- inflate=['1']
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inflate", [["1"], ["Intercept"], "_cons", []])
def test_zip_constant_only_inflation(inflate):
    z = sp.zip_model("y ~ x", data=_zero_inflated(), inflate=inflate)
    assert list(z.params.index) == ["Intercept", "x", "inflate:Intercept"]
    # Stata 18: zip y x, inflate(_cons) -> e(ll) -505.421132788,
    # _b[y:x] .417082501897, _b[inflate:_cons] -1.0838994279
    # (.174183718658)
    assert z.model_info["ll"] == pytest.approx(-505.421132788, rel=1e-10)
    assert z.params["x"] == pytest.approx(0.417082501897, rel=1e-6)
    assert z.params["inflate:Intercept"] == pytest.approx(-1.0838994279, rel=1e-6)
    assert z.std_errors["inflate:Intercept"] == pytest.approx(0.174183718658, rel=1e-5)


def test_hurdle_constant_only_zero_part():
    d = _zero_inflated()
    h = sp.hurdle("y ~ x", data=d, zero=["1"])
    assert list(h.params.index) == ["hurdle:Intercept", "count:Intercept", "count:x"]
    # a constant-only logit: P(y > 0) is the share of positive outcomes
    share = float((d["y"] > 0).mean())
    assert h.params["hurdle:Intercept"] == pytest.approx(
        np.log(share / (1 - share)), rel=1e-8
    )


# ---------------------------------------------------------------------------
# mlbayes:mcnulty-people-analytics:C3 -- sp.check_zeroinflation
# ---------------------------------------------------------------------------


def test_check_zeroinflation_ok_and_refusals():
    rng = np.random.default_rng(1)
    x = rng.normal(size=2000)
    y = rng.poisson(np.exp(0.2 + 0.3 * x))
    out = sp.check_zeroinflation(
        sp.poisson("y ~ x", data=pd.DataFrame({"y": y, "x": x}))
    )
    assert out["verdict"] == "ok"
    pos = pd.DataFrame({"y": y + 1, "x": x})
    with pytest.raises(MethodIncompatibility, match="no zeros"):
        sp.check_zeroinflation(sp.poisson("y ~ x", data=pos))
    with pytest.raises(MethodIncompatibility, match="tolerance"):
        sp.check_zeroinflation(sp.poisson("y ~ x", data=pos), tolerance=1.5)
    with pytest.raises(MethodIncompatibility, match="Poisson"):
        sp.check_zeroinflation(sp.regress("y ~ x", data=pos))


# ---------------------------------------------------------------------------
# mlbayes:mcnulty-people-analytics:A1 -- zinb reaches the higher maximum
# ---------------------------------------------------------------------------


def test_zinb_finds_stata_maximum_on_absenteeism():
    from pathlib import Path

    # McNulty, Handbook of Regression Modeling in People Analytics, 2nd ed.,
    # data/absenteeism.csv (commit 7c01bc8 of the book's repository)
    path = Path(__file__).parent / "fixtures" / "book_dec08_count" / "absenteeism.csv"
    d = pd.read_csv(path)
    x = ["tenure", "is_manager", "performance_rating"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.zinb(
            "days_absent ~ tenure + is_manager + performance_rating",
            data=d,
            inflate=x,
        )
    # Stata 18: zinb days_absent tenure is_manager performance_rating,
    #   inflate(tenure is_manager performance_rating)
    # -> e(ll) -2811.32878179, _b[inflate:_cons] 2.48431048001
    #   (2.42740669269), /lnalpha -.469685513532, _b[tenure] .0485162243493
    #   (.00333776383586). The old single start stopped at -2811.6132.
    assert r.model_info["ll"] == pytest.approx(-2811.32878179, rel=1e-10)
    assert r.params["tenure"] == pytest.approx(0.0485162243493, rel=1e-4)
    assert r.std_errors["tenure"] == pytest.approx(0.00333776383586, rel=1e-3)
    # the inflation equation is weakly identified (SE 2.4): Stata stops
    # about 2e-4 short of the maximum along it
    assert r.params["inflate:Intercept"] == pytest.approx(2.48431048001, abs=1e-3)
    assert r.params["ln_alpha"] == pytest.approx(-0.469685513532, abs=1e-4)


def test_minimize_from_starts_keeps_best_and_first_on_ties():
    from statspai.regression._zi_starts import minimize_from_starts

    # f(x) = (x^2 - 1)^2 + 0.3 x: local minimum near x = +0.96, global
    # minimum near x = -1.04 (f' = 4x^3 - 4x + 0.3 = 0)
    def f(t):
        x = float(t[0])
        return (x * x - 1.0) ** 2 + 0.3 * x

    res = minimize_from_starts(f, [np.array([0.9]), np.array([-0.9])], 200, 1e-10)
    root = np.roots([4.0, 0.0, -4.0, 0.3]).real.min()
    assert res.x[0] == pytest.approx(root, abs=1e-6)
    same = minimize_from_starts(f, [np.array([0.9]), np.array([0.95])], 200, 1e-10)
    assert same.x[0] > 0


def test_nbreg_boundary_found_when_the_optimiser_stops_early(monkeypatch):
    # On Linux the optimiser stopped with alpha ~1e-6 instead of < 1e-8, so
    # a size threshold missed the boundary. Simulate that stop: the score
    # test at the Poisson fit must still find it, with Stata's numbers.
    import importlib

    neg = importlib.import_module("statspai.regression._negbin")
    orig = neg.negbin_joint

    def early(y, X, offset, beta, dispersion, **kwargs):
        # the information and scores at alpha = 3e-6, no further polishing
        kwargs["maxiter"] = 0
        return orig(y, X, offset, beta, max(dispersion, 3e-6), **kwargs)

    monkeypatch.setattr(neg, "negbin_joint", early)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.nbreg(
            "y ~ 1",
            data=_polyp(),
            weights="f",
            weights_as="frequency",
            robust="robust",
        )
    assert r.model_info["dispersion_at_boundary"] is True
    assert np.isnan(r.model_info["se_lnalpha"])
    # Stata 18: nbreg y [fw=f], vce(robust) -> _se[_cons] .0213624831259
    assert r.std_errors["Intercept"] == pytest.approx(0.0213624831259, rel=1e-8)
    assert r.params["Intercept"] == pytest.approx(0.598939022653, rel=1e-9)


def test_nbreg_boundary_survives_loglik_rounding_noise(monkeypatch):
    # On Linux the fit stopped at alpha ~1e-7, where lgamma(y + 1/alpha) -
    # lgamma(1/alpha), taken directly, carried 1e-5 to 1e-4 of rounding
    # noise over these 1,179 rows. Noise that happened to be positive put
    # the NB likelihood above Poisson's by more than the fixed margin, so
    # the boundary was missed. The likelihood no longer cancels; the
    # margin is kept as a guard, and this test injects noise of that size.
    import importlib

    from statspai.regression import count

    neg = importlib.import_module("statspai.regression._negbin")
    orig_joint = neg.negbin_joint
    orig_ll = count._nb2_loglik

    def early(y, X, offset, beta, dispersion, **kwargs):
        kwargs["maxiter"] = 0
        return orig_joint(y, X, offset, beta, max(dispersion, 1e-7), **kwargs)

    def noisy(y, mu, alpha, weights=None):
        # +5e-5: within the rounding error measured at alpha 1e-8 to 1e-7,
        # and enough to lift the NB likelihood above Poisson's
        return orig_ll(y, mu, alpha, weights) + (5e-5 if alpha < 1e-6 else 0.0)

    monkeypatch.setattr(neg, "negbin_joint", early)
    monkeypatch.setattr(count, "_nb2_loglik", noisy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.nbreg(
            "y ~ 1",
            data=_polyp(),
            weights="f",
            weights_as="frequency",
            robust="robust",
        )
    assert r.model_info["dispersion_at_boundary"] is True
    assert np.isnan(r.model_info["se_lnalpha"])
    # Stata 18: nbreg y [fw=f], vce(robust) -> _se[_cons] .0213624831259
    assert r.std_errors["Intercept"] == pytest.approx(0.0213624831259, rel=1e-8)
