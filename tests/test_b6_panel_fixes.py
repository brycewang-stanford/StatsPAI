"""Batch-6 panel fixes against Stata 18 MP.

* ``sp.xtpcse``: each panel's AR(1) coefficient is truncated to [-1, 1]
  (Cameron and Trivedi, *Microeconometrics Using Stata*, 9.5: one state of
  ``mus209cigar`` has 1.0996).
* ``sp.xtregar(method='fe')``: Stata's standard error of ``_cons`` is kept
  as ``model_info['cons_se_stata']`` (ours stays divided by ``1 - rho``).
* ``sp.xtsum``: a between / within standard deviation that is rounding
  noise is 0, as in Stata.
* ``sp.cips``: period means that are rounding noise are omitted from the
  CADF regressions, as Stata's ``regress`` omits them.
* ``sp.xthtaylor(method='amacurdy')``: instruments that are float32
  rounding noise are dropped (Jones et al., *Applied Health Economics*,
  ch. 8: coefficients were up to 2% from Stata's).

The data are built by ``tests/_b6_panel_data.py``; the reference numbers
come from ``tests/reference_parity/_fixtures/_generate_b6_panel_Stata.do``
run on the CSVs that module writes.
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

_HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location(
    "_b6_panel_data", _HERE / "_b6_panel_data.py"
)
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

# ---------------------------------------------------------------- xtpcse
# xtpcse y x1 x2, corr(ar1|psar1) rhotype(regress)
PCSE = {
    "ar1": {
        "b": [3.75372237360360e-01, -3.15229631094513e-01, 1.56555761460495e00],
        "se": [8.79634438988806e-02, 1.02623635418246e-01, 2.59818657723912e-01],
        "rho": [6.99621148350152e-01],
    },
    "psar1": {
        "b": [3.86429818655330e-01, -2.99617351507724e-01, 1.52724807534379e00],
        "se": [7.45315187084299e-02, 8.68037937485647e-02, 1.45999749424749e-01],
        "rho": [
            8.70765181569954e-01,
            7.04803699191521e-01,
            1.0,
            4.77711607144012e-01,
            5.82089395656118e-01,
            5.62357006539310e-01,
        ],
    },
}


@pytest.mark.parametrize("corr", ["ar1", "psar1"])
def test_xtpcse_truncates_panel_rho_as_stata(corr):
    df = D.pcse_panel()
    with pytest.warns(RuntimeWarning, match=r"1 panel\(s\) \(3\).*truncated"):
        fit = sp.xtpcse(df, "y", ["x1", "x2"], "id", "t", correlation=corr)
    ref = PCSE[corr]
    np.testing.assert_allclose(fit.params.to_numpy(), ref["b"], rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=1e-10)
    rho = fit.model_info["rho"]
    rho = list(rho.values()) if isinstance(rho, dict) else [rho]
    np.testing.assert_allclose(rho, ref["rho"], rtol=1e-12)
    assert fit.model_info["rho_truncated"] == ["3"]


def test_xtpcse_no_warning_when_every_rho_is_inside():
    # rhotype='dw' keeps every panel's coefficient inside [-1, 1] here
    df = D.pcse_panel()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit = sp.xtpcse(
            df, "y", ["x1", "x2"], "id", "t", correlation="psar1", rhotype="dw"
        )
    assert "rho_truncated" not in fit.model_info
    assert all(abs(r) <= 1 for r in fit.model_info["rho"].values())


# --------------------------------------------------------------- xtregar
@pytest.mark.parametrize(
    "kw, tag",
    [({}, "fe"), ({"rhotype": "regress"}, "fe_regress"), ({"rhof": 0.5}, "fe_rhof")],
)
def test_xtregar_fe_reports_statas_constant_se(kw, tag):
    # the panel and Stata 18 xtregar output of tests/test_xtregar_stata.py
    fix = _HERE / "fixtures" / "xtregar"
    spec = importlib.util.spec_from_file_location("_xtregar_data", fix / "_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stata = json.loads((fix / "stata_xtregar.json").read_text(encoding="utf-8"))
    fit = sp.xtregar(
        mod.make_panel(), y="y", x=["x1", "x2"], id="id", time="t", method="fe", **kw
    )
    np.testing.assert_allclose(
        fit.model_info["cons_se_stata"], stata[tag]["_cons"][1], rtol=1e-10
    )
    # identity: ours is Stata's divided by 1 - rho
    np.testing.assert_allclose(
        fit.std_errors["Intercept"] * (1 - fit.model_info["rho_ar"]),
        fit.model_info["cons_se_stata"],
        rtol=1e-13,
    )


def test_xtregar_re_has_no_stata_constant_se():
    fix = _HERE / "fixtures" / "xtregar"
    spec = importlib.util.spec_from_file_location("_xtregar_data", fix / "_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fit = sp.xtregar(
        mod.make_panel(), y="y", x=["x1", "x2"], id="id", time="t", method="re"
    )
    assert "cons_se_stata" not in fit.model_info


# ----------------------------------------------------------------- xtsum
def test_xtsum_rounding_noise_sd_is_zero():
    # xtsum p / z / x: Stata r(sd), r(sd_b), r(sd_w)
    tab = sp.xtsum(D.xtsum_panel(), ["p", "z", "x"], id="id")
    sd = tab["sd"]
    assert sd[("p", "between")] == 0.0  # Stata 0
    assert sd[("z", "within")] == 0.0  # Stata 0
    np.testing.assert_allclose(sd[("p", "overall")], 4.43472825240978e-01, rtol=1e-13)
    np.testing.assert_allclose(sd[("p", "within")], 4.43472825240978e-01, rtol=1e-13)
    np.testing.assert_allclose(sd[("z", "between")], 3.00630656368599e00, rtol=1e-13)
    np.testing.assert_allclose(sd[("x", "between")], 2.30608966472342e-01, rtol=1e-13)
    np.testing.assert_allclose(sd[("x", "within")], 9.02093269267646e-01, rtol=1e-13)


def test_xtsum_keeps_small_but_real_between_sd():
    # a between spread of 1e-9 on values near 1 is data, not rounding
    df = D.xtsum_panel()
    df["q"] = 1.0 + 1e-9 * df["id"]
    sd = sp.xtsum(df, ["q"], id="id")["sd"][("q", "between")]
    np.testing.assert_allclose(sd, 1e-9 * np.std(np.arange(1, 29), ddof=1), rtol=1e-6)


# ------------------------------------------------------------------ cips
# cipsx e (plm cipstest, cmg, 2 lags) by hand: regress drops the four
# period means, which are rounding noise
CIPS = {
    "none": -1.72225680301944e00,
    "drift": -1.98721806163440e00,
    "trend": -2.25856862620906e00,
}


@pytest.mark.parametrize("kind", ["none", "drift", "trend"])
def test_cips_omits_noise_period_means_as_stata(kind):
    df = D.cips_panel()
    with pytest.warns(UserWarning, match="omitted as collinear"):
        r = sp.cips(df, "e", id="id", time="t", lags=2, type=kind, reps=0)
    np.testing.assert_allclose(r.statistic, CIPS[kind], rtol=1e-10)
    omitted = r.details["omitted_means"]
    assert len(omitted) == 12
    assert all(len(v) == 4 for v in omitted.values())


def test_cips_keeps_real_period_means():
    # a level series: its period means are data, nothing is omitted
    df = D.cips_panel()
    rng = np.random.default_rng(0)
    df["x"] = df["e"] + rng.normal(size=len(df))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = sp.cips(df, "x", id="id", time="t", lags=2, type="drift", reps=0)
    assert "omitted_means" not in r.details
    assert np.isfinite(r.statistic)


# ------------------------------------------------------------- xthtaylor
# xthtaylor y age agesq x1 x2 yr3 white deg, endog(x2 deg) amacurdy
AM = {
    "age": (1.68284372320767e-02, 1.80726664885414e-02),
    "agesq": (4.38318255451406e-03, 2.15514391593866e-02),
    "x1": (3.00990179978011e-01, 8.74884019036308e-03),
    "x2": (2.12089492336146e-01, 8.65398214468569e-03),
    "yr3": (7.44915991467062e-02, 1.93339782936285e-02),
    "white": (1.83059028074387e-01, 1.86532036025942e-01),
    "deg": (2.86595053852463e00, 1.29440779556476e00),
    "_cons": (1.10666866134681e00, 4.93508861017138e-01),
}
AM_SIGMA = (1.00269759934875e00, 3.01393472136949e-01)
FORMULA = "y ~ age + agesq + x1 + x2 + yr3 + white + deg"


def test_xthtaylor_amacurdy_drops_float32_noise_instruments():
    fit = sp.xthtaylor(
        FORMULA, D.am_panel(), id="id", time="t", endog=["x2", "deg"], method="amacurdy"
    )
    np.testing.assert_allclose(
        [fit.model_info["sigma_u"], fit.model_info["sigma_e"]], AM_SIGMA, rtol=1e-10
    )
    # 1e-6: Stata's regress solves this instrument set only to about 1e-7
    # (multiplying agesq by 128, an exact rescaling, moves its age
    # coefficient by 1.3e-4; R's QR on Stata's own instrument matrix agrees
    # with ours to 1e-11). Before the fix white was 68% off.
    for v, (b, se) in AM.items():
        np.testing.assert_allclose(fit.params[v], b, rtol=1e-6, err_msg=v)
        np.testing.assert_allclose(fit.std_errors[v], se, rtol=1e-6, err_msg=v)


def test_xthtaylor_amacurdy_invariant_to_exact_rescaling():
    df = D.am_panel()
    base = sp.xthtaylor(
        FORMULA, df, id="id", time="t", endog=["x2", "deg"], method="amacurdy"
    )
    df["agesq"] = df["agesq"] * 128.0  # exact in binary floating point
    scaled = sp.xthtaylor(
        FORMULA, df, id="id", time="t", endog=["x2", "deg"], method="amacurdy"
    )
    b, s = base.params, scaled.params.copy()
    s["agesq"] *= 128.0
    np.testing.assert_allclose(s.to_numpy(), b.to_numpy(), rtol=1e-10)
