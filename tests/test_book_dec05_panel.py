"""Book problem reports of 2026-12 (panel / dynamic panel / GMM items).

Every reference number comes from Stata 18 or R plm 2.6.7 run on the same
data, which the tests rebuild from a fixed seed (values rounded to six
decimals, so the CSV both programs read holds them exactly) or read from
the committed abdata fixture. The command is next to each number.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

ABDATA = (
    Path(__file__).parent / "reference_parity" / "_fixtures" / "dynpanel_abdata.csv"
)


def close(a, b, rtol=1e-9, atol=0.0):
    assert np.isclose(float(a), float(b), rtol=rtol, atol=atol), (a, b)


def sim_panel(seed=20261205, n_units=30):
    """Unbalanced panel, 185 rows in 30 units."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        a = rng.normal()
        T = 7 if i % 3 else int(rng.integers(3, 7))
        z = rng.normal()
        for t in range(T):
            x1 = rng.normal() + 0.5 * a
            x2 = rng.normal()
            y = (
                1.0
                + 0.8 * x1
                - 0.5 * x2
                + 0.3 * z
                + a
                + rng.normal() * (1 + 0.5 * abs(x2))
            )
            rows.append(
                (i + 1, 2000 + t, round(y, 6), round(x1, 6), round(x2, 6), round(z, 6))
            )
    return pd.DataFrame(rows, columns=["id", "year", "y", "x1", "x2", "z"])


def sim_iv(seed=7, n_units=40, T=6):
    """Balanced panel with one endogenous regressor and period dummies."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        a = rng.normal()
        for t in range(T):
            z = rng.normal()
            x = rng.normal()
            v = rng.normal()
            w = 0.8 * z + 0.3 * x + 0.5 * v + 0.3 * a
            y = 1.0 + 0.5 * w + 0.7 * x + 0.2 * t + a + 0.6 * v + rng.normal()
            rows.append(
                (i + 1, t + 1, round(y, 6), round(w, 6), round(x, 6), round(z, 6))
            )
    d = pd.DataFrame(rows, columns=["id", "t", "y", "w", "x", "z"])
    for t in range(2, T + 1):
        d[f"d{t}"] = (d["t"] == t).astype(float)
    return d


def sim_ht(seed=11, n_units=60, T=5):
    """Balanced Hausman-Taylor panel: x1, z2 endogenous; x2, z1 exogenous."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        a = rng.normal()
        z1 = rng.normal()
        z2 = rng.normal() + 0.7 * a
        for t in range(T):
            x1 = rng.normal() + 0.6 * a
            x2 = rng.normal()
            y = 1 + 0.5 * x1 + 0.4 * x2 + 0.8 * z1 - 0.6 * z2 + a + rng.normal()
            rows.append(
                (
                    i + 1,
                    t + 1,
                    round(y, 6),
                    round(x1, 6),
                    round(x2, 6),
                    round(z1, 6),
                    round(z2, 6),
                )
            )
    return pd.DataFrame(rows, columns=["id", "t", "y", "x1", "x2", "z1", "z2"])


@pytest.fixture(scope="module")
def panel():
    return sim_panel()


# ------------------------------------------------ system GMM period dummies
def _sys(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.xtabond(
            data,
            "n",
            x=["w", "k"],
            id="id",
            time="year",
            lags=1,
            twostep=True,
            robust=True,
            method="system",
            time_dummies=True,
            **kw,
        )


def test_system_gmm_keeps_first_level_period_dummy_as_xtabond2():
    # Stata 18: xtabond2 n L.n w k i.year, gmm(L.n) iv(w k i.year) twostep robust
    d = pd.read_csv(ABDATA)
    r = _sys(d)
    t = r.detail.set_index("variable")
    assert "_T1977" in t.index  # the first level-equation period
    close(t.loc["L1.n", "coefficient"], 0.755616138071339538, rtol=1e-8)
    close(t.loc["L1.n", "se"], 0.064674471850953735, rtol=1e-8)
    close(t.loc["w", "coefficient"], -0.173529105097795205, rtol=1e-8)
    close(t.loc["w", "se"], 0.081015397112152318, rtol=1e-8)
    close(r.diagnostics["hansen_stat"], 47.9080664761182362, rtol=1e-8)
    assert r.diagnostics["hansen_df"] == 34
    # Stata omits 1979, we omit 1984: the level-equation effect of 1978
    # (constant plus its dummy) is the same in both parametrisations
    close(
        t.loc["_cons", "coefficient"] + t.loc["_T1978", "coefficient"],
        0.900986641358316076,
        rtol=1e-8,
    )


def test_system_gmm_level_instruments_match_xtabond2():
    # Stata 18: xtabond2 n L.n w k i.year, gmm(L.n) iv(w k i.year, eq(level))
    #           twostep robust
    d = pd.read_csv(ABDATA)
    with warnings.catch_warnings():
        # the duplicate dummy instrument is dropped: no singular weight
        warnings.simplefilter("error")
        r = _sys(d, iv_equation="level")
    t = r.detail.set_index("variable")
    close(t.loc["L1.n", "coefficient"], 0.771033549612735403, rtol=1e-8)
    close(t.loc["L1.n", "se"], 0.057836419636180185, rtol=1e-8)
    close(t.loc["k", "coefficient"], 0.188461216112758151, rtol=1e-8)
    close(t.loc["k", "se"], 0.044125605720498805, rtol=1e-8)
    close(r.diagnostics["hansen_stat"], 50.2373445236973879, rtol=1e-8)


def test_time_dummy_rule_xtdpd_keeps_the_old_regressors():
    d = pd.read_csv(ABDATA)
    old = _sys(d, time_dummy_rule="xtdpd").detail["variable"].tolist()
    assert "_T1977" not in old
    # sp.xtdpdsys keeps Stata xtdpdsys's rule
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.xtdpdsys(d, y="n", x=["w", "k"], id="id", time="year", time_dummies=True)
    assert "_T1977" not in r.detail["variable"].tolist()
    with pytest.raises(ValueError, match="time_dummy_rule"):
        _sys(d, time_dummy_rule="stata")


# ------------------------------------------------------ between estimator N
def test_between_reports_rows_and_groups(panel):
    # Stata 18: xtreg y x1 x2, be -> e(N) = 185, e(N_g) = 30, e(df_r) = 27
    r = sp.panel(panel, "y ~ x1 + x2", entity="id", time="year", method="be")
    assert r.model_info["n_rows"] == 185 == r.data_info["n_rows"]
    assert r.model_info["n_groups"] == 30 == r.nobs  # nobs stays the groups
    assert r.data_info["df_resid"] == 27


# ------------------------------------------------------------- xtsum id
def test_xtsum_accepts_the_panel_id(panel):
    # Stata 18: xtsum id -> r(mean) 15.513513513513514, r(sd) 8.7016415918192962,
    # r(sd_b) 8.80340843082950464, r(sd_w) 0, r(n) 30, r(N) 185
    t = sp.xtsum(panel, ["id", "y"], id="id")
    close(t.loc[("id", "overall"), "mean"], 15.513513513513514)
    close(t.loc[("id", "overall"), "sd"], 8.7016415918192962)
    close(t.loc[("id", "between"), "sd"], 8.80340843082950464)
    assert t.loc[("id", "within"), "sd"] == 0.0
    close(t.loc[("id", "within"), "min"], 15.513513513513514)
    assert t.loc[("id", "between"), "obs"] == 30
    assert t.loc[("id", "overall"), "obs"] == 185


# ----------------------------------------------------------------- fixef
def test_fe_fixef_matches_predict_u(panel):
    # Stata 18: xtreg y x1 x2, fe ; predict u, u ; _b[_cons] 1.07872499208838546
    r = sp.panel(panel, "y ~ x1 + x2", entity="id", time="year", method="fe")
    u = r.fixef("dmean")["id"]
    for unit, ref in (
        (1, 0.495009016262749624),
        (2, 0.11242303294573297),
        (3, -0.86425135189564628),
        (10, -0.526012490794163901),
    ):
        close(u.loc[unit], ref, rtol=1e-8)
    lev = r.fixef()["id"]  # plm::fixef(type='level') = u_i + _cons
    close(lev.loc[1], 0.495009016262749624 + 1.07872499208838546, rtol=1e-8)
    close(r.model_info["constant"]["estimate"], 1.07872499208838546, rtol=1e-9)
    assert len(lev) == 30
    # identity: the level effects average (over rows) to the constant
    rows = panel.groupby("id").size().reindex(lev.index)
    close((lev * rows).sum() / rows.sum(), 1.07872499208838546, rtol=1e-9)


def test_fixef_refuses_other_methods(panel):
    r = sp.panel(panel, "y ~ x1 + x2", entity="id", time="year", method="re")
    with pytest.raises(MethodIncompatibility, match="method='fe'"):
        r.fixef()
    fe = sp.panel(panel, "y ~ x1 + x2", entity="id", time="year", method="fe")
    with pytest.raises(ValueError, match="type"):
        fe.fixef("bogus")


# ------------------------------------------------------------- ssc='none'
@pytest.mark.parametrize(
    "method, extra, cluster_se, white_se, df",
    [
        # R plm 2.6.7: sqrt(diag(vcovHC(m))) and
        # sqrt(diag(vcovHC(m, method="white1"))), df.residual(m)
        ("fe", {}, [0.127310609480194, 0.136125145427288],
         [0.106041912793931, 0.111970927753018], 153),
        ("fd", {"constant": True},
         [0.0877312072989308, 0.152098629253454, 0.154655651397227],
         [0.175144122063329, 0.112600516653504, 0.134325884549513], 152),
        ("pooled", {},
         [0.183857215759829, 0.135211587565213, 0.145362035093035],
         [0.128532256136918, 0.118542939535588, 0.140565525573851], 182),
    ],
)  # fmt: skip
def test_ssc_none_is_plm_vcovhc(panel, method, extra, cluster_se, white_se, df):
    common = dict(entity="id", time="year", method=method, ssc="none", **extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = sp.panel(panel, "y ~ x1 + x2", cluster="id", **common)
        w = sp.panel(panel, "y ~ x1 + x2", robust="robust", **common)
    np.testing.assert_allclose(c.std_errors.to_numpy(), cluster_se, rtol=1e-9)
    np.testing.assert_allclose(w.std_errors.to_numpy(), white_se, rtol=1e-9)
    assert c.data_info["df_inference"] == df
    assert c.model_info["ssc"] == "none"


def test_ssc_none_pvalues_are_coeftest(panel):
    # R: coeftest(plm(y ~ x1 + x2, model="within"), vcov=vcovHC)[, 4]
    c = sp.panel(
        panel, "y ~ x1 + x2", entity="id", time="year", ssc="none", cluster="id"
    )
    np.testing.assert_allclose(
        c.pvalues.to_numpy(), [1.55327332528801e-10, 1.52804274398218e-05], rtol=1e-6
    )  # p-values printed by R to 15 digits; 1e-6 is far below any disagreement


def test_ssc_error_lists_every_choice(panel):
    with pytest.raises(MethodIncompatibility) as exc:
        sp.panel(panel, "y ~ x1", entity="id", time="year", ssc="hc0")
    msg = str(exc.value)
    for choice in ("'stata'", "'fixest'", "'linearmodels'", "'none'"):
        assert choice in msg
    assert "omit it for linearmodels" not in msg


# -------------------------------------------- xtivreg with period dummies
def _iv(data, method, **kw):
    D = [f"d{t}" for t in range(2, 7)]
    return sp.xtivreg(
        data,
        "y",
        x=["x"] + D,
        endog=["w"],
        instruments=["z"],
        id="id",
        time="t",
        method=method,
        **kw,
    )


@pytest.mark.parametrize(
    "kw, b_w, se_w, b_d6, cons, sigma_u, theta",
    [
        # Stata 18: xtivreg y x d2-d6 (w = z), re [ec2sls | nosa]
        ({}, 0.606254483678219214, 0.116652053449192134, 0.637307183074429462,
         0.968995561420857743, 0.859105906128857177, 0.548504469648465443),
        ({"ec2sls": True}, 0.617595946687338859, 0.116120963632867252,
         0.638914169817073163, 0.968656760003123951, 0.859105906128857177,
         0.548504469648465443),
        ({"nosa": True}, 0.607159511851562916, 0.117024377431395807,
         0.637454912965829124, 0.968888036292049004, 0.821674652458831645,
         0.538845717978269967),
    ],
)  # fmt: skip
def test_xtivreg_re_with_period_dummies_on_balanced_panel(
    kw, b_w, se_w, b_d6, cons, sigma_u, theta
):
    r = _iv(sim_iv(), "re", **kw)
    close(r.params["w"], b_w)
    close(r.std_errors["w"], se_w)
    close(r.params["d6"], b_d6)
    close(r.params["Intercept"], cons)
    close(r.model_info["sigma_u"], sigma_u)
    close(r.model_info["theta"], theta)
    assert r.model_info["between_omitted"] == ["d2", "d3", "d4", "d5", "d6"]


def test_xtivreg_be_omits_constant_mean_dummies():
    # Stata 18: xtivreg y x d2-d6 (w = z), be -> o.d2 ... o.d6
    r = _iv(sim_iv(), "be")
    close(r.params["w"], 1.1548267, rtol=1e-7)  # Stata's 8-digit e(b) listing
    close(r.params["x"], 0.12385349, rtol=1e-7)
    close(r.params["Intercept"], 1.3516941, rtol=1e-7)
    assert r.model_info["omitted"] == ["d2", "d3", "d4", "d5", "d6"]
    assert r.nobs == 240


# ------------------------------------------------- intercept-only models
def test_intercept_only_fe_and_re(panel):
    # Stata 18: xtreg y, fe -> _cons 1.13745701621621631, se .138894886255813588
    fe = sp.panel(panel, "y ~ 1", entity="id", time="year", method="fe")
    assert len(fe.params) == 0  # slopes only, as every fe fit
    close(fe.model_info["constant"]["estimate"], 1.13745701621621631)
    close(fe.model_info["constant"]["se"], 0.138894886255813588)
    close(fe.model_info["constant"]["estimate"], panel["y"].mean())  # identity
    # Stata reports no clustered SE for this model
    fec = sp.panel(panel, "y ~ 1", entity="id", time="year", method="fe", cluster="id")
    assert fec.model_info["constant"]["se"] is None
    # Stata 18: xtreg y, re -> 1.22156913643740905 (.309749131302216541);
    #           vce(cluster id) se .30560480734310147
    re = sp.panel(panel, "y ~ 1", entity="id", time="year", method="re")
    close(re.params["Intercept"], 1.22156913643740905)
    close(re.std_errors["Intercept"], 0.309749131302216541)
    rec = sp.panel(panel, "y ~ 1", entity="id", time="year", method="re", cluster="id")
    close(rec.std_errors["Intercept"], 0.30560480734310147)


# --------------------------------------------------- margins after xtreg, re
def test_margins_after_random_effects(panel):
    # Stata 18: xtreg y i.g##c.x1 x2, re ; margins g ; margins, dydx(x1)
    d = panel.assign(g=panel["id"] % 3 + 1)
    r = sp.panel(d, "y ~ C(g) * x1 + x2", entity="id", time="year", method="re")
    assert r.model_info["link"] == "identity"
    m = sp.margins_at(r, data=d, at={"g": [1, 2, 3]})
    np.testing.assert_allclose(
        m["margin"], [1.234919228782155, 1.342276747803296, 0.9519975108675895],
        rtol=1e-9,
    )  # fmt: skip
    np.testing.assert_allclose(
        m["se"], [0.2991105890516567, 0.3344755736711855, 0.3009120874394924],
        rtol=1e-9,
    )  # fmt: skip
    me = sp.margins(r, data=d, variables=["x1"])
    close(me["dy/dx"].iloc[0], 1.089431877046121)
    close(me["se"].iloc[0], 0.1201085253347815)


# ----------------------------------------------------- sp.gmm covariance
def test_gmm_stores_its_covariance():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"y": rng.gamma(2, 3, 300)})

    def g(th, D):
        return np.column_stack(
            [D.y - th[0] * th[1], D.y**2 - th[0] * th[1] ** 2 - (th[0] * th[1]) ** 2]
        )

    r = sp.gmm(
        g,
        np.array([1.0, 5.0]),
        data=d,
        method="onestep",
        se="robust",
        param_names=["shape", "scale"],
    )
    V = r.vcov()
    assert list(V.index) == ["shape", "scale"]
    np.testing.assert_allclose(np.diag(V), r.std_errors.to_numpy() ** 2, rtol=1e-12)
    # just-identified: shape * scale is the sample mean, so its delta-method
    # SE is the sandwich SE of a mean, sqrt(mean((y - ybar)^2) / n); the
    # tolerance is the optimiser's stopping point
    nl = sp.nlcom(r, "_b[shape]*_b[scale]")
    y = d["y"].to_numpy()
    close(nl["estimate"], y.mean(), rtol=1e-8)
    close(nl["se"], np.sqrt(((y - y.mean()) ** 2).mean() / y.size), rtol=1e-8)


# --------------------------------------------------------- xthtaylor 'am'
def test_xthtaylor_am_is_amacurdy():
    # Stata 18: xthtaylor y x1 x2 z1 z2, endog(x1 z2) amacurdy
    d = sim_ht()
    kw = dict(id="id", time="t", endog=["x1", "z2"])
    am = sp.xthtaylor("y ~ x1 + x2 + z1 + z2", d, method="am", **kw)
    amc = sp.xthtaylor("y ~ x1 + x2 + z1 + z2", d, method="amacurdy", **kw)
    pd.testing.assert_series_equal(am.params, amc.params)
    close(am.params["x1"], 0.4607701120278815, rtol=1e-9)
    close(am.params["x2"], 0.3203937280258998, rtol=1e-9)
    close(am.params["z2"], 0.0129410865825674, rtol=1e-7)  # small coefficient
    close(am.std_errors["x1"], 0.0580265688268244, rtol=1e-9)
    with pytest.raises(MethodIncompatibility, match="alias 'am'"):
        sp.xthtaylor("y ~ x1 + x2 + z1 + z2", d, method="bms", **kw)
