"""Round-2 textbook fixes (Dec 2026), panel agent.

* ``sp.panel(method='re', random_method=, effect=)``: plm's Swamy-Arora,
  Amemiya, Wallace-Hussain and Nerlove variance components, one-way and
  two-way (Croissant-Millo B3, Kleiber-Zeileis C5); with ``ssc='none'`` the
  cluster SEs are plm's ``vcovHC`` (Heiss C1).
* ``sp.panel(method='mle', robust= / cluster=)``: Stata ``xtreg, mle
  vce(robust)`` / ``vce(cluster)`` (Rabe-Hesketh & Skrondal).
* ``sp.pggls``: R ``plm::pggls`` (Croissant-Millo C6).

Reference numbers come from R 4.x with plm 2.6.7 and from Stata 18 MP, run
on the simulated data built below (written to CSV with 6 decimals, the
rounding the generators apply).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _re_panel() -> tuple:
    rng = np.random.default_rng(51205)
    N, T = 12, 8
    rows = []
    lam = rng.normal(0, 0.7, T)
    for i in range(N):
        mu = rng.normal(0, 1.2)
        for t in range(T):
            x1 = rng.normal() + 0.4 * mu
            x2 = rng.uniform(0, 3)
            y = 2.0 + 0.8 * x1 - 0.5 * x2 + mu + lam[t] + rng.normal()
            rows.append((i + 1, 2001 + t, y, x1, x2))
    d = pd.DataFrame(rows, columns=["id", "year", "y", "x1", "x2"]).round(6)
    drop = np.random.default_rng(9).choice(len(d), 13, replace=False)
    return d, d.drop(index=drop).reset_index(drop=True)


# R: plm(y ~ x1 + x2, data=d, index=c("id","year"), model="random",
#        random.method=m, effect=eff); coef(r); sqrt(diag(vcov(r)));
#        ercomp(r)$sigma2 (idios, id[, time]); sqrt(diag(vcovHC(r)))
PLM = {
    ("bal", "individual", "swar"): dict(
        coef=[1.42432780342, 0.988834369283, -0.558152351669],
        se=[0.376485583936, 0.141127074409, 0.156357162743],
        s2=[1.19528177116, 0.630691512706],
        cl0=[0.499537543547, 0.0937518580781, 0.164999708644],
    ),
    ("bal", "individual", "amemiya"): dict(
        coef=[1.38872754378, 0.85471952259, -0.535092624751],
        se=[0.54854203166, 0.124265980502, 0.135570966114],
        s2=[1.16682268137, 2.89032875128],
        cl0=[0.512873901559, 0.0865645578865, 0.162128529677],
    ),
    ("bal", "individual", "walhus"): dict(
        coef=[1.4043403206, 0.912710120782, -0.545211990201],
        se=[0.422930771648, 0.131998526446, 0.144960582161],
        s2=[1.69370395677, 1.74121756637],
        cl0=[0.506242396938, 0.0849169263372, 0.162146586435],
    ),
    ("bal", "individual", "nerlove"): dict(
        coef=[1.38579454267, 0.843957178561, -0.533190600419],
        se=[0.6060460479, 0.122745456572, 0.133749581226],
        s2=[1.0209698462, 3.31219809431],
        cl0=[0.514251148228, 0.0877795715096, 0.162341990483],
    ),
    ("bal", "twoways", "swar"): dict(
        coef=[1.42698938918, 0.949445454261, -0.560255352516],
        se=[0.408038255027, 0.137935643393, 0.153347490395],
        s2=[1.07675607526, 0.645507224693, 0.159471958729],
        cl0=[0.562909765586, 0.0944759237926, 0.173418801001],
    ),
    ("bal", "twoways", "amemiya"): dict(
        coef=[1.39360856137, 0.824490418225, -0.538627116047],
        se=[0.566558307159, 0.12119403673, 0.132629534521],
        s2=[1.04878838499, 2.98991581215, 0.0947272720727],
        cl0=[0.525951587951, 0.0824263399868, 0.169930125166],
    ),
    ("bal", "twoways", "walhus"): dict(
        coef=[1.40500538274, 0.905101573918, -0.545720345097],
        se=[0.425374967455, 0.131301978551, 0.144292437339],
        s2=[1.65086473226, 1.74657246944, 0.0202878138163],
        cl0=[0.510346646656, 0.084447784966, 0.163913592632],
    ),
    ("bal", "twoways", "nerlove"): dict(
        coef=[1.39393508176, 0.800209060719, -0.53903427134],
        se=[0.647433225377, 0.118189209289, 0.129386112211],
        s2=[0.841215683797, 3.40474293848, 0.208144347606],
        cl0=[0.537769326192, 0.0802996969996, 0.173793643065],
    ),
    ("unbal", "individual", "swar"): dict(
        coef=[1.39552430985, 1.0259159952, -0.553124565699],
        se=[0.393730655261, 0.155076821854, 0.174591033584],
        s2=[1.26114938208, 0.583511184378],
        cl0=[0.521462127214, 0.104914653101, 0.198895847458],
    ),
    ("unbal", "individual", "amemiya"): dict(
        coef=[1.36268653379, 0.864909881852, -0.544100358226],
        se=[0.571670222176, 0.132567321675, 0.146547054102],
        s2=[1.26114938208, 3.20697775208],
        cl0=[0.544516257537, 0.0879737296611, 0.193821629495],
    ),
    ("unbal", "individual", "walhus"): dict(
        coef=[1.37248780044, 0.911713509693, -0.546940359515],
        se=[0.461117933136, 0.139724184031, 0.155273278549],
        s2=[1.73810114244, 2.13627670633],
        cl0=[0.53697145282, 0.0881421521972, 0.194208806077],
    ),
    ("unbal", "individual", "nerlove"): dict(
        coef=[1.3605183207, 0.854682225787, -0.543457442335],
        se=[0.623315774894, 0.130923551992, 0.144564479691],
        s2=[1.04842538993, 3.39232476495],
        cl0=[0.546255389286, 0.0885922640296, 0.193860425495],
    ),
}


@pytest.fixture(scope="module")
def re_data() -> dict:
    bal, unbal = _re_panel()
    return {"bal": bal, "unbal": unbal}


@pytest.mark.parametrize("key", sorted(PLM))
def test_re_variance_components_match_plm(re_data: dict, key: tuple) -> None:
    which, effect, method = key
    ref = PLM[key]
    kw = dict(
        entity="id", time="year", method="re", random_method=method, effect=effect
    )
    fit = sp.panel(re_data[which], "y ~ x1 + x2", **kw)
    # plm prints 12 significant digits; the arithmetic is the same closed
    # form, so agreement is limited by that rounding
    np.testing.assert_allclose(fit.params.to_numpy(), ref["coef"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=1e-9)
    s2 = [fit.model_info["sigma_e"] ** 2, fit.model_info["sigma_u"] ** 2]
    if effect == "twoways":
        s2.append(fit.model_info["sigma_lambda"] ** 2)
        assert set(fit.model_info["theta"]) == {"id", "time", "total"}
    np.testing.assert_allclose(s2, ref["s2"], rtol=1e-9)
    assert fit.model_info["random_method"] == method
    # plm vcovHC (Arellano, CR0, no small-sample factor) = ssc='none'
    cl = sp.panel(re_data[which], "y ~ x1 + x2", cluster="entity", ssc="none", **kw)
    np.testing.assert_allclose(cl.params.to_numpy(), ref["coef"], rtol=1e-9)
    np.testing.assert_allclose(cl.std_errors.to_numpy(), ref["cl0"], rtol=1e-9)


def test_balanced_swar_equals_default_xtreg_re(re_data: dict) -> None:
    # On a balanced panel plm's Swamy-Arora is Stata's xtreg, re: the
    # explicit option and the default give the same fit.
    kw = dict(entity="id", time="year", method="re")
    a = sp.panel(re_data["bal"], "y ~ x1 + x2", **kw)
    b = sp.panel(re_data["bal"], "y ~ x1 + x2", random_method="swar", **kw)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-10)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


def test_twoway_theta_identity(re_data: dict) -> None:
    # theta_total = theta_id + theta_time + sigma_e / sigma_3 - 1, with
    # sigma_3^2 = T s2_u + N s2_lambda + s2_e (Baltagi's two-way GLS weights)
    fit = sp.panel(
        re_data["bal"],
        "y ~ x1 + x2",
        entity="id",
        time="year",
        method="re",
        random_method="nerlove",
        effect="twoways",
    )
    mi = fit.model_info
    N, T = 12, 8
    s3 = T * mi["sigma_u"] ** 2 + N * mi["sigma_lambda"] ** 2 + mi["sigma_e"] ** 2
    th = mi["theta"]
    assert th["total"] == pytest.approx(
        th["id"] + th["time"] + mi["sigma_e"] / np.sqrt(s3) - 1.0, rel=1e-12
    )


def test_twoways_on_an_unbalanced_panel_is_gls(re_data: dict) -> None:
    """Refused until 2026-12; the slopes are the GLS ones at the reported
    components (dense covariance). plm parity: test_panel_re_components_parity."""
    d = re_data["unbal"]
    fit = sp.panel(
        d, "y ~ x1 + x2", entity="id", time="year", method="re", effect="twoways"
    )
    mi = fit.model_info
    Z = pd.get_dummies(d["id"]).to_numpy(float)
    D = pd.get_dummies(d["year"]).to_numpy(float)
    V = (
        mi["sigma_e"] ** 2 * np.eye(len(d))
        + mi["sigma_u"] ** 2 * Z @ Z.T
        + mi["sigma_lambda"] ** 2 * D @ D.T
    )
    X = np.column_stack([np.ones(len(d)), d["x1"], d["x2"]])
    ViX = np.linalg.solve(V, X)
    b = np.linalg.solve(X.T @ ViX, ViX.T @ d["y"].to_numpy())
    np.testing.assert_allclose(fit.params.to_numpy(), b, rtol=1e-9)


def test_random_method_needs_method_re(re_data: dict) -> None:
    with pytest.raises(Exception, match="random-effects variance components"):
        sp.panel(
            re_data["bal"],
            "y ~ x1 + x2",
            entity="id",
            time="year",
            method="fe",
            random_method="amemiya",
        )
    with pytest.raises(Exception, match="not one of"):
        sp.panel(
            re_data["bal"],
            "y ~ x1 + x2",
            entity="id",
            time="year",
            method="re",
            random_method="baltagi",
        )


def test_walhus_works_with_few_units() -> None:
    # Kleiber-Zeileis C5: Grunfeld with three firms has no between degrees
    # of freedom for Swamy-Arora; Wallace-Hussain does not need them.
    # Identity: with balanced data theta = 1 - sqrt(s2_e / (T s2_u + s2_e)).
    bal, _ = _re_panel()
    three = bal[bal["id"] <= 3]
    with pytest.raises(DataInsufficient):
        sp.panel(
            three,
            "y ~ x1 + x2",
            entity="id",
            time="year",
            method="re",
            random_method="swar",
        )
    fit = sp.panel(
        three,
        "y ~ x1 + x2",
        entity="id",
        time="year",
        method="re",
        random_method="walhus",
    )
    mi = fit.model_info
    T = 8
    theta = 1.0 - np.sqrt(
        mi["sigma_e"] ** 2 / (T * mi["sigma_u"] ** 2 + mi["sigma_e"] ** 2)
    )
    assert mi["theta"] == pytest.approx(theta, rel=1e-12)


# --------------------------------------------------------------------------
# xtreg, mle vce(robust) / vce(cluster)
# --------------------------------------------------------------------------


def _mle_panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    rows = []
    for i in range(60):
        T = rng.integers(3, 9)
        u = rng.normal(0, 0.8)
        reg = i % 6
        for t in range(T):
            x1 = rng.normal()
            x2 = rng.normal() + 0.3 * u
            e = rng.normal(0, 1.0) * (1 + 0.5 * abs(x1))
            rows.append((i + 1, 2000 + t, reg, 1 + 0.5 * x1 - 0.3 * x2 + u + e, x1, x2))
    return pd.DataFrame(rows, columns=["id", "year", "region", "y", "x1", "x2"]).round(
        6
    )


# Stata 18: xtset id year; xtreg y x1 x2, mle vce(robust) tolerance(1e-12)
#   ltolerance(1e-14) nrtolerance(1e-14)   (tight tolerances: at Stata's
#   default convergence the sandwich, evaluated off the optimum, moves in
#   the fifth digit)
STATA_ROBUST = {
    "x1": 0.093027113717395,
    "x2": 0.070202955429285,
    "const": 0.134872963088540,
    "sigma_u": 0.130187777346748,
    "sigma_e": 0.062872247026030,
}
# ... vce(cluster region) with the same tolerances
STATA_CLUSTER = {
    "x1": 0.029757068129675,
    "x2": 0.072757252050878,
    "const": 0.077443206395873,
    "sigma_u": 0.140222623549457,
    "sigma_e": 0.070471670491781,
}


@pytest.mark.parametrize(
    "kw, ref",
    [({"robust": "robust"}, STATA_ROBUST), ({"cluster": "region"}, STATA_CLUSTER)],
)
def test_xtreg_mle_robust_matches_stata(kw: dict, ref: dict) -> None:
    d = _mle_panel()
    fit = sp.panel(d, "y ~ x1 + x2", entity="id", time="year", method="mle", **kw)
    se = fit.std_errors
    # Stata's iterate stops at |gradient| ~ 1e-12; 1e-7 covers it
    for name in ("x1", "x2"):
        assert se[name] == pytest.approx(ref[name], rel=1e-7)
    assert se.iloc[0] == pytest.approx(ref["const"], rel=1e-7)
    assert fit.model_info["sigma_u_se"] == pytest.approx(ref["sigma_u"], rel=1e-7)
    assert fit.model_info["sigma_e_se"] == pytest.approx(ref["sigma_e"], rel=1e-7)
    # coefficients are the ML ones whatever the variance
    plain = sp.panel(d, "y ~ x1 + x2", entity="id", time="year", method="mle")
    np.testing.assert_allclose(fit.params, plain.params, rtol=1e-12)


def test_xtreg_mle_cluster_must_nest_panels() -> None:
    d = _mle_panel()
    with pytest.raises(Exception, match="not nested"):
        sp.panel(d, "y ~ x1 + x2", entity="id", time="year", method="mle", cluster="x1")
    with pytest.raises(Exception, match="does not nest"):
        sp.panel(
            d, "y ~ x1 + x2", entity="id", time="year", method="mle", cluster="time"
        )


def test_re_mle_scores_sum_to_zero_at_optimum() -> None:
    # identity: the panel scores of the MLE add up to zero
    from statspai.panel._re_mle import _concentrated_fit, re_scores

    d = _mle_panel()
    y = d["y"].to_numpy()
    X = np.column_stack([np.ones(len(d)), d[["x1", "x2"]].to_numpy()])
    codes = pd.factorize(d["id"], sort=True)[0]
    beta, s2u, s2e = _concentrated_fit(y, X, codes)
    total = re_scores(y, X, codes, beta, s2u, s2e).sum(axis=0)
    assert np.max(np.abs(total)) < 1e-6


# --------------------------------------------------------------------------
# sp.pggls
# --------------------------------------------------------------------------


def _pggls_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(40):
        a = rng.normal()
        prev = 0.0
        for t in range(6):
            prev = 0.6 * prev + rng.normal()
            x1 = rng.normal() + 0.5 * a
            x2 = rng.normal()
            rows.append(
                (
                    i + 1,
                    2000 + t,
                    round(1 + 0.8 * x1 - 0.5 * x2 + a + prev, 6),
                    round(x1, 6),
                    round(x2, 6),
                )
            )
    return pd.DataFrame(rows, columns=["id", "year", "y", "x1", "x2"])


# R: pggls(y ~ x1 + x2, d, index=c("id","year"), model=m); coef / sqrt(diag(vcov))
PGGLS = {
    "pooling": (
        [0.523608354044, 0.880649041083, -0.507653526431],
        [0.165140953689, 0.0615203010223, 0.0642587534511],
    ),
    "within": (
        [0.756285455997, -0.518666557699],
        [0.0506492758595, 0.0535637737527],
    ),
    "fd": (
        [-0.0716585607312, 0.762592872277, -0.513571367146],
        [0.0373428121246, 0.049835081073, 0.0531568168012],
    ),
}


@pytest.mark.parametrize("model", sorted(PGGLS))
def test_pggls_matches_plm(model: str) -> None:
    fit = sp.pggls(_pggls_panel(), "y ~ x1 + x2", id="id", time="year", model=model)
    coef, se = PGGLS[model]
    # plm prints 12 significant digits
    np.testing.assert_allclose(fit.params.to_numpy(), coef, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=1e-9)
    # plm's df.residual: rows of the GLS step minus coefficients
    n_rows = 200 if model == "fd" else 240
    assert fit.data_info["df_resid"] == n_rows - len(coef)


def test_pggls_refuses_short_panels() -> None:
    d = _pggls_panel()
    few = d[d["id"] <= 4]
    with pytest.raises(DataInsufficient, match="rank below"):
        sp.pggls(few, "y ~ x1 + x2", id="id", time="year")
    with pytest.raises(MethodIncompatibility, match="not one of"):
        sp.pggls(d, "y ~ x1 + x2", id="id", time="year", model="random")
