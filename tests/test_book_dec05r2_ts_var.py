"""Round-2 book fixes, VAR family (Becketti C2 / C3, Paccagnini C2-C6).

* ``sp.var(..., constraints=)`` and ``sp.svar`` on a constrained VAR
  (Stata ``var, constraints()`` / ``svar, varconstraints()``);
* ``sp.vec(..., alpha_constraints=, beta_constraints=)`` (Stata ``vec,
  aconstraints() bconstraints()``) and the per-rank LL / IC table of
  ``vecrank, ic``.

The data are simulated with fixed seeds; Stata 18 read the same numbers
from CSV files written with ``%.17g`` (``import delimited ..., asdouble``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


# ------------------------------------------------------------------ data
def _var3() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    T = 150
    y = np.zeros((T, 3))
    A1 = np.array([[0.5, 0.1, 0.0], [0.2, 0.4, 0.1], [0.0, 0.3, 0.5]])
    A2 = np.array([[0.1, 0.1, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.2]])
    P = np.array([[1, 0, 0], [0.5, 1, 0], [0.3, -0.4, 1.0]])
    for t in range(2, T):
        y[t] = A1 @ y[t - 1] + A2 @ y[t - 2] + P @ rng.normal(size=3)
    return pd.DataFrame(y, columns=["y1", "y2", "y3"])


def _vec3() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    T = 160
    w = np.cumsum(rng.normal(size=T))
    e = rng.normal(size=(T, 3))
    u1 = np.zeros(T)
    u2 = np.zeros(T)
    for t in range(1, T):
        u1[t] = 0.6 * u1[t - 1] + e[t, 0]
        u2[t] = 0.5 * u2[t - 1] + e[t, 1]
    return pd.DataFrame({"y1": 0.8 * w + u1, "y2": 1.2 * w + u2 + 0.3 * u1, "y3": w})


CNS = ["[y3]L2.y1 = 0", "[y3]L2.y2 = 0", "[y1]L.y2 - [y1]L2.y2 = 0", "[y2]L.y3 = 0.1"]


# ------------------------------------------------------- constrained VAR
def test_constrained_var_matches_stata_isure():
    # Stata 18: constraint 1 [y3]L2.y1 = 0 ... constraint 4 [y2]L.y3 = 0.1
    #   var y1 y2 y3, lags(1/2) constraints(1/4) tolerance(1e-13) iterate(5000)
    #   _b[y1:L.y2] .150181724010001  _se .0550213411361586
    #   _b[y3:_cons] .00395028282699056  _se .107867021836419
    #   e(ll) -627.408915509079  e(aic) 8.76228264201459  e(fpe) 1.21495829160583
    f = sp.var(_var3(), variables=["y1", "y2", "y3"], lags=2, constraints=CNS)
    # 1e-9: Stata stops its iterated SUR at its own tolerance
    assert f.params["y1:L1.y2"] == pytest.approx(0.150181724010001, rel=1e-9)
    assert f.params["y1:L2.y2"] == pytest.approx(f.params["y1:L1.y2"], rel=1e-12)
    assert f.params["y2:L1.y3"] == pytest.approx(0.1, abs=1e-12)
    assert f.params["y3:L2.y1"] == pytest.approx(0.0, abs=1e-12)
    assert f.std_errors["y1:L1.y2"] == pytest.approx(0.0550213411361586, rel=1e-8)
    assert f.params["y3:_cons"] == pytest.approx(0.00395028282699056, rel=1e-7)
    assert f.std_errors["y3:_cons"] == pytest.approx(0.107867021836419, rel=1e-8)
    assert f.log_likelihood == pytest.approx(-627.408915509079, rel=1e-12)
    assert f.aic == pytest.approx(8.76228264201459, rel=1e-11)
    assert f.fpe == pytest.approx(1.21495829160583, rel=1e-9)
    # vcov is the constrained covariance: its diagonal gives the SEs
    V = f.vcov
    assert np.sqrt(V.loc["y1:L1.y2", "y1:L1.y2"]) == pytest.approx(
        f.std_errors["y1:L1.y2"], rel=1e-12
    )


def test_constrained_var_two_step_matches_stata_noisure():
    # Stata 18: var y1 y2 y3, lags(1/2) constraints(1/4) noisure
    #   _b[y1:L.y2] .150169675379387  _se .0550202851896728  e(ll) -627.408916141678
    f = sp.var(
        _var3(), variables=["y1", "y2", "y3"], lags=2, constraints=CNS, isure=False
    )
    assert f.params["y1:L1.y2"] == pytest.approx(0.150169675379387, rel=1e-11)
    assert f.std_errors["y1:L1.y2"] == pytest.approx(0.0550202851896728, rel=1e-10)
    assert f.log_likelihood == pytest.approx(-627.408916141678, rel=1e-12)


def test_constrained_var_without_binding_constraints_is_ols():
    # a constraint at the OLS value leaves every other coefficient at OLS
    d = _var3()
    ols = sp.var(d, variables=["y1", "y2", "y3"], lags=2)
    value = float(ols.params["y1:L1.y1"])
    f = sp.var(d, variables=["y1", "y2", "y3"], lags=2, constraints={"y1:L1.y1": value})
    np.testing.assert_allclose(f.params.to_numpy(), ols.params.to_numpy(), atol=1e-10)


def test_svar_on_constrained_var_matches_stata():
    # Stata 18: matrix A = [1,0,0\.,1,0\.,0,1]; matrix B = diag free
    #   svar y1 y2 y3, lags(1/2) aeq(A) beq(B) varconst(1/4) istolerance(1e-13)
    #   e(A)[2,1] -.343184396078696  e(A)[3,1] -.37949186313694
    #   e(B) diag 1.0619488070835 .958319855564657 1.05761507463941
    #   e(ll) -640.893884193095  e(chi2_oid) 26.969937368031
    #   _se[/A:2_1] .0741781584566806  _se[/B:1_1] .0617245206451364
    f = sp.var(_var3(), variables=["y1", "y2", "y3"], lags=2, constraints=CNS)
    A = np.array([[1, 0, 0], [np.nan, 1, 0], [np.nan, 0, 1.0]])
    B = np.diag([np.nan] * 3)
    s = sp.svar(f, A=A, B=B)
    assert s.A.iloc[1, 0] == pytest.approx(-0.343184396078696, rel=1e-7)
    assert s.A.iloc[2, 0] == pytest.approx(-0.37949186313694, rel=1e-7)
    np.testing.assert_allclose(
        np.diag(s.B.to_numpy()),
        [1.0619488070835, 0.958319855564657, 1.05761507463941],
        rtol=1e-7,
    )
    assert s.log_likelihood == pytest.approx(-640.893884193095, rel=1e-10)
    assert s.overid["statistic"] == pytest.approx(26.969937368031, rel=1e-7)
    assert s.table.loc["A[2,1]", "se"] == pytest.approx(0.0741781584566806, rel=1e-6)
    assert s.table.loc["B[1,1]", "se"] == pytest.approx(0.0617245206451364, rel=1e-6)


def test_constrained_var_refuses_ols_post_estimation():
    f = sp.var(_var3(), variables=["y1", "y2", "y3"], lags=2, constraints=CNS)
    with pytest.raises(MethodIncompatibility, match="constraints="):
        f.granger_table()
    with pytest.raises(MethodIncompatibility, match="constraints="):
        f.irf(5, ci="asymptotic")
    # point responses only need the coefficients and the covariance
    assert len(f.irf(5)["irf"]) == 9


@pytest.mark.parametrize(
    "bad, msg",
    [
        (["[y1]L.y2 = 0", "[y1]L.y2 = 1"], "contradict"),
        (["[y9]L.y2 = 0"], "not a coefficient"),
        (["[y1]L.y2"], "exactly one"),
    ],
)
def test_constrained_var_bad_constraints(bad, msg):
    with pytest.raises(MethodIncompatibility, match=msg):
        sp.var(_var3(), variables=["y1", "y2", "y3"], lags=2, constraints=bad)


# --------------------------------------------------------- restricted VEC
ACNS = ["[D_y1]L._ce2=0", "[D_y2]L._ce1=0"]
BCNS = ["[_ce1]y1=1", "[_ce1]y2=0", "[_ce2]y1=0", "[_ce2]y2=1"]


def test_vec_alpha_beta_constraints_match_stata():
    # Stata 18: constraint 1 [D_y1]L1._ce2=0, 2 [D_y2]L1._ce1=0,
    #   3 [_ce1]y1=1, 4 [_ce1]y2=0, 5 [_ce2]y1=0, 6 [_ce2]y2=1
    #   vec y1 y2 y3, rank(2) lags(2) trend(constant) aconstraints(1/2)
    #       bconstraints(3/6) ltolerance(1e-14) iterate(5000)
    #   e(ll) -610.814800117843  e(chi2_res) .394093964567674  e(df_lr) 2
    #   e(aic) 7.95968101414991  e(k_rank) 18
    #   beta _ce1:y3 -.787372449822197 (se .029265182723927)
    #        _ce2:y3 -1.19409725235026 (se .0215312618251545)
    #        _ce1:_cons .793052957167618  _ce2:_cons .606118567928005
    #   _b[D_y1:L._ce1] -.368561639551311 (se .0749250078668484)
    #   _b[D_y3:L._ce2] .0689423164955516 (se .0637694573039478)
    #   _b[D_y2:LD.y3] .149921346676422 (se .215221177876137)
    #   _b[D_y3:_cons] -.214317028000736 (se .0777851691019255)
    g = sp.vec(
        _vec3(),
        ["y1", "y2", "y3"],
        lags=1,
        rank=2,
        trend="c",
        alpha_constraints=ACNS,
        beta_constraints=BCNS,
    )
    # 1e-8 / 1e-6: Stata's switching algorithm stops at its tolerance
    assert g.log_likelihood == pytest.approx(-610.814800117843, rel=1e-11)
    assert g.restriction_test["statistic"] == pytest.approx(0.394093964567674, rel=1e-6)
    assert g.restriction_test["df"] == 2
    assert g.n_params == 18
    assert g.aic == pytest.approx(7.95968101414991, rel=1e-10)
    assert g.beta.loc["y3", "_ce1"] == pytest.approx(-0.787372449822197, rel=1e-8)
    assert g.beta.loc["y3", "_ce2"] == pytest.approx(-1.19409725235026, rel=1e-8)
    assert g.beta.loc["_cons", "_ce1"] == pytest.approx(0.793052957167618, rel=1e-7)
    assert g.beta.loc["_cons", "_ce2"] == pytest.approx(0.606118567928005, rel=1e-7)
    assert g.beta_se.loc["y3", "_ce1"] == pytest.approx(0.029265182723927, rel=1e-6)
    assert g.beta_se.loc["y3", "_ce2"] == pytest.approx(0.0215312618251545, rel=1e-6)
    c1, c2, c3 = g.coefs["D_y1"], g.coefs["D_y2"], g.coefs["D_y3"]
    assert c1.loc["L._ce1", "coef"] == pytest.approx(-0.368561639551311, rel=1e-7)
    assert c1.loc["L._ce1", "se"] == pytest.approx(0.0749250078668484, rel=1e-6)
    assert c1.loc["L._ce2", "coef"] == pytest.approx(0.0, abs=1e-12)
    assert c3.loc["L._ce2", "coef"] == pytest.approx(0.0689423164955516, rel=1e-7)
    assert c3.loc["L._ce2", "se"] == pytest.approx(0.0637694573039478, rel=1e-6)
    assert c2.loc["LD.y3", "coef"] == pytest.approx(0.149921346676422, rel=1e-7)
    assert c2.loc["LD.y3", "se"] == pytest.approx(0.215221177876137, rel=1e-6)
    assert c3.loc["_cons", "coef"] == pytest.approx(-0.214317028000736, rel=1e-7)
    assert c3.loc["_cons", "se"] == pytest.approx(0.0777851691019255, rel=1e-6)


def test_vec_beta_overidentified_matches_stata():
    # Stata 18: constraint 7 [_ce1]y3=-0.8
    #   vec y1 y2 y3, rank(2) lags(2) trend(constant) bconstraints(3/7)
    #   e(ll) -610.657768305525  e(chi2_res) .0800303399309996  e(df_lr) 1
    #   _b[D_y1:L._ce1] -.328472779609417 (se .0936154322649396)
    #   beta _ce2:y3 -1.19201205839856 (se .0213370522357045)
    h = sp.vec(
        _vec3(),
        ["y1", "y2", "y3"],
        lags=1,
        rank=2,
        trend="c",
        beta_constraints=BCNS + ["[_ce1]y3=-0.8"],
    )
    assert h.log_likelihood == pytest.approx(-610.657768305525, rel=1e-11)
    assert h.restriction_test["statistic"] == pytest.approx(
        0.0800303399309996, rel=1e-6
    )
    assert h.restriction_test["df"] == 1
    assert h.beta.loc["y3", "_ce1"] == pytest.approx(-0.8, abs=1e-12)
    assert h.beta.loc["y3", "_ce2"] == pytest.approx(-1.19201205839856, rel=1e-8)
    assert h.beta_se.loc["y3", "_ce2"] == pytest.approx(0.0213370522357045, rel=1e-6)
    a = h.coefs["D_y1"].loc["L._ce1"]
    assert a["coef"] == pytest.approx(-0.328472779609417, rel=1e-7)
    assert a["se"] == pytest.approx(0.0936154322649396, rel=1e-6)


def test_vec_just_identifying_alpha_constraints_keep_likelihood():
    # two zeros in alpha with rank 2 only rotate beta: same likelihood and
    # parameter count as the unrestricted model; beta is not identified
    d = _vec3()
    u = sp.vec(d, ["y1", "y2", "y3"], lags=1, rank=2, trend="c")
    with pytest.warns(Warning, match="do not identify beta"):
        f = sp.vec(
            d, ["y1", "y2", "y3"], lags=1, rank=2, trend="c", alpha_constraints=ACNS
        )
    assert f.log_likelihood == pytest.approx(u.log_likelihood, rel=1e-11)
    assert f.n_params == u.n_params
    assert f.restriction_test is None


def test_vec_constraint_on_unknown_coefficient():
    with pytest.raises(MethodIncompatibility, match="beta_constraints"):
        sp.vec(
            _vec3(), ["y1", "y2", "y3"], lags=1, rank=2, beta_constraints=["[_ce3]y1=1"]
        )


# ----------------------------------------------------------- vecrank, ic
def test_vecrank_ic_table_matches_stata():
    # Stata 18: vecrank y1 y2 y3, lags(2) trend(constant) ic max
    #   rank params LL         SBIC     HQIC     AIC
    #   0    12  -642.03313  8.511503 8.373363 8.2789
    #   3    21  -609.21542  8.384464 8.14272  7.97741
    # and e(ll) of vec ..., rank(r) lags(2) trend(constant):
    #   r=1 -623.245117114172 (sbic 8.43388828980888), r=2 -610.617753135559
    from statspai.timeseries._vecrank_ic import vecrank_ic

    t = vecrank_ic(_vec3(), ["y1", "y2", "y3"], lags=1, trend="c")
    assert t["params"].tolist() == [12, 17, 20, 21]
    assert t.loc[1, "ll"] == pytest.approx(-623.245117114172, rel=1e-11)
    assert t.loc[2, "ll"] == pytest.approx(-610.617753135559, rel=1e-11)
    assert t.loc[1, "sbic"] == pytest.approx(8.43388828980888, rel=1e-11)
    # printed to 5 decimals by vecrank
    assert t.loc[0, "ll"] == pytest.approx(-642.03313, abs=6e-6)
    assert t.loc[3, "ll"] == pytest.approx(-609.21542, abs=6e-6)
    assert t.loc[0, "hqic"] == pytest.approx(8.373363, abs=6e-7)
    assert t.loc[3, "aic"] == pytest.approx(7.97741, abs=6e-6)
    assert t.attrs["selected"]["sbic"] == 2
    # the same table rides on sp.johansen's result
    j = sp.johansen(_vec3(), ["y1", "y2", "y3"], lags=1, trend="c")
    pd.testing.assert_frame_equal(j.ic_table, t, rtol=1e-12)
    assert j.ic_table.attrs["selected"] == t.attrs["selected"]


# ------------------------------------------------- new public functions
def _midas_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    lags = sp.midas_lags(x, m=3, lags=6)
    w = np.exp(-0.4 * np.arange(1, 7))
    w /= w.sum()
    y = 1 + 2 * lags.fillna(0).to_numpy() @ w + 0.3 * rng.normal(size=100)
    return lags.assign(y=y)


def test_midas_umidas_is_ols():
    # weights='umidas' is least squares on the lag columns
    d = _midas_frame()
    cols = [c for c in d.columns if c.startswith("x_")]
    f = sp.midas(d, "y", cols, weights="umidas")
    s = d.dropna()
    X = np.column_stack([np.ones(len(s)), s[cols].to_numpy()])
    b = np.linalg.lstsq(X, s["y"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(f.params.to_numpy(), b, rtol=1e-10)
    # nealmon: lag coefficients are b times weights that sum to one
    g = sp.midas(d, "y", cols, n_theta=1)
    lw = g.lag_weights["x"]
    assert lw["coef"].sum() == pytest.approx(g.params["x"], rel=1e-12)
    pred = g.predict(d.dropna())
    np.testing.assert_allclose(pred.to_numpy(), g.fitted.to_numpy(), rtol=1e-12)


def test_midas_input_errors():
    d = _midas_frame()
    with pytest.raises(MethodIncompatibility, match="list of lag columns"):
        sp.midas(d, "y", "x_1")
    with pytest.raises(MethodIncompatibility, match="weights="):
        sp.midas(d, "y", ["x_1", "x_2", "x_3"], weights="almon")
    with pytest.raises(MethodIncompatibility, match="at least three"):
        sp.midas(d, "y", ["x_1", "x_2"])
    with pytest.raises(MethodIncompatibility, match="multiple"):
        sp.midas_lags(np.arange(7.0), m=3, lags=2)


def test_tvar_input_errors():
    d = pd.DataFrame(np.random.default_rng(0).normal(size=(80, 2)), columns=["a", "b"])
    with pytest.raises(MethodIncompatibility, match="delay"):
        sp.tvar(d, lags=1, delay=2)
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.tvar(d, lags=1, trim=0.6)
    with pytest.raises(MethodIncompatibility, match="reps"):
        sp.tvar(d, lags=1).linearity_test(reps=5)


def test_panel_var_refuses_unbalanced_panel():
    rng = np.random.default_rng(1)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(30), 6),
            "t": np.tile(np.arange(6), 30),
            "a": rng.normal(size=180),
            "b": rng.normal(size=180),
        }
    )
    with pytest.raises(MethodIncompatibility, match="unbalanced"):
        sp.panel_var(d.iloc[1:], ["a", "b"], "id", "t")
    with pytest.raises(MethodIncompatibility, match="transformation"):
        sp.panel_var(d, ["a", "b"], "id", "t", transformation="within")


def test_gw_and_fluctuation_input_errors():
    e = np.random.default_rng(2).normal(size=50)
    with pytest.raises(MethodIncompatibility, match="not both"):
        sp.gw_test(e, e, loss_diff=e)
    with pytest.raises(MethodIncompatibility, match="window"):
        sp.fluctuation_test(e, e * 2, window=60)
    from statspai.exceptions import NumericalInstability

    with pytest.raises(NumericalInstability):
        sp.fluctuation_test(e, e, window=20)
