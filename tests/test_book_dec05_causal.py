"""Book problem reports, December 2026 round: DiD / synth / DML / QTE fixes.

Every reference number below was produced by Stata 18 on the CSV written by
the same generator (``import delimited ..., asdouble``); the command sits
next to the number.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

# --------------------------------------------------------------------------
# fect(cv=True, seed=): the CV folds follow seed when random_state is None
# --------------------------------------------------------------------------


def _fect_panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n, t_len = 30, 12
    f = rng.normal(size=t_len)
    lam = rng.normal(size=n)
    rows = []
    for i in range(n):
        for t in range(t_len):
            d = int(i < 8 and t >= 8)
            rows.append(
                (i, t, d, lam[i] * f[t] + 0.1 * t + 2 * d + rng.normal(scale=0.5))
            )
    return pd.DataFrame(rows, columns=["u", "t", "d", "y"])


def _fect_cv(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.fect(
            df,
            y="y",
            treat="d",
            unit="u",
            time="t",
            method="ife",
            cv=True,
            r_range=(0, 3),
            k=5,
            **kw,
        )


def test_fect_cv_folds_follow_seed():
    df = _fect_panel()
    a, b = _fect_cv(df, seed=1), _fect_cv(df, seed=1)
    c = _fect_cv(df, random_state=1)
    # Same seed -> the same folds: fold scores identical, not just close.
    np.testing.assert_array_equal(
        np.asarray(a.model_info["cv"]["fold_scores"]),
        np.asarray(b.model_info["cv"]["fold_scores"]),
    )
    # seed= alone is the same stream as random_state=seed.
    np.testing.assert_array_equal(
        np.asarray(a.model_info["cv"]["fold_scores"]),
        np.asarray(c.model_info["cv"]["fold_scores"]),
    )
    assert a.estimate == b.estimate == c.estimate


# --------------------------------------------------------------------------
# did_imputation pretrends: Stata's F(k, G - 1) next to the chi-square
# --------------------------------------------------------------------------


def _bjs_panel() -> pd.DataFrame:
    rng = np.random.default_rng(606)
    n, t_len = 40, 8
    g = rng.choice([0, 4, 5, 6], size=n)
    rows = []
    for i in range(n):
        a = rng.normal()
        for t in range(1, t_len + 1):
            y = (
                a
                + 0.2 * t
                + 0.15 * t * (g[i] == 6)
                + (g[i] > 0) * (t >= g[i]) * 1.0
                + rng.normal()
            )
            rows.append((i + 1, t, g[i], round(y, 6)))
    return pd.DataFrame(rows, columns=["id", "t", "g", "y"])


def test_did_imputation_pretrend_f_matches_stata():
    df = _bjs_panel()
    df["fy"] = df["g"].where(df["g"] != 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.did_imputation(
            df,
            y="y",
            group="id",
            time="t",
            first_treat="fy",
            horizon=[0, 1, 2],
            pretrends=3,
        )
    pt = res.model_info["pretrend_test"]
    # Stata: gen fy = g if g != 0
    #        did_imputation y id t fy, horizons(0/2) pretrends(3)
    #        e(pre_F) = .881635135905129, e(pre_p) = .459005957073983,
    #        e(pre_df) = 39
    # 1e-6: did_imputation solves the fixed effects iteratively (15 sweeps),
    # we solve them exactly; the two agree to 1.7e-8 here.
    assert pt["f_statistic"] == pytest.approx(0.881635135905129, rel=1e-6)
    assert pt["f_pvalue"] == pytest.approx(0.459005957073983, rel=1e-6)
    assert pt["df_denom"] == 39.0
    assert pt["df_num"] == 3.0
    # identity: F is the chi-square divided by the number of leads
    assert pt["f_statistic"] == pytest.approx(pt["statistic"] / 3, rel=1e-14)


# --------------------------------------------------------------------------
# sp.dml: n_folds inferred from fold_indices; store_oof for PLR / PLIV
# --------------------------------------------------------------------------


def _dml_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["d"] = 0.6 * df.x1 - 0.3 * df.x2 + rng.normal(size=n)
    df["y"] = 1.2 * df.d + df.x1 + 0.5 * df.x2 + rng.normal(size=n)
    df["fold"] = np.arange(n) % 3 + 1
    return df


def test_dml_infers_n_folds_from_fold_indices():
    df = _dml_frame()
    kw = dict(ml_g="linear", ml_m="linear", fold_indices="fold")
    inferred = sp.dml(df, "y", "d", ["x1", "x2"], **kw)
    explicit = sp.dml(df, "y", "d", ["x1", "x2"], n_folds=3, **kw)
    assert inferred.model_info["n_folds"] == 3
    assert inferred.estimate == explicit.estimate
    assert inferred.se == explicit.se
    with pytest.raises(MethodIncompatibility, match="define 3 folds"):
        sp.dml(df, "y", "d", ["x1", "x2"], n_folds=4, **kw)


def test_dml_plr_store_oof_reproduces_stata_ddml():
    df = _dml_frame()
    res = sp.dml(
        df,
        "y",
        "d",
        ["x1", "x2"],
        ml_g="linear",
        ml_m="linear",
        fold_indices="fold",
        store_oof=True,
    )
    t = res.get_residuals()
    assert list(t["fold_id"].unique()) == [0, 1, 2]
    # identity: the PLR estimate is the no-intercept slope of the retained
    # residuals, and its score sums to zero
    u, v = t["y_resid"].to_numpy(), t["d_resid"].to_numpy()
    assert res.estimate == pytest.approx(np.sum(u * v) / np.sum(v * v), rel=1e-13)
    assert abs(t["psi"].sum()) <= 1e-10 * np.abs(t["psi"]).sum()
    # identity: l_hat / m_hat are the out-of-fold OLS predictions
    for k in (1, 2, 3):
        tr, te = df["fold"] != k, (df["fold"] == k).to_numpy()
        Xtr = np.column_stack([np.ones(tr.sum()), df.loc[tr, ["x1", "x2"]]])
        Xte = np.column_stack([np.ones(te.sum()), df.loc[te, ["x1", "x2"]]])
        beta = np.linalg.lstsq(Xtr, df.loc[tr, "y"], rcond=None)[0]
        np.testing.assert_allclose(t.loc[te, "l_hat"], Xte @ beta, rtol=1e-12)
    # Stata ddml (same folds, OLS learners):
    #   ddml init partial, foldvar(fold)
    #   ddml E[Y|X]: reg y x1 x2 ;  ddml E[D|X]: reg d x1 x2
    #   ddml crossfit ;  ddml estimate, robust
    #   _b[d] = 1.2229769031877, _se[d] = .0711848048316375
    # ddml regresses the residuals with a constant and reports HC1; from the
    # retained table that is:
    X = np.column_stack([np.ones_like(v), v])
    beta = np.linalg.lstsq(X, u, rcond=None)[0]
    e = u - X @ beta
    bread = np.linalg.inv(X.T @ X)
    n = len(u)
    vcov = bread @ (X.T * e**2) @ X @ bread * n / (n - 2)
    # 1e-10: the ddml numbers are printed to 15 significant digits
    assert beta[1] == pytest.approx(1.2229769031877, rel=1e-10)
    assert np.sqrt(vcov[1, 1]) == pytest.approx(0.0711848048316375, rel=1e-10)
    # get_oof() is IRM's bundle; a PLR fit points to get_residuals()
    with pytest.raises(ValueError, match="get_residuals"):
        res.get_oof()


def test_dml_pliv_store_oof_and_repeats():
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "z": rng.normal(size=n)})
    df["d"] = 0.8 * df.z + 0.5 * df.x1 + rng.normal(size=n)
    df["y"] = 1.0 * df.d + df.x1 + rng.normal(size=n)
    res = sp.dml(
        df,
        "y",
        "d",
        ["x1"],
        model="pliv",
        instrument="z",
        ml_g="linear",
        ml_m="linear",
        ml_r="linear",
        n_rep=2,
        store_oof=True,
    )
    t = res.get_residuals()
    assert sorted(t["rep"].unique()) == [0, 1]
    for rep in (0, 1):
        b = res.get_residuals(rep=rep)
        z, u, v = b["z_resid"], b["y_resid"], b["d_resid"]
        # identity: the PLIV estimate of each repeat is sum(z u) / sum(z v)
        theta = float(np.sum(z * u) / np.sum(z * v))
        assert theta == pytest.approx(res.model_info["theta_all_reps"][rep], 1e-12)
        np.testing.assert_allclose(b["r_hat"], b["z"] - z, rtol=0, atol=1e-12)
    with pytest.raises(IndexError):
        res.get_residuals(rep=2)


def test_dml_iivm_store_oof_keeps_the_residual_table():
    rng = np.random.default_rng(2)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "z": rng.integers(0, 2, n)})
    df["d"] = ((df.z + rng.normal(size=n)) > 0.5).astype(float)
    df["y"] = df.d + df.x1 + rng.normal(size=n)
    res = sp.dml(df, "y", "d", ["x1"], model="iivm", instrument="z", store_oof=True)
    t = res.get_residuals()
    assert t.psi_y.mean() / t.psi_d.mean() == pytest.approx(res.estimate, rel=1e-12)


# --------------------------------------------------------------------------
# sp.qte(method='firpo_qte'): trim= / trim_method= ; QTEResult.detail
# --------------------------------------------------------------------------


def _qte_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 800
    x1 = rng.normal(size=n)
    x2 = (rng.random(n) < 0.4).astype(float)
    p = 1 / (1 + np.exp(-(-2.5 + 2.2 * x1 + 0.8 * x2)))
    d = (rng.random(n) < p).astype(float)
    y = np.round(2 + 1.0 * d + 1.5 * x1 + x2 + rng.normal(size=n) * (1 + 0.5 * d), 6)
    return pd.DataFrame({"y": y, "d": d, "x1": np.round(x1, 6), "x2": x2})


def _qte(df, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = sp.qte(
            df,
            y="y",
            treatment="d",
            controls=["x1", "x2"],
            quantiles=[0.25, 0.5, 0.75],
            se="analytic",
            **kw,
        )
    return res, w


@pytest.mark.parametrize("trim, n_dropped", [(0.001, 12), (0.05, 317)])
def test_qte_drop_rule_trims_the_rows_ivqte_trims(trim, n_dropped):
    from statspai.qte._firpo import firpo_quantiles, logit_pscore

    df = _qte_frame()
    res, w = _qte(df, trim=trim, trim_method="drop")
    # Stata: ivqte y (d), quantiles(0.25 0.5 0.75) continuous(x1) dummy(x2)
    #   [trim(0.05)] -> "12 observations have been trimmed. 788 observations
    #   are left" (default trim 0.001); "317 ... trimmed. 483 ... left"
    #   with trim(0.05).
    mi = res.model_info
    assert mi["n_trimmed_low"] + mi["n_trimmed_high"] == n_dropped
    assert res.n_obs == len(df) - n_dropped
    assert any(issubclass(x.category, AssumptionWarning) for x in w)
    # identity: the drop rule is the Firpo estimator on the kept rows with
    # their original scores
    X, d, y = df[["x1", "x2"]].to_numpy(), df["d"].to_numpy(), df["y"].to_numpy()
    p = logit_pscore(X, d, trim=None)
    keep = (p >= trim) & (p <= 1 - trim)
    q1, q0 = firpo_quantiles(y[keep], d[keep], p[keep], res.quantiles)
    np.testing.assert_allclose(res.effects, q1 - q0, rtol=0, atol=0)


def test_qte_clip_default_is_unchanged_and_warns():
    from statspai.qte._firpo import firpo_quantiles, logit_pscore

    df = _qte_frame()
    res, w = _qte(df)
    X, d, y = df[["x1", "x2"]].to_numpy(), df["d"].to_numpy(), df["y"].to_numpy()
    p = np.clip(logit_pscore(X, d, trim=None), 0.001, 0.999)
    q1, q0 = firpo_quantiles(y, d, p, res.quantiles)
    np.testing.assert_allclose(res.effects, q1 - q0, rtol=0, atol=0)
    assert res.n_obs == len(df)
    assert res.model_info["n_trimmed_low"] == 12
    msgs = [str(x.message) for x in w if issubclass(x.category, AssumptionWarning)]
    assert any("12 of 800" in m and "trim_method='drop'" in m for m in msgs)


def test_qte_trim_options_are_validated():
    df = _qte_frame()
    with pytest.raises(MethodIncompatibility, match="trim_method"):
        _qte(df, trim_method="cut")
    with pytest.raises(MethodIncompatibility, match="trim"):
        _qte(df, trim=0.6)
    with pytest.raises(MethodIncompatibility, match="Firpo"):
        sp.qte(df, y="y", treatment="d", method="conditional_qr", trim_method="drop")


def test_qte_result_detail_is_the_tidy_table():
    df = _qte_frame()
    res, _ = _qte(df)
    pd.testing.assert_frame_equal(res.detail, res.to_frame())
    assert list(res.detail["qte"]) == list(res.effects)


# --------------------------------------------------------------------------
# sp.synth: regression V through synth's sweep rule; custom_v= (customV())
# --------------------------------------------------------------------------


def _synth_panel() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    n_units, t_len = 16, 12
    rows = []
    for u in range(1, n_units + 1):
        a = rng.uniform(20, 50)
        b = rng.uniform(10, 40)
        f = rng.normal(0, 1)
        lvl = 5 + 0.08 * a - 0.05 * b + f
        for t in range(1, t_len + 1):
            y = lvl + 0.3 * t * (1 + 0.2 * f) + rng.normal(0, 0.3)
            rows.append([u, t, y, a + rng.normal(0, 0.5), b, rng.normal(3, 1)])
    df = pd.DataFrame(rows, columns=["unit", "year", "y", "a", "b", "x"])
    mix = {2: 0.5, 3: 0.3, 4: 0.2}  # unit 1 is a mix of units 2-4 plus noise
    for col in ("y", "a", "b", "x"):
        blend = sum(w * df.loc[df.unit == k, col].to_numpy() for k, w in mix.items())
        df.loc[df.unit == 1, col] = blend + rng.normal(0, 0.05, t_len)
    df[["y", "a", "b", "x"]] = df[["y", "a", "b", "x"]].round(6)
    df["c"] = (100.0 - df["a"] - df["b"]).round(6)  # a + b + c = 100
    return df[["unit", "year", "y", "a", "b", "c", "x"]]


_SYNTH_PRED = [(c, slice(1, 9), "mean") for c in ["a", "b", "c", "x"]] + [
    ("y", t, "mean") for t in (2, 5, 9)
]


def _synth(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.synth(
            df,
            outcome="y",
            unit="unit",
            time="year",
            treated_unit=1,
            treatment_time=10,
            special_predictors=_SYNTH_PRED,
            placebo=False,
            **kw,
        )


def _pre_rmspe(res) -> float:
    gap = np.asarray(res.model_info["Y_treated"]) - np.asarray(
        res.model_info["Y_synth"]
    )
    return float(np.sqrt(np.mean(gap[:9] ** 2)))  # years 1-9 are pre-treatment


def test_synth_regression_v_collinear_predictors_matches_stata():
    res = _synth(_synth_panel(), v_method="regression")
    v = res.model_info["v_weights"]["v_weight"].to_numpy()
    # Stata: synth y a(1(1)9) b(1(1)9) c(1(1)9) x(1(1)9) y(2) y(5) y(9),
    #        trunit(1) trperiod(10)      -> diag(e(V_matrix)):
    stata_v = [
        0.0179078885,
        0.0079882099,
        0.0151136157,
        0.0055900388,
        0.1569727268,
        0.3274580239,
        0.4689694965,
    ]
    # 1e-8: Stata prints V to 10 decimals (a minimum-norm solve gave
    # 0.01838 for the first entry, off in the third digit)
    np.testing.assert_allclose(v / v.sum(), stata_v, rtol=0, atol=1e-9)
    # e(W_weights), printed to 3 decimals: 2 .395, 3 .353, 4 .169, 6 .047,
    # 9 .029, 12 .007
    w = res.model_info["weights"].set_index("unit")["weight"]
    for unit, ref in {
        2: 0.395,
        3: 0.353,
        4: 0.169,
        6: 0.047,
        9: 0.029,
        12: 0.007,
    }.items():  # noqa: E501
        assert w.loc[unit] == pytest.approx(ref, abs=5e-4)
    # e(RMSPE) = .0551453358; 1e-4: Stata's optimiser stops earlier than ours
    assert _pre_rmspe(res) == pytest.approx(0.0551453358, rel=1e-4)


@pytest.mark.parametrize(
    "custom_v, stata_w, stata_rmspe",
    [
        (
            [1, 2, 1, 1, 3, 3, 3],
            {2: 0.405, 3: 0.368, 4: 0.165, 6: 0.024, 12: 0.029, 13: 0.009},
            0.0611116528,
        ),
        (
            [5, 0, 0, 1, 1, 1, 1],
            {2: 0.442, 3: 0.390, 4: 0.148, 6: 0.011, 9: 0.009},
            0.0602500828,
        ),
    ],
)
def test_synth_custom_v_matches_stata_customV(custom_v, stata_w, stata_rmspe):
    # Stata: synth y a(1(1)9) b(1(1)9) c(1(1)9) x(1(1)9) y(2) y(5) y(9),
    #        trunit(1) trperiod(10) customV(<custom_v>)
    #        -> e(W_weights) (3 decimals) and e(RMSPE)
    res = _synth(_synth_panel(), custom_v=custom_v)
    assert res.model_info["v_method"] == "custom"
    np.testing.assert_allclose(
        res.model_info["custom_v"], np.asarray(custom_v) / sum(custom_v), rtol=1e-15
    )
    w = res.model_info["weights"].set_index("unit")["weight"]
    for unit, ref in stata_w.items():
        assert w.loc[unit] == pytest.approx(ref, abs=5e-4)
    assert w.sum() - w.reindex(list(stata_w)).sum() < 5e-4  # no other donor
    # RMSPE from Stata's own (unrounded) weights; ours to 1e-4 relative
    assert _pre_rmspe(res) == pytest.approx(stata_rmspe, rel=1e-4)


def test_synth_custom_v_validation_and_placebos():
    df = _synth_panel()
    with pytest.raises(MethodIncompatibility, match="weight"):
        _synth(df, custom_v=[1, 2, 3])
    with pytest.raises(MethodIncompatibility, match="nested"):
        _synth(df, custom_v=[1] * 7, v_method="nested")
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        _synth(df, custom_v=[1, -1, 1, 1, 1, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.synth(
            df,
            outcome="y",
            unit="unit",
            time="year",
            treated_unit=1,
            treatment_time=10,
            special_predictors=_SYNTH_PRED,
            custom_v=[1] * 7,
            placebo=True,
        )
    # every donor gets a placebo fit under the same custom V
    assert res.model_info["n_placebos"] == 15


# --------------------------------------------------------------------------
# callaway_santanna(weights_period='base'): csdid's time-varying weights
# --------------------------------------------------------------------------


def _cs_panel() -> pd.DataFrame:
    rng = np.random.default_rng(55)
    n = 90
    g = rng.choice([0, 2003, 2005], size=n, p=[0.4, 0.3, 0.3])
    rows = []
    for i in range(n):
        a = rng.normal()
        b = rng.uniform(1, 5)
        for t in range(2001, 2007):
            te = (t >= g[i]) * (g[i] > 0) * (1 + 0.5 * (t - g[i]))
            w = round(b * (1 + 0.15 * (t - 2001)) + rng.uniform(0, 0.5), 4)
            y = round(a + 0.3 * (t - 2001) + te + rng.normal(), 6)
            rows.append((i + 1, t, g[i], y, w))
    return pd.DataFrame(rows, columns=["id", "year", "g", "y", "w"])


def test_cs_base_period_weights_match_csdid():
    df = _cs_panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.callaway_santanna(
            df,
            y="y",
            g="g",
            t="year",
            i="id",
            weights="w",
            estimator="reg",
            parity="stata",
            weights_period="base",
        )
        dyn = sp.aggte(res, type="dynamic")
        grp = sp.aggte(res, type="group")
    # Stata: csdid y [iw=w], ivar(id) time(year) gvar(g) method(reg)
    #        e(b) / sqrt(diag(e(V))) for the ATT(g, t) cells:
    stata = {
        (2003, 2002): (0.305570301, 0.332873800),
        (2003, 2003): (0.608066434, 0.386225208),
        (2003, 2004): (1.006430199, 0.339449593),
        (2003, 2005): (1.639964523, 0.293726385),
        (2003, 2006): (2.273258773, 0.375909916),
        (2005, 2002): (-0.286015667, 0.348210148),
        (2005, 2003): (0.008497913, 0.355034806),
        (2005, 2004): (-0.268910701, 0.398473658),
        (2005, 2005): (0.588958726, 0.381489430),
        (2005, 2006): (1.210680392, 0.428575850),
    }
    det = res.detail.set_index(["group", "time"])
    for cell, (att, se) in stata.items():
        # 1e-8: csdid's e(b) printed to 9 decimals
        assert det.loc[cell, "att"] == pytest.approx(att, abs=1e-8)
        assert det.loc[cell, "se"] == pytest.approx(se, abs=1e-8)
    # estat simple: 1.221308824 (.219361165)
    assert res.estimate == pytest.approx(1.221308824, abs=1e-8)
    assert res.se == pytest.approx(0.219361165, abs=1e-8)
    # estat event: Tp0 .598516251 (.273947436), Tp3 2.273258773 (.375909916)
    ev = dyn.detail.set_index("relative_time")
    assert ev.loc[0, "att"] == pytest.approx(0.598516251, abs=1e-8)
    assert ev.loc[0, "se"] == pytest.approx(0.273947436, abs=1e-8)
    assert ev.loc[3, "att"] == pytest.approx(2.273258773, abs=1e-8)
    # estat group: GAverage 1.140967388 (.228109387), G2005 .899819559
    assert grp.estimate == pytest.approx(1.140967388, abs=1e-8)
    assert grp.se == pytest.approx(0.228109387, abs=1e-8)
    assert grp.detail.set_index("group").loc[2005, "att"] == pytest.approx(
        0.899819559, abs=1e-8
    )


def test_cs_time_varying_weights_still_refused_by_default():
    df = _cs_panel()
    with pytest.raises(MethodIncompatibility, match="weights_period='base'"):
        sp.callaway_santanna(df, y="y", g="g", t="year", i="id", weights="w")
    with pytest.raises(MethodIncompatibility, match="needs weights"):
        sp.callaway_santanna(df, y="y", g="g", t="year", i="id", weights_period="base")


def test_cs_base_weights_equal_constant_weights_when_constant():
    """With a weight that does not change within unit the two rules agree."""
    df = _cs_panel()
    df["w0"] = df.groupby("id")["w"].transform("first")
    kw = dict(y="y", g="g", t="year", i="id", weights="w0", estimator="reg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.callaway_santanna(df, **kw)
        b = sp.callaway_santanna(df, weights_period="base", **kw)
    assert b.estimate == pytest.approx(a.estimate, rel=1e-12)
    assert b.se == pytest.approx(a.se, rel=1e-12)
