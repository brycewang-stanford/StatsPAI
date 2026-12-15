"""Round-2 fixes from the December 2026 textbook reports (agent ``causal``).

* barrett-causal-inference-in-r C2: ``sp.weightit(method="optweight")``
  (R ``optweight`` parity in
  ``tests/reference_parity/test_weightit_optweight_parity.py``);
* barrett-causal-inference-in-r C3: energy weights code every level of a
  categorical covariate, as ``WeightIt`` does;
* barrett-causal-inference-in-r C4: weighted propensity-score AUC in
  ``sp.balance_diagnostics``;
* de-chaisemartin-dhaultfoeuille-did 4: ``sp.did_multiplegt_stat``
  (Stata parity in ``tests/reference_parity/test_did_multiplegt_stat_parity.py``);
* the-effect C1: ``sp.mhbounds`` (Stata ``rmhbounds``; parity in
  ``tests/reference_parity/test_mhbounds_parity.py``);
* clarke-applied-microeconometrics B1: ``sp.lprobust`` on a grid (Stata
  parity in ``tests/reference_parity/test_lprobust_grid_parity.py``) and
  top-level ``sp.mte`` / ``sp.ivmte_bounds``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.matching._energy import distance_matrix

# ---------------------------------------------------------------------------
# C4: weighted AUC of the propensity score
# ---------------------------------------------------------------------------


def _ps_frame(seed: int = 3, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    ps = 1 / (1 + np.exp(-0.8 * x))
    t = (rng.uniform(size=n) < ps).astype(int)
    # rounded scores create ties, which count one half
    return pd.DataFrame({"t": t, "x": x, "ps": np.round(ps, 2)})


def test_auc_unweighted_is_mann_whitney():
    df = _ps_frame()
    res = sp.balance_diagnostics(
        df, "t", ["x"], weights=np.ones(len(df)), ps=df["ps"].to_numpy()
    )
    s1 = df.loc[df.t == 1, "ps"]
    s0 = df.loc[df.t == 0, "ps"]
    # Mann-Whitney U / (n1 n0) is the AUC with ties counted one half
    u = stats.mannwhitneyu(s1, s0).statistic / (len(s1) * len(s0))
    assert res.summary_stats["ps_auc_raw"] == pytest.approx(u, abs=1e-12)
    # equal weights leave the AUC unchanged
    assert res.summary_stats["ps_auc_weighted"] == pytest.approx(u, abs=1e-12)


def test_auc_integer_weights_equal_replicated_rows():
    df = _ps_frame(seed=5)
    w = np.random.default_rng(1).integers(1, 4, size=len(df))
    res = sp.balance_diagnostics(df, "t", ["x"], weights=w, ps=df["ps"].to_numpy())
    rep = df.loc[df.index.repeat(w)].reset_index(drop=True)
    res_rep = sp.balance_diagnostics(
        rep, "t", ["x"], weights=np.ones(len(rep)), ps=rep["ps"].to_numpy()
    )
    # a frequency weight is the same as repeating the row
    assert res.summary_stats["ps_auc_weighted"] == pytest.approx(
        res_rep.summary_stats["ps_auc_raw"], abs=1e-12
    )
    # Book data (Barrett ch. 9, IPW ATE weights): raw 0.6540816326530612,
    # weighted 0.4989166366176167 = R pairwise / exact trapezoid
    # 0.498916636617634 (halfmoon 0.2.0 check_model_auc reports 0.498973
    # because its compute_auc re-sorts tied ROC points by fpr only).


def test_auc_zero_weight_group_raises():
    from statspai.matching.ps_diagnostics import _weighted_auc

    # balance_diagnostics rejects such weights before the AUC; the helper
    # guards itself as well
    with pytest.raises(MethodIncompatibility, match="weighted AUC"):
        _weighted_auc(np.array([0.2, 0.4]), np.array([0.3]), np.zeros(2), np.ones(1))
    # ties count one half: 0.3 beats 0.2, ties 0.3, loses to 0.4
    assert _weighted_auc(
        np.array([0.2, 0.3, 0.4]), np.array([0.3]), np.ones(3), np.ones(1)
    ) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# C3: energy weights code every level of a factor (WeightIt)
# ---------------------------------------------------------------------------


def _energy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 120
    x = np.round(rng.normal(size=n), 6)
    season = rng.choice(["peak", "regular", "value"], size=n, p=[0.3, 0.4, 0.3])
    sex = rng.choice(["f", "m"], size=n)
    lin = 0.5 * x + 0.6 * (season == "peak") - 0.4 * (sex == "m")
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-lin))).astype(int)
    return pd.DataFrame({"t": t, "x": x, "season": season, "sex": sex})


def test_energy_weights_invariant_to_reference_level():
    df = _energy_frame()
    w1 = sp.weightit(df, "t", ["x", "season"], method="energy").weights
    df2 = df.assign(
        season=df.season.map({"peak": "a_peak", "regular": "regular", "value": "value"})
    )
    df3 = df.assign(
        season=df.season.map({"peak": "peak", "regular": "regular", "value": "0_value"})
    )
    w2 = sp.weightit(df2, "t", ["x", "season"], method="energy").weights
    w3 = sp.weightit(df3, "t", ["x", "season"], method="energy").weights
    # every level enters the distance, so relabelling the base level is a
    # no-op (exact QP solution; 1e-8 covers the active-set solver)
    np.testing.assert_allclose(w1.to_numpy(), w2.to_numpy(), atol=1e-8)
    np.testing.assert_allclose(w1.to_numpy(), w3.to_numpy(), atol=1e-8)


def _energy_objective_att(w: np.ndarray, df: pd.DataFrame, lam: float = 1e-4) -> float:
    """WeightIt's ATT energy objective with every factor level coded."""
    X = np.column_stack(
        [df.x.to_numpy()]
        + [(df.season == lv).to_numpy(float) for lv in ("peak", "regular", "value")]
    )
    D = distance_matrix(X, "scaled_euclidean")
    tr = df.t.to_numpy() == 1
    v = w[~tr] / (~tr).sum()
    target = tr / tr.sum()
    return float(
        2 * v @ D[~tr] @ target - v @ D[np.ix_(~tr, ~tr)] @ v + 0.5 * lam * (v**2).sum()
    )


def test_energy_att_factor_objective_not_worse_than_weightit(book_fixture):
    df = _energy_frame()
    ours = sp.weightit(
        df, "t", ["x", "season"], method="energy", estimand="ATT"
    ).weights
    r_w = np.asarray(book_fixture["energy_factor"]["season_att"])
    # R: weightit(t ~ x + season, method="energy", estimand="ATT"),
    # WeightIt 1.7.0. OSQP stops early (max weight gap 8.5e-4), so the exact
    # solution is compared on the objective: ours must be no larger.
    assert (
        _energy_objective_att(ours.to_numpy(), df)
        <= _energy_objective_att(r_w, df) + 1e-12
    )
    np.testing.assert_allclose(ours.to_numpy(), r_w, atol=2e-3)


@pytest.fixture(scope="module")
def book_fixture() -> dict:
    import json
    from pathlib import Path

    p = (
        Path(__file__).parent
        / "reference_parity"
        / "_fixtures"
        / "book_dec05r2_causal.json"
    )
    return json.loads(p.read_text(encoding="utf-8"))


def test_energy_factor_matches_weightit(book_fixture):
    df = _energy_frame()
    ours = sp.weightit(df, "t", ["x", "season", "sex"], method="energy").weights
    # R: weightit(t ~ x + season + sex, method="energy", estimand="ATE"),
    # WeightIt 1.7.0 (factors season, sex). Max gap 5.6e-11; 1e-6 leaves
    # room for OSQP's stopping rule.
    np.testing.assert_allclose(
        ours.to_numpy(), book_fixture["energy_factor"]["season_sex"], atol=1e-6
    )


# ---------------------------------------------------------------------------
# C2: optweight
# ---------------------------------------------------------------------------


def _ow_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 150
    x1 = np.round(rng.normal(size=n), 6)
    x2 = np.round(rng.gamma(2.0, 1.5, size=n), 6)
    b = (rng.uniform(size=n) < 0.4).astype(float)
    g3 = rng.choice(["a", "b", "c"], size=n)
    lin = 0.6 * x1 - 0.2 * x2 + 0.5 * b
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-lin))).astype(int)
    u = 0.4 * lin + rng.normal(size=n)
    m = np.where(u > 0.5, "hi", np.where(u > -0.5, "mid", "lo"))
    return pd.DataFrame({"t": t, "m": m, "x1": x1, "x2": x2, "b": b, "g3": g3})


def test_optweight_balance_within_tolerance():
    df = _ow_frame()
    res = sp.weightit(df, "t", ["x1", "x2", "b"], method="optweight", tols=0.05)
    w = res.weights.to_numpy()
    t = df.t.to_numpy() == 1
    # group sums equal group sizes
    assert w[t].sum() == pytest.approx(t.sum(), rel=1e-9)
    assert w[~t].sum() == pytest.approx((~t).sum(), rel=1e-9)
    for c in ("x1", "x2", "b"):
        x = df[c].to_numpy()
        diff = np.average(x[t], weights=w[t]) - np.average(x[~t], weights=w[~t])
        scale = 1.0 if c == "b" else np.sqrt((x[t].var(ddof=1) + x[~t].var(ddof=1)) / 2)
        # the tolerance is a constraint of the QP: 1e-8 is solver slack
        assert abs(diff) / scale <= 0.05 + 1e-8


def test_optweight_exact_balance_hits_full_sample_mean():
    df = _ow_frame()
    w = sp.weightit(df, "t", ["x1", "x2"], method="optweight").weights.to_numpy()
    t = df.t.to_numpy() == 1
    for c in ("x1", "x2"):
        x = df[c].to_numpy()
        # tols=0: both weighted means equal the full-sample mean
        assert np.average(x[t], weights=w[t]) == pytest.approx(x.mean(), abs=1e-9)
        assert np.average(x[~t], weights=w[~t]) == pytest.approx(x.mean(), abs=1e-9)


def test_optweight_att_keeps_treated_weights():
    df = _ow_frame()
    w = sp.weightit(
        df, "t", ["x1", "b"], method="optweight", estimand="ATT", tols=0.1
    ).weights
    np.testing.assert_array_equal(w[df.t == 1].to_numpy(), 1.0)


def test_optweight_errors():
    df = _ow_frame()
    with pytest.raises(MethodIncompatibility, match="tols has 2 values"):
        sp.weightit(df, "t", ["x1", "x2", "b"], method="optweight", tols=[0.1, 0.1])
    with pytest.raises(MethodIncompatibility, match="min_w must be a number below 1"):
        sp.weightit(df, "t", ["x1"], method="optweight", min_w=1.5)
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        sp.weightit(df, "t", ["x1"], method="optweight", tols=-0.1)
    # perfectly separated covariate: no non-negative weights balance it
    noise = np.random.default_rng(0).uniform(size=len(df))
    sep = df.assign(z=df.t * 10.0 + noise)
    with pytest.raises(MethodIncompatibility, match="no weights at or above min_w"):
        sp.weightit(sep, "t", ["z"], method="optweight")


# ---------------------------------------------------------------------------
# C1: Mantel-Haenszel bounds
# ---------------------------------------------------------------------------


def _mh_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    s = rng.integers(1, 9, size=n)
    d = (rng.uniform(size=n) < 0.25 + 0.05 * (s % 3)).astype(int)
    y = (rng.uniform(size=n) < 0.3 + 0.04 * s + 0.15 * d).astype(int)
    w = np.where(d == 1, 1, rng.integers(1, 4, size=n))
    return pd.DataFrame({"y": y, "d": d, "s": s, "w": w})


def test_mhbounds_gamma_one_is_mantel_haenszel():
    df = _mh_frame()
    res = sp.mhbounds(df, "y", "d", "s", gamma=[1.5])
    # Gamma = 1: central hypergeometric moments, the continuity-corrected
    # Mantel-Haenszel statistic
    E = V = 0.0
    for _, g in df.groupby("s"):
        N, n1, m = len(g), g.d.sum(), g.y.sum()
        E += n1 * m / N
        V += n1 * (N - n1) * m * (N - m) / (N**2 * (N - 1))
    Y = ((df.d == 1) & (df.y == 1)).sum()
    q = (abs(Y - E) - 0.5) / np.sqrt(V)
    row = res.detail.iloc[0]
    assert row["Gamma"] == 1.0
    assert row["Q_mh_plus"] == pytest.approx(q, abs=1e-12)
    assert row["Q_mh_minus"] == pytest.approx(q, abs=1e-12)
    assert row["p_mh_plus"] == pytest.approx(stats.norm.sf(q), abs=1e-14)


def test_mhbounds_monotone_and_critical_gamma():
    df = _mh_frame()
    res = sp.mhbounds(df, "y", "d", "s", gamma=np.arange(1.1, 2.01, 0.1))
    e_plus = res.detail["E_plus"].to_numpy()
    e_minus = res.detail["E_minus"].to_numpy()
    # stronger bias raises (lowers) the expected treated successes
    assert np.all(np.diff(e_plus) > 0) and np.all(np.diff(e_minus) < 0)
    above = res.detail.loc[res.detail.p_mh_plus > 0.05, "Gamma"]
    assert res.gamma_critical == pytest.approx(float(above.iloc[0]))


def test_mhbounds_weights_only_select_rows():
    df = _mh_frame()
    with pytest.warns(UserWarning, match="only whether a weight is positive"):
        a = sp.mhbounds(df, "y", "d", "s", weights="w")
    b = sp.mhbounds(df, "y", "d", "s")
    # weights 1..3 are all positive: same sample, same statistics
    np.testing.assert_allclose(a.detail.to_numpy(), b.detail.to_numpy(), atol=1e-14)
    df2 = df.assign(w=df.w.astype(float).where(df.index % 9 != 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c = sp.mhbounds(df2, "y", "d", "s", weights="w")
        dd = sp.mhbounds(df[df.index % 9 != 0], "y", "d", "s")
    # a missing matching weight is an unmatched unit
    np.testing.assert_allclose(c.detail.to_numpy(), dd.detail.to_numpy(), atol=1e-14)


def test_mhbounds_errors():
    df = _mh_frame()
    with pytest.raises(MethodIncompatibility, match="y must take only the values"):
        sp.mhbounds(df.assign(y=df.y * 2), "y", "d", "s")
    with pytest.raises(MethodIncompatibility, match="every gamma must be"):
        sp.mhbounds(df, "y", "d", "s", gamma=[0.5])
    with pytest.raises(DataInsufficient, match="no stratum holds"):
        sp.mhbounds(df.assign(d=1), "y", "d", "s")


# ---------------------------------------------------------------------------
# B1: lprobust on a grid; MTE at top level
# ---------------------------------------------------------------------------


def _lp_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 500
    x = np.round(rng.uniform(0, 10, n), 4)
    y = np.round(np.sin(x / 2) + 0.1 * x + rng.normal(0, 0.4, n), 6)
    return pd.DataFrame({"x": x, "y": y})


def test_lprobust_grid_agrees_with_point_function():
    df = _lp_frame()
    res = sp.lprobust(df, "y", "x", [2.0, 5.0], h=1.2)
    for _, row in res.table.iterrows():
        pt = sp.lprobust_at_point(
            df["x"].to_numpy(), df["y"].to_numpy(), row["eval"], h=1.2, b=1.2
        )
        # same algebra, two code paths
        assert row["tau_us"] == pytest.approx(pt.tau_us, abs=1e-12)
        assert row["tau_bc"] == pytest.approx(pt.tau_bc, abs=1e-12)
        assert row["se_us"] == pytest.approx(pt.se_us, abs=1e-12)
        assert row["se_rb"] == pytest.approx(pt.se_rb, abs=1e-12)


def test_lprobust_covgrid_diagonal_is_se_squared():
    df = _lp_frame()
    res = sp.lprobust(df, "y", "x", [3.0, 4.0], h=1.5, covgrid=True)
    np.testing.assert_allclose(
        np.diag(res.cov_rb), res.table.se_rb.to_numpy() ** 2, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.diag(res.cov_us), res.table.se_us.to_numpy() ** 2, rtol=1e-12
    )
    # windows 3 +/- 1.5 and 4 +/- 1.5 overlap: non-zero covariance
    assert abs(res.cov_rb.iloc[1, 0]) > 1e-6


def test_lprobust_errors():
    df = _lp_frame()
    with pytest.raises(MethodIncompatibility, match="bwselect must be one of"):
        sp.lprobust(df, "y", "x", bwselect="cv")
    with pytest.raises(MethodIncompatibility, match="eval_points must be finite"):
        sp.lprobust(df, "y", "x", [np.nan], h=1.0)
    with pytest.raises(MethodIncompatibility, match="neval must be at least 1"):
        sp.lprobust(df, "y", "x", neval=0)


def test_mte_family_top_level():
    import importlib

    mte = importlib.import_module("statspai.iv.mte")
    ivmte_lp = importlib.import_module("statspai.iv.ivmte_lp")

    assert sp.mte is mte.mte and sp.MTEResult is mte.MTEResult
    assert sp.ivmte_bounds is ivmte_lp.ivmte_bounds
    assert sp.IVMTEBounds is ivmte_lp.IVMTEBounds
    assert {"mte", "MTEResult", "ivmte_bounds", "IVMTEBounds", "lprobust"} <= set(
        sp.__all__
    )


# ---------------------------------------------------------------------------
# did_multiplegt_stat
# ---------------------------------------------------------------------------


def _stat_panel(seed: int = 0, effect: float = 1.5, G: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(G):
        d = int(rng.integers(0, 3))
        a = rng.normal()
        for t in range(4):
            if t and rng.uniform() < 0.3:
                d = int(rng.integers(0, 3))
            rows.append((g, t, d, a + effect * d + 0.5 * t + rng.normal()))
    return pd.DataFrame(rows, columns=["g", "t", "d", "y"])


def test_stat_two_periods_closed_form():
    # two periods, one baseline level: AS is the mean of the switchers'
    # (dY - mean stayer dY) / dD
    df = pd.DataFrame(
        {
            "g": np.repeat(np.arange(6), 2),
            "t": np.tile([1, 2], 6),
            "d": [0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1],
            "y": [0.0, 2.0, 1.0, 5.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.4, 0.0, 1.1],
        }
    )
    res = sp.did_multiplegt_stat(df, "y", "g", "t", "d", estimator="as")
    m0 = np.mean([0.5, 0.0, 0.4])
    expected = np.mean([(2.0 - m0) / 1, (4.0 - m0) / 2, (1.1 - m0) / 1])
    assert res.estimate == pytest.approx(expected, abs=1e-12)
    was = sp.did_multiplegt_stat(df, "y", "g", "t", "d", estimator="was")
    # WAS: sum of (dY - m) over sum of dD
    assert was.estimate == pytest.approx(
        ((2.0 - m0) + (4.0 - m0) + (1.1 - m0)) / 4, abs=1e-12
    )


def test_stat_recovers_constant_effect():
    res = sp.did_multiplegt_stat(_stat_panel(), "y", "g", "t", "d", placebo=1)
    det = res.detail
    agg = det[det.level == "aggregate"].set_index(["estimator", "placebo"])
    # constant slope 1.5; 4 SE is well inside a false-alarm rate of 1e-4
    for est in ("AS", "WAS"):
        assert abs(agg.loc[(est, 0), "estimate"] - 1.5) < 4 * agg.loc[(est, 0), "se"]
        # parallel trends hold: the placebo is centred on zero
        assert abs(agg.loc[(est, 1), "estimate"]) < 4 * agg.loc[(est, 1), "se"]


def test_stat_switchers_and_aliases():
    df = _stat_panel(seed=1)
    up = sp.did_multiplegt_stat(df, "y", "g", "t", "d", switchers="up")
    det = up.detail[(up.detail.level == "period") & (up.detail.estimator == "AS")]
    # the pooled count is the sum of the period counts
    assert det.n_switchers.sum() == up.detail.iloc[0]["n_switchers"]
    # an increase in d: the up-switchers are exactly the units with dD > 0
    w = df.pivot(index="g", columns="t", values="d")
    n_up = int((w.diff(axis=1).iloc[:, 1:] > 0).to_numpy().sum())
    assert (
        up.detail.iloc[0]["n_switchers"] + up.model_info["n_switchers_dropped"] == n_up
    )
    # canonical id / treat accept the did_multiplegt spellings
    alias = sp.did_multiplegt_stat(df, "y", group="g", time="t", treatment="d")
    canon = sp.did_multiplegt_stat(df, "y", "g", "t", "d")
    assert alias.estimate == canon.estimate


def test_stat_errors():
    df = _stat_panel()
    with pytest.raises(MethodIncompatibility, match="order must be"):
        sp.did_multiplegt_stat(df, "y", "g", "t", "d", exact_match=False, order=-1)
    with pytest.raises(MethodIncompatibility, match="estimator must be"):
        sp.did_multiplegt_stat(df, "y", "g", "t", "d", estimator="dr")
    with pytest.raises(MethodIncompatibility, match="more than one row"):
        sp.did_multiplegt_stat(pd.concat([df, df.iloc[:1]]), "y", "g", "t", "d")
    cont = df.assign(d=df.d + np.random.default_rng(0).uniform(size=len(df)))
    with pytest.raises(DataInsufficient, match="no period has switchers"):
        sp.did_multiplegt_stat(cont, "y", "g", "t", "d")
