"""Book problem reports of 2026-12-05, matching / weighting line.

Reports: Facure (Brave and True; Causal Inference in Python), Barrett
(Causal Inference in R), Ding (A First Course in Causal Inference), Dogan.
Every reference number carries the command that produced it (Stata 18 MP,
R 4.x with MatchIt 4.7.2, estimatr 2.0.0, cobalt).
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

# ---------------------------------------------------------------------------
# Facure "Brave and True" trainees data (40 rows: unit, trainees, age,
# earnings), the file the book reads as trainees.csv.
# ---------------------------------------------------------------------------
_TRAINEES = [
    (1, 1, 28, 17700), (2, 1, 34, 10200), (3, 1, 29, 14400), (4, 1, 25, 20800),
    (5, 1, 29, 6100), (6, 1, 23, 28600), (7, 1, 33, 21900), (8, 1, 27, 28800),
    (9, 1, 31, 20300), (10, 1, 26, 28100), (11, 1, 25, 9400), (12, 1, 27, 14300),
    (13, 1, 29, 12500), (14, 1, 24, 19700), (15, 1, 25, 10100), (16, 1, 43, 10700),
    (17, 1, 28, 11500), (18, 1, 27, 10700), (19, 1, 28, 16300), (20, 0, 43, 20900),
    (21, 0, 50, 31000), (22, 0, 30, 21000), (23, 0, 27, 9300), (24, 0, 54, 41100),
    (25, 0, 48, 29800), (26, 0, 39, 42000), (27, 0, 28, 8800), (28, 0, 24, 25500),
    (29, 0, 33, 15500), (31, 0, 26, 400), (32, 0, 31, 26600), (33, 0, 26, 16500),
    (34, 0, 34, 24200), (35, 0, 25, 23300), (36, 0, 24, 9700), (37, 0, 29, 6200),
    (38, 0, 35, 30200), (39, 0, 32, 17800), (40, 0, 23, 9500), (41, 0, 32, 25900),
]  # fmt: skip


@pytest.fixture(scope="module")
def trainees():
    return pd.DataFrame(_TRAINEES, columns=["unit", "trainees", "age", "earnings"])


def _nn(df, **kw):
    return sp.match(
        df,
        y="earnings",
        treat="trainees",
        covariates=["age"],
        method="nnmatch",
        **kw,
    )


# --- facure-brave-and-true A1: teffects nnmatch refusals --------------------


def test_nnmatch_exact_refuses_controls_without_treated_match(trainees):
    # teffects nnmatch (earnings age) (trainees), atet ematch(age) osample(o)
    # -> r(459) "no exact matches for observation 21"; the 8 controls whose
    # age no trainee has (units 21 22 24 25 26 38 39 41, rows 20..39 below).
    with pytest.raises(DataInsufficient, match="no admissible match") as err:
        _nn(trainees, exact=["age"])
    flagged = err.value.unmatched
    assert flagged[flagged].index.tolist() == [20, 21, 23, 24, 25, 36, 37, 39]
    assert trainees.loc[flagged, "trainees"].eq(0).all()
    # the message names the observations
    assert "index 20, 21, 23" in str(err.value)


def test_nnmatch_exact_refuses_too_few_same_arm_matches(trainees):
    # After dropping those 8 controls:
    # teffects nnmatch ..., atet ematch(age) osample(o) -> "20 observations
    # have fewer than 2 exact matches when in-group clustering for the
    # robust() option" (7 treated, 13 controls).
    n_t = trainees.groupby("age")["trainees"].transform("sum")
    kept = trainees[~((trainees.trainees == 0) & (n_t == 0))]
    with pytest.raises(DataInsufficient, match="vce_nn=2") as err:
        _nn(kept, exact=["age"])
    flagged = err.value.unmatched
    assert int(flagged.sum()) == 20
    assert kept.loc[flagged, "trainees"].value_counts().to_dict() == {0: 13, 1: 7}


def test_nnmatch_exact_iid_matches_stata(trainees):
    # teffects nnmatch (earnings age) (trainees), atet ematch(age) vce(iid)
    # -> 2450, 3082.117 (full data: vce(iid) checks only the treated).
    res = _nn(trainees, exact=["age"], vce="iid")
    assert res.estimate == pytest.approx(2450.0, rel=1e-12)
    # rel: Stata prints 7 significant digits in the table
    assert res.se == pytest.approx(3082.117, rel=2e-7)


def test_nnmatch_caliper_robust_warns_for_controls(trainees):
    # teffects nnmatch ..., atet caliper(0.01) -> r(459) "no nearest-neighbor
    # matches for observation 21 within caliper"; with vce(iid) it runs
    # (2450, 3082.117). The ATT does not use the controls' matches, so the
    # caliper case warns (as a treated shortfall inside the caliper does).
    with pytest.warns(UserWarning, match="8 control"):
        res = _nn(trainees, caliper=0.01)
    # without the caliper: teffects nnmatch ..., atet -> 3040.783267660888
    assert res.se == pytest.approx(3040.783267660888, rel=1e-10)
    res = _nn(trainees, caliper=0.01, vce="iid")
    assert res.se == pytest.approx(3082.117, rel=2e-7)


def test_nnmatch_robust_flags_match_stata_osample_on_nsw():
    df = sp.datasets.nsw_dw()
    X = ["age", "education", "black", "hispanic", "married", "nodegree"]
    X += ["re74", "re75"]
    exact = ["black", "hispanic", "married", "nodegree", "education"]
    # teffects nnmatch (re78 $X)(treat), atet ematch(...) osample(o):
    # 1305 flagged (1296 controls, 9 treated); with vce(iid) 9 (treated).
    for vce, counts in (("robust", {0: 1296, 1: 9}), ("iid", {1: 9})):
        with pytest.raises(DataInsufficient) as err:
            sp.match(
                df,
                y="re78",
                treat="treat",
                covariates=X,
                method="nnmatch",
                exact=exact,
                vce=vce,
            )
        flagged = err.value.unmatched
        got = df.loc[flagged[flagged].index, "treat"].value_counts().to_dict()
        assert got == counts


# --- ding-first-course 1: matched sets ---------------------------------------


def test_nnmatch_matches_table_equals_teffects_generate(trainees):
    # teffects nnmatch (earnings age) (trainees), atet generate(nn): the nn#
    # variables of the 19 trainees (Stata observation numbers, 1-based).
    stata_nn = {
        0: [27], 1: [33], 2: [36], 3: [34], 4: [36], 5: [39], 6: [29],
        7: [23], 8: [31], 9: [30, 32], 10: [34], 11: [23], 12: [36],
        13: [28, 35], 14: [34], 15: [20], 16: [27], 17: [23], 18: [27],
    }  # fmt: skip
    res = _nn(trainees)
    # same fit: 2450 / 3040.783267660888 (teffects nnmatch ..., atet)
    assert res.se == pytest.approx(3040.783267660888, rel=1e-10)
    m = res.model_info["matches"]
    got = m.groupby("unit")["match"].apply(lambda s: sorted(int(v) + 1 for v in s))
    assert got.to_dict() == stata_nn
    # weights are 1 / |matched set| and add up to one per treated unit
    assert m.groupby("unit")["weight"].sum().tolist() == pytest.approx([1.0] * 19)
    assert (m["treated"] == 1).all()
    # K_m identity: a unit's matching weight is the sum of its shares
    k = m.groupby("match")["weight"].sum()
    km = res.model_info["match_weights"]
    assert km[k.index].to_numpy() == pytest.approx(k.to_numpy(), abs=1e-12)
    assert km.drop(k.index).eq(0).all()


def test_nnmatch_matches_table_ate_has_both_arms(trainees):
    m = _nn(trainees, estimand="ATE").model_info["matches"]
    assert set(m["treated"]) == {0, 1}
    assert m["unit"].nunique() == len(trainees)


# ---------------------------------------------------------------------------
# barrett B1 / C1: MatchIt ratio rounds and the subclass column.
# Data: b1 below, written to CSV with %.17g and read by MatchIt 4.7.2:
#   matchit(t ~ x1 + x2, data=d, distance=d$ps, ratio=k, replace=FALSE,
#           m.order="largest"[, caliper=0.03, std.caliper=FALSE])
# Fingerprints of match.data(m): matched treated / controls, the sum of the
# control row numbers, the sum of the control scores and sum(subclass * row).
# ---------------------------------------------------------------------------


def _b1():
    rng = np.random.default_rng(20261205)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.integers(0, 4, size=n)
    ps = 1 / (1 + np.exp(-(-0.9 + 0.8 * x1 + 0.3 * x2)))
    t = (rng.uniform(size=n) < ps).astype(int)
    y = 1 + 2 * t + x1 + 0.5 * x2 + rng.normal(size=n)
    d = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, ps=ps))
    d.index = np.arange(1, n + 1)  # R row names
    return d


_MATCHIT = {
    # label: (kwargs, n_treated, n_control, ctrl_row_sum, ps_sum, sub_row)
    "r1": ({"n_matches": 1}, 98, 98, 12497, 40.434905342541, 1360554),
    "r2": ({"n_matches": 2}, 98, 142, 17591, 48.812054726431, 1614451),
    "r4": ({"n_matches": 4}, 98, 142, 17591, 48.812054726431, 1614451),
    "r2cal": (
        {"n_matches": 2, "caliper": 0.03, "caliper_scale": "raw"},
        76,
        121,
        15291,
        44.755331019346,
        1043910,
    ),
    # distance="mahalanobis", m.order="data"
    "mah": (
        {"n_matches": 2, "distance": "mahalanobis", "m_order": "data"},
        98,
        142,
        17591,
        48.812054726431,
        1499470,
    ),
    # exact=~x2
    "exact": (
        {"n_matches": 2, "exact": "x2"},
        97,
        141,
        17464,
        48.746738054094,
        1621399,
    ),
}


def _fingerprint(res):
    md = res.matched_data
    on = md["_weight"].fillna(0) > 0
    ctrl = on & (md["t"] == 0)
    rows = md.index.to_numpy()
    sub = md["_subclass"]
    return (
        int((on & (md["t"] == 1)).sum()),
        int(ctrl.sum()),
        int(rows[ctrl.to_numpy()].sum()),
        float(md.loc[ctrl, "ps"].sum()),
        int((sub[on] * rows[on.to_numpy()]).sum()),
    )


def _fit_b1(d, **kw):
    base = dict(
        y="y",
        treat="t",
        covariates=["x1", "x2"],
        replace=False,
        estimand="ATT",
    )
    if kw.get("distance") != "mahalanobis":
        base.update(pscore="ps", m_order="largest")
    base.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.match(d, **base)


@pytest.mark.parametrize("label", sorted(_MATCHIT))
def test_ratio_rounds_and_subclass_equal_matchit(label):
    kw, n_t, n_c, row_sum, ps_sum, sub_row = _MATCHIT[label]
    got = _fingerprint(_fit_b1(_b1(), ratio_order="rounds", **kw))
    assert got[:3] == (n_t, n_c, row_sum)
    # abs: R printed the sum with 12 decimals
    assert got[3] == pytest.approx(ps_sum, abs=1e-11)
    assert got[4] == sub_row


def test_ratio_rounds_with_enough_controls_matches_matchit():
    # Every third treated unit kept (37 treated, 142 controls): k = 2 never
    # exhausts the pool, yet the rounds still decide who gets whom.
    # matchit(..., data=d2, distance=d2$ps, ratio=2, replace=FALSE,
    #         m.order="largest") -> 37, 74, 9417, 31.059676171051, 289534
    d = _b1()
    d2 = d[(d.t == 0) | (np.arange(1, len(d) + 1) % 3 == 0)]
    got = _fingerprint(_fit_b1(d2, n_matches=2, ratio_order="rounds"))
    assert got[:3] == (37, 74, 9417)
    assert got[3] == pytest.approx(31.059676171051, abs=1e-11)
    assert got[4] == 289534


def test_ratio_order_unit_default_is_unchanged_for_k1():
    d = _b1()
    a = _fit_b1(d, n_matches=1)
    b = _fit_b1(d, n_matches=1, ratio_order="rounds")
    # k = 1: one pass, the two rules are the same rule
    assert a.estimate == b.estimate
    assert _fingerprint(a) == _fingerprint(b)


def test_subclass_is_a_partition_of_the_matched_sample():
    md = _fit_b1(_b1(), n_matches=2).matched_data
    on = md["_weight"].fillna(0) > 0
    assert md.loc[on, "_subclass"].notna().all()
    assert md.loc[~on, "_subclass"].isna().all()
    sizes = md.loc[on].groupby("_subclass")["t"].agg(["sum", "size"])
    assert (sizes["sum"] == 1).all()  # one treated unit per matched set
    # numbered 1..S over the matched treated units in data order
    tr = md.loc[on & (md["t"] == 1), "_subclass"]
    assert tr.tolist() == list(range(1, len(tr) + 1))


def test_subclass_absent_with_replacement():
    res = _fit_b1(_b1(), n_matches=1, replace=True)
    assert "_subclass" not in res.matched_data.columns


def test_ratio_order_bad_values_raise():
    d = _b1()
    with pytest.raises(MethodIncompatibility, match="ratio_order"):
        _fit_b1(d, n_matches=2, ratio_order="round")
    with pytest.raises(MethodIncompatibility, match="static m_order"):
        _fit_b1(d, n_matches=2, ratio_order="rounds", m_order="closest")
    with pytest.raises(MethodIncompatibility, match="without replacement"):
        _fit_b1(d, n_matches=2, ratio_order="rounds", replace=True)


# ---------------------------------------------------------------------------
# ding 2: difference_in_means with singleton blocks (estimatr 2.0.0)
# ---------------------------------------------------------------------------

_DIM_Y = [0.31, -1.20, 0.85, 1.40, -0.22, 0.67, 2.10, 1.35, 0.18, -0.50, 0.92]
_DIM_Y += [1.73, 0.44, 1.05, -0.31, 0.80, 0.12, 1.90, 0.25, -0.62, 0.58, 1.11]
_DIM_Y += [0.07, 0.95, -0.40, 1.62, 0.33, 0.71]
_DIM_B = [1] * 6 + [2] * 6 + [3] * 5 + [4] * 4 + [5] * 7
_DIM_Z = [1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1]
_DIM_Z += [1, 1, 0, 0, 0, 1, 0]


def test_difference_in_means_hybrid_blocks_equal_estimatr():
    # estimatr 2.0.0: difference_in_means(y ~ z, blocks = b, data = d)
    # -> Hybrid blocked, -0.0671130952380951, se 0.38530448473097,
    #    df 4.37206933447222
    d = pd.DataFrame({"y": _DIM_Y, "z": _DIM_Z, "b": _DIM_B})
    res = sp.difference_in_means(d, "y", "z", blocks="b")
    assert res.model_info["design"] == "Hybrid blocked"
    assert res.estimate == pytest.approx(-0.0671130952380951, rel=1e-12)
    assert res.se == pytest.approx(0.38530448473097, rel=1e-12)
    assert res.model_info["df"] == pytest.approx(4.37206933447222, rel=1e-12)


def test_difference_in_means_small_blocks_equal_estimatr():
    # blocks of three, one treated each:
    # difference_in_means(y ~ z, blocks = b) -> Small blocks, 0.875,
    # se 0.263391343821318, df 3
    y = [1.2, 0.3, -0.4, 0.9, 1.5, 0.1, -0.2, 0.8, 0.4, 2.0, 0.6, 1.1]
    z = [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0]
    d = pd.DataFrame({"y": y, "z": z, "b": np.repeat([1, 2, 3, 4], 3)})
    res = sp.difference_in_means(d, "y", "z", blocks="b")
    assert res.model_info["design"] == "Small blocks"
    assert res.estimate == pytest.approx(0.875, rel=1e-12)
    assert res.se == pytest.approx(0.263391343821318, rel=1e-12)
    assert res.model_info["df"] == pytest.approx(3.0)


def test_difference_in_means_one_singleton_block_still_refuses():
    # estimatr: "Only one block has a single treated or control unit"
    d = pd.DataFrame({"y": _DIM_Y, "z": _DIM_Z, "b": _DIM_B})
    d = d[d.b.isin([1, 2, 5])]
    with pytest.raises(DataInsufficient, match="only one block"):
        sp.difference_in_means(d, "y", "z", blocks="b")
    d = pd.DataFrame({"y": _DIM_Y, "z": _DIM_Z, "b": _DIM_B})
    with pytest.raises(DataInsufficient, match="ATE"):
        sp.difference_in_means(d, "y", "z", blocks="b", estimand="ATT")


# ---------------------------------------------------------------------------
# ding 3 / 4: asymmetric trim for ipw / aipw
# Data: trim.csv below; R:
#   e <- fitted(glm(t ~ x1 + x2, binomial)); ec <- pmin(0.9, e)
#   Hajek ATE / ATT with ec; AIPW with per-arm lm and ec (or pmax(.05, ec))
# ---------------------------------------------------------------------------


def _trim_data():
    rng = np.random.default_rng(7)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    e = 1 / (1 + np.exp(-(0.3 + 1.5 * x1 - 0.5 * x2)))
    t = (rng.uniform(size=n) < e).astype(int)
    y = 1 + t * (1 + 0.5 * x1) + x1**2 + 0.5 * x2 + rng.normal(size=n)
    return pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2))


# rel: R's glm stops at its own deviance tolerance (~1e-9 on the score)
_GLM_REL = 1e-7


def test_ipw_one_sided_trim_equals_pmin():
    d = _trim_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ate = sp.ipw(d, "y", "t", ["x1", "x2"], trim=(0, 0.9), se_method="sandwich")
        att = sp.ipw(
            d,
            "y",
            "t",
            ["x1", "x2"],
            estimand="ATT",
            trim=(0, 0.9),
            se_method="sandwich",
        )
    assert ate.estimate == pytest.approx(0.918590026608294, rel=_GLM_REL)
    assert att.estimate == pytest.approx(1.29410269495165, rel=_GLM_REL)
    assert ate.model_info["trim"] == (0, 0.9)


def test_aipw_asymmetric_trim_equals_r():
    d = _trim_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.aipw(d, "y", "t", ["x1", "x2"], cross_fit=False, trim=(0, 0.9))
        b = sp.aipw(d, "y", "t", ["x1", "x2"], cross_fit=False, trim=(0.05, 0.9))
    assert a.estimate == pytest.approx(1.03194830043634, rel=_GLM_REL)
    # sd(psi) / sqrt(n)
    assert a.se == pytest.approx(0.296860848608377, rel=_GLM_REL)
    assert a.model_info["n_propensity_clipped"] == 31  # sum(e > 0.9)
    assert b.estimate == pytest.approx(1.03104637103152, rel=_GLM_REL)
    assert b.model_info["n_propensity_clipped"] == 31 + 2  # R: sum(e < 0.05) = 2


def test_symmetric_pair_equals_scalar_trim():
    d = _trim_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.ipw(d, "y", "t", ["x1", "x2"], trim=0.1, se_method="sandwich")
        b = sp.ipw(d, "y", "t", ["x1", "x2"], trim=(0.1, 0.9), se_method="sandwich")
    assert b.estimate == pytest.approx(a.estimate, rel=1e-14)
    assert b.se == pytest.approx(a.se, rel=1e-12)


@pytest.mark.parametrize("bad", [(0.9, 0.1), (0.0, 1.2), (0.1,), 0.6, "a"])
def test_bad_trim_raises(bad):
    d = _trim_data()
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.ipw(d, "y", "t", ["x1", "x2"], trim=bad)
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.aipw(d, "y", "t", ["x1", "x2"], cross_fit=False, trim=bad)


# --- facure-causal-inference-in-python A2: aipw SE under misspecification --


def test_aipw_sandwich_equals_teffects_under_misspecified_outcome():
    # Outcome mean has x1^2, the outcome model is linear in x1, x2.
    # teffects aipw (y x1 x2) (t x1 x2), ate -> 1.008082511651326,
    #   se 0.293729163886279
    # R: sd(psi) / sqrt(n) with full-sample glm / lm -> 0.301637621034312
    d = _trim_data()
    kw = dict(cross_fit=False, trim=0)
    infl = sp.aipw(d, "y", "t", ["x1", "x2"], **kw)
    sand = sp.aipw(d, "y", "t", ["x1", "x2"], se_method="sandwich", **kw)
    assert sand.estimate == pytest.approx(1.008082511651326, rel=1e-9)
    assert sand.se == pytest.approx(0.293729163886279, rel=1e-9)
    assert infl.se == pytest.approx(0.301637621034312, rel=_GLM_REL)


# ---------------------------------------------------------------------------
# ding 5: evalue_rr with one bound
# ---------------------------------------------------------------------------


def test_evalue_rr_single_bound_nearer_null():
    # E-value of a bound b > 1: b + sqrt(b (b - 1)) (VanderWeele-Ding)
    res = sp.evalue_rr(10.73, rr_lower=8.02)
    assert res["evalue_ci"] == pytest.approx(8.02 + math.sqrt(8.02 * 7.02), rel=1e-14)
    assert "ci" not in res
    both = sp.evalue_rr(10.73, rr_lower=8.02, rr_upper=14.35)
    assert res["evalue_ci"] == both["evalue_ci"]
    # rr < 1: the upper bound; E-value of 1/0.8
    low = sp.evalue_rr(0.5, rr_upper=0.8)
    assert low["evalue_ci"] == pytest.approx(1.25 + math.sqrt(1.25 * 0.25), rel=1e-14)


def test_evalue_rr_single_bound_on_the_far_side_raises():
    with pytest.raises(MethodIncompatibility, match="rr_upper"):
        sp.evalue_rr(0.5, rr_lower=0.3)
    with pytest.raises(MethodIncompatibility, match="rr_lower"):
        sp.evalue_rr(2.0, rr_upper=3.0)


# ---------------------------------------------------------------------------
# dogan 17: bal_tab binary='std_sample'
# ---------------------------------------------------------------------------

_BT = pd.DataFrame(
    {
        "t": [1] * 6 + [0] * 10,
        "b": [1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
        "x": [2.1, 3.4, 1.2, 4.4, 2.2, 3.1, 1.0, 2.5, 0.4, 1.9, 2.2, 0.7]
        + [1.6, 1.1, 2.9, 0.3],
    }
)


def test_bal_tab_binary_sample_variance_is_imbens_rubin():
    # R: (mean(b[t==1]) - mean(b[t==0])) /
    #    sqrt((var(b[t==1]) + var(b[t==0])) / 2)   -> 0.733333333333333
    #    ... / sd(b[t==1])                          -> 0.710046946804693
    # cobalt bal.tab(binary = "std", s.d.denom = "pooled") -> 0.788738213320282
    tab = sp.bal_tab(_BT, "t", ["b", "x"], binary="std_sample").table
    assert tab.loc["b", "diff_un"] == pytest.approx(0.733333333333333, rel=1e-13)
    att = sp.bal_tab(_BT, "t", ["b", "x"], binary="std_sample", estimand="ATT")
    assert att.table.loc["b", "diff_un"] == pytest.approx(0.710046946804693, rel=1e-13)
    std = sp.bal_tab(_BT, "t", ["b", "x"], binary="std").table
    assert std.loc["b", "diff_un"] == pytest.approx(0.788738213320282, rel=1e-13)
    # continuous covariates are untouched: 1.24554916725352 either way
    assert tab.loc["x", "diff_un"] == std.loc["x", "diff_un"]
    assert tab.loc["x", "diff_un"] == pytest.approx(1.24554916725352, rel=1e-13)


def test_bal_tab_binary_bad_value_raises():
    with pytest.raises(MethodIncompatibility, match="std_sample"):
        sp.bal_tab(_BT, "t", ["b"], binary="sample")


# ---------------------------------------------------------------------------
# facure-brave-and-true B4: cate_gain_curve slope with a constant outcome
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ties", [False, True])
def test_cate_gain_curve_constant_outcome_is_exactly_zero(ties):
    rng = np.random.default_rng(3)
    n = 200
    cate = rng.normal(size=n)
    if ties:  # tied scores take the weighted branch of the top-k slope
        cate = np.round(cate, 1)
    g = pd.DataFrame({"cate": cate, "t": rng.integers(0, 2, n).astype(float), "y": 3.7})
    res = sp.cate_gain_curve(g, "cate", "y", "t", normalize=False)
    eff = res.curve["cumulative_effect"].dropna()
    # regress y t on a constant y: the slope is exactly 0
    assert len(eff) > 90
    assert (eff == 0.0).all()
    assert res.ate == 0.0
