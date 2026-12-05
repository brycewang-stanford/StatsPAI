"""Book problem reports of 2026-12-05: classic tests, tables, survival, smoothers.

Every reference value carries the Stata 18 or R command that produced it.
Unless a tolerance says otherwise, ``rel=1e-9`` is the reproducibility
budget for closed-form statistics computed in double precision.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.output._diagnostics import _fmt_num, _iv_first_stage_F_cell

REL = 1e-9  # closed-form double-precision statistics

# ---------------------------------------------------------------------------
# shared data
# ---------------------------------------------------------------------------

# fmt: off
SMALL = pd.DataFrame(
    {
        "x": [
            2.0, 3.0, 4.0, 5.0, 3.55, 7.91, 9.05, 1.77, 6.53, 2.98, 9.67, 9.2, 6.36,
            7.53, 5.15, 8.26, 4.48, 3.39, 2.78, 2.26, 5.26, 4.31, 6.63, 0.13
        ],
        "y": [
            1.77, 1.77, 0.16, 1.08, 0.18, 3.44, 2.61, 2.05, 2.54, 1.51, 2.3, 3.26, 1.78,
            3.02, 0.84, 3.75, 0.45, 0.52, 0.86, 2.03, 0.96, 0.66, 3.2, -0.16
        ],
        "g": [
            1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
        ],
        "c": [
            2.56, 3.15, 1.62, 0.83, -0.66, 0.99, -0.44, -0.02, -0.29, 0.28, 1.29, -0.56,
            -0.99, -1.0, -0.97, -1.43, -0.91, 1.29, -0.59, 0.26, -1.22, 0.17, -1.74,
            -0.7
        ],
        "w": [
            5.19, 2.71, 3.49, 2.35, 0.85, 1.34, 2.42, 1.21, 3.15, 1.25, 2.63, 1.93,
            1.58, -0.03, 0.55, 0.75, 0.8, 3.65, 2.43, 0.4, -0.34, 1.02, 1.27, 3.81
        ],
        "tie": [
            -0.4, 0.3, -1.1, -1.0, -2.0, -0.0, 0.9, -0.4, 1.4, 0.2, -0.0, 0.5, 0.5, 1.1,
            -0.8, -2.3, 0.1, -0.6, -0.0, 1.7, -1.1, 0.8, 0.9, 0.5
        ],
    }
)
# fmt: on

# fmt: off
COX = pd.DataFrame(
    {
        "t": [
            4, 5, 58, 8, 1, 2, 24, 23, 7, 7, 3, 8, 12, 21, 4, 17, 1, 1, 9, 1, 4, 11, 2,
            12, 2, 7, 16, 15, 21, 1, 29, 4, 11, 9, 8, 7, 1, 9, 3, 25
        ],
        "e": [
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1,
            1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1
        ],
        "x": [
            0.359, 1.511, -1.786, 1.687, -0.047, -0.8, -0.803, -1.083, -0.224, 0.834,
            0.584, 0.638, -1.695, -1.571, 1.554, 0.969, 2.183, 1.21, -1.024, 1.285,
            0.628, 0.215, -0.82, 0.003, -0.147, 0.893, 0.124, 1.585, -0.774, 0.471,
            0.499, -0.864, -1.181, 1.014, 0.517, -0.163, 0.394, -0.675, 0.238, -0.605
        ],
        "x2": [
            0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1,
            1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0
        ],
    }
)
# fmt: on

# fmt: off
ALPHA = pd.DataFrame(
    {
        "q1": [
            4, 4, 3, 3, 4, 2, 4, 4, 3, 1, 4, 3, 5, 2, 2, 2, 2, 3, 3, 3, 4, 3, 4, 3, 3,
            1, 3, 3, 1, 3
        ],
        "q2": [
            3, 5, 4, 3, 3, 2, 4, 3, 4, 1, 5, 4, 3, 4, 4, 5, 2, 4, 3, 3, 1, 3, 2, 3, 3,
            1, 2, 1, 2, 5
        ],
        "q3": [
            5, 3, 4, 3, 4, 3, 3, 3, 4, 1, 4, 3, 4, 3, 2, 2, 3, 4, 3, 2, 3, 2, 5, 2, 1,
            1, 4, 4, 1, 2
        ],
        "q4": [
            4, 4, 4, 2, 3, 3, 4, 4, 3, 1, 3, 1, 5, 2, 3, 4, 5, 4, 4, 4, 1, 1, 3, 1, 1,
            2, 3, 1, 1, 3
        ],
        "q5": [
            3, 4, 3, 3, 2, 5, 4, 5, 5, 3, 3, 3, 3, 4, 3, 3, 1, 3, 2, 3, 3, 4, 4, 4, 4,
            3, 3, 3, 3, 3
        ],
    }
)
# fmt: on

# fmt: off
ANCOVA_K = pd.DataFrame(
    {
        "g": [
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
        ],
        "x": [
            0.001, 0.299, -0.274, -0.891, -0.455, -0.992, 0.06, 1.34, -0.492, -0.62,
            0.49, 0.357, 0.105, -0.93, -0.029, 0.695, -1.344, -0.458, -1.901, -1.29,
            -1.842, -0.235, -1.267, 0.271, 0.157, -0.187, -2.517, -0.539, -0.049, 0.113,
            -1.53, -0.478, -0.979, -0.809, 1.061, -0.808, -0.033, 0.884, -0.584, -0.112
        ],
        "y": [
            1.611, 1.803, 0.056, 0.863, 2.495, -0.841, 2.407, 2.691, 0.465, 3.004,
            3.154, 1.086, 2.159, 1.833, 1.788, 3.239, 0.858, 2.301, 1.918, 0.292, 1.23,
            1.849, 1.614, 1.53, 2.046, 2.154, 1.385, 3.214, 1.137, 1.796, 2.423, 0.625,
            1.754, 2.256, 5.106, 3.043, 2.646, 3.339, 2.283, 4.434
        ],
    }
)
# fmt: on

# fmt: off
GQ = pd.DataFrame(
    {
        "x": [
            8.245, 8.271, 5.638, 3.572, 1.485, 4.45, 4.676, 1.407, 1.439, 9.993, 6.871,
            3.111, 4.915, 9.768, 9.079, 8.598, 4.532, 5.437, 7.09, 1.547, 6.0, 3.443,
            8.917, 1.578, 7.113, 8.831, 3.046, 9.059, 8.85, 1.167, 7.367, 1.011, 5.53,
            4.93, 2.829, 3.924, 8.256, 3.848, 2.341, 7.287, 5.037, 8.19, 3.12, 3.878,
            8.199
        ],
        "z": [
            0.033, 0.044, -1.988, -0.233, -0.256, 0.962, -1.181, 0.738, -1.099, -0.331,
            -0.84, 1.449, 0.568, 2.432, 0.642, 0.845, 0.841, -0.607, -0.07, 1.35,
            -0.397, 0.189, -0.021, 0.609, -0.365, -0.152, 0.242, 0.103, -0.865, 0.896,
            -1.298, -1.201, -1.282, 0.967, -0.361, -0.971, -1.136, 0.421, -1.055,
            -1.272, 0.614, -1.197, -0.322, -0.007, -0.445
        ],
        "y": [
            17.279, 21.927, 13.098, 6.578, 3.135, 8.574, 10.874, 3.225, 4.71, 19.404,
            13.6, 5.126, 10.577, 16.618, 18.881, 23.89, 10.092, 9.053, 20.166, 2.959,
            11.138, 8.946, 18.918, 3.159, 13.789, 15.305, 6.909, 22.888, 18.414, 2.634,
            22.559, 3.732, 13.912, 9.289, 5.82, 8.209, 18.598, 8.943, 6.239, 17.005,
            11.915, 19.549, 8.646, 9.479, 19.443
        ],
    }
)
# fmt: on


# ---------------------------------------------------------------------------
# power_two_proportions: integer group sizes (imai A1)
# ---------------------------------------------------------------------------


class TestPowerTwoProportionsRounding:
    # Stata 18: power twoproportions p1 p2, power(.) [nratio(.)]
    # -> r(N) r(N1) r(N2)
    @pytest.mark.parametrize(
        "p1, p2, power, ratio, expected",
        [
            (0.05, 0.1, 0.9, 1.0, (1164, 582, 582)),
            (0.5, 0.65, 0.8, 2.0, (378, 126, 252)),
            (0.5, 0.65, 0.8, 1.5, (353, 141, 212)),
        ],
    )
    def test_groups_matches_stata(self, p1, p2, power, ratio, expected):
        res = sp.power_two_proportions(
            p1=p1, p2=p2, power_target=power, ratio=ratio, rounding="groups"
        )
        assert (res.n, res.params["n1"], res.params["n2"]) == expected

    def test_none_returns_fractional_n(self):
        # Stata 18: power twoproportions .05 .1, power(.9) nfractional
        # -> N = 1162.1637 (4 decimals printed)
        res = sp.power_two_proportions(
            p1=0.05, p2=0.1, power_target=0.9, rounding="none"
        )
        assert res.n == pytest.approx(1162.1637, abs=5e-5)  # 4 printed decimals

    def test_default_unchanged_and_n_exact_reported(self):
        res = sp.power_two_proportions(p1=0.05, p2=0.1, power_target=0.9)
        assert res.params["rounding"] == "total"
        assert res.params["n_exact"] == pytest.approx(1162.1637, abs=5e-5)

    def test_bad_rounding_refused(self):
        with pytest.raises((ValueError, MethodIncompatibility)):
            sp.power_two_proportions(p1=0.05, p2=0.1, power_target=0.9, rounding="up")


# ---------------------------------------------------------------------------
# closeness_centrality(mode=) (imai B1)
# ---------------------------------------------------------------------------


def _wf_graph(weights=None):
    edges = [(0, 1), (1, 2), (3, 1), (2, 4), (4, 0)]
    A = np.zeros((6, 6))
    for k, (i, j) in enumerate(edges):
        A[i, j] = 1.0 if weights is None else weights[k]
    return sp.network_graph(A, directed=True)


class TestClosenessMode:
    # R igraph 2.x, Wasserman-Faust scaling (closeness * reachable / (n-1)):
    # g <- graph_from_edgelist(rbind(c(1,2),c(2,3),c(4,2),c(3,5),c(5,1)));
    # g <- add_vertices(g, 1); closeness(g, mode=m, normalized=TRUE) *
    # (ego_size(g, order=6, mode=m) - 1) / 5
    @pytest.mark.parametrize(
        "mode, expected",
        [
            ("out", [0.3, 0.3, 0.3, 0.32, 0.3, 0.0]),
            ("in", [0.32, 0.457142857143, 0.4, 0.0, 0.355555555556, 0.0]),
            ("all", [0.533333333333, 0.64, 0.533333333333, 0.4, 0.457142857143, 0.0]),
        ],
    )
    def test_unweighted_matches_igraph(self, mode, expected):
        got = sp.closeness_centrality(_wf_graph(), mode=mode).to_numpy()
        np.testing.assert_allclose(got, expected, atol=1e-11)  # 12 printed digits

    def test_weighted_out_matches_igraph(self):
        # same graph, E(g)$weight <- c(2, 1, 3, .5, 4), mode = "out"
        got = sp.closeness_centrality(
            _wf_graph([2, 1, 3, 0.5, 4]), weighted=True, mode="out"
        ).to_numpy()
        expected = [0.211764705882, 0.225, 0.156521739130, 0.16, 0.105882352941, 0.0]
        np.testing.assert_allclose(got, expected, atol=1e-11)  # 12 printed digits

    def test_bad_mode_refused(self):
        with pytest.raises(ValueError):
            sp.closeness_centrality(_wf_graph(), mode="both")


# ---------------------------------------------------------------------------
# prtest(correct=True) (imai B2)
# ---------------------------------------------------------------------------


class TestPrtestContinuityCorrection:
    def test_one_sample_matches_r(self):
        # R: prop.test(37, 80, p = 0.4, correct = TRUE)
        res = sp.prtest(n=80, proportion=37 / 80, p=0.4, correct=True)
        assert res.statistic**2 == pytest.approx(1.0546875, rel=REL)
        assert res.pvalue == pytest.approx(0.304429978122832, rel=1e-12)
        assert res.ci == pytest.approx(
            (0.351620346899628, 0.577008022206449), rel=1e-12
        )

    def test_two_sample_matches_r(self):
        # R: prop.test(c(37, 52), c(80, 90), correct = TRUE)
        res = sp.prtest(n=[80, 90], proportion=[37 / 80, 52 / 90], correct=True)
        assert res.statistic**2 == pytest.approx(1.81783284012269, rel=REL)
        assert res.pvalue == pytest.approx(0.177571456413333, rel=1e-12)
        assert res.ci == pytest.approx(
            (-0.276580982367227, 0.0460254268116712), rel=1e-12
        )
        assert "continuity corrected" in res.method

    def test_default_uncorrected(self):
        # R: prop.test(37, 80, p = 0.4, correct = FALSE)$statistic = 1.25520833
        # = (37/80 - .4)^2 / (.4 * .6 / 80)
        res = sp.prtest(n=80, proportion=37 / 80, p=0.4)
        assert res.statistic**2 == pytest.approx(
            (37 / 80 - 0.4) ** 2 / (0.4 * 0.6 / 80), rel=REL
        )


# ---------------------------------------------------------------------------
# fisher_test and tab(exact=True) (imai B3)
# ---------------------------------------------------------------------------


class TestFisherTest:
    # Stata 18: tabi ..., exact -> r(p_exact) [r(p1_exact)]
    @pytest.mark.parametrize(
        "table, two_sided, one_sided",
        [
            ([[3, 1], [1, 3]], 0.4857142857142853, 0.2428571428571426),
            ([[10, 3], [2, 15]], 0.0005367241191434, 0.0004651809433629),
        ],
    )
    def test_2x2_matches_stata(self, table, two_sided, one_sided):
        res = sp.fisher_test(np.array(table))
        assert res.pvalue == pytest.approx(two_sided, rel=1e-10)
        assert res.estimates["pvalue_one_sided"] == pytest.approx(one_sided, rel=1e-10)

    @pytest.mark.parametrize(
        "table, expected",
        [
            ([[2, 3, 4], [5, 1, 0], [1, 6, 2]], 0.0342792035849956),
            ([[8, 2, 5, 1], [3, 9, 2, 6], [4, 4, 7, 3]], 0.0362547933573625),
        ],
    )
    def test_rxc_matches_stata(self, table, expected):
        assert sp.fisher_test(np.array(table)).pvalue == pytest.approx(
            expected, rel=1e-10
        )

    def test_odds_ratio_matches_r(self):
        # R: fisher.test(matrix(c(3, 1, 1, 3), 2)) -> estimate 6.408309,
        # conf.int 0.2117356 621.9337 printed; full digits via
        # sprintf("%.12g"): 6.4083196582, 0.211735595447, 626.243530589
        est = sp.fisher_test(np.array([[3, 1], [1, 3]])).estimates
        assert est["odds_ratio"] == pytest.approx(6.4083196582, rel=1e-8)  # root finder
        assert est["ci_lower"] == pytest.approx(0.211735595447, rel=1e-8)
        assert est["ci_upper"] == pytest.approx(626.243530589, rel=1e-8)

    def test_from_dataframe_columns(self):
        df = pd.DataFrame({"a": [0] * 4 + [1] * 4, "b": [0, 0, 0, 1, 0, 1, 1, 1]})
        # table [[3, 1], [1, 3]]
        res = sp.fisher_test(df, "a", "b")
        assert res.pvalue == pytest.approx(0.4857142857142853, rel=1e-10)

    def test_tab_exact(self):
        df = pd.DataFrame({"a": [0] * 4 + [1] * 4, "b": [0, 0, 0, 1, 0, 1, 1, 1]})
        out = sp.tab(df, "a", "b", output="dataframe", exact=True)
        assert out.attrs["test"]["fisher_pvalue"] == pytest.approx(
            0.4857142857142853, rel=1e-10
        )


# ---------------------------------------------------------------------------
# sumstats(by=) and TTestResult.groups keep group values (imai B5, dogan 9)
# ---------------------------------------------------------------------------


def test_sumstats_by_keeps_numeric_keys():
    df = pd.DataFrame({"g": [0, 0, 1, 1], "v": [1.0, 2.0, 3.0, 5.0]})
    out = sp.sumstats(df, ["v"], by="g", stats=["mean", "sd"], output="numeric")
    assert list(out.columns.get_level_values(0).unique()) == [0, 1]
    assert out.loc["v", (1, "Std. Dev.")] == pytest.approx(
        np.std([3.0, 5.0], ddof=1), rel=REL
    )


def test_ttest_groups_keep_original_values():
    df = pd.DataFrame({"g": [0, 0, 0, 1, 1, 1], "y": [1.0, 2, 3, 4, 6, 8]})
    res = sp.ttest(df, "y", by="g")
    assert list(res.groups.index) == [0, 1, "combined"]
    # Stata: ttest y, by(g) -> mean of group 1 = 6
    assert res.groups.loc[1, "mean"] == pytest.approx(6.0, rel=REL)


def test_ttest_other_looks_column_up_as_given():
    df = pd.DataFrame({1: [1.0, 2, 3, 4], 2: [2.0, 2, 5, 6]})
    res = sp.ttest(df, 1, other=2)
    # paired differences -1, 0, -2, -2: mean -1.25
    assert res.estimate == pytest.approx(-1.25, rel=REL)


# ---------------------------------------------------------------------------
# tab one-way dataframe (imai B6)
# ---------------------------------------------------------------------------


def test_tab_oneway_dataframe_numeric():
    df = pd.DataFrame({"a": [1, 1, 2, 3, 3, 3]})
    out = sp.tab(df, "a", output="dataframe")
    assert pd.api.types.is_numeric_dtype(out["Percent"])
    assert pd.api.types.is_numeric_dtype(out["Cum."])
    no_total = sp.tab(df, "a", output="dataframe", margins=False)
    assert "Total" not in no_total.index
    assert no_total["Percent"].tolist() == pytest.approx(
        [100 * 2 / 6, 100 / 6, 100 * 3 / 6], rel=REL
    )


# ---------------------------------------------------------------------------
# one-sample ksmirnov (hansen B3)
# ---------------------------------------------------------------------------


class TestKsmirnovOneSample:
    def test_normal_matches_stata(self):
        # Stata 18: ksmirnov y = normal((y - 1.5) / 1)
        with pytest.warns(UserWarning):  # tied values
            res = sp.ksmirnov(SMALL, "y", cdf="normal", cdf_params=[1.5, 1])
        tab = res.table
        assert tab.loc["y", "D"] == pytest.approx(0.080401483784302008, rel=REL)
        assert tab.loc["Cumulative", "D"] == pytest.approx(
            -0.148086539864706129, rel=REL
        )
        # Stata's asymptotic series uses A = n * 1e7 / (n + 1e7) and five
        # terms; ours sums to convergence, a ~1e-6 gap
        assert res.pvalue == pytest.approx(0.668519704731529552, abs=5e-6)
        assert tab.loc["y", "pvalue"] == pytest.approx(0.733234003060948547, abs=5e-6)

    def test_no_ties_statistic(self):
        # Stata 18: ksmirnov v = normal((v - 4.5) / 2.5) with v = 1..8
        df = pd.DataFrame({"v": np.arange(1.0, 9.0)})
        res = sp.ksmirnov(df, "v", cdf="normal", cdf_params=[4.5, 2.5])
        assert res.statistic == pytest.approx(0.100746882249926451, rel=REL)

    def test_by_and_cdf_refused(self):
        with pytest.raises(MethodIncompatibility):
            sp.ksmirnov(SMALL, "y", by="g", cdf="normal")


# ---------------------------------------------------------------------------
# ecdf, pwcorr covariance and output= (hansen B5, dogan 18)
# ---------------------------------------------------------------------------


def test_ecdf_matches_r():
    # R: e <- ecdf(c(3, 1, 2, 2, 5)); e(c(1, 2, 3, 5)) -> .2 .6 .8 1
    out = sp.ecdf([3, 1, 2, 2, 5])
    assert out["value"].tolist() == [1.0, 2.0, 3.0, 5.0]
    assert out["ecdf"].tolist() == pytest.approx([0.2, 0.6, 0.8, 1.0], rel=REL)


def test_pwcorr_covariance_matches_stata():
    # Stata 18: replace x = . in 4; correlate g x y, covariance (obs=39)
    df = ANCOVA_K.copy()
    df.loc[3, "x"] = np.nan
    cov = sp.pwcorr(
        df, ["g", "x", "y"], covariance=True, listwise=True, output="dataframe"
    )
    assert cov.loc["g", "g"] == pytest.approx(1.255060728744938015, rel=REL)
    assert cov.loc["x", "g"] == pytest.approx(-0.0974635627530364423, rel=REL)
    assert cov.loc["y", "g"] == pytest.approx(0.4732489878542511241, rel=REL)
    assert cov.loc["x", "x"] == pytest.approx(0.6846974588394064698, rel=REL)
    assert cov.loc["y", "x"] == pytest.approx(0.3995239979757086446, rel=REL)
    assert cov.loc["y", "y"] == pytest.approx(1.294905060728745561, rel=REL)


def test_pwcorr_unknown_output_refused():
    with pytest.raises(MethodIncompatibility):
        sp.pwcorr(ANCOVA_K, ["x", "y"], output="numbers")


# ---------------------------------------------------------------------------
# inequality_index(gini=) (core A1, rey 6)
# ---------------------------------------------------------------------------


def test_gini_population_and_corrected_match_r():
    # R ineq: y <- c(3,7,1,12,5,5,20,2,9,4); Gini(y); Gini(y, corr = TRUE)
    y = np.array([3, 7, 1, 12, 5, 5, 20, 2, 9, 4], dtype=float)
    assert sp.inequality_index(y, "gini", gini="population") == pytest.approx(
        0.411764705882353, rel=1e-12
    )
    assert sp.inequality_index(y, "gini") == pytest.approx(0.457516339869281, rel=1e-12)


# ---------------------------------------------------------------------------
# cronbach_alpha (core B1)
# ---------------------------------------------------------------------------


class TestCronbachAlpha:
    def test_matches_stata(self):
        # Stata 18: alpha q1-q5, asis item
        res = sp.cronbach_alpha(ALPHA, ["q1", "q2", "q3", "q4", "q5"])
        assert res.alpha == pytest.approx(0.6185873946500549, rel=REL)
        assert res.average_interitem == pytest.approx(0.3104597701149425, rel=REL)
        assert res.items.loc["q1", "alpha_if_deleted"] == pytest.approx(
            0.461155705769140556, rel=REL
        )
        assert res.items.loc["q5", "alpha_if_deleted"] == pytest.approx(
            0.698818059784565904, rel=REL
        )

    def test_standardized_matches_stata(self):
        # Stata 18: alpha q1-q5, asis std
        res = sp.cronbach_alpha(
            ALPHA, ["q1", "q2", "q3", "q4", "q5"], standardized=True
        )
        assert res.alpha == pytest.approx(0.604281781557087117, rel=REL)
        assert res.average_interitem == pytest.approx(0.23395722944532002, rel=REL)

    def test_one_item_refused(self):
        with pytest.raises(MethodIncompatibility):
            sp.cronbach_alpha(ALPHA, ["q1"])


# ---------------------------------------------------------------------------
# ttest(other=) with string column names (core B2): covered above.
# gqtest (colonescu C6)
# ---------------------------------------------------------------------------


class TestGqtest:
    # R lmtest 0.9-40: m <- lm(y ~ x + z, d); gqtest(m, ...) ->
    # sprintf("%.12g", c(statistic, df1, df2, p.value))
    @pytest.fixture()
    def fit(self):
        return sp.regress("y ~ x + z", data=GQ)

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, (0.611603015177754, 20, 19, 0.85819702278406)),
            ({"order_by": "x"}, (12.9510873533181, 20, 19, 3.23098961826711e-07)),
            (
                {"order_by": "x", "fraction": 0.2, "alternative": "two-sided"},
                (11.817358442601, 15, 15, 2.05534812363413e-05),
            ),
            (
                {
                    "order_by": GQ["z"].to_numpy(),
                    "point": 20,
                    "fraction": 5,
                    "alternative": "less",
                },
                (1.33340534244966, 20, 14, 0.705505745598721),
            ),
        ],
    )
    def test_matches_lmtest(self, fit, kwargs, expected):
        out = sp.gqtest(fit, **kwargs)
        assert out["statistic"] == pytest.approx(expected[0], rel=1e-10)
        assert (out["df1"], out["df2"]) == expected[1:3]
        assert out["pvalue"] == pytest.approx(expected[3], rel=1e-9)

    def test_estat_entry(self, fit):
        out = sp.estat(fit, "gqtest", variables="x", print_results=False)
        assert out["statistic"] == pytest.approx(12.9510873533181, rel=1e-10)


# ---------------------------------------------------------------------------
# swilk(ties=) (ruppert B1)
# ---------------------------------------------------------------------------


def test_swilk_average_ties_matches_stata():
    # Stata 18: swilk tie -> W = .974893673700026886, z = -.794700870240048762
    out = sp.swilk(SMALL, "tie", ties="average")
    assert out.loc["tie", "W"] == pytest.approx(0.974893673700026886, rel=1e-8)
    assert out.loc["tie", "z"] == pytest.approx(-0.794700870240048762, rel=1e-6)


def test_swilk_order_is_stata_noties():
    # Stata 18: swilk tie, noties -> W = .971157353862054595 (= R shapiro.test)
    out = sp.swilk(SMALL, "tie")
    assert out.loc["tie", "W"] == pytest.approx(0.971157353862054595, rel=1e-8)


# ---------------------------------------------------------------------------
# spearman p-value (turrell A2)
# ---------------------------------------------------------------------------


def test_spearman_pvalue_is_stata_p_tdist():
    # Stata 18: spearman x y -> r(rho) .9370629370629370847,
    # r(p_tdist) 6.99316495321057e-06 (r(p), the default beta fit, .000101)
    df = pd.DataFrame(
        {
            "x": np.arange(1.0, 13.0),
            "y": [2.3, 1.9, 3.6, 3.1, 4.8, 4.2, 6.9, 5.1, 7.7, 6.0, 9.4, 8.8],
        }
    )
    res = sp.spearman(df, "x", "y")
    assert res.statistic == pytest.approx(0.9370629370629370847, rel=REL)
    assert res.pvalue == pytest.approx(6.99316495321057e-06, rel=1e-8)


# ---------------------------------------------------------------------------
# ancova with k groups (turrell B6)
# ---------------------------------------------------------------------------


class TestAncovaKGroups:
    def test_classic_f_matches_stata_anova(self):
        # Stata 18: anova w i.g c.c -> F(2, 20) for g
        res = sp.ancova(SMALL, "w", "g", ["c"], robust="nonrobust")
        assert res.estimate == pytest.approx(0.045259531770945091, rel=1e-8)
        assert res.pvalue == pytest.approx(0.955847001987209177, rel=1e-8)
        assert (res.model_info["df_num"], res.model_info["df_denom"]) == (2, 20)
        assert math.isnan(res.se)

    def test_robust_f_matches_stata(self):
        # Stata 18: regress w i.g c, vce(robust); testparm i.g
        res = sp.ancova(SMALL, "w", "g", ["c"], robust="hc1")
        assert res.estimate == pytest.approx(0.041513675067256423, rel=1e-8)
        assert res.pvalue == pytest.approx(0.959418657026551047, rel=1e-8)


# ---------------------------------------------------------------------------
# lpoly / kdensity kernels (cameron-trivedi A2, clarke A4)
# ---------------------------------------------------------------------------

GRID = np.array([3.0, 4.0, 6.5])


class TestKernels:
    def test_lpoly_rectangle_excludes_boundary(self):
        # Stata 18: lpoly y x, kernel(rectangle) bwidth(1) degree(0)
        # at(3 4 6.5) -> 1.145, .394, 2.506666666666667
        res = sp.lpoly(
            SMALL,
            "y",
            "x",
            bandwidth=1,
            degree=0,
            kernel="uniform",
            grid=GRID,
            ci=False,
        )
        np.testing.assert_allclose(
            res.fitted, [1.145, 0.394, 2.506666666666667], rtol=REL
        )

    def test_lpoly_epan_matches_stata(self):
        # Stata 18: lpoly y x, kernel(epan) bwidth(1.3) degree(1) at(3 4 6.5)
        res = sp.lpoly(
            SMALL, "y", "x", bandwidth=1.3, degree=1, kernel="epan", grid=GRID, ci=False
        )
        np.testing.assert_allclose(
            res.fitted,
            [1.22453135454798923, 1.03221100700034318, 2.21620016514599172],
            rtol=REL,
        )

    def test_kdensity_rectangle_and_epan_match_stata(self):
        # Stata 18: kdensity x, kernel(rectangle) bwidth(1) at(.) and
        # kernel(epan) bwidth(1.3)
        rect = sp.kdensity(SMALL, "x", bandwidth=1, kernel="uniform", grid=GRID)
        np.testing.assert_allclose(
            rect.density, [0.125, 0.104166666666666671, 0.0625], rtol=REL
        )
        epan = sp.kdensity(SMALL, "x", bandwidth=1.3, kernel="epan", grid=GRID)
        np.testing.assert_allclose(
            epan.density,
            [0.122531588922249801, 0.132848722094492944, 0.0987082285864124],
            rtol=REL,
        )


# ---------------------------------------------------------------------------
# Nelson-Aalen, KP baseline survival (cameron-trivedi B4, A3, C3)
# ---------------------------------------------------------------------------


class TestSurvival:
    def test_nelson_aalen_matches_stata(self):
        # Stata 18: stset t, failure(e); sts generate H = na se = se(na)
        tab = sp.kaplan_meier(COX, "t", "e").survival_table.set_index("time")
        expected = {
            1: (0.1, 0.05),
            2: (0.158823529411764697, 0.065039248198517585),
            3: (0.22333965844402276, 0.079443497272475738),
            4: (0.361270692926781378, 0.105202242501064802),
            5: (0.401270692926781358, 0.112550041436033449),
            7: (0.567937359593448043, 0.140042694460286971),
            58: (3.7985862858306092, 1.25871329913809671),
        }
        for t, (h, se) in expected.items():
            assert tab.loc[t, "cumhaz"] == pytest.approx(h, rel=REL)
            assert tab.loc[t, "cumhaz_se"] == pytest.approx(se, rel=REL)

    def test_km_ci_nan_where_survival_zero(self):
        # Stata 18: sts list prints "." for the CI where S(t) = 0 (t = 58)
        tab = sp.kaplan_meier(COX, "t", "e").survival_table.set_index("time")
        assert tab.loc[58, "survival"] == 0.0
        assert tab.filter(like="ci").loc[58].isna().all()

    def test_kp_baseline_survival_matches_stata(self):
        # Stata 18: stcox x x2, breslow; predict s0, basesurv
        fit = sp.cox("t ~ x + x2", data=COX, event="e", ties="breslow")
        base = fit.baseline_hazard(survival="kp").set_index("time")
        expected = {
            1: 0.923948794603347778,
            2: 0.879967674462476701,
            3: 0.834373084179064639,
            4: 0.739080121966123715,
            5: 0.714081059815232289,
            7: 0.608712918268624836,
        }
        for t, s in expected.items():
            # coefficients agree with Stata to ~1e-8 (Newton stop point)
            assert base.loc[t, "baseline_survival"] == pytest.approx(s, rel=1e-6)
        assert base.loc[58, "baseline_survival"] == 0.0

    def test_kp_refused_with_strata(self):
        df = COX.assign(s=[0, 1] * 20)
        fit = sp.cox("t ~ x", data=df, event="e", strata="s")
        with pytest.raises(MethodIncompatibility):
            fit.baseline_hazard(survival="kp")


# ---------------------------------------------------------------------------
# oneway(compare='tukey') (islp 4)
# ---------------------------------------------------------------------------


def test_oneway_tukey_matches_r_tukeyhsd():
    # R: TukeyHSD(aov(y ~ g)) with y = SMALL$x then c(4.4, 5.1), g = 1x8, 2x8,
    # 3x10 -> p adj 2-1 .095696786194322758, 3-1 .806932202605633031,
    # 3-2 .019945122619266065
    y = SMALL["x"].tolist() + [4.4, 5.1]
    g = [1] * 8 + [2] * 8 + [3] * 10
    res = sp.oneway(pd.DataFrame({"y": y, "g": g}), "y", "g", compare="tukey")
    p = res.estimates["pvalues"]
    d = res.estimates["differences"]
    # R ptukey and scipy studentized_range integrate numerically; 1e-9 covers
    # the ~5e-12 gap
    assert p.loc[2, 1] == pytest.approx(0.095696786194322758, rel=1e-9)
    assert p.loc[3, 1] == pytest.approx(0.806932202605633031, rel=1e-9)
    assert p.loc[3, 2] == pytest.approx(0.019945122619266065, rel=1e-9)
    assert d.loc[3, 2] == pytest.approx(-3.086, rel=REL)


# ---------------------------------------------------------------------------
# estat df keys (baum C9), regtable inf cell (coordinator)
# ---------------------------------------------------------------------------


def test_fmt_num_prints_inf_and_keeps_nan_blank():
    assert _fmt_num(float("inf")) == "inf"
    assert _fmt_num(float("-inf")) == "-inf"
    assert _fmt_num(float("nan")) == ""


def test_iv_first_stage_cell_shows_inf():
    class _Fit:
        diagnostics = {"F (first stage)": float("inf")}
        model_info: dict = {}

    assert "inf" in _iv_first_stage_F_cell(_Fit())


def test_estat_overid_has_df1_df2():
    rng = np.random.default_rng(3)
    n = 300
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    u = rng.normal(size=n)
    d = z1 + z2 + 0.5 * u + rng.normal(size=n)
    y = 1 + 2 * d + u
    fit = sp.ivreg(
        "y ~ (d ~ z1 + z2)", data=pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2})
    )
    out = sp.estat(fit, "overid", print_results=False)
    assert out["df1"] == out["df"] == 1
    assert out["df2"] is None
