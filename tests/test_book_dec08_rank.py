"""Rank tests and Rosenbaum sensitivity analyses: 2026-12 book problem reports.

Rosenbaum, *Design of Observational Studies* (A1, C1, C2, D1) and
*Theory of Observational Studies* (B1, C2, D1); Pfaff (ktau tau_b); Molak
(spearman rho). Every reference number comes from Stata 18 or R with the
command quoted next to it.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# DOS2::werfel, d <- serpc_p - cerpc_p (39 pairs, no ties, no zeros). The
# differences are kept as R computes them in double precision: the Table 3.3
# shifts sit on a Walsh average, where the last bits decide the side.
WERFEL_SERPC = np.array(
    [0.899, 1.233, 1.733, 3.156, 1.749, 0.431, 1.43, 1.283, 1.137,
     1.728, 2.233, 2.021, 1.048, 1.248, 0.958, 0.954, 0.459, 1.106,
     1.195, 1.818, 1.72, 2.373, 1.147, 0.915, 1.149, 0.983, 1.261,
     1.234, 0.976, 3.476, 1.659, 0.76, 1.138, 1.692, 1.754, 0.78, 1.223,
     0.942, 1.433]
)  # fmt: skip
WERFEL_CERPC = np.array(
    [0.751, 0.875, 0.161, 0.63, 1.462, 0.702, 0.936, 0.567, 0.726, 0.74,
     1.16, 0.924, 0.557, 0.954, 0.896, 0.537, 1.345, 0.792, 1.017,
     0.951, 1.181, 0.582, 1.148, 0.982, 0.37, 0.87, 0.532, 0.86, 0.366,
     1.199, 1.356, 1.086, 0.611, 0.489, 0.9, 0.511, 0.54, 1.132, 0.655]
)  # fmt: skip
WERFEL_D = WERFEL_SERPC - WERFEL_CERPC

# DOS2::lead, d <- exposed - control (33 pairs, ties and one zero)
LEAD_D = np.array(
    [1, -3, 14, 23, -6, 42, 22, 5, 18, 47, 6, 36, 25, 30, 25, 16, 32, 16, 60,
     17, 15, 9, 4, 1, 23, 0, 25, 13, 2, 7, 14, -9, -3],
    dtype=float,
)  # fmt: skip

# DOS2::pinto, mn differences of the 12 long-exposure pairs (Table 5.5)
PINTO_LONG = np.array(
    [0.66, 0.66, 0.0, 0.65, 0.33, 0.66, 0.97, 1.54, 1.0, 4.84, 2.57, 4.05]
)


# ---------------------------------------------------------------- A1
class TestOpenInterval:
    def test_two_sided_interval_without_finite_end_is_infinite(self):
        # Stata 18: rbounds d, gamma(2 3.3) -> Gamma 3.3: CI+ -99, CI- 99
        # (rbounds' code for "no finite end"); R senWilcox(conf.int=TRUE)
        # stops with "end points not of opposite sign".
        with pytest.warns(UserWarning, match="no finite end"):
            res = sp.rosenbaum_bounds(
                PINTO_LONG,
                np.zeros(12),
                alternative="two-sided",
                gamma_grid=[2.0, 3.3],
                estimates=True,
            )
        row = res.detail.set_index("Gamma")
        assert row.loc[3.3, "ci_lower"] == -np.inf
        assert row.loc[3.3, "ci_upper"] == np.inf
        # The finite rows are unchanged: rbounds Gamma 2: CI+ .325, CI- 4.05
        assert row.loc[2.0, "ci_lower"] == pytest.approx(0.325, abs=1e-9)
        assert row.loc[2.0, "ci_upper"] == pytest.approx(4.05, abs=1e-9)
        # rbounds Gamma 3.3: t-hat+ .66, t-hat- 2.355 (still finite)
        assert row.loc[3.3, "hl_lower"] == pytest.approx(0.66, abs=1e-9)
        assert row.loc[3.3, "hl_upper"] == pytest.approx(2.355, abs=1e-9)

    def test_finite_interval_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sp.rosenbaum_bounds(
                PINTO_LONG, np.zeros(12), gamma_grid=[1.0], estimates=True
            )

    def test_weighted_rank_interval_without_finite_end(self):
        # Pairs as blocks of two with equal weights: the sign test. With all
        # 12 treated larger the largest possible deviate at Gamma is
        # sqrt(I (1 - p) / p) = sqrt(12 / 3.3) = 1.907 < z_.975, so no shift
        # is rejected two-sided at Gamma = 3.3 (closed form).
        assert np.sqrt(12 / 3.3) < stats.norm.isf(0.025)
        y = np.column_stack([PINTO_LONG + 0.01, np.zeros(12)])
        with pytest.warns(UserWarning, match="no finite end"):
            res = sp.weighted_rank(
                y, gamma=3.3, phi="wilcoxon", estimates=True, alternative="two-sided"
            )
        assert res.conf_int == (-np.inf, np.inf)


# ---------------------------------------------------------------- C1
class TestExactWilcoxonBound:
    def test_matches_senwilcoxexact_on_werfel(self):
        # R: DOS2::senWilcoxExact(d, gamma = 2) = 0.00063762743955608769,
        #    gamma = 3: 0.01108742036632071 (Section 3.9 of the book)
        # gamma = 1: wilcox.test(d, alternative="greater", exact=TRUE)$p.value
        #    = 3.1236959330271988e-07 (senWilcoxExact gives 3.12369595745e-07
        #    through an FFT convolution, accurate to ~1e-8 relative only)
        res = sp.rosenbaum_bounds(
            WERFEL_D, np.zeros(39), gamma_grid=[1.0, 2.0, 3.0], exact=True
        )
        # tolerance: senWilcoxExact's FFT rounding (observed 4e-12 relative)
        np.testing.assert_allclose(
            res.pvalue_upper,
            [3.1236959330271988e-07, 0.00063762743955608769, 0.01108742036632071],
            rtol=1e-9,
        )

    def test_table_3_3_shifts_and_interval(self):
        # R: senWilcoxExact(d - 0.0935, gamma = 3) = 0.048590036967826267
        #    senWilcoxExact(d - 0.0936, gamma = 3) = 0.050554659057164941
        # Table 3.3: one-sided 95% interval [0.0935, inf) at Gamma = 3.
        for tau, ref in (
            (0.0935, 0.048590036967826267),
            (0.0936, 0.050554659057164941),
        ):
            res = sp.rosenbaum_bounds(
                WERFEL_D - tau, np.zeros(39), gamma_grid=[3.0], exact=True
            )
            assert res.pvalue_upper[0] == pytest.approx(ref, rel=1e-9)
        # The estimates' interval uses alpha / 2 in each tail, so alpha=0.10
        # gives the one-sided 95% end; it jumps at a Walsh average.
        res = sp.rosenbaum_bounds(
            WERFEL_D,
            np.zeros(39),
            gamma_grid=[3.0],
            exact=True,
            estimates=True,
            alpha=0.10,
        )
        assert res.detail["ci_lower"].iloc[0] == pytest.approx(0.0935, abs=1e-9)

    def test_brute_force_enumeration_with_ties_and_zero(self):
        # Exact identity: enumerate all 2^n sign vectors with probability
        # p^k (1-p)^(n-k) and sum where the signed-rank statistic >= T_obs.
        d = np.array([1.0, 2.0, 2.0, -3.0, 0.0, 4.0, -1.0, 5.0, 2.0])
        gamma = 1.7
        p = gamma / (1 + gamma)
        ad = np.abs(d)
        ranks = stats.rankdata(ad) * (ad > 0)  # Pratt: zero keeps rank 0
        t_obs = ranks[d > 0].sum()
        prob = 0.0
        for signs in itertools.product([0, 1], repeat=d.size):
            s = np.array(signs)
            if (ranks * s).sum() >= t_obs - 1e-12:
                prob += p ** s.sum() * (1 - p) ** (d.size - s.sum())
        res = sp.rosenbaum_bounds(d, np.zeros(d.size), gamma_grid=[gamma], exact=True)
        assert res.pvalue_upper[0] == pytest.approx(prob, rel=1e-12)

    def test_zero_method_wilcox_matches_r_zero_drop(self):
        # R: senWilcoxExact(c(1,2,0,3,-1.5,4,-2.5), gamma=1.5) = 0.37152
        #    (drops the zero; exactly 0.37152 = senWilcoxExact without it)
        d = np.array([1.0, 2.0, 0.0, 3.0, -1.5, 4.0, -2.5])
        res = sp.rosenbaum_bounds(
            d, np.zeros(7), gamma_grid=[1.5], exact=True, zero_method="wilcox"
        )
        assert res.pvalue_upper[0] == pytest.approx(0.37152, abs=5e-12)

    def test_exact_t_is_refused(self):
        with pytest.raises(MethodIncompatibility, match="exact=True"):
            sp.rosenbaum_bounds(WERFEL_D, np.zeros(39), method="t", exact=True)


# ---------------------------------------------------------------- C2
class TestExactUScores:
    @pytest.mark.parametrize(
        "phi, gamma, ref_exact, ref_large",
        [
            # R: DOS2::senU(d, gamma, m, m1, m2)$pval (exact = TRUE since
            # n <= 50), and exact = FALSE for the large-sample column
            ((8, 5, 8), 5.8, 0.04918212315920556, None),
            ((5, 4, 5), 5.0, 0.040963728413947464, None),
            ((2, 2, 2), 5.0, 0.06936935822443191, 0.073990684444483756),
        ],
    )
    def test_lead_matches_senu(self, phi, gamma, ref_exact, ref_large):
        y = np.column_stack([LEAD_D, np.zeros(LEAD_D.size)])
        exact = sp.weighted_rank(y, gamma=gamma, phi=phi, exact=True)
        # tolerance: floating-point summation order of the binomial scores
        assert exact.pvalue == pytest.approx(ref_exact, rel=1e-10)
        if ref_large is not None:
            large = sp.weighted_rank(y, gamma=gamma, phi=phi)
            assert large.pvalue == pytest.approx(ref_large, rel=1e-10)

    def test_exact_scores_closed_form(self):
        # (m, m1, m2) = (2, 2, 2): score of rank i is C(i-1, 1) C(n-i, 0) = i - 1.
        from statspai.diagnostics.weighted_rank import _u_weight_exact

        i = np.arange(1.0, 11.0)
        np.testing.assert_allclose(_u_weight_exact(i, 10, 2, 2, 2), i - 1)

    def test_exact_needs_u_weights(self):
        y = np.column_stack([LEAD_D, np.zeros(LEAD_D.size)])
        with pytest.raises(MethodIncompatibility, match="exact=True"):
            sp.weighted_rank(y, phi="quade", exact=True)
        with pytest.raises(MethodIncompatibility, match="exact=True"):
            sp.weighted_rank(y, phi=lambda p: p, exact=True)


# ---------------------------------------------------------------- B1
# R: set.seed(3); y <- matrix(round(rnorm(160, 10, 2)), 40, 4); y[,1] += 2
SMALL_C = np.array(
    [[10, 12, 13, 7], [11, 9, 9, 11], [13, 13, 11, 11], [10, 8, 12, 9],
     [12, 11, 12, 11], [12, 5, 10, 8], [12, 10, 10, 11], [14, 12, 8, 9],
     [10, 9, 11, 7], [15, 8, 8, 12], [11, 11, 8, 11], [10, 8, 8, 10],
     [11, 11, 9, 13], [13, 7, 12, 7], [12, 7, 9, 10], [11, 9, 10, 5],
     [10, 8, 9, 13], [11, 13, 11, 8], [14, 12, 12, 7], [12, 8, 10, 8],
     [11, 11, 11, 8], [10, 12, 9, 6], [12, 11, 12, 8], [9, 11, 11, 10],
     [11, 12, 12, 12], [11, 9, 11, 11], [14, 9, 10, 8], [14, 12, 6, 9],
     [12, 7, 9, 14], [10, 10, 11, 11], [14, 10, 9, 7], [14, 11, 9, 15],
     [13, 12, 9, 11], [13, 11, 13, 12], [11, 10, 9, 12], [13, 11, 9, 10],
     [15, 12, 10, 10], [12, 11, 10, 8], [10, 8, 10, 7], [14, 10, 10, 15]],
    dtype=float,
)  # fmt: skip


class TestConditionalScores:
    @pytest.mark.parametrize(
        "phi, gamma, ref",
        [
            # R: weightedRank::wgtRankC(y, gamma, phi) (sourced from the 0.7.2
            # package): pval, Deviate, Statistic, Expected, Variance, and
            # "Used Blocks with Ties" = 18 of 29 used
            ("u868", 1.5, (9.88763660453196e-04, 3.09358674544913,
                           40.2095461652052, 27.7218419643508, 16.2944838908448)),
            ("quade", 1.0, (7.15784907590056e-06, 4.33896244449012,
                            52.3375, 33.88125, 18.0931901041667)),
        ],
    )  # fmt: skip
    def test_rank_scores_match_wgtrankc(self, phi, gamma, ref):
        res = sp.weighted_rank(
            SMALL_C, gamma=gamma, phi=phi, conditional=True, conditional_scores="rank"
        )
        got = (res.pvalue, res.deviate, res.statistic, res.expectation, res.variance)
        # tolerance: R prints 15 significant digits, and the far-tail
        # p-value magnifies the rounding of its deviate (7.5e-12 observed)
        np.testing.assert_allclose(got, ref, rtol=1e-10)
        assert res.diagnostics["n_decisive"] == 29
        assert res.diagnostics["n_decisive_tied_extremes"] == 18
        assert res.diagnostics["conditional_scores"] == "rank"

    def test_scores_agree_without_tied_extremes(self):
        # Without ties the mid-rank score is 1 + (J - 1) * indicator in every
        # block, an affine map with the same slope, so deviates are equal.
        rng = np.random.default_rng(4)
        y = rng.normal(size=(120, 4))
        y[:, 0] += 0.8
        a = sp.weighted_rank(y, gamma=1.8, phi="u878", conditional=True)
        b = sp.weighted_rank(
            y, gamma=1.8, phi="u878", conditional=True, conditional_scores="rank"
        )
        assert b.deviate == pytest.approx(a.deviate, rel=1e-12)
        assert b.pvalue == pytest.approx(a.pvalue, rel=1e-12)

    def test_rank_scores_need_one_treated(self):
        z = np.zeros_like(SMALL_C)
        z[:, :2] = 1
        with pytest.raises(MethodIncompatibility, match="exactly one"):
            sp.weighted_rank(
                SMALL_C, treated=z, conditional=True, conditional_scores="rank"
            )
        with pytest.raises(MethodIncompatibility, match="conditional=True"):
            sp.weighted_rank(SMALL_C, conditional_scores="rank")


# ---------------------------------------------------------------- D1
STRAT = pd.DataFrame(
    {
        "y": [3.1, 4.7, 2.2, 8.9, 5.5, 1.3, 6.4, 7.7, 2.9, 10.2, 4.1, 3.6,
              12.5, 6.8, 5.0, 9.4, 0.7, 2.5],
        "z": [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0],
        "s": [1] * 6 + [2] * 6 + [3] * 6,
    }
)  # fmt: skip


class TestAlignedRanks:
    @pytest.mark.parametrize(
        "align, ranks, pvalue, variance",
        [
            # R: sc <- senstrat::hodgeslehmann(y, z, st, align = a);
            #    senstrat(sc, z, st, gamma = 1.5, method = "RK")$Result
            ("mean", [8, 10, 6, 17, 13, 3, 11, 14, 4, 16, 7, 5, 18, 12, 9, 15, 1, 2],
             0.0108524042309, 141.0233776264843),
            ("median", [9, 10, 5, 17, 13, 3, 12, 14, 4, 16, 7, 6, 18, 11, 8, 15, 1, 2],
             8.52838772166e-03, 140.340924682),
            ("huber", [9, 11, 6, 17, 13, 4, 10, 14, 3, 16, 7, 5, 18, 12, 8, 15, 1, 2],
             0.0118024759551, 139.5449147167431),
            ("hl", [9, 11, 6, 17, 13, 4, 10, 14, 3, 16, 7, 5, 18, 12, 8, 15, 1, 2],
             0.0118024759551, 139.5449147167431),
        ],
    )  # fmt: skip
    def test_matches_senstrat(self, align, ranks, pvalue, variance):
        from statspai.diagnostics.rosenbaum_strata import _scores_for

        got = _scores_for(
            STRAT["y"].to_numpy(), STRAT["s"].to_numpy() - 1, "aligned_rank", align
        )
        np.testing.assert_array_equal(got, ranks)
        res = sp.rosenbaum_stratified(
            STRAT, "y", "z", "s", gamma=1.5, score="aligned_rank", align=align
        )
        # tolerance: R prints 12 significant digits
        assert res.pvalue == pytest.approx(pvalue, rel=1e-9)
        assert res.detail["variance"].iloc[0] == pytest.approx(variance, rel=1e-9)
        assert res.diagnostics["align"] == align

    def test_hl_location_is_walsh_median(self):
        from statspai.diagnostics.rosenbaum_strata import _walsh_median

        v = np.array([1.0, 4.0, 2.0])
        # Walsh averages: 1, 2.5, 1.5, 4, 3, 2 -> median 2.25
        assert _walsh_median(v) == 2.25

    def test_align_needs_aligned_rank(self):
        with pytest.raises(MethodIncompatibility, match="aligned_rank"):
            sp.rosenbaum_stratified(STRAT, "y", "z", "s", align="median")
        with pytest.raises(MethodIncompatibility, match="align must be"):
            sp.rosenbaum_stratified(
                STRAT, "y", "z", "s", score="aligned_rank", align="trimmed"
            )

    def test_huber_with_zero_mad_stratum_raises(self):
        df = pd.DataFrame(
            {"y": [1.0, 1.0, 1.0, 2.0, 3.0, 5.0, 4.0, 9.0],
             "z": [1, 0, 0, 1, 1, 0, 0, 1],
             "s": [1, 1, 1, 1, 2, 2, 2, 2]}
        )  # fmt: skip
        with pytest.raises(MethodIncompatibility, match="median absolute"):
            sp.rosenbaum_stratified(
                df, "y", "z", "s", score="aligned_rank", align="huber"
            )


# ---------------------------------------------------------------- signrank etc.
PAIRS = pd.DataFrame(
    {
        "a": [121, 153, 90, 132, 154, 180, 117, 142, 109, 166, 133, 128, 140, 99],
        "b": [100, 120, 95, 140, 110, 130, 112, 120, 114, 130, 128, 101, 125, 104],
    }
)
CORR = pd.DataFrame(
    {
        "x": [1, 2, 2, 3, 4, 4, 4, 5, 6, 7, 8, 8],
        "y": [2, 1, 3, 3, 5, 4, 6, 6, 8, 7, 9, 9],
    }
)


class TestSignrankCorrection:
    def test_default_is_stata(self):
        # Stata 18: signrank a = b -> r(z) = 2.365801117036919, p .0179911062
        res = sp.signrank(PAIRS, "a", other="b")
        assert res.statistic == pytest.approx(2.365801117036919, rel=1e-12)
        assert res.pvalue == pytest.approx(0.01799110623832141, rel=1e-12)
        assert res.estimates["correction"] is False

    def test_correction_matches_r(self):
        # R: wilcox.test(a, b, paired=TRUE, exact=FALSE, correct=TRUE)$p.value
        #    = 0.019582263511763 (ties in |d|, no zeros)
        res = sp.signrank(PAIRS, "a", other="b", correction=True)
        assert res.pvalue == pytest.approx(0.019582263511763, rel=1e-12)
        # identity: z = (T+ - E - 1/2) / sd with T+ = 90, E = 52.5, Var 251.25
        assert res.statistic == pytest.approx((90 - 52.5 - 0.5) / np.sqrt(251.25))

    def test_correction_at_the_centre_is_zero(self):
        df = pd.DataFrame({"d": [1.0, -1.0, 2.0, -2.0]})
        assert sp.signrank(df, "d", correction=True).statistic == 0.0


class TestCorrelationEstimates:
    def test_ktau_reports_tau_b(self):
        # Stata 18: ktau x y -> r(tau_a) = .83333333333333337,
        #           r(tau_b) = .887212183909016683
        # R: cor(x, y, method = "kendall") = 0.887212183909017
        res = sp.ktau(CORR, "x", "y")
        assert res.estimates["tau_b"] == pytest.approx(0.887212183909016683, rel=1e-12)
        assert res.estimates["tau_a"] == pytest.approx(0.83333333333333337, rel=1e-12)
        assert res.estimates["tau_b"] == res.statistic
        assert res.tau_b == res.statistic

    def test_spearman_reports_rho(self):
        # Stata 18: spearman x y -> r(rho) = .964489714245000185
        res = sp.spearman(CORR, "x", "y")
        assert res.estimates["rho"] == pytest.approx(0.964489714245, rel=1e-12)
        assert res.rho == res.statistic
        assert "t" in res.estimates
