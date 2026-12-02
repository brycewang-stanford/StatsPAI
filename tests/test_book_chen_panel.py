"""Chen Qiang, *Econometrics and Stata Applications*: the panel, matching
and data-management findings of the replication report (items A2, B1, B3,
C2 of StatsPAI问题汇总-chen-econometrics-stata.md).

Every Stata number below was produced by Stata 18 MP on the same bytes: the
data literals in this file written to CSV and read with import delimited,
asdouble under set type double. The commands are quoted beside the
numbers.
"""

from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._stata_run import StataSession
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.matching._matched_frame import build_matched_frame
from statspai.utils.ipolate import ipolate

# 12 units x 2001-2008. x2 is missing in 2004 for every unit (the shape of
# lin_1992, where hrs is missing in 1980), y is missing for unit 3 in 2007.
_PANEL_CSV = """id,year,x1,x2,z,y
1,2001,-0.3883,0.2156,0.1986,-1.4963
1,2002,0.0894,0.1563,0.5303,-1.2861
1,2003,1.0349,-0.0624,2.0937,-0.6939
1,2004,-2.9118,,-0.6304,-1.9045
1,2005,-0.9531,-0.9902,-0.373,1.722
1,2006,-0.3683,0.8424,-0.218,-0.2316
1,2007,0.2742,1.318,0.495,3.2117
1,2008,0.1287,-1.1492,-0.3215,3.658
2,2001,-1.4812,-0.5928,-0.0134,0.6324
2,2002,0.1006,-0.0301,-0.0119,-0.1812
2,2003,-1.3098,-0.1562,0.1892,-2.002
2,2004,-1.5962,,0.7515,-0.629
2,2005,-0.1038,-1.7577,0.6017,0.8168
2,2006,-2.4167,0.5817,-0.5608,-2.4388
2,2007,0.5925,1.0988,0.4091,1.9972
2,2008,-2.3051,1.2689,-0.9889,-1.8378
3,2001,0.5262,-0.1686,-0.5827,-0.7184
3,2002,-0.5487,-0.3489,0.5648,0.3835
3,2003,0.4372,0.4172,0.5405,1.8764
3,2004,-0.1378,,-0.1203,0.1133
3,2005,-1.1965,0.4331,0.6661,1.8487
3,2006,0.6588,1.1384,2.0989,-1.0405
3,2007,-0.6175,0.7738,-0.7647,
3,2008,-0.093,0.5731,1.3305,2.746
4,2001,2.5546,0.4511,1.3506,3.2437
4,2002,0.9297,-0.0452,-0.0117,1.7256
4,2003,0.0172,-0.78,-0.0585,4.4111
4,2004,-1.0387,,-2.0009,2.9228
4,2005,1.3809,0.1927,-0.7637,4.4913
4,2006,1.2984,-0.8828,2.2017,6.2701
4,2007,1.4885,-1.7326,0.1816,6.111
4,2008,1.4757,1.2141,2.2044,6.0925
5,2001,-0.1125,-1.6424,-0.9585,1.0559
5,2002,-0.005,-0.5134,0.5895,-1.2795
5,2003,1.1946,0.5179,1.5925,4.0873
5,2004,2.0677,,-0.1879,3.8698
5,2005,-0.4807,1.4593,0.5626,2.8747
5,2006,1.498,-0.8341,0.5638,4.8153
5,2007,-0.1692,0.0597,0.5035,1.332
5,2008,0.5464,-0.9326,0.1383,3.1249
6,2001,-0.6118,-0.6974,0.7114,-0.2046
6,2002,-1.209,-1.2014,0.394,-1.1279
6,2003,-1.1131,0.0652,-2.5954,-0.3064
6,2004,-0.0975,,-0.6376,1.2382
6,2005,-0.3806,-0.3341,0.9992,1.3531
6,2006,-1.4718,0.3979,-1.9445,2.2494
6,2007,-0.8988,-1.3022,1.3194,2.6783
6,2008,-1.3288,-0.3331,1.5366,3.1261
7,2001,0.4928,-0.2379,1.2099,-1.0991
7,2002,0.5821,1.322,0.0606,1.9119
7,2003,-0.9613,-1.0555,0.0684,1.5033
7,2004,-1.6988,,0.49,0.8177
7,2005,-0.2795,-0.5311,0.2691,2.1641
7,2006,0.0411,0.4742,-0.6331,1.5329
7,2007,0.7582,1.3823,-0.6662,3.9496
7,2008,0.3684,0.4222,0.4552,3.6745
8,2001,-0.1769,-0.4792,0.4702,0.9603
8,2002,-1.0351,-0.4497,-0.5874,-0.7433
8,2003,0.8158,-0.1182,-0.3914,0.8204
8,2004,0.0796,,-0.4326,3.7094
8,2005,-1.1281,0.8702,-1.0839,-0.6811
8,2006,1.7861,0.8429,-0.3705,1.2082
8,2007,0.9574,0.707,1.1693,3.4519
8,2008,-0.0116,-0.1808,-0.7329,2.2306
9,2001,0.0828,0.0187,-0.1063,0.4961
9,2002,0.8511,-0.5845,-0.7183,0.8881
9,2003,-0.2813,0.1471,0.875,-1.4125
9,2004,-0.7601,,0.5802,2.7063
9,2005,-0.3767,-1.4488,1.2326,1.9813
9,2006,0.3878,-0.1181,0.9291,3.0208
9,2007,-2.4195,-2.2617,-0.6168,2.4415
9,2008,0.4655,-0.5798,0.5582,3.3254
10,2001,0.6234,-1.0687,-1.3078,2.3259
10,2002,0.0845,-0.7016,-0.5459,0.9305
10,2003,1.2132,-0.0971,0.2258,3.4209
10,2004,-0.408,,-0.5319,0.0524
10,2005,1.2717,1.2388,-1.0167,4.2189
10,2006,-0.7295,2.2376,-1.1913,0.9435
10,2007,0.7649,1.9157,0.3819,3.5336
10,2008,1.8184,1.4831,-2.8159,6.5554
11,2001,-0.9057,-1.1557,0.6307,0.5894
11,2002,-1.1391,1.7691,-0.6924,-1.9473
11,2003,0.1708,-0.8402,0.1955,-0.6827
11,2004,-0.0239,,0.1312,0.0479
11,2005,-0.3274,0.6386,-0.6004,0.6295
11,2006,-0.3067,-2.5425,-0.3458,1.9749
11,2007,2.3283,-0.1239,0.4315,3.5365
11,2008,0.538,0.1045,1.2903,4.4576
12,2001,0.5927,0.9894,-0.0323,1.6994
12,2002,1.4089,1.2181,-0.6486,1.2313
12,2003,-1.452,1.3702,-0.1872,0.9306
12,2004,0.6171,,0.6147,2.9694
12,2005,1.8788,2.3943,-0.2549,2.9167
12,2006,0.3666,-0.3506,-0.3165,4.0937
12,2007,0.3274,-2.3701,-1.3695,4.1184
12,2008,0.1861,0.2849,-1.7688,4.7665
"""


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(_PANEL_CSV))


def _fd(data: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.panel(
            data, "y ~ x1 + x2", entity="id", time="year", method="fd", **kw
        )


# ---------------------------------------------------------------- A2
class TestFirstDifferenceByTime:
    def test_period_lost_to_a_missing_value_is_not_differenced_across(self, panel):
        """xtset id year / regress D.(y x1 x2), nocons vce(cluster id):
        2004 drops out of the sample for every unit, and Stata forms neither
        D. at 2004 nor at 2005. Before the fix 2005 was differenced against
        2003 (N = 70)."""
        res = _fd(panel, cluster="id")
        assert res.data_info["nobs"] == 58
        np.testing.assert_allclose(
            res.params[["x1", "x2"]].to_numpy(),
            [0.7788348558728585003, -0.3056944754454096191],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            res.std_errors[["x1", "x2"]].to_numpy(),
            [0.2027401145016591577, 0.097733541293795051],
            rtol=1e-11,
        )

    def test_intercept_form_matches_regress_of_the_differences(self, panel):
        """regress D.(y x1 x2): the constant column still differences to one
        on the pairs that are kept."""
        res = _fd(panel, constant=True)
        assert res.data_info["nobs"] == 58
        np.testing.assert_allclose(
            res.params[["x1", "x2", "Intercept"]].to_numpy(),
            [
                0.7754081863387894957,
                -0.3168939478747669347,
                0.3145492293711886767,
            ],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            res.std_errors[["x1", "x2", "Intercept"]].to_numpy(),
            [0.1557877097728917193, 0.1555920952740160179, 0.219872320294409257],
            rtol=1e-11,
        )

    def test_gap_warning_counts_the_lost_period(self, panel):
        with pytest.warns(UserWarning, match="within-unit gap"):
            sp.panel(panel, "y ~ x1 + x2", entity="id", time="year", method="fd")

    def test_xtivreg_fd_uses_the_same_clock(self, panel):
        """xtivreg y x2 (x1 = z), fd -> N = 58."""
        res = sp.xtivreg(
            panel,
            y="y",
            x=["x2"],
            endog=["x1"],
            instruments=["z"],
            id="id",
            time="year",
            method="fd",
        )
        np.testing.assert_allclose(
            res.params[["x1", "x2"]].to_numpy(),
            [0.8113625356377153208, -0.3214136829524476546],
            rtol=1e-11,
        )
        np.testing.assert_allclose(
            res.std_errors[["x1", "x2"]].to_numpy(),
            [0.5714490854723643931, 0.1703196719688991057],
            rtol=1e-10,
        )

    def test_regular_spacing_other_than_one_differences_adjacent_periods(self, panel):
        """A panel observed every five years is the same panel with the
        periods renumbered: the step is the spacing of the data, and the
        lost period is still a gap."""
        five = panel.assign(year=2001 + 5 * (panel["year"] - 2001))
        a, b = _fd(panel, cluster="id"), _fd(five, cluster="id")
        assert b.data_info["nobs"] == 58
        np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())
        np.testing.assert_array_equal(a.std_errors.to_numpy(), b.std_errors.to_numpy())

    def test_xtset_delta_is_the_step_when_the_rows_are_gone(self, panel):
        """With the incomplete rows deleted beforehand 2004 is no longer a
        value of the data, so adjacent periods are 2003 and 2005 and the
        unequal spacing is announced; the declaration of sp.xtset restores
        Stata's reading (2005 - 2003 is not delta)."""
        gone = panel.dropna().copy()
        with pytest.warns(UserWarning, match="not equally spaced"):
            loose = sp.panel(gone, "y ~ x1 + x2", entity="id", time="year", method="fd")
        assert loose.data_info["nobs"] == 70
        sp.xtset(gone, id="id", time="year")
        strict = _fd(gone, cluster="id")
        assert strict.model_info["fd_clock"] == {"rule": "xtset", "delta": 1.0}
        np.testing.assert_allclose(
            strict.params.to_numpy(),
            _fd(panel, cluster="id").params.to_numpy(),
            rtol=1e-13,
        )

    def test_no_consecutive_periods_is_refused(self, panel):
        five = panel.assign(year=2001 + 5 * (panel["year"] - 2001))
        sp.xtset(five, id="id", time="year")  # delta = 1 on five-yearly data
        with pytest.raises(DataInsufficient, match="two consecutive periods"):
            _fd(five)


# ---------------------------------------------------------------- B1
@pytest.fixture(scope="module")
def fits(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(entity="id", time="year")
        fe = sp.panel(panel, "y ~ x1 + x2", method="fe", **kw)
        re = sp.panel(panel, "y ~ x1 + x2", method="re", **kw)
    return fe, re


class TestHausmanConstant:
    def test_fe_constant_and_its_covariance_are_xtreg_fe(self, fits):
        """xtreg y x1 x2, fe: _b[_cons], _se[_cons]."""
        held = fits[0].model_info["constant"]
        assert held["estimate"] == pytest.approx(1.684645078322473788, rel=1e-12)
        assert held["se"] == pytest.approx(0.1870913700684057879, rel=1e-11)
        assert set(held["cov"]) == {"x1", "x2"}

    def test_constant_true_is_hausman_constant_sigmamore(self, fits):
        """hausman FE RE, constant sigmamore -> chi2(3) = 7.5221275..."""
        fe, re = fits
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = sp.hausman(fe, re, constant=True, sigmamore=True)
            plain = sp.hausman(fe, re, sigmamore=True)
            unscaled = sp.hausman(fe, re, constant=True)
        assert out["statistic"] == pytest.approx(7.522127521485538537, rel=1e-10)
        assert out["df"] == 3
        assert "_cons" in out["table"].index
        # hausman FE RE, sigmamore -> chi2(2); the two are different tests
        assert plain["statistic"] == pytest.approx(7.52220129872753418, rel=1e-10)
        assert plain["df"] == 2
        # hausman FE RE, constant
        assert unscaled["statistic"] == pytest.approx(9.881533270630400878, rel=1e-9)

    def test_constant_true_without_a_constant_is_refused(self, panel, fits):
        """A time-clustered FE fit has no standard error for the constant;
        the statistic without it must not come back under constant=True."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fe_t = sp.panel(
                panel,
                "y ~ x1 + x2",
                method="fe",
                entity="id",
                time="year",
                cluster="year",
            )
        assert fe_t.model_info["constant"]["se"] is None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(MethodIncompatibility, match="constant=True") as err:
                sp.hausman(fe_t, fits[1], constant=True)
            assert err.value.diagnostics["lacking_constant"] == ["consistent"]
            assert sp.hausman(fe_t, fits[1])["df"] == 2  # still available


# ---------------------------------------------------------------- B3
# 40 rows, discrete covariates so that the logit score has ties.
_MATCH = pd.DataFrame(
    {
        # fmt: off
        "y": [0.906, -2.007, 9.257, 2.738, 5.567, 5.302, 3.4, 1.697, 2.691,
              1.244, 2.514, 8.024, 2.222, 2.425, 3.704, 0.579, 6.421, 6.254,
              7.297, 6.983, 6.796, 1.266, 0.387, 6.308, 3.907, 6.778, 5.715,
              -0.486, 7.206, 1.809, 1.56, 9.334, 2.53, 7.108, 6.063, 3.539,
              6.552, 5.324, 8.57, 5.179],
        "t": [1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1,
              0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1],
        "x1": [0, 0, 5, 3, 4, 4, 4, 0, 3, 1, 2, 6, 3, 0, 3, 0, 5, 6, 6, 4, 6,
               2, 1, 3, 3, 4, 6, 1, 5, 0, 2, 5, 1, 4, 3, 3, 6, 5, 5, 3],
        "x2": [2, 2, 0, 0, 0, 1, 2, 1, 2, 1, 2, 1, 2, 0, 1, 2, 2, 2, 2, 0, 2,
               1, 2, 0, 0, 0, 2, 2, 0, 1, 0, 0, 2, 2, 0, 0, 1, 2, 2, 0],
        # fmt: on
    }
).astype({"x1": float, "x2": float})

# teffects psmatch (y) (t x1 x2, logit), atet nn(2) gen(match)
# list match* if t == 1  (observation numbers, 1-based)
_STATA_MATCH_TREATED = {
    1: [2, 16], 3: [29, 6], 7: [12, 38], 8: [31, 10], 9: [6, 29],
    13: [6, 29], 14: [31, 10], 17: [38, 12], 18: [38, 12], 19: [38, 12],
    20: [5, 15], 21: [38, 12], 24: [4, 25, 36], 26: [5, 15], 27: [38, 12],
    30: [31, 10], 32: [29, 6], 33: [23, 28], 34: [12, 38], 35: [4, 25, 36],
    37: [12, 38], 39: [38, 12], 40: [4, 25, 36],
}  # fmt: skip
# the same run (generate() fills the control rows too):
# list match* if inlist(_n, 2, 4, 5, 6, 10)
_STATA_MATCH_CONTROLS = {
    2: [1, 24, 35, 40], 4: [24, 35, 40], 5: [20, 26], 6: [9, 13],
    10: [1, 8, 30],
}  # fmt: skip


def _listed(frame: pd.DataFrame) -> dict:
    cols = [c for c in frame.columns if c[:2] == "_n" and c[2:].isdigit()]
    ids = frame["_id"].to_numpy()
    table = frame[cols].to_numpy()
    return {
        int(i): [int(v) for v in row if not np.isnan(v)]
        for i, row in zip(ids, table)
        if not np.isnan(row).all()
    }


class TestMatchedNeighbourColumns:
    def _fit(self, estimand: str, n_matches: int = 2, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sp.match(
                _MATCH,
                y="y",
                treat="t",
                covariates=["x1", "x2"],
                method="psm",
                n_matches=n_matches,
                estimand=estimand,
                **kw,
            )

    def test_att_lists_every_match_nearest_first_as_teffects_gen(self):
        res = self._fit("ATT")
        # the estimate is untouched: _b[ATET:r1vs0.t]
        assert res.estimate == pytest.approx(0.6224130434782615406, rel=1e-12)
        frame = res.model_info["matched_data"]
        assert _listed(frame) == _STATA_MATCH_TREATED
        # three columns: units 24, 35 and 40 have a tie for the second place
        assert "_n3" in frame.columns and "_n4" not in frame.columns
        assert "_n3" in res.model_info["matched_columns"]
        listed = frame.filter(regex=r"^_n\d+$").notna().sum(axis=1)
        treated = frame["_treated"] == 1
        assert (listed[treated] == frame.loc[treated, "_nn"]).all()

    def test_ate_lists_both_arms(self):
        frame = self._fit("ATE").model_info["matched_data"]
        got = _listed(frame)
        for unit, expected in {**_STATA_MATCH_TREATED, **_STATA_MATCH_CONTROLS}.items():
            assert got[unit] == expected

    def test_one_match_and_first_tie_keeps_a_single_column(self):
        frame = self._fit("ATT", n_matches=1, ties="first").model_info["matched_data"]
        assert [c for c in frame.columns if c.startswith("_n")] == ["_n1", "_nn"]

    def test_order_is_bookkeeping_only(self):
        """Distances reorder _n1.._nK and set _pdif to the nearest match;
        _weight and _y are those of the frame built without them."""
        common = dict(
            index=pd.RangeIndex(5),
            treated=np.array([1, 0, 0, 0, 0]),
            pscore=np.array([0.50, 0.80, 0.52, 0.45, 0.45]),
            idx_t=np.array([0]),
            idx_c=np.array([1, 2, 3, 4]),
            matches=[np.array([0, 3, 2, 1])],
            weights=[np.full(4, 0.25)],
            n_matches=2,
            outcome=np.array([1.0, 2.0, 3.0, 5.0, 7.0]),
        )
        plain = build_matched_frame(**common)
        ordered = build_matched_frame(
            **common, distances=[np.array([0.30, 0.05, 0.05, 0.02])]
        )
        # nearest (id 3) first, then the tie 4 / 5 by id, then 2
        assert ordered.loc[0, ["_n1", "_n2", "_n3", "_n4"]].tolist() == [3, 4, 5, 2]
        assert plain.loc[0, ["_n1", "_n2", "_n3", "_n4"]].tolist() == [2, 5, 4, 3]
        assert ordered.loc[0, "_pdif"] == pytest.approx(0.02)
        for col in ("_weight", "_y", "_nn"):
            pd.testing.assert_series_equal(plain[col], ordered[col])


# ---------------------------------------------------------------- C2
# ipolate y x, gen(a) / gen(ae) epolate / gen(b) by(g) / gen(be) by(g) epolate
_IPOLATE_CSV = """g,x,y
1,1,
1,2,10
1,3,
1,4,
1,5,16
1,5,20
1,7,
1,8,30
1,10,
1,,5
2,3,
2,1,2.5
2,2,
2,6,
2,4,-1
2,0,
3,1,
3,2,7
3,3,
4,1,
4,2,
"""
_NA = np.nan
_STATA_IPOLATE = {
    "a": [2.5, 8.5, 3.75, -1, 18, 18, 26, 30, _NA, _NA, 3.75, 2.5, 8.5, 22,
          -1, _NA, 2.5, 8.5, 3.75, 2.5, 8.5],
    "ae": [2.5, 8.5, 3.75, -1, 18, 18, 26, 30, 38, _NA, 3.75, 2.5, 8.5, 22,
           -1, -3.5, 2.5, 8.5, 3.75, 2.5, 8.5],
    "b": [_NA, 10, 38 / 3, 46 / 3, 18, 18, 26, 30, _NA, _NA, 1 / 6, 2.5,
          4 / 3, _NA, -1, _NA, _NA, 7, _NA, _NA, _NA],
    "be": [22 / 3, 10, 38 / 3, 46 / 3, 18, 18, 26, 30, 38, _NA, 1 / 6, 2.5,
           4 / 3, -10 / 3, -1, 11 / 3, _NA, 7, _NA, _NA, _NA],
}  # fmt: skip


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(_IPOLATE_CSV))


class TestIpolate:
    @pytest.mark.parametrize(
        "column, kwargs",
        [
            ("a", {}),
            ("ae", {"epolate": True}),
            ("b", {"by": "g"}),
            ("be", {"by": "g", "epolate": True}),
        ],
    )
    def test_matches_stata(self, data, column, kwargs):
        """Unsorted rows, a repeated x (its two y are averaged, 16 and 20
        both become 18), a missing x, a group with one point (nothing to
        extrapolate from) and a group with none. Stata lists the values to
        eight digits; the fractions are the exact ones."""
        got = ipolate(data, "y", "x", **kwargs)
        assert got.index.equals(data.index) and got.name == "y"
        np.testing.assert_allclose(
            got.to_numpy(), _STATA_IPOLATE[column], rtol=1e-12, equal_nan=True
        )

    def test_generate_returns_a_copy_with_the_new_column(self, data):
        out = ipolate(data, "y", "x", by=["g"], generate="yi")
        assert list(out.columns) == [*data.columns, "yi"]
        assert "yi" not in data.columns
        np.testing.assert_allclose(
            out["yi"].to_numpy(), _STATA_IPOLATE["b"], rtol=1e-12, equal_nan=True
        )

    def test_repeated_index_labels_do_not_misalign(self, data):
        stacked = pd.concat([data, data])  # every label twice
        got = ipolate(stacked.assign(g=np.repeat([1, 2], len(data))), "y", "x", by="g")
        np.testing.assert_allclose(
            got.to_numpy(), _STATA_IPOLATE["a"] * 2, rtol=1e-12, equal_nan=True
        )

    def test_bad_input_is_refused(self, data):
        with pytest.raises(MethodIncompatibility, match="already a column"):
            ipolate(data, "y", "x", generate="g")
        with pytest.raises(MethodIncompatibility, match="not numeric"):
            ipolate(data.assign(x=data["x"].astype(str)), "y", "x")
        with pytest.raises(sp.exceptions.ColumnNotFound):
            ipolate(data, "y", "nope")

    def test_stata_translator_runs_ipolate_with_by(self, data):
        session = StataSession(data.copy())
        session.run("ipolate y x, gen(b) by(g)")
        session.run("ipolate y x, gen(be) by(g) epolate")
        for column in ("b", "be"):
            np.testing.assert_allclose(
                session.data[column].to_numpy(dtype=float),
                _STATA_IPOLATE[column],
                rtol=1e-12,
                equal_nan=True,
            )
