"""Book problem reports, 2026-12-05: limited-dependent-variable models.

Stata 18 references were produced on the CSV of each simulated data set
below (``import delimited ..., asdouble``); the commands are quoted next
to each number.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- data


def _ordered_data():
    rng = np.random.default_rng(20261205)
    n = 400
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.uniform(0, 2, size=n), 4)
    d = (rng.uniform(size=n) < 0.4).astype(float)
    u = rng.logistic(size=n)
    s = 0.8 * x1 + 0.5 * x2 - 0.6 * d + u
    y = np.where(s < -0.5, 1, np.where(s < 0.6, 2, np.where(s < 1.4 + 0.5 * x2, 3, 4)))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "d": d})


def _censored_data():
    rng = np.random.default_rng(7)
    n = 300
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.uniform(0, 3, size=n), 4)
    ys = 1.0 + 1.5 * x1 - 0.8 * x2 + 2.0 * rng.normal(size=n)
    y = np.round(np.maximum(ys, 0.0), 4)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _choice5_data():
    rng = np.random.default_rng(55)
    n = 250
    z = np.round(rng.normal(size=n), 4)
    U = np.column_stack([0.3 * j * z + 0.2 * j for j in range(5)]) + rng.normal(
        size=(n, 5)
    )
    return pd.DataFrame({"y": U.argmax(axis=1) + 1, "z": z})


def _clogit_data():
    rng = np.random.default_rng(99)
    rows = []
    for g in range(60):
        m = int(rng.integers(2, 8))
        x1 = np.round(rng.normal(size=m), 4)
        x2 = np.round(rng.uniform(size=m), 4)
        eta = 0.8 * x1 - 1.0 * x2 + rng.normal()
        y = (rng.uniform(size=m) < 1 / (1 + np.exp(-eta))).astype(int)
        for i in range(m):
            rows.append((g, g // 3, y[i], x1[i], x2[i]))
    return pd.DataFrame(rows, columns=["g", "cl", "y", "x1", "x2"])


# ------------------------------------------------- separation (adams B1)


class TestSeparationFlag:
    def _separated(self):
        rng = np.random.default_rng(131313)
        x = pd.DataFrame({"a": np.arange(1, 1001, dtype=float)})
        e = rng.normal(size=1000)
        x["hi"] = (2 - 3 * x.a + e > -1500).astype(float)
        return x

    @pytest.mark.parametrize("fn", [sp.probit, sp.logit])
    def test_complete_separation_is_not_convergence(self, fn):
        # hi = 1 exactly when a < ~500.7: a threshold on a splits the
        # outcomes, so the MLE does not exist (Stata probit: r(2000))
        with pytest.raises(sp.exceptions.DataInsufficient, match="separates"):
            fn("hi ~ a", data=self._separated())
        r = _quiet(fn, "hi ~ a", data=self._separated(), perfect_prediction="keep")
        assert r.model_info["separation"] == "complete"
        assert r.model_info["converged"] is False

    def test_regular_fit_keeps_converged(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"x": rng.normal(size=300)})
        d["y"] = (d.x + rng.logistic(size=300) > 0).astype(int)
        r = sp.logit("y ~ x", data=d)
        assert r.model_info["separation"] is None
        assert r.model_info["converged"] is True


# ---------------------------------------- predict(newdata=) (heiss C1 ...)


class TestPredictNewdata:
    def _data(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"x": rng.normal(size=200), "g": rng.choice(list("abc"), 200)})
        d["y"] = d.x + rng.normal(size=200)
        d["b"] = (d.y > 0).astype(int)
        return d

    @pytest.mark.parametrize("fn", [sp.probit, sp.logit])
    def test_binary_newdata_is_data(self, fn):
        d = self._data()
        r = fn("b ~ x + C(g)", data=d)
        new = d.head(7)
        np.testing.assert_array_equal(r.predict(newdata=new), r.predict(new))
        np.testing.assert_array_equal(
            r.predict(newdata=new, what="confidence").to_numpy(),
            r.predict(data=new, what="confidence").to_numpy(),
        )

    def test_binary_refuses_two_spellings(self):
        d = self._data()
        r = sp.probit("b ~ x", data=d)
        with pytest.raises(MethodIncompatibility, match="given twice"):
            r.predict(d, newdata=d)
        with pytest.raises(MethodIncompatibility, match="given twice"):
            r.predict(data=d, newdata=d)

    def test_qreg_predict_is_x_b(self):
        d = self._data()
        r = _quiet(sp.qreg, d, "y ~ x + C(g) + I(x**2)")
        # in sample: the stored fitted conditional quantile
        np.testing.assert_allclose(
            r.predict(newdata=d), r.fitted_values(), rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(r.predict(), r.fitted_values())
        # new rows with only some factor levels: x'b by hand
        new = pd.DataFrame({"x": [0.0, 1.0, -2.0], "g": ["a", "c", "c"]})
        b = r.params
        by_hand = (
            b["Intercept"]
            + b["x"] * new.x
            + b["C(g)[T.c]"] * (new.g == "c")
            + b["I(x ** 2)"] * new.x**2
        )
        np.testing.assert_allclose(r.predict(new), by_hand, rtol=1e-12)

    def test_qreg_predict_refusals(self):
        d = self._data()
        r = _quiet(sp.qreg, d, y="y", x=["x"])
        with pytest.raises(MethodIncompatibility, match="once"):
            r.predict(d, newdata=d)
        with pytest.raises(MethodIncompatibility, match="not available"):
            r.predict(d, what="confidence")


# ------------------------------------------------ intreg with infinite bounds


def _intreg_bounds(d, open_value_lo, open_value_hi):
    d = d.copy()
    d["lo"] = np.where(d.y > 0, d.y, open_value_lo)
    d["hi"] = np.where(d.y > 0, d.y, 0.0)
    d.loc[d.y > 4, "hi"] = open_value_hi
    d.loc[d.y > 4, "lo"] = 4.0
    return d


class TestIntregInfiniteBounds:
    def test_inf_is_an_open_bound(self):
        d = _censored_data()
        a = sp.intreg(
            _intreg_bounds(d, -np.inf, np.inf), y_lower="lo", y_upper="hi",
            x=["x1", "x2"],
        )  # fmt: skip
        b = sp.intreg(
            _intreg_bounds(d, np.nan, np.nan), y_lower="lo", y_upper="hi",
            x=["x1", "x2"],
        )  # fmt: skip
        np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())
        np.testing.assert_array_equal(a.std_errors.to_numpy(), b.std_errors.to_numpy())
        # Stata 18: gen double lo/hi as above (missing for open);
        # intreg lo hi x1 x2 -> e(b); tolerance: Stata's ml stopping rule
        np.testing.assert_allclose(
            a.params[["x1", "x2", "Intercept"]].to_numpy(),
            [1.58441782152699, -0.678287329427685, 0.814665093126158],
            rtol=0, atol=1e-7,
        )  # fmt: skip
        assert a.model_info["lnsigma"] == pytest.approx(0.66735865206713, abs=1e-7)
        assert a.model_info["n_left_censored"] == 166
        assert a.model_info["n_right_censored"] == 13

    def test_impossible_infinite_bounds_refused(self):
        d = _intreg_bounds(_censored_data(), np.nan, np.nan)
        d.loc[d.index[0], "lo"] = np.inf
        with pytest.raises(MethodIncompatibility, match=r"\+inf"):
            sp.intreg(d, y_lower="lo", y_upper="hi", x=["x1", "x2"])
        d = _intreg_bounds(_censored_data(), np.nan, np.nan)
        d.loc[d.index[0], "hi"] = -np.inf
        with pytest.raises(MethodIncompatibility, match="-inf"):
            sp.intreg(d, y_lower="lo", y_upper="hi", x=["x1", "x2"])


# ------------------------------------- tobit / intreg covariance (colonescu C1)


class TestCensoredCovariance:
    def test_tobit_vcov_test_nlcom(self):
        t = sp.tobit(_censored_data(), y="y", x=["x1", "x2"], ll=0)
        V = t.vcov().to_numpy()
        np.testing.assert_allclose(
            np.sqrt(np.diag(V)), t.std_errors.to_numpy(), rtol=1e-12
        )
        # Stata 18: tobit y x1 x2, ll(0); test x1 x2 -> r(F)*r(df)
        # (Stata's tobit reports the F form; F * df is the Wald chi2)
        w = sp.test(t, ["x1", "x2"])
        assert w["chi2"] == pytest.approx(97.4117086629559, rel=1e-7)
        # nlcom _b[x1]*sqrt(_b[/var(e.y)]) -> r(V) = .201988105841436
        # (our sigma is Stata's sqrt(var(e.y))); 1e-6: Stata's nlcom takes
        # numerical derivatives
        n = sp.nlcom(t, "_b[x1]*_b[sigma]")
        assert n["estimate"] == pytest.approx(3.12379, abs=5e-6)
        assert n["se"] ** 2 == pytest.approx(0.201988105841436, rel=1e-6)

    def test_intreg_vcov_test_nlcom(self):
        d = _intreg_bounds(_censored_data(), np.nan, np.nan)
        r = sp.intreg(d, y_lower="lo", y_upper="hi", x=["x1", "x2"])
        np.testing.assert_allclose(
            np.sqrt(np.diag(r.vcov().to_numpy())), r.std_errors.to_numpy(),
            rtol=1e-12,
        )  # fmt: skip
        # Stata 18: intreg lo hi x1 x2; test x1 x2 -> r(chi2)
        assert sp.test(r, ["x1", "x2"])["chi2"] == pytest.approx(
            88.4885965000595, rel=1e-7
        )
        # nlcom _b[x1]*exp(_b[/lnsigma]) -> b 3.08816074919175,
        # V .234977988613775
        n = sp.nlcom(r, "_b[x1]*_b[sigma]")
        assert n["estimate"] == pytest.approx(3.08816074919175, rel=1e-7)
        assert n["se"] ** 2 == pytest.approx(0.234977988613775, rel=1e-6)


# ------------------------------------------------ Brant test (long-freese A1)


def test_brant_matches_stata_spost13():
    r = sp.ologit("y ~ x1 + x2 + d", data=_ordered_data())
    bt = r.brant_test
    # Stata 18: ologit y x1 x2 d; brant (spost13 4.0.0) -> r(ivtests),
    # r(chi2). 5e-6: brant's internal logits stop at Stata's default
    # tolerance, ours at the optimum.
    ref = {"x1": 1.64784240685636, "x2": 3.43495871221421, "d": 0.85804463761168}
    for name, chi2 in ref.items():
        assert bt[name]["chi2"] == pytest.approx(chi2, rel=5e-6)
        assert bt[name]["df"] == 2
    assert bt["_omnibus"]["chi2"] == pytest.approx(5.90925250459472, rel=5e-6)
    assert bt["_omnibus"]["df"] == 6
    assert r.model_info["brant_binary_slopes"].shape == (3, 3)


def test_brant_absent_for_oprobit_and_two_categories():
    d = _ordered_data()
    assert sp.oprobit("y ~ x1 + x2", data=d).brant_test == {}
    two = d.assign(y=(d.y > 2).astype(int))
    assert sp.ologit("y ~ x1 + x2", data=two).brant_test == {}


# ------------------------------------- mprobit, 5 alternatives (long-freese A2)


def test_mprobit_independent_five_alternatives_is_exact():
    d = _choice5_data()
    d["case"] = np.arange(len(d))
    long = d.merge(pd.DataFrame({"alt": [1, 2, 3, 4, 5]}), how="cross")
    long["choice"] = (long.y == long.alt).astype(float)
    m = _quiet(
        sp.mprobit, long, y="choice", case_vars=["z"], chid="case", alt="alt",
        base=1, correlation="independent", stddev="homoskedastic",
    )  # fmt: skip
    assert "Gauss-Hermite" in m.model_info["method"]
    # Stata 18: mprobit y z, baseoutcome(1) intpoints(120) -> e(ll)
    assert m.model_info["ll"] == pytest.approx(-340.525145692388, abs=1e-8)
    # e(b), equations 2..5 (z, _cons); 1e-6: Stata ml's stopping rule
    ref_b = [
        0.098353034698354, -0.150062224779199, 0.59724119559674,
        0.374211676458415, 0.73288386355611, 0.588175980333571,
        1.35137272924478, 0.478240079311001,
    ]  # fmt: skip
    np.testing.assert_allclose(m.params.to_numpy(), ref_b, rtol=0, atol=1e-6)
    # vecdiag(e(V)); 1e-5: both sides take numerical second derivatives
    ref_v = [
        0.0308174724913955, 0.0399566287836513, 0.0266347173355165,
        0.0297698696245548, 0.0256520608062883, 0.0282669186988481,
        0.0332679766175624, 0.0312270634200575,
    ]  # fmt: skip
    np.testing.assert_allclose(m.std_errors.to_numpy() ** 2, ref_v, rtol=1e-5)


# --------------------------------- two-category ordered / multinomial (B5, C5)


class TestTwoCategories:
    def _data(self):
        d = _ordered_data()
        return d.assign(y=(d.y > 2).astype(int))

    def test_ologit_is_logit(self):
        d = self._data()
        o = sp.ologit("y ~ x1 + x2 + d", data=d)
        lg = sp.logit("y ~ x1 + x2 + d", data=d)
        # one cutpoint: Pr(y = 1) = F(x'b - cut), so cut = -_cons
        np.testing.assert_allclose(
            o.params[["x1", "x2", "d"]], lg.params[["x1", "x2", "d"]], rtol=1e-8
        )
        assert o.params["/cut1"] == pytest.approx(-lg.params["Intercept"], rel=1e-8)
        np.testing.assert_allclose(
            o.std_errors[["x1", "x2", "d", "/cut1"]].to_numpy(),
            lg.std_errors[["x1", "x2", "d", "Intercept"]].to_numpy(),
            rtol=1e-6,
        )

    def test_oprobit_is_probit(self):
        d = self._data()
        o = sp.oprobit("y ~ x1 + x2", data=d)
        pr = sp.probit("y ~ x1 + x2", data=d)
        np.testing.assert_allclose(
            o.params[["x1", "x2"]], pr.params[["x1", "x2"]], rtol=1e-8
        )
        assert o.params["/cut1"] == pytest.approx(-pr.params["Intercept"], rel=1e-8)

    def test_mlogit_is_logit(self):
        d = self._data()
        m = sp.mlogit("y ~ x1 + x2", data=d)
        lg = sp.logit("y ~ x1 + x2", data=d)
        np.testing.assert_allclose(m.params.to_numpy(), lg.params.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(
            m.std_errors.to_numpy(), lg.std_errors.to_numpy(), rtol=1e-6
        )
        assert m.iia_test == {}

    @pytest.mark.parametrize("fn", [sp.ologit, sp.oprobit, sp.mlogit])
    def test_one_category_refused(self, fn):
        d = self._data().assign(y=1)
        with pytest.raises(DataInsufficient, match="at least two"):
            fn("y ~ x1", data=d)


# ---------------------------------------------- sample_index (long-freese B7)


@pytest.mark.parametrize("fn", [sp.ologit, sp.oprobit, sp.mlogit])
def test_sample_index_is_the_rows_used(fn):
    d = _ordered_data()
    d.index = d.index + 1000
    d.loc[[1003, 1010], "x1"] = np.nan
    r = fn("y ~ x1 + x2", data=d)
    expected = d.dropna().index
    assert list(r.sample_index) == list(expected)
    assert len(r.sample_index) == r.nobs


# ------------------------------------- clogit with several positives (A1, 0)


class TestClogitExact:
    def test_matches_stata_clogit(self):
        d = _clogit_data()
        with pytest.warns(UserWarning, match="14 group"):
            r = sp.clogit("y ~ x1 + x2", data=d, group="g")
        # Stata 18: clogit y x1 x2, group(g)  (multiple positives within
        # groups; 14 groups / 59 obs omitted) -> e(b), e(V), e(ll), e(N)
        np.testing.assert_allclose(
            r.params.to_numpy(), [0.929304230395785, -0.916654339332028],
            rtol=1e-7,
        )  # fmt: skip
        np.testing.assert_allclose(
            r.data_info["var_cov"],
            [[0.0411991240925919, -0.0112734025066081],
             [-0.0112734025066081, 0.297697943257506]],
            rtol=1e-6,
        )  # fmt: skip
        assert r.model_info["log_likelihood"] == pytest.approx(
            -82.4958601000189, abs=1e-9
        )
        assert r.model_info["log_likelihood_0"] == pytest.approx(
            -96.7013576654216, abs=1e-9
        )
        assert r.nobs == 241
        assert r.model_info["n_rows"] == 241
        assert r.model_info["n_groups_dropped"] == 14
        assert r.model_info["n_obs_dropped"] == 59
        assert r.model_info["n_cases"] == 46

    def test_cluster_covariance_matches_stata(self):
        d = _clogit_data()
        r = _quiet(sp.clogit, "y ~ x1 + x2", data=d, group="g", cluster="cl")
        # Stata 18: clogit y x1 x2, group(g) vce(cluster cl) -> e(V)
        np.testing.assert_allclose(
            r.data_info["var_cov"],
            [[0.0561401172883058, -0.0149445614474381],
             [-0.0149445614474381, 0.188282163092113]],
            rtol=1e-6,
        )  # fmt: skip

    def test_exact_likelihood_by_enumeration(self):
        # one group of 5 rows with 2 positives: the likelihood is the
        # chosen pair's weight over all C(5, 2) = 10 pairs
        from itertools import combinations

        d = _clogit_data()
        r = _quiet(sp.clogit, "y ~ x1 + x2", data=d, group="g")
        b = r.params.to_numpy()
        ll = 0.0
        for _, grp in d.groupby("g"):
            yv, X = grp.y.to_numpy(), grp[["x1", "x2"]].to_numpy()
            k = int(yv.sum())
            if k in (0, len(yv)):
                continue
            xb = X @ b
            den = sum(
                np.exp(xb[list(s)].sum()) for s in combinations(range(len(yv)), k)
            )
            ll += xb[yv == 1].sum() - np.log(den)
        assert r.model_info["log_likelihood"] == pytest.approx(ll, rel=1e-12)

    def test_no_informative_group_refused(self):
        d = pd.DataFrame(
            {"g": [1, 1, 2, 2], "y": [1, 1, 0, 0], "x": [0.1, 0.5, 0.2, 0.3]}
        )
        with pytest.raises(DataInsufficient, match="all positive or all negative"):
            _quiet(sp.clogit, "y ~ x", data=d, group="g")


# -------------------------------------------- nlogit counts (croissant C2)


def test_nlogit_reports_both_counts():
    rng = np.random.default_rng(0)
    n, modes = 300, ["air", "bus", "car", "train"]
    df = pd.DataFrame({"trip": np.repeat(np.arange(n), 4), "mode": modes * n})
    df["cost"] = rng.normal(size=len(df))
    utility = -0.8 * df["cost"].to_numpy() + rng.gumbel(size=len(df))
    best = utility.reshape(n, 4).argmax(axis=1)
    df["chosen"] = (np.tile(np.arange(4), n) == np.repeat(best, 4)).astype(int)
    res = _quiet(
        sp.nlogit, df, y="chosen", x=["cost"], chid="trip", alt="mode",
        nests={"ground": ["bus", "car", "train"], "air": ["air"]},
    )  # fmt: skip
    assert res.nobs == n
    assert res.model_info["n_cases"] == n
    assert res.model_info["n_rows"] == 4 * n


def test_clogit_only_multiple_positive_groups():
    # every group has 2 of 4 positives: no single-positive group at all;
    # the likelihood is the chosen pair over the C(4, 2) = 6 pairs
    from itertools import combinations

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "grp": np.repeat(np.arange(50), 4),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    df["ch"] = np.where(np.arange(n) % 4 < 2, 1, 0)
    r = sp.clogit("ch ~ x1 + x2", df, group="grp")
    assert r.nobs == n and r.model_info["n_groups_multiple_positive"] == 50
    b = r.params.to_numpy()
    ll = 0.0
    for _, grp in df.groupby("grp"):
        xb = grp[["x1", "x2"]].to_numpy() @ b
        den = sum(np.exp(xb[list(s)].sum()) for s in combinations(range(4), 2))
        ll += xb[grp.ch.to_numpy() == 1].sum() - np.log(den)
    assert r.model_info["log_likelihood"] == pytest.approx(ll, rel=1e-12)
