"""Formula and postestimation-design fixes from the December 2026 book
problem reports (agent ``formula``).

Reference numbers come from Stata 18 and R 4.x on the simulated frame
built by :func:`_frame` (written to CSV with ``to_csv(index=False)`` and
read with ``import delimited ..., asdouble`` / ``read.csv``).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 400
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "c": rng.integers(1, 5, n).astype(float),
            "age": rng.uniform(20, 60, n).round(1),
        }
    )
    eta = 0.6 * d.x + 0.3 * d.c - 0.5 * (d.c == 3) + 0.002 * (d.age - 40) ** 2 - 0.4
    d["yb"] = (eta + rng.normal(size=n) > 0).astype(float)
    cut = pd.cut(eta + rng.logistic(size=n), [-np.inf, -0.3, 0.8, np.inf], labels=False)
    d["yo"] = cut.astype(float)
    d["g"] = np.where(d.c <= 2, "a", np.where(d.c == 3, "b", "c"))
    return d


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ---------------------------------------------------------------- hanck B1
class TestNullableColumns:
    def _data(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"x": rng.standard_normal(200), "g": rng.integers(1, 5, 200)})
        d["y"] = d.x + rng.standard_normal(200)
        return d

    def test_int64_factor_equals_numpy_int(self):
        d = self._data()
        ref = sp.regress("y ~ x + C(g)", data=d).params
        d["g"] = d.g.astype("Int64")
        got = sp.regress("y ~ x + C(g)", data=d).params
        # same design, same solver: identical to the int64 column
        assert list(got.index) == list(ref.index)
        assert "C(g)[T.2]" in got.index  # level names as for int64
        np.testing.assert_array_equal(got.values, ref.values)

    def test_int64_with_missing_drops_rows_and_keeps_labels(self):
        d = self._data()
        ref = sp.regress("y ~ x + C(g)", data=d.drop(index=[3, 9])).params
        d["g"] = d.g.astype("Int64")
        d.loc[[3, 9], "g"] = pd.NA
        res = sp.regress("y ~ x + C(g)", data=d)
        assert list(res.params.index) == list(ref.index)
        # listwise deletion of the two rows: the fit on the 198 complete rows
        np.testing.assert_allclose(res.params.values, ref.values, rtol=1e-12)

    def test_boolean_factor_equals_numpy_bool(self):
        d = self._data()
        d["b"] = d.x > 0
        ref = sp.regress("y ~ g + C(b)", data=d).params
        d["b"] = d.b.astype("boolean")
        got = sp.regress("y ~ g + C(b)", data=d).params
        assert "C(b)[T.True]" in got.index
        np.testing.assert_array_equal(got.values, ref.values)

    def test_boolean_with_missing_under_generated_term(self):
        d = self._data()
        d["b"] = (d.x > 0).astype("boolean")
        d.loc[4, "b"] = pd.NA
        res = sp.regress("y ~ I(x**2) + C(b)", data=d)
        ref = sp.regress("y ~ I(x**2) + C(b)", data=d.drop(index=4).astype({"b": bool}))
        np.testing.assert_allclose(res.params.values, ref.params.values, rtol=1e-12)

    def test_float64_nullable_in_generated_term(self):
        d = self._data()
        d["f"] = d.x.astype("Float64")
        d.loc[7, "f"] = pd.NA
        res = sp.regress("y ~ I(f**2) + C(g)", data=d)
        ref = sp.regress(
            "y ~ I(f**2) + C(g)", data=d.drop(index=7).astype({"f": float})
        )
        np.testing.assert_allclose(res.params.values, ref.params.values, rtol=1e-12)


# --------------------------------------------------- baum B1 (empty terms)
class TestEmptyTerm:
    def _data(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"x": rng.normal(size=50)})
        d["y"] = d.x + rng.normal(size=50)
        return d

    def test_single_level_text_column_is_named(self):
        d = self._data()
        d["s"] = "a"
        with pytest.warns(AssumptionWarning, match=r"\['s'\].*no column"):
            res = sp.regress("y ~ x + s", data=d)
        ref = sp.regress("y ~ x", data=d)
        np.testing.assert_allclose(res.params.values, ref.params.values, rtol=1e-12)

    def test_constant_factor_is_named(self):
        d = self._data().assign(t=1)
        with pytest.warns(AssumptionWarning, match=r"C\(t\)"):
            sp.regress("y ~ x + C(t)", data=d)

    def test_column_of_methods_is_refused(self):
        d = self._data()
        d["m"] = [d.x.mean] * len(d)
        with pytest.raises(MethodIncompatibility, match="Python objects"):
            sp.regress("y ~ x + m", data=d)

    def test_two_level_text_column_unchanged(self):
        d = self._data()
        d["s"] = np.where(d.x > 0, "hi", "lo")
        with warnings.catch_warnings():
            warnings.simplefilter("error", AssumptionWarning)
            res = sp.regress("y ~ x + s", data=d)
        assert "s[T.lo]" in res.params.index


# ------------------------------------------------- islp 1 (poly / ns)
class TestPolyNs:
    """R 4.x: ``lm(yb ~ x + poly(age, 3), data = d)`` etc. on ``_frame()``
    with ``x`` set missing in rows 5 and 17; ``predict(m, new)``."""

    NEW = pd.DataFrame({"age": [18.0, 33.3, 45.0, 70.0], "x": [0.1, 0.2, 0.3, 0.4]})

    def _data(self):
        d = _frame()
        d.loc[[5, 17], "x"] = np.nan
        return d

    def test_poly_matches_r(self):
        d = self._data()  # kept alive: predict() reads the basis off it
        res = sp.regress("yb ~ x + poly(age, 3)", data=d)
        r_coef = [
            0.630862950808255,
            0.198957045124132,
            -0.535935365554677,
            2.045793674048347,
            -0.487685507640015,
        ]
        r_se = [
            0.0215089971418966,
            0.0213275259614768,
            0.4313149900984949,
            0.4295442126603748,
            0.4306099123974390,
        ]
        r_pred = [
            1.099927300473633,
            0.576730532565505,
            0.603908566053364,
            0.890628717197391,
        ]
        # LAPACK vs LINPACK QR rounding only
        np.testing.assert_allclose(res.params.values, r_coef, rtol=1e-9)
        np.testing.assert_allclose(res.std_errors.values, r_se, rtol=1e-9)
        np.testing.assert_allclose(res.predict(self.NEW), r_pred, rtol=1e-9)
        assert "poly(age, 3)[0]" in res.params.index

    def test_poly_columns_orthonormal(self):
        from statspai.core.utils import create_design_matrices

        d = _frame()
        _, X = create_design_matrices("yb ~ poly(age, 3)", d)
        P = X.iloc[:, 1:].to_numpy()
        np.testing.assert_allclose(P.T @ P, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(P.sum(axis=0), 0.0, atol=1e-12)

    def test_poly_raw_matches_r(self):
        res = sp.regress("yb ~ x + poly(age, 2, raw=True)", data=self._data())
        r_coef = [
            1.957742306159863777,
            0.200461839622278065,
            -0.070110832701481163,
            0.000849167093758116,
        ]
        np.testing.assert_allclose(res.params.values, r_coef, rtol=1e-9)

    def test_ns_matches_r(self):
        d = self._data()
        res = sp.regress("yb ~ x + ns(age, df=4)", data=d)
        r_coef = [
            0.9558762663368746,
            0.1985127679202520,
            -0.4370490096938520,
            -0.2592389875109317,
            -0.6366890063253726,
            0.0669485202297104,
        ]
        # 18 and 70 lie outside the fitted range: linear continuation
        r_pred = [
            1.084391684459044,
            0.566136525419127,
            0.610986525993939,
            1.027665558081883,
        ]
        np.testing.assert_allclose(res.params.values, r_coef, rtol=1e-9)
        np.testing.assert_allclose(res.predict(self.NEW), r_pred, rtol=1e-9)

    def test_predict_without_fitted_frame_uses_recorded_basis(self):
        import gc

        d = self._data()
        res = sp.regress("yb ~ x + poly(age, 3)", data=d)
        del d
        gc.collect()
        # the fit recorded poly()'s alpha / norm2 (R's attr(, "coefs")):
        # R predict(m, new) as in test_poly_matches_r
        r_pred = [
            1.099927300473633,
            0.576730532565505,
            0.603908566053364,
            0.890628717197391,
        ]
        np.testing.assert_allclose(res.predict(self.NEW), r_pred, rtol=1e-9)

    def test_predict_without_fitted_frame_or_record_refused(self):
        import gc

        from statspai.core._formula_state import FIT_STATE_ATTR

        d = self._data()
        res = sp.regress("yb ~ x + poly(age, 3)", data=d)
        delattr(res, FIT_STATE_ATTR)
        del d
        gc.collect()
        # rebuilt on the four new rows the basis would be a different one
        with pytest.raises(MethodIncompatibility, match=r"poly\(\)"):
            res.predict(self.NEW)

    def test_margins_on_estimation_copy_allowed(self):
        import gc

        d = self._data()
        res = sp.regress("yb ~ x + poly(age, 3)", data=d)
        copy = d.copy()
        del d
        gc.collect()
        # the stored design confirms the copy is the estimation sample
        out = sp.margins(res, copy, variables=["x"])
        assert out["dy/dx"].iloc[0] == pytest.approx(res.params["x"], rel=1e-12)

    def test_poly_degree_too_high_refused(self):
        d = pd.DataFrame({"x": [1.0, 2.0, 1.0, 2.0, 1.0], "y": [1.0, 2, 3, 4, 5]})
        with pytest.raises(Exception, match="distinct"):
            sp.regress("y ~ poly(x, 2)", data=d)


# --------------------------------------- long-freese B1 (ologit + I())
def test_ologit_margins_at_with_identity_term_matches_stata():
    d = _frame()
    m = sp.ologit("yo ~ x + age + I(age**2)", data=d)
    out = sp.margins_at(m, d, at={"x": [0, 1]})
    # Stata 18: ologit yo x age c.age#c.age
    #           margins, at(x=(0 1)) predict(outcome(0)) predict(outcome(2))
    stata = {
        (0, 0.0): (0.349047444806712, 0.0244800122179372),
        (1, 0.0): (0.234419048985644, 0.0278555807641215),
        (0, 2.0): (0.418485463894758, 0.0254045566424572),
        (1, 2.0): (0.557529407198698, 0.0354045382856981),
    }
    for (xv, k), (b, se) in stata.items():
        row = out[(out["x"] == xv) & (out["outcome"] == k)].iloc[0]
        # ML stopping rule: point to 1e-6, numerical-derivative SE to 1e-4
        assert row["margin"] == pytest.approx(b, rel=1e-6)
        assert row["se"] == pytest.approx(se, rel=1e-4)


# ------------------------- dogan 3 (variable linear and inside I())
class TestLinearAndIdentity:
    def _model(self):
        d = _frame()
        return d, sp.probit("yb ~ x + c + I(c == 3)", data=d, robust="robust")

    def test_default_margins_include_c_and_match_stata(self):
        d, m = self._model()
        out = sp.margins(m, d).set_index("variable")
        assert list(out.index) == ["x", "c"]
        # Stata 18: gen c3 = c == 3; probit yb x c c3, vce(robust)
        #           margins, dydx(x c)
        assert out.loc["x", "dy/dx"] == pytest.approx(0.190951089094272, rel=1e-6)
        assert out.loc["x", "se"] == pytest.approx(0.0173180488427442, rel=1e-5)
        assert out.loc["c", "dy/dx"] == pytest.approx(0.123850477822548, rel=1e-6)
        assert out.loc["c", "se"] == pytest.approx(0.0185341834363193, rel=1e-5)

    def test_margins_at_recomputes_indicator(self):
        d, m = self._model()
        out = sp.margins_at(m, d, at={"c": [2.0]})
        # Stata 18: margins, at(c=2 c3=0)  (I(c == 3) is 0 at c = 2)
        assert out["margin"].iloc[0] == pytest.approx(0.625200448231298, rel=1e-6)
        assert out["se"].iloc[0] == pytest.approx(0.0272690878130628, rel=1e-5)


# ------------------------------- dogan 5 (predict with C() and I())
class TestPredictFactorAndIdentity:
    def test_probit_new_rows_with_one_level(self):
        d = _frame()
        d["lv"] = pd.Categorical(
            np.where(d.age < 33, "low", np.where(d.age < 46, "medium", "high")),
            categories=["low", "medium", "high"],
        )
        m = sp.probit("yb ~ x + c + C(lv) + I(c == 3)", data=d)
        new = pd.DataFrame({"x": [0.3, 0.3], "c": [2.0, 3.0], "lv": ["medium"] * 2})
        b = m.params
        eta = (
            b["Intercept"]
            + b["C(lv)[T.medium]"]
            + 0.3 * b["x"]
            + np.array([2.0, 3.0]) * b["c"]
            + np.array([0.0, 1.0]) * b["I(c == 3)[T.True]"]
        )
        np.testing.assert_allclose(m.predict(new), stats.norm.cdf(eta), rtol=1e-12)

    def test_logit_subset_equals_rows_of_full_prediction(self):
        d = _frame()
        d["k"] = d.c.astype(int)
        m = sp.logit("yb ~ x + C(k) + I(age**2)", data=d)
        full = np.asarray(m.predict(d))
        mask = (d.k == 2).to_numpy()
        np.testing.assert_allclose(m.predict(d[mask]), full[mask], rtol=1e-12)

    def test_two_levels_without_dummy_refused(self):
        d = _frame()
        d["lv"] = np.where(d.age < 33, "low", np.where(d.age < 46, "medium", "high"))
        m = sp.probit("yb ~ x + C(lv) + I(c == 3)", data=d)
        new = pd.DataFrame({"x": [0.3, 0.3], "c": [2.0, 2.0], "lv": ["zzz", "high"]})
        with pytest.raises(MethodIncompatibility):
            m.predict(new)


# ------------------------- facure A1 (predict after collinear omit)
class TestPredictAfterOmit:
    def _model(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame(
            {"g": np.repeat(["a", "b", "c"], 20), "x": rng.normal(size=60)}
        )
        d["t"] = (d["g"] == "a").astype(float)
        d["y"] = d["x"] + 2 * d["t"] + rng.normal(size=60)
        return d, sp.regress("y ~ x + t:C(g)", data=d)

    def test_training_rows_reproduce_fitted_values(self):
        d, m = self._model()
        assert list(m.params.index) == ["Intercept", "x", "t:C(g)[a]"]
        b = m.params
        expected = b["Intercept"] + b["x"] * d.x + b["t:C(g)[a]"] * d.t
        np.testing.assert_allclose(m.predict(d), expected, rtol=1e-12)

    def test_counterfactual_zero_is_intercept_plus_slope(self):
        d, m = self._model()
        b = m.params
        np.testing.assert_allclose(
            m.predict(d.assign(t=0.0)), b["Intercept"] + b["x"] * d.x, rtol=1e-12
        )

    def test_omitted_zero_column_nonzero_in_new_rows_warns(self):
        d, m = self._model()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m.predict(d.assign(t=1.0))
        assert any(
            issubclass(x.category, AssumptionWarning) and "all zero" in str(x.message)
            for x in w
        )
