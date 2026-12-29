"""Interface defects found by the retest of 1.51.0 (Dec 2026): formulas,
options, labels, result shapes and speed paths that must not move numbers.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIWarning


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def ols():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=200), "z": rng.normal(size=200)})
    d["y"] = d.x + rng.normal(size=200)
    return d


# ------------------------------------------------------- formulas


def test_formula_with_hundreds_of_terms():
    """patsy's recursion stopped at about 500 terms. Same numbers as a
    least-squares solve on the matrix."""
    rng = np.random.default_rng(0)
    n, k = 900, 600
    X = rng.normal(size=(n, k))
    names = [f"v{j}" for j in range(k)]
    d = pd.DataFrame(X, columns=names)
    d["y"] = X[:, 0] + rng.normal(size=n)
    r = sp.regress("y ~ " + " + ".join(names), data=d)
    b = np.linalg.lstsq(np.column_stack([np.ones(n), X]), d.y, rcond=None)[0]
    assert list(r.params.index[1:]) == names
    np.testing.assert_allclose(r.params.to_numpy(), b, atol=1e-10)


def test_shallow_formula_keeps_the_terms():
    from patsy import ModelDesc

    from statspai.core._formula_depth import shallow_formula

    short = "y ~ a + b - 1"
    assert shallow_formula(short) == short
    terms = [f"x{i}" for i in range(250)]
    text = "np.log(y) ~ " + " + ".join(terms) + " + I(x1 + x2) + a:b - 1 + C(g, [1])"
    grouped = shallow_formula(text)
    assert grouped != text
    one, two = ModelDesc.from_formula(text), ModelDesc.from_formula(grouped)
    assert one.rhs_termlist == two.rhs_termlist
    assert one.lhs_termlist == two.lhs_termlist


def test_covariate_lists_take_formula_terms(ols):
    d = ols.assign(g=np.where(ols.z > 0, "u", "v"), t=(ols.x > 0).astype(int))
    d["z2"], d["gv"] = d.z**2, (d.g == "v").astype(float)
    one = sp.lm_lin(d, "y", "t", ["I(z**2)", "C(g)"])
    two = sp.lm_lin(d, "y", "t", ["z2", "gv"])
    assert one.estimate == pytest.approx(two.estimate, rel=1e-12)
    assert one.se == pytest.approx(two.se, rel=1e-12)


def test_feols_without_pyfixest_drops_collinear_columns(monkeypatch):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"f": np.repeat(np.arange(30), 10), "x": rng.normal(size=300)})
    d["absorbed"] = d.f * 2.0  # constant within f
    d["twice"] = 2 * d.x
    d["y"] = d.x + d.f * 0.1 + rng.normal(size=300)
    monkeypatch.setitem(sys.modules, "pyfixest", None)
    clean = sp.feols("y ~ x | f", data=d, vcov="hetero")
    with pytest.warns(StatsPAIWarning, match="absorbed"):
        r = sp.feols("y ~ x + absorbed + twice | f", data=d, vcov="hetero")
    assert list(r.params.index) == ["x"]
    assert r.params["x"] == pytest.approx(clean.params["x"], rel=1e-12)
    assert r.std_errors["x"] == pytest.approx(clean.std_errors["x"], rel=1e-12)
    assert set(r.model_info["omitted"]) == {"absorbed", "twice"}


def test_feols_refusal_names_the_spellings_that_work(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyfixest", None)
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": np.arange(60) % 3, "x": rng.normal(size=60)})
    d["y"] = d.x + rng.normal(size=60)
    with pytest.raises(ImportError, match=r"i\(g, ref="):
        sp.feols("y ~ i(g) + x", d)
    assert len(sp.feols("y ~ i(g, ref=0) + x", d).params) == 4


def test_pyfixest_spelling_of_the_fixest_grammar(monkeypatch):
    from statspai.fixest import _pyfixest_compat as compat

    monkeypatch.setattr(compat, "_bracket_syntax", lambda: True)
    assert compat.pf_formula("y ~ x | f | d ~ z") == "y ~ x + [d ~ z] | f"
    assert compat.pf_formula("y ~ x | a^b + c") == "y ~ x | a:b + c"
    assert compat.pf_formula("y ~ x") == "y ~ x"
    monkeypatch.setattr(compat, "_bracket_syntax", lambda: False)
    assert compat.pf_formula("y ~ x | f | d ~ z") == "y ~ x | f | d ~ z"


# ------------------------------------------------------- options and labels


def test_estat_refuses_variables_the_test_does_not_read(ols):
    m = sp.regress("y ~ x + z", data=ols)
    with pytest.raises(MethodIncompatibility, match="variables"):
        sp.estat(m, "bgodfrey", variables=["x"], print_results=False)


def test_estat_degrees_of_freedom_have_one_set_of_keys(ols):
    m = sp.regress("y ~ x + z", data=ols)
    for name, chi2 in [("hettest", True), ("bgodfrey", True), ("imtest", True)]:
        out = sp.estat(m, name, print_results=False)
        assert chi2 and out["df1"] == out["df"] and out["df2"] is None
    f = sp.estat(m, "ovtest", print_results=False)
    assert f["df"] == (f["df1"], f["df2"])


def test_residuals_attribute_says_to_call_the_method(ols):
    m = sp.regress("y ~ x", data=ols)
    with pytest.raises(AttributeError, match=r"result\.residuals\(\)\.mean"):
        m.residuals.mean()
    assert not hasattr(m.residuals, "shape")
    assert m.residuals().mean() == pytest.approx(0, abs=1e-12)


def test_iia_test_with_a_negative_statistic_has_no_p_value():
    """Hausman-McFadden on a difference of covariances that is not positive
    definite: the p-value was reported as 1, support for IIA."""
    found = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        n = 300
        d = pd.DataFrame({"x": rng.normal(size=n)})
        u = np.column_stack([np.zeros(n), 0.5 * d.x, -0.3 * d.x])
        d["y"] = (u + rng.gumbel(size=(n, 3))).argmax(axis=1)
        fit = _quiet(sp.mlogit, "y ~ x", data=d)
        for row in fit.iia_test.values():
            stat = float(row.get("chi2", row.get("statistic")))
            if stat < 0:
                found += 1
                assert np.isnan(row["pvalue"])
            else:
                assert 0 <= row["pvalue"] <= 1
    assert found > 0


def test_policy_tree_takes_one_column_of_scores():
    rng = np.random.default_rng(0)
    n = 200
    d = pd.DataFrame({"x": rng.normal(size=n), "t": rng.integers(0, 2, n)})
    s = np.where(d.x > 0, 1.0, -1.0) + 0.1 * rng.normal(size=n)
    d["y"] = s * d.t + rng.normal(size=n)
    kw = dict(y="y", treat="t", covariates=["x"], max_depth=1)
    one = _quiet(sp.policy_tree, d, scores=s, **kw)
    two = _quiet(sp.policy_tree, d, scores=s[:, None], **kw)
    assert one.value_policy == two.value_policy


# ------------------------------------------------------- shapes, weights, speed


def test_sdid_weights_have_one_shape():
    d = _quiet(sp.california_tobacco)
    kw = dict(
        outcome="cigsale",
        unit="state",
        time="year",
        treated_unit="California",
        treatment_time=1989,
    )
    a = _quiet(sp.sdid, d, se_method="noinference", **kw)
    b = _quiet(sp.sdid, d, se_method="placebo", n_reps=3, seed=1, **kw)
    wa, wb = a.model_info["unit_weights"], b.model_info["unit_weights"]
    assert list(wa.columns) == list(wb.columns) == ["unit", "weight"]
    both = wa.merge(wb, on="unit")
    np.testing.assert_allclose(both.weight_x, both.weight_y, atol=1e-12)
    assert wa.weight.sum() == pytest.approx(1.0)
    ta, tb = a.model_info["time_weights"], b.model_info["time_weights"]
    pd.testing.assert_series_equal(ta, tb, check_exact=False, atol=1e-12)


@pytest.mark.parametrize("fn", [sp.sar, sp.sem, sp.sdm])
def test_mid_size_sparse_weights_give_the_dense_answer(monkeypatch, fn):
    """Above 1,000 rows a W with few neighbours takes the sparse LU path."""
    from statspai.spatial.models import ml

    rng = np.random.default_rng(0)
    W = sp.knn_weights(rng.uniform(size=(300, 2)), k=5)
    W.transform = "R"
    d = pd.DataFrame({"x": rng.normal(size=300)})
    d["y"] = 1 + d.x + rng.normal(size=300)
    dense = fn(W, d, "y ~ x")
    assert dense.model_info["logdet_method"] == "eigenvalues"
    monkeypatch.setattr(ml, "_DENSE_ALWAYS_N", 100)
    sparse = fn(W, d, "y ~ x")
    assert sparse.model_info["logdet_method"] == "sparse_lu"
    np.testing.assert_allclose(sparse.params, dense.params, atol=1e-6)
    np.testing.assert_allclose(sparse.std_errors, dense.std_errors, rtol=1e-6)


def test_weights_outside_the_unit_spectral_radius_stay_dense(monkeypatch):
    from scipy import sparse

    from statspai.spatial.models import ml

    monkeypatch.setattr(ml, "_DENSE_ALWAYS_N", 10)
    ring = sparse.diags([1.0, 1.0], [1, -1], shape=(50, 50), format="csr")
    assert ml._use_dense(ring)  # binary: row sums of 2
    assert not ml._use_dense(ring * 0.5)


def test_rook_weights_count_the_closing_edge():
    """A 3 x 3 grid of rings that do not repeat their first point: corner 2,
    side 3, centre 4 neighbours. The closing edge was left out."""

    def ring(x, y):
        return np.array([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], float)

    W = sp.rook_weights([ring(x, y) for y in range(3) for x in range(3)])
    assert [len(W.neighbors[i]) for i in range(9)] == [2, 3, 2, 3, 4, 3, 2, 3, 2]


def test_nn_variance_matches_the_pairwise_definition():
    """The O(n log n) search against the distance matrix, ties included."""
    from statspai.nonparametric._lprobust_bw import nn_variance

    rng = np.random.default_rng(0)
    for x in (rng.normal(size=80), np.round(rng.normal(size=80), 1)):
        y = rng.normal(size=80)
        for k in (1, 3, 7):
            expect = np.empty(80)
            for i in range(80):
                dist = np.abs(x - x[i])
                dist[i] = np.inf
                near = dist <= np.sort(dist)[k - 1]
                m = near.sum()
                expect[i] = m / (m + 1) * (y[i] - y[near].mean()) ** 2
            np.testing.assert_allclose(nn_variance(x, y, k), expect, rtol=1e-9)


def test_level_codes_of_unseen_and_missing_values():
    from statspai.core._levels import level_categorical, level_codes

    values = ["b", "zz", None, "a"]
    assert level_codes(values, ["a", "b"]).tolist() == [1, -1, -1, 0]
    cat = level_categorical(values, ["a", "b"])
    assert list(cat.categories) == ["a", "b"]
    assert pd.isna(np.asarray(cat, dtype=object)[1])


@pytest.mark.parametrize(
    "written, spelled",
    [
        ("y ~ x | f | d ~ z", "y ~ x | f | d ~ z"),
        ("y ~ I((x > 0) | (g == 1)) | f", "y ~ I(np.bitwise_or(x > 0, g == 1)) | f"),
        ("y ~ I(~(x > 0)) + z", "y ~ I(np.invert(x > 0)) + z"),
        ("工资 ~ I(~(年龄 > 30)) | 省份", "工资 ~ I(np.invert(年龄 > 30)) | 省份"),
        ("y ~ 收入.isin([1 | 2]) + x", "y ~ 收入.isin([np.bitwise_or(1, 2)]) + x"),
        ("log(y) ~ i(t, ref=3) + I(x**2)", "log(y) ~ i(t, ref=3) + I(x**2)"),
        ("y ~ I(x | ", "y ~ I(x | "),
    ],
)
def test_bar_and_tilde_inside_a_term_are_spelled_out(written, spelled):
    # pyfixest 0.60, the last one for Python 3.10, cuts the formula at them
    from statspai.fixest._pyfixest_compat import _without_bar_and_tilde

    assert _without_bar_and_tilde(written) == spelled


def test_feols_reads_or_and_not_inside_a_term():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=80), "g": rng.integers(0, 3, 80)})
    d["y"] = d.x + rng.normal(size=80)
    for term, column in (
        ("I((x > 0) | (g == 1))", (d.x > 0) | (d.g == 1)),
        ("I(~(x > 0))", ~(d.x > 0)),
    ):
        got = sp.feols(f"y ~ {term}", d)
        want = sp.regress("y ~ v", d.assign(v=column.astype(float)))
        np.testing.assert_allclose(got.params, want.params, rtol=1e-10)
