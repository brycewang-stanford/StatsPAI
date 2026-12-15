"""Design columns in the order the formula writes them (``core/_formula_order``).

patsy puts categorical-only terms first; R ``lm``, Stata ``regress y x i.g``
and ``sp.feols`` keep the written order. ``create_design_matrices`` now
permutes the columns (and the stored ``DesignInfo``) into that order. The
guards below are the ones planned in ``docs/dev/modules/formulas_covariates.md``
before the change: only the order moves, every estimate is the same as with
patsy's order (a permutation of the columns of a full-rank design leaves the
fit unchanged), and every rebuild for ``predict`` / ``margins`` uses the same
order, so in-sample predictions on ``newdata`` equal the fitted values.
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
import statspai.core._formula_order as fo
from statspai.core.utils import create_design_matrices


@contextlib.contextmanager
def _patsy_order():
    """Fit as before the change (patsy's column order)."""
    saved = fo.formula_ordered
    fo.formula_ordered = lambda X, formula: X
    try:
        yield
    finally:
        fo.formula_ordered = saved


def _data(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "g": rng.integers(1, 4, n),
            "s": rng.choice(["a", "b"], n),
        }
    )
    eta = 0.6 * d.x - 0.4 * d.z + 0.5 * (d.g == 2) - 0.3 * (d.s == "b")
    d["y"] = eta + rng.normal(size=n)
    d["b"] = (eta + rng.logistic(size=n) > 0).astype(int)
    d["c"] = rng.poisson(np.exp(0.2 + 0.4 * eta))
    d["o"] = np.digitize(d.y, [-0.5, 0.5])
    return d


D = _data()
FORMULA = "{y} ~ x + C(g) + z + C(s) + x:C(s)"
WRITTEN = [
    "Intercept",
    "x",
    "C(g)[T.2]",
    "C(g)[T.3]",
    "z",
    "C(s)[T.b]",
    "x:C(s)[T.b]",
]

FITS = {
    "regress": ("y", lambda f: sp.regress(f, data=D)),
    "glm": ("y", lambda f: sp.glm(f, data=D)),
    "logit": ("b", lambda f: sp.logit(f, data=D)),
    "probit": ("b", lambda f: sp.probit(f, data=D)),
    "poisson": ("c", lambda f: sp.poisson(f, data=D)),
    "nbreg": ("c", lambda f: sp.nbreg(f, data=D)),
    "qreg": ("y", lambda f: sp.qreg(f, data=D)),
    "tobit": ("y", lambda f: sp.tobit(f, data=D)),
    "fracreg": ("b", lambda f: sp.fracreg(formula=f, data=D)),
    "gee": ("y", lambda f: sp.gee(f, data=D.assign(id=np.arange(len(D)) // 5),
                                  id="id")),
}  # fmt: skip


def _fit(name: str):
    y, fit = FITS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(FORMULA.format(y=y))


@pytest.mark.parametrize("name", list(FITS))
def test_coefficients_follow_the_written_order(name):
    fit = _fit(name)
    own = [c for c in fit.params.index if c in WRITTEN]
    assert own == WRITTEN


@pytest.mark.parametrize("name", list(FITS))
def test_estimates_are_patsy_orders_permuted(name):
    new = _fit(name)
    with _patsy_order():
        old = _fit(name)
    assert list(old.params.index) != list(new.params.index)
    assert set(old.params.index) == set(new.params.index)
    idx = new.params.index
    # the same fit with its columns permuted: equal up to rounding
    np.testing.assert_allclose(old.params[idx], new.params, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        old.std_errors[idx], new.std_errors, rtol=1e-7, atol=1e-10
    )


@pytest.mark.parametrize("name", ["regress", "glm", "logit", "probit", "poisson"])
def test_prediction_on_the_estimation_rows_is_the_fitted_value(name):
    fit = _fit(name)
    rebuilt = np.asarray(fit.predict(newdata=D), dtype=float).ravel()
    np.testing.assert_allclose(rebuilt, np.asarray(fit.predict(), float), rtol=1e-10)


@pytest.mark.parametrize("name", ["regress", "logit", "poisson"])
def test_margins_unchanged(name):
    new = sp.margins(_fit(name), data=D)
    with _patsy_order():
        old = sp.margins(_fit(name), data=D)
    merged = old.merge(new, on="variable", suffixes=("_old", "_new"))
    assert len(merged) == len(new) == len(old)
    np.testing.assert_allclose(merged["dy/dx_old"], merged["dy/dx_new"], rtol=1e-8)
    np.testing.assert_allclose(merged["se_old"], merged["se_new"], rtol=1e-7)


def test_ordered_and_multinomial_predictions_unchanged():
    for fn in (sp.ologit, sp.mlogit):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = fn(formula="o ~ x + C(g) + z", data=D)
            with _patsy_order():
                old = fn(formula="o ~ x + C(g) + z", data=D)
        assert list(new.params.index) != list(old.params.index)
        np.testing.assert_allclose(
            np.asarray(new.predict(data=D)), np.asarray(old.predict(data=D)),
            rtol=1e-8,
        )  # fmt: skip


def test_same_order_as_feols_and_stata_syntax():
    reg = sp.regress("y ~ x + C(g) + z", data=D)
    fe = sp.feols("y ~ x + C(g) + z", data=D)
    assert list(reg.params.index) == list(fe.params.index)
    stata = sp.regress("y ~ x + i.g + z", data=D)
    assert list(stata.params.index) == list(reg.params.index)


def test_text_column_without_c_is_placed_as_written():
    fit = sp.regress("y ~ x + s + z", data=D)
    assert list(fit.params.index) == ["Intercept", "x", "s[T.b]", "z"]


def test_collinear_set_loses_the_later_written_column():
    """``d2 = 1{g == 2}`` written before ``C(g)``: R ``lm`` and Stata
    ``regress y d2 i.g`` keep ``d2`` and omit the level-2 dummy."""
    d = D.assign(d2=(D.g == 2).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.regress("y ~ d2 + C(g) + x", data=d)
    assert "C(g)[T.2]" not in fit.params.index
    assert list(fit.params.index) == ["Intercept", "d2", "C(g)[T.3]", "x"]
    # the same fitted values as the model without the redundant column
    small = sp.regress("y ~ d2 + I(g == 3) + x", data=d)
    np.testing.assert_allclose(fit.predict(), small.predict(), rtol=1e-10)


def test_no_intercept_keeps_patsys_coding():
    """Without an intercept patsy codes the first categorical term in full;
    only the order changes."""
    y, X = create_design_matrices("y ~ 0 + x + C(g) + C(s)", D)
    assert list(X.columns) == ["x", "C(g)[1]", "C(g)[2]", "C(g)[3]", "C(s)[T.b]"]
    assert list(X.design_info.column_names) == list(X.columns)


def test_matrix_return_and_newdata_rebuild_keep_the_order():
    import patsy

    _, X = create_design_matrices("y ~ x + C(g)", D, return_type="matrix")
    assert list(X.design_info.column_names) == [
        "Intercept",
        "x",
        "C(g)[T.2]",
        "C(g)[T.3]",
    ]
    _, Xd = create_design_matrices("y ~ x + C(g)", D)
    (again,) = patsy.build_design_matrices([Xd.design_info], D.iloc[:7])
    np.testing.assert_allclose(np.asarray(again), Xd.iloc[:7].to_numpy())
    np.testing.assert_allclose(np.asarray(X), Xd.to_numpy())


def test_written_order_needs_no_permutation():
    _, X = create_design_matrices("y ~ C(g) + x", D)
    assert list(X.columns) == ["Intercept", "C(g)[T.2]", "C(g)[T.3]", "x"]
    assert fo.written_term_permutation("y ~ C(g) + x", X.design_info) is None
