"""``sp.lasso_linear`` and ``sp.rlasso`` against Stata 18 on the same bytes.

Stata ``lasso linear`` with ``selection(plugin)``, ``selection(plugin,
homoskedastic)``, ``selection(bic)``, ``selection(none)`` + ``lassoselect``,
fitted at ``tolerance(1e-13)``; lassopack ``rlasso`` on a design with
proportional columns. ``_fixtures/_generate_stata_lasso.{py,do}``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "stata_lasso.csv", dtype=str, keep_default_na=False)


def _hex(v):
    """Stata's %21x: +1.489a..X-002."""
    mant, exp = v.split("X")
    sign = -1.0 if mant[0] == "-" else 1.0
    return sign * float.fromhex("0x" + mant[1:]) * 2.0 ** int(exp, 16)


REF["num"] = REF["value"].map(_hex)


def ref(design, spec, quantity):
    r = REF[(REF.design == design) & (REF.spec == spec) & (REF.quantity == quantity)]
    s = pd.Series(r.num.to_numpy(), index=r.name.rename(None))
    return s.rename({"_cons": "Intercept"})


def data(design):
    d = pd.read_csv(FIX / f"stata_lasso_{design}.csv")
    x = [c for c in d if c[0] == "x"]
    z = [c for c in d if c[0] == "z"]
    return d, x, z or None


def same(fit, design, spec):
    assert fit.penalty == pytest.approx(ref(design, spec, "lambda").iloc[0], rel=1e-12)
    # Stata stops its coordinate descent on relative coefficient changes of
    # 1e-13; what is left is 2e-7 of the largest coefficient.
    std = ref(design, spec, "std").drop("Intercept")
    assert list(fit.params_standardized.index) == list(std.index)
    np.testing.assert_allclose(fit.params_standardized, std, atol=1e-6, rtol=0)
    b = ref(design, spec, "b")
    assert list(fit.params.index) == list(b.index)
    np.testing.assert_allclose(fit.params, b, atol=1e-6, rtol=0)
    # post-selection least squares depends on the selected set only
    np.testing.assert_allclose(
        fit.params_post, ref(design, spec, "post"), rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("design", ["a", "b", "c"])
@pytest.mark.parametrize("vce,spec", [("robust", "plugin"), ("iid", "homoskedastic")])
def test_plugin(design, vce, spec):
    d, x, z = data(design)
    same(sp.lasso_linear(d, "y", x, unpenalized=z, vce=vce), design, spec)


@pytest.mark.parametrize("design", ["a", "b", "c"])
def test_grid_bic_and_lassoselect(design):
    d, x, z = data(design)
    fit = sp.lasso_linear(d, "y", x, unpenalized=z, selection="none")
    assert fit.penalty is None
    # a penalty where several regressors enter or leave has several rows
    knots = {q: ref(design, "none", q) for q in ("lambda", "nonzero", "r2")}
    knots = pd.DataFrame(
        {k: v.to_numpy() for k, v in knots.items()},
        index=knots["lambda"].index.astype(int),
    )
    knots = knots[~knots.index.duplicated()]
    assert len(fit.path) == len(knots)
    # Stata adds 1e-10 to the first penalty of the grid
    np.testing.assert_allclose(fit.path["lambda"], knots["lambda"], rtol=2e-10)
    assert list(fit.path["nonzero"]) == list(knots["nonzero"].astype(int))
    np.testing.assert_allclose(fit.path["r2"], knots["r2"], rtol=0, atol=1e-7)
    for i in (3, 12, 25):
        same(fit.select(id=i), design, f"id{i}")
    same(fit.select(lambda_=0.2), design, "near02")
    bic = sp.lasso_linear(d, "y", x, unpenalized=z, selection="bic")
    same(bic, design, "bic")
    assert bic.path["bic"].min() == pytest.approx(
        ref(design, "bic", "bic_min").iloc[0], rel=1e-9
    )


@pytest.mark.parametrize(
    "spec,lassopsi", [("rlasso_lassopsi", True), ("rlasso", False)]
)
def test_lassopack_proportional_columns(spec, lassopsi):
    """Three pairs of proportional columns: the minimiser is not unique, and
    Stata's is the one coordinate descent reaches from its ridge start."""
    d, x, _ = data("a")
    d["x16"], d["x17"], d["x18"] = 2 * d.x1, -d.x4, d.x7 / 10
    x = [*x, "x16", "x17", "x18"]
    fit = sp.rlasso(
        d[x].to_numpy(),
        d["y"].to_numpy(),
        post=False,
        control={"iteration": "lassopack", "lassopsi": lassopsi},
    )
    got = pd.Series(fit.beta, index=x)
    want = ref("a", spec, "lasso").drop("Intercept").reindex(x).fillna(0.0)
    # both programs stop at 1e-10 on standardised coefficients
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
