"""IV and shift-share options that rename or rearrange an input: the same
numbers as the call without them. The functions behind are compared with R
and Stata in ``tests/reference_parity``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "reference_parity/_fixtures"


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_iv.csv").assign(one=1.0)


def test_mte_without_constant(d):
    where = dict(y="y", treat="d", instruments=["z", "z2"], data=d)
    a = sp.mte(exog=["c1"], **where)
    b = sp.mte(exog=["c1", "one"], add_const=False, **where)
    for name in ("ate", "att", "atu"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-7)
    np.testing.assert_allclose(b.mte_curve["mte"], a.mte_curve["mte"], rtol=1e-6)


@pytest.mark.parametrize("target", ["ate", "att", "prte"])
def test_ivmte_bounds_without_constant(d, target):
    where = dict(y="y", treat="d", instruments=["z", "z2"], data=d, target=target)
    if target == "prte":
        where["policy_prob"] = 1 / (1 + np.exp(-(d.z + 0.3)))
    a = sp.ivmte_bounds(exog=["c1"], **where)
    b = sp.ivmte_bounds(exog=["c1", "one"], add_const=False, **where)
    assert np.isfinite([a.lower_bound, a.upper_bound]).all()
    np.testing.assert_allclose(
        [b.lower_bound, b.upper_bound], [a.lower_bound, a.upper_bound], rtol=1e-5
    )


def test_ssaggregate_shock_data(d):
    rng = np.random.default_rng(3)
    shares = rng.dirichlet(np.ones(12), len(d))
    g = rng.normal(size=12)
    table = pd.DataFrame({"shift": g})
    where = dict(y="y", x="x", shares=shares, controls=["c1"])
    a = sp.ssaggregate(d, shocks=g, **where)
    b = sp.ssaggregate(d, shocks="shift", shock_data=table, **where)
    np.testing.assert_array_equal(np.asarray(a.params), np.asarray(b.params))
    np.testing.assert_array_equal(np.asarray(a.std_errors), np.asarray(b.std_errors))


@pytest.fixture(scope="module")
def rotemberg():
    panel = pd.read_csv(FX / "rotemberg_panel.csv")
    sh = pd.read_csv(FX / "rotemberg_shocks.csv")
    return dict(
        data=panel,
        y="y",
        x="x",
        shares=[c for c in panel.columns if c.startswith("sh")],
        shocks=pd.DataFrame(
            {"period": sh.year, "industry": "sh" + sh.ind.astype(str), "g": sh.g}
        ),
        time="year",
        covariates=["c1", "c2", "t2"],
        weights="w",
    )


@pytest.mark.parametrize(
    "words,argument",
    [(dict(vce="cluster unit"), dict(cluster="unit")), (dict(vce="robust"), {})],
    ids=["cluster", "robust"],
)
def test_rotemberg_summary_vce(rotemberg, words, argument):
    a = sp.rotemberg_summary(**rotemberg, **words)
    b = sp.rotemberg_summary(**rotemberg, **argument)
    for key in ("panel_d", "industries"):
        pd.testing.assert_frame_equal(a[key], b[key])
    other = sp.rotemberg_summary(
        **rotemberg, **({} if argument else dict(cluster="unit"))
    )
    assert not np.allclose(a["panel_d"]["ci_lower"], other["panel_d"]["ci_lower"])


def test_rlasso_effects_vce():
    f = pd.read_csv(FX / "rlasso_effect.csv")
    f["g"] = np.arange(len(f)) % 23
    X = f[[c for c in f.columns if c.startswith("x")]].to_numpy()
    y = f.y.to_numpy()
    for word, argument in (
        ("robust", dict(robust=True)),
        ("nonrobust", dict(robust=False)),
    ):
        many = sp.rlasso_effects(X, y, index=[0, 1], vce=word)
        for j, fit in enumerate(many.values()):
            one = sp.rlasso_effect(np.delete(X, j, 1), y, X[:, j], **argument)
            assert (fit.alpha, fit.se) == (one.alpha, one.se)
    many = sp.rlasso_effects(X, y, index=[0, 1], cluster=f.g.to_numpy())
    for j, fit in enumerate(many.values()):
        one = sp.rlasso_effect(np.delete(X, j, 1), y, X[:, j], cluster=f.g.to_numpy())
        assert (fit.alpha, fit.se) == (one.alpha, one.se)


def test_rlasso_I3_where_it_has_no_meaning():
    f = pd.read_csv(FX / "rlasso_effect.csv")
    X = f[[c for c in f.columns if c.startswith("x")]].to_numpy()
    flags = np.zeros(X.shape[1], dtype=bool)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="double"):
        sp.rlasso_effect(X, f.y, f.d, method="partialling out", I3=flags)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="entries"):
        sp.rlassologit_effects(X, (f.y > 0).astype(float), index=[0], I3=flags[1:])


def test_iv_compare_rows_are_iv_fits(d):
    formula = "y ~ (x ~ z + z2) + c1"
    methods = ["2sls", "liml", "jive"]
    table = sp.iv.iv_compare(formula=formula, data=d, methods=methods)
    assert list(table["method"]) == methods
    for _, row in table.iterrows():
        fit = sp.iv(formula, data=d, method=row["method"])
        assert row["estimate"] == pytest.approx(fit.params["x"], rel=1e-12)
        assert row["SE"] == pytest.approx(fit.std_errors["x"], rel=1e-12)
