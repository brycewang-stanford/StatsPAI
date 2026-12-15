"""``sp.listcoef``: definitions, invariances and refusals.

The comparison with SPost is in ``reference_parity/test_spost_parity.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 600
    d = pd.DataFrame({"x": rng.normal(size=n), "w": 3.0 * rng.normal(size=n)})
    d["g"] = rng.choice(["a", "b", "c"], size=n)
    d["late"] = 1.0 + 0.6 * d.x - 0.2 * d.w + rng.normal(size=n)
    d["tob"] = d.late.clip(lower=0.0)
    d["bin"] = (d.late + rng.normal(size=n) > 1).astype(int)
    u = np.column_stack([np.zeros(n), 0.2 + 0.5 * d.x, -0.1 + 0.3 * d.w]) + rng.gumbel(
        size=(n, 3)
    )
    d["cat"] = u.argmax(axis=1)
    d["cnt"] = rng.poisson(np.exp(0.3 + 0.4 * d.x))
    d.index = np.arange(n)[::-1] + 1000  # nothing may depend on the index
    return d


def test_factor_percent_and_standardized_definitions(d) -> None:
    fit = sp.logit("bin ~ x + w", data=d)
    factor = sp.listcoef(fit).table.set_index("term")
    for v in ("x", "w"):
        b, sd = fit.params[v], d[v].std()
        assert factor.loc[v, "exp_b"] == pytest.approx(np.exp(b), rel=1e-13)
        assert factor.loc[v, "exp_b_sd_x"] == pytest.approx(np.exp(b * sd), rel=1e-12)
    percent = sp.listcoef(fit, "percent").table.set_index("term")
    np.testing.assert_allclose(
        percent.loc[["x", "w"], "pct"],
        100 * (factor.loc[["x", "w"], "exp_b"] - 1),
        rtol=1e-11,
    )
    # the constant has no transformed coefficient
    assert factor.loc["Intercept", ["exp_b", "exp_b_sd_x", "sd_x"]].isna().all()


def test_reverse_is_the_reciprocal(d) -> None:
    fit = sp.ologit("cat ~ x + w", data=d)
    up, down = sp.listcoef(fit), sp.listcoef(fit, reverse=True)
    np.testing.assert_allclose(up.table["exp_b"] * down.table["exp_b"], 1, rtol=1e-13)


def test_linear_regression_gives_beta_weights(d) -> None:
    """b_sd_xy of a regression is the coefficient on standardized data."""
    ours = sp.listcoef(sp.regress("late ~ x + w", data=d))
    assert ours.kind == "std"
    z = (d[["late", "x", "w"]] - d[["late", "x", "w"]].mean()) / d[
        ["late", "x", "w"]
    ].std()
    beta = sp.regress("late ~ x + w", data=z).params
    table = ours.table.set_index("term")
    np.testing.assert_allclose(
        table.loc[["x", "w"], "b_sd_xy"], beta[["x", "w"]], rtol=1e-11
    )


def test_latent_standardization_ignores_the_unit_of_a_tobit_outcome(d) -> None:
    a = sp.listcoef(sp.tobit(d, "tob", ["x", "w"]), data=d)
    d2 = d.assign(tob=100.0 * d.tob)
    b = sp.listcoef(sp.tobit(d2, "tob", ["x", "w"]), data=d2)
    assert b.sd_latent == pytest.approx(100 * a.sd_latent, rel=1e-6)
    ka, kb = a.table.set_index("term"), b.table.set_index("term")
    # each optimizer stops on its own scale
    np.testing.assert_allclose(
        ka.loc[["x", "w"], "b_sd_xy"], kb.loc[["x", "w"], "b_sd_xy"], rtol=1e-6
    )


def test_multinomial_comparisons_are_antisymmetric_and_transitive(d) -> None:
    table = sp.listcoef(sp.mlogit("cat ~ x + w", data=d)).table
    b = table.set_index(["term", "outcome", "versus"])["coefficient"]
    se = table.set_index(["term", "outcome", "versus"])["std_error"]
    for v in ("x", "w"):
        assert b[v, 2, 1] == pytest.approx(-b[v, 1, 2], rel=1e-12)
        assert se[v, 2, 1] == pytest.approx(se[v, 1, 2], rel=1e-12)
        assert b[v, 2, 1] + b[v, 1, 0] == pytest.approx(b[v, 2, 0], rel=1e-10)


def test_multinomial_comparison_equals_the_refit_with_another_base(d) -> None:
    table = sp.listcoef(sp.mlogit("cat ~ x + w", data=d)).table
    row = table.query("term == 'x' and outcome == 2 and versus == 1").iloc[0]
    # relabel so that category 1 is the base of the second fit
    d2 = d.assign(cat=d.cat.map({1: 0, 0: 1, 2: 2}))
    other = sp.listcoef(sp.mlogit("cat ~ x + w", data=d2)).table
    ref = other.query("term == 'x' and outcome == 2 and versus == 0").iloc[0]
    for c in ("coefficient", "std_error", "exp_b_sd_x"):
        assert row[c] == pytest.approx(ref[c], rel=1e-7)


@pytest.mark.parametrize("pairs,n", [("all", 6), ("gt", 3), ("lt", 3), ("adjacent", 4)])
def test_pairs_selects_comparisons(d, pairs, n) -> None:
    table = sp.listcoef(sp.mlogit("cat ~ x + w", data=d), pairs=pairs).table
    assert (table.term == "x").sum() == n


def test_factor_dummies_and_missing_rows(d) -> None:
    holes = d.copy()
    holes.loc[holes.index[:50], "x"] = np.nan
    ours = sp.listcoef(sp.poisson("cnt ~ x + C(g)", data=holes))
    used = holes.dropna()
    table = ours.table.set_index("term")
    assert ours.nobs == len(used) == 550
    assert table.loc["x", "sd_x"] == pytest.approx(used.x.std(), rel=1e-12)
    dummy = [t for t in table.index if "b" in t and "g" in t][0]
    assert table.loc[dummy, "sd_x"] == pytest.approx((used.g == "b").std(), rel=1e-12)


def test_conditional_logit(d) -> None:
    rng = np.random.default_rng(3)
    n = 300
    long = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 3),
            "alt": np.tile([0, 1, 2], n),
            "cost": rng.uniform(1, 5, 3 * n),
        }
    )
    u = -0.8 * long.cost + rng.gumbel(size=3 * n)
    long["pick"] = (u == u.groupby(long.case).transform("max")).astype(int)
    fit = sp.clogit(data=long, y="pick", x=["cost"], group="case")
    row = sp.listcoef(fit).table.iloc[0]
    assert row["exp_b"] == pytest.approx(np.exp(fit.params["cost"]), rel=1e-13)
    assert row["sd_x"] == pytest.approx(long.cost.std(), rel=1e-12)


def test_refusals_are_typed(d) -> None:
    probit = sp.probit("bin ~ x", data=d)
    count = sp.poisson("cnt ~ x", data=d)
    cases = [
        (probit, {"kind": "factor"}, "std"),
        (count, {"kind": "std"}, "factor"),
        (count, {"kind": "odds"}, "factor"),
        (count, {"pairs": "gt"}, "pairs"),
        (count, {"pairs": "some"}, "all"),
        (probit, {"kind": "std", "reverse": True}, "reverse"),
    ]
    for fit, kwargs, hint in cases:
        with pytest.raises(MethodIncompatibility) as err:
            sp.listcoef(fit, **kwargs)
        assert hint in err.value.recovery_hint


def test_result_object(d) -> None:
    out = sp.listcoef(sp.logit("bin ~ x + w", data=d))
    assert out.tidy().equals(out.table)
    assert out.tidy() is not out.table
    assert "x" in out.summary() and "exp_b" in out._repr_html_()


def test_exports_hold_the_table(d, tmp_path) -> None:
    out = sp.listcoef(sp.logit("bin ~ x + w", data=d))
    assert out.to_latex(digits=2).count("\\\\") == 4  # header and three terms
    assert f"{out.table.exp_b[1]:.3f}" in out.to_markdown()
    path = tmp_path / "a.xlsx"
    out.to_excel(str(path))
    back = pd.read_excel(path)
    np.testing.assert_allclose(back["coefficient"], out.table["coefficient"])
    out.to_word(str(tmp_path / "a.docx"))
    assert (tmp_path / "a.docx").stat().st_size > 0
    with pytest.raises(MethodIncompatibility, match="digits"):
        out.to_latex(fmt="%.2f")


def test_agent_contract(d) -> None:
    out = sp.listcoef(sp.mlogit("cat ~ x", data=d))
    payload = json.loads(json.dumps(out.to_dict(detail="agent"), allow_nan=False))
    assert len(payload["table"]) == len(out.table)
    assert payload["n_obs"] == len(d)
    assert out.cite() == "long2014regression"
    assert any("mchange" in s["action"] for s in out.next_steps())
