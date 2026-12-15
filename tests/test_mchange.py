"""``sp.mchange``: closed forms, agreement with ``sp.margins``, refusals.

The comparison with SPost is in ``reference_parity/test_spost_parity.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 500
    d = pd.DataFrame({"x": rng.normal(size=n), "f": rng.integers(0, 2, n)})
    d["g"] = rng.choice(["a", "b", "c"], size=n)
    d["w"] = rng.uniform(0.5, 2.0, n)
    d["lin"] = 1 + 0.7 * d.x - 0.4 * d.f + rng.normal(size=n)
    d["bin"] = (0.7 * d.x - 0.4 * d.f + rng.logistic(size=n) > 0).astype(int)
    d["cnt"] = rng.poisson(np.exp(0.2 + 0.4 * d.x + 0.3 * d.f))
    d["zin"] = np.where(rng.uniform(size=n) < 0.3, 0, d.cnt)
    d.index = np.arange(n)[::-1] + 50
    return d


def _cells(out):
    return out.table.set_index(["term", "change"])


def test_linear_model_changes_are_multiples_of_the_coefficient(d) -> None:
    fit = sp.regress("lin ~ x + f", data=d)
    t = _cells(sp.mchange(fit, amount=["one", "sd", 5, "range", "marginal"]))
    b, se = fit.params["x"], fit.std_errors["x"]
    sizes = {
        "+1": 1.0,
        "+SD": d.x.std(),
        "+5": 5.0,
        "Range": np.ptp(d.x),
        "Marginal": 1.0,
    }
    for change, size in sizes.items():
        # 1e-8: the derivative is a central difference with step 1e-5
        assert t.loc[("x", change), "estimate"] == pytest.approx(size * b, rel=1e-8)
        assert t.loc[("x", change), "std_error"] == pytest.approx(size * se, rel=1e-8)
    assert t.loc[("f", "1 vs 0"), "estimate"] == pytest.approx(fit.params["f"])


def test_logit_changes_by_hand(d) -> None:
    fit = sp.logit("bin ~ x + f", data=d)
    a, bx, bf = fit.params[["Intercept", "x", "f"]]

    def p(x, f):
        return expit(a + bx * x + bf * f)

    out = sp.mchange(fit, amount=["one", "range"], trim=5, at={"f": 1})
    t = _cells(out)
    up = np.mean(p(d.x + 1, 1) - p(d.x, 1))
    assert t.loc[("x", "+1"), "estimate"] == pytest.approx(up, rel=1e-11)
    lo, hi = np.quantile(d.x, [0.05, 0.95], method="weibull")
    cell = t.loc[("x", "5% to 95%")]
    assert cell["start"] == pytest.approx(p(lo, 1), rel=1e-11)
    assert cell["end"] == pytest.approx(p(hi, 1), rel=1e-11)
    # the variable held by at= still changes over its own levels
    f = np.mean(p(d.x, 1) - p(d.x, 0))
    assert t.loc[("f", "1 vs 0"), "estimate"] == pytest.approx(f, rel=1e-11)
    assert out.base.iloc[0] == pytest.approx(np.mean(p(d.x, 1)), rel=1e-11)


def test_centered_change_is_symmetric_about_the_observed_value(d) -> None:
    fit = sp.logit("bin ~ x + f", data=d)
    a, bx, bf = fit.params[["Intercept", "x", "f"]]
    eta = a + bx * d.x + bf * d.f
    t = _cells(sp.mchange(fit, "x", 2, centered=True))
    ref = np.mean(expit(eta + bx) - expit(eta - bx))
    assert t.loc[("x", "+2 centered"), "estimate"] == pytest.approx(ref, rel=1e-11)


def test_marginal_and_factor_rows_equal_sp_margins(d) -> None:
    for fit in (
        sp.poisson("cnt ~ x + C(g)", data=d),
        sp.logit("bin ~ x + C(g)", data=d, weights="w", robust="hc1"),
    ):
        ours = _cells(sp.mchange(fit, data=d))
        ref = sp.margins(fit, data=d)
        key = "x" if "variable" not in ref else None
        table = ref.set_index("variable") if key is None else ref
        # 1e-6: both are delta-method numbers from numerical derivatives
        for c, r in (("estimate", "dy/dx"), ("std_error", "se")):
            assert ours.loc[("x", "Marginal"), c] == pytest.approx(
                table.loc["x", r], rel=1e-6
            )


def test_factor_levels_are_compared_pairwise(d) -> None:
    fit = sp.poisson("cnt ~ x + C(g)", data=d)
    t = _cells(sp.mchange(fit, "g"))["estimate"]
    assert list(t.index.get_level_values("change")) == ["b vs a", "c vs a", "c vs b"]
    assert t["g", "c vs b"] == pytest.approx(t["g", "c vs a"] - t["g", "b vs a"])


def test_category_changes_sum_to_zero(d) -> None:
    d = d.assign(cat=d.cnt.clip(upper=2))
    for fit in (sp.ologit("cat ~ x + f", data=d), sp.mlogit("cat ~ x + f", data=d)):
        out = sp.mchange(fit)
        total = out.table.groupby(["term", "change"])["estimate"].sum()
        np.testing.assert_allclose(total, 0.0, atol=1e-9)
        assert out.base.sum() == pytest.approx(1.0, abs=1e-10)


def test_several_statistics_of_a_zero_inflated_model(d) -> None:
    fit = sp.zip_model("zin ~ x + f", data=d, inflate=["f"])
    both = sp.mchange(fit, ["x"], "one", predict=["n", "pr(0)"])
    for stat in ("n", "pr(0)"):
        one = sp.mchange(fit, ["x"], "one", predict=stat).table.iloc[0]
        row = both.table[both.table.outcome == stat].iloc[0]
        for c in ("estimate", "std_error"):
            assert row[c] == pytest.approx(one[c], rel=1e-9)
    assert both.base["pr(0)"] == pytest.approx(np.mean(d.zin == 0), abs=0.02)


def test_missing_rows_are_left_out_of_the_standard_deviation(d) -> None:
    holes = d.copy()
    holes.loc[holes.index[:40], "lin"] = np.nan
    fit = sp.regress("lin ~ x", data=holes)
    t = _cells(sp.mchange(fit, amount="sd"))
    sd = holes.x[holes.lin.notna()].std()
    ref = fit.params["x"] * sd
    assert t.loc[("x", "+SD"), "estimate"] == pytest.approx(ref, rel=1e-10)


def test_refusals_are_typed(d) -> None:
    fit = sp.logit("bin ~ x + f", data=d)
    for kwargs in (
        {"amount": "two"},
        {"amount": 0},
        {"amount": np.inf},
        {"amount": []},
        {"trim": 50},
        {"trim": -1},
        {"variables": "nope"},
        {"at": {"f": [0, 1]}},
        {"predict": []},
        {"predict": "pr(0)"},
    ):
        with pytest.raises(MethodIncompatibility) as err:
            sp.mchange(fit, **kwargs)
        assert err.value.recovery_hint


def test_choice_models_are_refused() -> None:
    rng = np.random.default_rng(3)
    n = 200
    long = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 3),
            "alt": np.tile([0, 1, 2], n),
            "cost": rng.uniform(1, 5, 3 * n),
        }
    )
    u = -0.8 * long.cost + rng.gumbel(size=3 * n)
    long["pick"] = (u == u.groupby(long.case).transform("max")).astype(int)
    fit = sp.clogit(data=long, y="pick", x=["cost"], group="case", alt="alt")
    with pytest.raises(MethodIncompatibility, match="alternative"):
        sp.mchange(fit)


def test_result_object(d) -> None:
    d = d.assign(cat=d.cnt.clip(upper=2))
    out = sp.mchange(sp.ologit("cat ~ x", data=d), alpha=0.1)
    assert out.params.index.names == ["term", "change", "outcome"]
    assert out.table.attrs["conf_level"] == pytest.approx(0.9)
    width = (out.table.conf_high - out.table.conf_low) / out.table.std_error
    np.testing.assert_allclose(width, 2 * 1.6448536269514722, rtol=1e-9)
    assert "+SD" in out.summary()
    assert out.tidy() is not out.table


def test_exports_and_agent_contract(d, tmp_path) -> None:
    out = sp.mchange(sp.logit("bin ~ x + f", data=d))
    payload = json.loads(json.dumps(out.to_dict(detail="agent"), allow_nan=False))
    assert len(payload["table"]) == len(out.table) == 4
    assert out.cite() == "long2014regression"
    path = tmp_path / "a.xlsx"
    out.to_excel(str(path))
    sheets = pd.read_excel(path, sheet_name=None)
    np.testing.assert_allclose(sheets["base"]["average"], out.base)
    assert "1 vs 0" in out.to_latex() and "1 vs 0" in out.to_markdown()


def test_tidy_intervals_use_the_reference_distribution(d) -> None:
    fit = sp.regress("lin ~ x + f", data=d)
    out = sp.mchange(fit, "x", "one", alpha=0.1)
    same = out.tidy(conf_level=0.9)
    for c in ("conf_low", "conf_high"):  # t with the residual df
        assert same[c].iloc[0] == pytest.approx(out.table[c].iloc[0], rel=1e-10)
    coef = sp.listcoef(fit).tidy(conf_level=0.95).set_index("term").loc["x"]
    half = 1.9647489829672 * coef["std_error"]  # t quantile at 497 df
    assert coef["conf_high"] - coef["coefficient"] == pytest.approx(half, rel=1e-5)
    with pytest.raises(MethodIncompatibility, match="conf_level"):
        out.tidy(conf_level=95)
