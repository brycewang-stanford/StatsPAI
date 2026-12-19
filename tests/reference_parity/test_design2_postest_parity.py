"""``sp.xttest0``, ``sp.nlcom``, ``sp.robustness_report`` and
``sp.poststratify`` against Stata 18 and R; ``sp.match_analyses`` on
analyses whose grouping is known.

Frozen references, all on the committed files written by
``_fixtures/_generate_design2_data.py``:

* ``_fixtures/design2_Stata.csv`` from ``_generate_design2_Stata.do``
  (Stata 18 MP, ``set type double``): ``xtreg, re`` + ``xttest0``;
  ``nlcom`` after ``regress``, ``regress, vce(cluster)`` and ``logit``;
  ``regress`` with ``vce(robust)`` / ``vce(cluster)``.
* ``_fixtures/design2_R.json`` from ``_generate_design2_R.R`` (R 4.5.2):
  ``plm::plmtest``, ``car::deltaMethod``, ``sandwich::vcovHC``,
  ``marginaleffects::avg_predictions``, ``survey::postStratify`` +
  ``svymean`` and ``stats::quantile`` / ``sd`` / ``mad`` of the draws in
  ``design2_poststrat_draws.csv``.

Tolerances are stated where they are used. What is not covered: nlcom
after estimators other than OLS and logit; ``sp.poststratify`` on a
Bayesian fit (its draws are the sampler's, the summary of given draws is
what is pinned here).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "design2_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(_FIX / "design2_Stata.csv", float_precision="round_trip").set_index(
    "key"
)["value"]


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(_FIX / "design2_panel.csv", float_precision="round_trip")


# --------------------------------------------------------------------------
# xttest0
# --------------------------------------------------------------------------

XT = {
    "unbal": ("y ~ x1 + x2", False),
    "unbal1": ("y ~ x1", False),
    "bal": ("y ~ x1 + x2", True),
}


@pytest.mark.parametrize("tag", sorted(XT))
def test_xttest0_matches_stata_and_plm(panel, tag):
    formula, balanced = XT[tag]
    data = panel[panel["bal"] == 1] if balanced else panel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.panel(data, formula, entity="id", time="t", method="re")
    out = sp.xttest0(fit)
    ref = R["xttest0"][tag]
    # The statistic is a ratio of sums of squares of pooled OLS residuals:
    # closed form, so 1e-10 (observed 2e-15 on both sides).
    assert out["chibar2"] == pytest.approx(S[f"xttest0_{tag}_lm"], rel=1e-10)
    assert out["chibar2"] == pytest.approx(ref["lm"], rel=1e-10)
    # chibar2(01) p-value: Stata's r(p); plm's Honda test is its one-sided
    # normal form (honda^2 = lm). Tail probabilities down to 1e-20, hence
    # 1e-9 relative (observed 7e-14).
    assert out["pvalue"] == pytest.approx(S[f"xttest0_{tag}_p"], rel=1e-9)
    assert out["pvalue"] == pytest.approx(ref["p_honda"], rel=1e-9)
    assert ref["honda"] ** 2 == pytest.approx(ref["lm"], rel=1e-12)
    # two-sided chi2(1) p-value: plmtest(type = "bp")
    assert out["pvalue_chi2"] == pytest.approx(ref["p_chi2"], rel=1e-9)
    assert out["df"] == 1


# --------------------------------------------------------------------------
# nlcom
# --------------------------------------------------------------------------

#: tag -> expression in sp.nlcom's syntax (Stata's function names).
EXPR = {
    "ols_ratio": "x1 / x2",
    "ols_turn": "-x1 / (2 * x2)",
    "ols_exp": "exp(x1) - 1",
    "ols_prod": "x1 * x2 + _cons^2",
    "ols_fun": "sqrt(abs(x2)) + ln(_cons)",
    "ols_normal": "normal(x1) - normalden(x2)",
    "ols_quant": "_cons + x1 * invnormal(0.05)",
    "ols_invt": "x1 * invt(20, 0.975) + invchi2(3, 0.9) * x2",
}


@pytest.fixture(scope="module")
def fits(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "ols": sp.regress("y ~ x1 + x2", data=panel),
            "cl": sp.regress("y ~ x1 + x2", data=panel, cluster="id"),
            "hc1": sp.regress("y ~ x1 + x2", data=panel, robust="hc1"),
            "logit": sp.logit("d ~ x1 + x2", data=panel),
        }


def _stata_nlcom(out, tag, rtol_b=1e-10):
    assert out["estimate"] == pytest.approx(S[f"nlcom_{tag}_b"], rel=rtol_b)
    # Stata's nlcom differentiates numerically: its standard errors agree
    # with the analytic gradient to about 1e-10 (observed up to 3e-10),
    # against 1e-15 for car::deltaMethod's symbolic derivative below.
    assert out["se"] == pytest.approx(S[f"nlcom_{tag}_se"], rel=1e-8)
    # p-values down to 1e-88 magnify that difference (observed 1.2e-7).
    assert out["pvalue"] == pytest.approx(S[f"nlcom_{tag}_p"], rel=1e-6)
    assert out["ci"][0] == pytest.approx(S[f"nlcom_{tag}_lo"], rel=1e-8)
    assert out["ci"][1] == pytest.approx(S[f"nlcom_{tag}_hi"], rel=1e-8)
    assert out["distribution"] == "z"


@pytest.mark.parametrize("tag", sorted(EXPR))
def test_nlcom_after_regress(fits, tag):
    out = sp.nlcom(fits["ols"], EXPR[tag])
    _stata_nlcom(out, tag)
    if tag in R["nlcom"]:  # car has no invt / invchi2 counterpart in D()
        assert out["estimate"] == pytest.approx(R["nlcom"][tag]["b"], rel=1e-12)
        assert out["se"] == pytest.approx(R["nlcom"][tag]["se"], rel=1e-11)


def test_nlcom_uses_the_fit_covariance(fits):
    # regress, vce(cluster id) + nlcom; lm + vcovHC(type = "HC1") + deltaMethod
    _stata_nlcom(sp.nlcom(fits["cl"], "x1 / x2"), "cl_ratio")
    out = sp.nlcom(fits["hc1"], "x1 / x2")
    assert out["se"] == pytest.approx(R["nlcom"]["hc1_ratio"]["se"], rel=1e-11)


@pytest.mark.parametrize(
    "tag, expr",
    [
        ("logit_ratio", "x1 / x2"),
        ("logit_invlogit", "invlogit(_cons + x1) - invlogit(_cons)"),
    ],
)
def test_nlcom_after_logit(fits, tag, expr):
    out = sp.nlcom(fits["logit"], expr)
    # Stata's logit stops at its default tolerance (estimates 2e-11 from the
    # tightly converged fit); R's glm was run with epsilon = 1e-14.
    _stata_nlcom(out, tag, rtol_b=1e-9)
    assert out["estimate"] == pytest.approx(R["nlcom"][tag]["b"], rel=1e-10)
    assert out["se"] == pytest.approx(R["nlcom"][tag]["se"], rel=1e-10)


def test_nlcom_posted_estimates():
    # car::deltaMethod(b, "b1/b2", vcov. = V) on a named vector
    ref = R["nlcom"]
    b = pd.Series(ref["posted_b"], index=["b0", "b1", "b2"])
    out = sp.nlcom((b, np.array(ref["posted_V"])), "b1 / b2")
    assert out["estimate"] == pytest.approx(ref["posted_ratio"]["b"], rel=1e-13)
    assert out["se"] == pytest.approx(ref["posted_ratio"]["se"], rel=1e-12)


# --------------------------------------------------------------------------
# robustness_report
# --------------------------------------------------------------------------

#: row label -> (source, tag)
RR = {
    "Baseline": ("S", "baseline"),
    "SE: OLS (non-robust)": ("S", "ols"),
    "SE: Clustered (id)": ("S", "cluster"),
    "+ d": ("S", "add_d"),
    "- x2": ("S", "drop_x2"),
    "Sub: bal": ("S", "sub_bal"),
    "Winsorize Y (5%)": ("R", "winsor_5"),
    "Trim Y (2% tails)": ("R", "trim_2"),
}


@pytest.fixture(scope="module")
def report(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.robustness_report(
            panel,
            "y ~ x1 + x2",
            x="x1",
            cluster_var="id",
            extra_controls=["d"],
            drop_controls=["x2"],
            winsor_levels=[0.05],
            trim_pct=0.02,
            subsets={"bal": panel["bal"] == 1},
        )
    return res.results_df.set_index("check")


def test_robustness_report_has_exactly_the_referenced_rows(report):
    assert sorted(report.index) == sorted(RR)


@pytest.mark.parametrize("check", sorted(RR))
def test_robustness_report_rows(report, check):
    """Every row is one regression: Stata ``regress`` (``vce(robust)`` is
    HC1; the clustered row uses t with G - 1 degrees of freedom), and for
    the winsorised / trimmed outcome R's type-7 quantiles, ``lm`` and
    ``vcovHC(type = "HC1")``. Closed form: 1e-9 (observed below 1e-12)."""
    side, tag = RR[check]
    if side == "S":
        ref = {k: S[f"rr_{tag}_{k}"] for k in ("b", "se", "lo", "hi", "p", "n", "r2")}
    else:
        ref = R["robustness_report"][tag]
    row = report.loc[check]
    assert row["estimate"] == pytest.approx(ref["b"], rel=1e-9)
    assert row["se"] == pytest.approx(ref["se"], rel=1e-9)
    assert row["ci_lower"] == pytest.approx(ref["lo"], rel=1e-9)
    assert row["ci_upper"] == pytest.approx(ref["hi"], rel=1e-9)
    assert row["pvalue"] == pytest.approx(ref["p"], rel=1e-8)
    assert int(row["nobs"]) == int(ref["n"])
    assert row["r_squared"] == pytest.approx(ref["r2"], rel=1e-9)


# --------------------------------------------------------------------------
# poststratify
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def poll():
    return pd.read_csv(_FIX / "design2_poll.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def cells():
    return pd.read_csv(_FIX / "design2_cells.csv")


def test_poststratify_logit_matches_avg_predictions(poll, cells):
    """``avg_predictions(glm, newdata = cells, wts = "N", by = "region")``.
    The cell predictions come from a logit fit, so the agreement is that of
    two converged maximum-likelihood fits: 1e-9 (observed 1e-11)."""
    ref = R["poststratify"]
    fit = sp.logit("vote ~ C(pid) + C(age)", data=poll)
    out = sp.poststratify(fit, cells, count="N", by="region")
    assert out.estimate == pytest.approx(ref["logit_overall"], rel=1e-9)
    np.testing.assert_allclose(
        out.cells["prediction"], ref["logit_cell_predictions"], rtol=1e-9
    )
    for region, want in ref["logit_by_region"].items():
        got = out.table.loc[f"region={region}", "estimate"]
        assert got == pytest.approx(want, rel=1e-9)
    assert out.table.loc["overall", "population"] == cells["N"].sum()
    assert np.isnan(out.sd)  # a classical fit gives the point estimate only


def test_poststratify_saturated_model_is_the_survey_poststratified_mean(poll, cells):
    """With one parameter per cell the model predictions are the cell means,
    and the estimate is the poststratified mean of ``survey::postStratify``
    + ``svymean`` (and ``avg_predictions`` of the same ``lm``). Linear:
    1e-12."""
    ref = R["poststratify"]
    fit = sp.regress("score ~ C(pid) * C(age)", data=poll)
    out = sp.poststratify(fit, cells, count="N")
    assert out.estimate == pytest.approx(ref["survey_poststratified_mean"], rel=1e-12)
    assert out.estimate == pytest.approx(ref["saturated_overall"], rel=1e-12)


def test_poststratify_draws_summary_matches_R(cells):
    """Given the same draws-by-cells matrix, the weighted draws and their
    mean, median, sd, MAD sd (R ``mad``, constant 1.4826) and the 5% / 95%
    quantiles (R's default type 7). Arithmetic on identical doubles:
    1e-12."""
    ref = R["poststratify"]
    draws = pd.read_csv(
        _FIX / "design2_poststrat_draws.csv", header=None, float_precision="round_trip"
    ).to_numpy()
    out = sp.poststratify(
        draws, cells, count="N", by="region", level=ref["draws_level"]
    )
    wanted = {"overall": ref["draws_overall"]}
    wanted.update({f"region={k}": v for k, v in ref["draws_by_region"].items()})
    assert sorted(out.table.index) == sorted(wanted)
    for label, want in wanted.items():
        row = out.table.loc[label]
        for col in (
            "estimate",
            "median",
            "sd",
            "mad_sd",
            "lower",
            "upper",
            "population",
        ):
            assert row[col] == pytest.approx(want[col], rel=1e-12), (label, col)
    assert out.sd == pytest.approx(ref["draws_overall"]["sd"], rel=1e-12)


# --------------------------------------------------------------------------
# match_analyses: groups known by construction
# --------------------------------------------------------------------------


def test_match_analyses_groups_equal_computations(panel):
    """Two programs for one least-squares fit and its sign flip are one
    analysis; the same fit with the outcome in other units is the same
    analysis only up to scale; a fit without a control is another."""
    data = panel.assign(y1000=panel["y"] * 1000.0)
    analyses = {
        "ols": "sp.regress('y ~ x1 + x2', data=df)",
        "feols": "sp.feols('y ~ x1 + x2', data=df)",
        "negated": lambda t: -sp.regress("y ~ x1 + x2", data=t).params["x1"],
        "rescaled": "sp.regress('y1000 ~ x1 + x2', data=df)",
        "short": "sp.regress('y ~ x1', data=df)",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.match_analyses(analyses, data, term="x1", reference="ols")
        scale = sp.match_analyses(
            analyses, data, term="x1", reference="ols", up_to="scale"
        )
        exact = sp.match_analyses(
            analyses, data, term="x1", reference="ols", up_to="nothing"
        )
    assert m.matches.to_dict() == {
        "ols": True,
        "feols": True,
        "negated": True,
        "rescaled": False,
        "short": False,
    }
    assert m.n_groups == 3
    assert scale.matches.to_dict() == {
        "ols": True,
        "feols": True,
        "negated": True,
        "rescaled": True,
        "short": False,
    }
    assert scale.n_groups == 2
    assert exact.matches.to_dict() == {
        "ols": True,
        "feols": True,
        "negated": False,
        "rescaled": False,
        "short": False,
    }
    assert exact.n_groups == 4
