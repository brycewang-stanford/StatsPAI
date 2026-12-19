"""Implicit weights of ``sp.design_robust_event_study`` against Stata.

Sun and Abraham (2021) show that the coefficient on relative time ``k`` in a
two-way fixed-effects event study is a weighted sum of the effects of every
cohort at every relative time. The weights are the coefficients of an
auxiliary regression with the indicator of one (cohort, relative time) cell
as the outcome. ``eventstudyweights`` (SSC, by Liyang Sun) computes them.

Reference: ``_fixtures/design_robust_weights_Stata.json``
(``_generate_design_robust_weights_Stata.do``, Stata 18, eventstudyweights
0.2) on ``_fixtures/design_robust_es_data.csv``: balanced with two windows,
rows removed at random, and six consecutive periods per unit.

Tolerance: 1e-10 absolute on weights of size 0.01 to 1 (observed 9e-12 on the
unbalanced sample, 1e-14 on the others).

Until 1.60 ``model_info['weights']`` was a copy of the coefficients and the
diagnostics counted negative coefficients.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
REF = json.loads(
    (_FIX / "design_robust_weights_Stata.json").read_text(encoding="utf-8")
)["cases"]
COLS = dict(y="y", treat="g", time="t", id="id")


@pytest.fixture(scope="module")
def samples():
    d = pd.read_csv(_FIX / "design_robust_es_data.csv")
    start = (d["id"] * 7) % 5 + 1
    return {
        "balanced": d,
        "unbalanced": d[d["keep"] == 1],
        "rotating": d[(d["t"] >= start) & (d["t"] < start + 6)],
    }


def _weights(df, leads, lags):
    fit = sp.design_robust_event_study(df, leads=leads, lags=lags, **COLS)
    return fit, fit.model_info["weights"]


@pytest.mark.parametrize("case", sorted(REF))
def test_weights_match_eventstudyweights(samples, case):
    ref = REF[case]
    fit, w = _weights(samples[ref["sample"]], ref["leads"], ref["lags"])
    assert fit.n_obs == ref["n"]
    wide = w.pivot(index=["cohort", "rel_time"], columns="coefficient", values="weight")
    exp = pd.DataFrame(
        ref["rows"], columns=["cohort", "rel_time", *ref["coefficients"]]
    ).set_index(["cohort", "rel_time"])
    assert len(wide) == len(exp)
    assert list(wide.columns) == ref["coefficients"]
    np.testing.assert_allclose(
        wide.to_numpy(), exp.loc[wide.index].to_numpy(), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("sample", ["balanced", "rotating"])
def test_coefficients_are_the_weighted_sum_of_the_cell_effects(samples, sample):
    """Known truth. With fixed effects plus one effect per (cohort, relative
    time) cell and no noise, coefficient k is exactly sum(weight * effect)."""
    d = samples[sample].copy()
    rng = np.random.default_rng(11)
    rel = np.where(d["g"] > 0, d["t"] - d["g"], np.nan)
    effects = {
        (g, r): rng.normal() for g, r in {(a, b) for a, b in zip(d["g"], rel) if a > 0}
    }
    tau = np.array([effects[(g, r)] if g > 0 else 0.0 for g, r in zip(d["g"], rel)])
    d["y"] = 0.3 * d["id"] + np.sin(d["t"]) + tau
    fit, w = _weights(d, 2, 2)
    w = w.assign(
        effect=[effects[(g, float(r))] for g, r in zip(w["cohort"], w["rel_time"])]
    )
    implied = (w["weight"] * w["effect"]).groupby(w["coefficient"]).sum()
    es = fit.model_info["event_study"].set_index("rel_time")["att"]
    np.testing.assert_allclose(es, implied.loc[es.index], rtol=0, atol=1e-9)


def test_weight_sums_and_diagnostics(samples):
    leads, lags = 2, 2
    fit, w = _weights(samples["rotating"], leads, lags)
    own = w["rel_time"] == w["coefficient"]
    for k, g in w.groupby("coefficient"):
        by_rel = g.groupby("rel_time")["weight"].sum()
        assert by_rel[k] == pytest.approx(1.0, abs=1e-10)
        for other in (-2, 0, 1, 2):
            if other != k:
                assert by_rel[other] == pytest.approx(0.0, abs=1e-10)
        assert by_rel[by_rel.index > lags].sum() == pytest.approx(0.0, abs=1e-10)
        omitted = (by_rel.index == -1) | (by_rel.index < -leads)
        assert by_rel[omitted].sum() == pytest.approx(-1.0, abs=1e-10)
    diag = fit.model_info["diagnostics"]
    negative = w[own & (w["weight"] < -1e-10)]["coefficient"].nunique()
    assert diag["n_negative_weight_periods"] == negative
    leak = w[~own & (w["rel_time"] >= 0)]
    worst = leak["weight"].abs().groupby(leak["coefficient"]).sum().max()
    assert diag["max_contamination"] == pytest.approx(worst, rel=1e-12)
    assert diag["contamination_warning"] is True


def test_one_cohort_has_no_contamination(samples):
    """One cohort and never-treated units: coefficient k is that cohort's
    own contrast, with weight 1 on relative time k and none elsewhere
    after treatment. A treatment that lowers the outcome changes nothing
    (the old count of negative coefficients would have been 3)."""
    d = samples["balanced"]
    d = d[d["g"].isin([0, 6])].copy()
    d["y"] = -5.0 * ((d["g"] > 0) & (d["t"] >= d["g"]))
    fit, w = _weights(d, 2, 2)
    diag = fit.model_info["diagnostics"]
    assert (fit.model_info["event_study"]["att"] < -4.0).sum() == 3
    assert diag["n_negative_weight_periods"] == 0
    assert diag["max_contamination"] < 1e-10
    assert diag["contamination_warning"] is False
