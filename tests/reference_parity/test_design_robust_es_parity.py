"""``sp.design_robust_event_study`` against R ``fixest::feols``.

What the function estimates is a two-way fixed-effects event-study
regression: one dummy per relative time in ``[-leads, lags]`` except ``-1``,
one unreported dummy for treated rows later than ``lags``, unit and period
effects, cluster-robust covariance, and a headline equal to the mean of the
post-treatment coefficients with its delta-method standard error.
``fixest::feols`` fits the same regression on the same bytes
(``_fixtures/_generate_design_robust_es_R.R`` builds the dummies in R).

Six settings on ``_fixtures/design_robust_es_data.csv`` (150 units in 30
clusters, 10 periods, cohorts first treated at 4, 6 and 8 plus never-treated
units): three balanced, two with one row in seven removed, one where every
unit is observed in six consecutive periods.

Convention difference in the standard errors
--------------------------------------------
StatsPAI multiplies the cluster sandwich by ``G / (G - 1) * n / (n - K)``,
``K`` being the number of event-time dummies (the unreported bin included)
and not the fixed effects. No fixest setting has that second factor:
``ssc(adj = FALSE, cluster.adj = TRUE)`` is ``G / (G - 1)`` alone and
fixest's default is ``(n - 1) / (n - K')`` with the period effects counted in
``K'``. The fixture stores the ``G / (G - 1)`` covariance, and the test
divides StatsPAI's standard error by ``sqrt(n / (n - K))`` before comparing.
The default is unchanged; the factor is pinned, not hidden.

What this found (fixed 2026-12-20)
----------------------------------
The within transformation ran five alternating sweeps of unit and period
means. That is exact on a balanced panel only. On the rotating sample the
coefficients were off by up to 1.3e-3; with shorter windows the error
exceeded the effect. ``test_unbalanced_within_transformation_is_exact``
keeps that from coming back. ``cluster=`` naming the unit column also raised
``AttributeError``; the two unit-cluster cases here pass it explicitly.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
REF = json.loads((_FIX / "design_robust_es_R.json").read_text(encoding="utf-8"))
CASES = REF["cases"]

# Both sides solve the same least-squares problem in double precision.
# Observed worst relative gap: 6e-12 on a coefficient (one of size 1.7e-3,
# so 1e-14 absolute), 1e-12 on a standard error. fixest demeans the two
# unbalanced samples iteratively (fixef.tol = 1e-11 in the generator);
# 1e-8 leaves room for that and for another BLAS.
RTOL = 1e-8


def _read_exact(path: pathlib.Path) -> pd.DataFrame:
    """Parse every field with ``float``: correctly rounded on every platform."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    out = pd.DataFrame(
        {name: [float(r[j]) for r in rows[1:]] for j, name in enumerate(rows[0])}
    )
    for col in ("id", "st", "t", "g", "keep"):
        out[col] = out[col].astype(int)
    return out


@pytest.fixture(scope="module")
def samples() -> dict:
    d = _read_exact(_FIX / "design_robust_es_data.csv")
    start = (d["id"] * 7) % 5 + 1
    return {
        "balanced": d,
        "unbalanced": d[d["keep"] == 1],
        "rotating": d[(d["t"] >= start) & (d["t"] < start + 6)],
    }


def _fit(samples: dict, case: dict):
    return sp.design_robust_event_study(
        samples[case["sample"]],
        y="y",
        treat="g",
        time="t",
        id="id",
        leads=case["leads"],
        lags=case["lags"],
        cluster=case["cluster"],
    )


def _dof_factor(case: dict) -> float:
    """StatsPAI's ``n / (n - K)``, which the ``G / (G - 1)`` fixture lacks."""
    return float(np.sqrt(case["n"] / (case["n"] - case["n_regressors"])))


def test_reference_versions_are_recorded():
    assert REF["_meta"]["fixest"] == "0.14.0"
    assert REF["_meta"]["R"].startswith("R version 4.5.2")
    assert len(CASES) == 6


@pytest.mark.parametrize("cid", sorted(CASES))
def test_sample_is_the_one_r_used(samples, cid):
    case = CASES[cid]
    fit = _fit(samples, case)
    assert fit.n_obs == case["n"]
    assert samples[case["sample"]][case["cluster"]].nunique() == case["n_clusters"]
    assert fit.model_info["diagnostics"]["n_obs_binned_post"] == case["n_post_bin"]
    es = fit.model_info["event_study"]
    assert es["rel_time"].tolist() == case["rel_time"]


@pytest.mark.parametrize("cid", sorted(CASES))
def test_event_time_coefficients_match_feols(samples, cid):
    case = CASES[cid]
    es = _fit(samples, case).model_info["event_study"]
    np.testing.assert_allclose(es["att"], case["coef"], rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("cid", sorted(CASES))
def test_cluster_standard_errors_match_feols_up_to_the_dof_factor(samples, cid):
    case = CASES[cid]
    es = _fit(samples, case).model_info["event_study"]
    np.testing.assert_allclose(
        es["se"] / _dof_factor(case), case["se_cluster_adj_only"], rtol=RTOL
    )


@pytest.mark.parametrize("cid", sorted(CASES))
def test_headline_is_the_mean_post_coefficient_of_feols(samples, cid):
    case = CASES[cid]
    fit = _fit(samples, case)
    assert fit.estimate == pytest.approx(case["avg_post"], rel=RTOL)
    assert fit.se / _dof_factor(case) == pytest.approx(
        case["avg_post_se_cluster_adj_only"], rel=RTOL
    )


@pytest.mark.parametrize("cid", sorted(CASES))
def test_unreported_post_bin_coefficient_matches_feols(samples, cid):
    case = CASES[cid]
    got = _fit(samples, case).model_info["diagnostics"]["binned_post_coef"]
    assert got == pytest.approx(case["post_bin_coef"], rel=RTOL)


@pytest.mark.parametrize("cid", sorted(CASES))
def test_default_standard_error_is_not_fixest_default(samples, cid):
    """Pin the convention: the two defaults differ by a known ratio.

    fixest's default cluster covariance is ``G/(G-1) * (n-1)/(n-K')`` with
    ``K'`` counting the regressors and the non-nested period effects; ours
    is ``G/(G-1) * n/(n-K)``. Both are the same sandwich, so the ratio of
    the reported standard errors is the same for every coefficient and
    follows from the stored ``G/(G-1)`` covariance.
    """
    case = CASES[cid]
    es = _fit(samples, case).model_info["event_study"]
    ratio_fixest = np.asarray(case["se_fixest_default"]) / np.asarray(
        case["se_cluster_adj_only"]
    )
    ratio_ours = es["se"].to_numpy() / np.asarray(case["se_cluster_adj_only"])
    np.testing.assert_allclose(ratio_ours, _dof_factor(case), rtol=RTOL)
    np.testing.assert_allclose(ratio_fixest, ratio_fixest[0], rtol=RTOL)
    assert ratio_fixest[0] > ratio_ours[0] > 1.0


def test_unbalanced_within_transformation_is_exact(samples):
    """Dummy-variable OLS is the definition; the sweep must reproduce it."""
    df = samples["rotating"]
    rel = np.where(df["g"] > 0, df["t"] - df["g"], np.nan)
    ks = [-2, 0, 1, 2]
    cols = [(rel == k).astype(float) for k in ks] + [(rel > 2).astype(float)]
    design = np.column_stack(
        cols
        + [pd.get_dummies(df["id"]).to_numpy(float)]
        + [pd.get_dummies(df["t"]).to_numpy(float)[:, 1:]]
    )
    assert np.linalg.matrix_rank(design) == design.shape[1]
    beta = np.linalg.lstsq(design, df["y"].to_numpy(), rcond=None)[0][: len(ks)]
    fit = sp.design_robust_event_study(
        df, y="y", treat="g", time="t", id="id", leads=2, lags=2
    )
    es = fit.model_info["event_study"]
    # Five alternating sweeps left 1.3e-3 here; the exact projection and the
    # dummy-variable solve agree to rounding (observed 2e-14).
    np.testing.assert_allclose(es["att"], beta, rtol=0, atol=1e-10)


def test_cluster_may_name_the_unit_column(samples):
    """``cluster='id'`` is the default spelled out; it used to raise."""
    df = samples["balanced"]
    kw = dict(y="y", treat="g", time="t", id="id", leads=3, lags=3)
    default = sp.design_robust_event_study(df, **kw)
    explicit = sp.design_robust_event_study(df, cluster="id", **kw)
    assert explicit.estimate == default.estimate
    assert explicit.se == default.se
