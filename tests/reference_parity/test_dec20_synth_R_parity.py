"""Synthetic-control tools against R (parity closure round, 2026-12-20).

References are frozen in ``_fixtures/dec20_synth_R.json``, written by
``_generate_dec20_synth_R.R`` from the CSVs of
``_generate_dec20_synth_data.py`` (and, for the staggered panel and the
individual-level DiSCo data, from fixtures of earlier rounds). Package
versions are in the fixtures' ``meta``. No R is needed to run the tests.

Unique weights. Synthetic-control weights need not be unique (the Basque
case: R ``Synth`` and Stata ``synth`` disagree with each other). Every
panel here has more pre-periods than donors and donors in general
position, so the simplex-constrained least-squares problem is strictly
convex and has one solution, as in Track A module ``52_scm_unique``.

What each comparison depends on
-------------------------------
* ``sp.synth_ttest``: ``scinference::scinference(inference_method =
  "ttest", estimation_method = "sc")``, the package of Chernozhukov,
  Wuthrich and Zhu, with K = 2, 3, 4 blocks. Estimate, standard error and
  the t interval at two levels.
* ``sp.synthdid_placebo``: ``kind="time"`` is ``synthdid::
  synthdid_placebo``. In synthdid 0.0.9 that function stops for an
  ``sc_estimate`` fit (the error is in the fixture), so for ``method="sc"``
  the reference is ``synthdid_estimate`` run on the pre-period panel with
  the options stored in the fit and zero time weights; the same
  construction reproduces ``synthdid_placebo`` for a ``did_estimate`` fit.
  ``kind="unit"`` is ``synthdid_estimate`` /
  ``did_estimate`` with each control in turn as the treated unit; its
  standard errors come from random placebo draws and are not compared.
* ``sp.sequential_sdid``: per cohort, ``synthdid_estimate`` and
  ``vcov(method = "jackknife")`` on the same sub-panel; the aggregate and
  its standard error follow from those by the documented formula. The
  default ``se_method="placebo"`` draws at random and is not compared.
* ``sp.geolift``: ``GeoLift::GeoLift(model = "none", fixed_effects =
  FALSE)`` 2.7.5 (github.com/facebookincubator/GeoLift-Legacy), two
  treated markets averaged. GeoLift solves the weights with OSQP (its
  solution is 1e-7 from the optimum), so the exact quadratic programme is
  also solved with ``quadprog`` and compared at 1e-9. GeoLift's conformal
  p-value has no counterpart in ``sp.geolift`` and is not compared;
  ``agg="sum"`` and the other ``method=`` values are not compared.
* ``sp.qqsynth``: ``DiSCos::DiSCo(mixture = FALSE)`` through the frozen
  fixture of ``sp.discos`` (``did_synth_synthvar_R.json``), with R's
  random quantile nodes replayed through ``q_nodes``.
* ``sp.synth_experimental_design`` and ``sp.synth_survival`` have no R or
  Stata implementation. Their deterministic cores (leave-one-out
  pre-period MSPE; simplex least squares on the complementary log-log
  scale) are pinned against ``quadprog::solve.QP``. That is a check of the
  arithmetic, not a parity grade.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "dec20_synth_R.json").read_text(encoding="utf-8"))
DISCO = json.loads((FX / "did_synth_synthvar_R.json").read_text(encoding="utf-8"))
# Exact active-set solutions of strictly convex problems against
# quadprog / limSolve: rounding only.
TIGHT = 1e-9


def _csv(name):
    """Read a fixture CSV with correctly rounded doubles on every pandas.

    The fast C parser of older pandas is off by one ulp on some values and
    ``float_precision="round_trip"`` is deprecated in pandas 3; converting
    the text with ``float`` is exact on both.
    """
    df = pd.read_csv(FX / name, dtype=str)
    for col in df.columns:
        try:
            df[col] = df[col].astype("int64")
        except ValueError:
            try:
                df[col] = df[col].map(float)
            except ValueError:
                pass
    return df


@pytest.fixture(scope="module")
def panel():
    return _csv("dec20_synth_panel.csv")


PANEL = dict(unit="unit", time="time")


def test_fixture_records_versions():
    meta = R["meta"]
    assert meta["scinference"] and meta["synthdid"] and meta["GeoLift"]


# --------------------------------------------------------------------------
# synth_ttest vs scinference
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case", R["ttest"], ids=lambda c: f"K{c['K']}_alpha{c['alpha']}"
)
def test_synth_ttest_matches_scinference(panel, case):
    res = sp.synth_ttest(
        panel,
        outcome="y",
        treated_unit="T",
        treatment_time=25,
        n_folds=case["K"],
        alpha=case["alpha"],
        **PANEL,
    )
    assert res.estimate == pytest.approx(case["att"], rel=TIGHT)
    assert res.se == pytest.approx(case["se"], rel=TIGHT)
    assert res.ci[0] == pytest.approx(case["lb"], rel=TIGHT, abs=1e-10)
    assert res.ci[1] == pytest.approx(case["ub"], rel=TIGHT)
    # scinference reports no p-value: ours is the t test its interval inverts
    t = case["att"] / case["se"]
    assert res.pvalue == pytest.approx(2 * stats.t.sf(abs(t), case["K"] - 1), rel=1e-8)


# --------------------------------------------------------------------------
# synthdid_placebo vs synthdid
# --------------------------------------------------------------------------
_PLACEBO = dict(y="y", treat_unit="T", treat_time=25, **PANEL)


@pytest.mark.parametrize("method", ["sdid", "sc", "did"])
def test_synthdid_time_placebo_matches_synthdid(panel, method):
    ref = R["synthdid_placebo"]
    out = sp.synthdid_placebo(panel, method=method, kind="time", **_PLACEBO)
    assert out.attrs["placebo_pre_periods"] == ref["placebo_T0"]
    # Frank-Wolfe run to the same stopping rule from the same start; the
    # observed gap is 1e-12 or less
    assert float(out["estimate"].iloc[0]) == pytest.approx(ref[method], rel=1e-8)


def test_synthdid_sc_placebo_reference_is_a_reconstruction():
    """Why ``sc`` is held to ``synthdid_estimate`` and not to
    ``synthdid_placebo``: synthdid 0.0.9 stops on an ``sc_estimate`` fit.
    The construction used in its place reproduces ``synthdid_placebo``
    where that function runs (a ``did_estimate`` fit)."""
    ref = R["synthdid_placebo"]
    assert "matched by multiple actual arguments" in ref["sc_error"]
    assert ref["did_reconstructed"] == pytest.approx(ref["did"], rel=1e-13)


def test_synthdid_sc_time_placebo_is_a_plain_gap(panel):
    """Known truth for the fix of 2026-12-20: a synthetic control has no
    time weights, so its in-time placebo is the mean placebo-post gap between
    the treated unit and the weighted donors, with nothing subtracted for
    the placebo pre-period."""
    from statspai.synth.sdid import _sc_weight_fw, _sparsify_function, _synthdid_opts

    wide = panel.pivot(index="unit", columns="time", values="y")
    donors = [u for u in wide.index if u != "T"]
    Y = wide.loc[donors + ["T"]].to_numpy()
    opts = _synthdid_opts(Y, 8, 24, "sc")
    T0p = R["synthdid_placebo"]["placebo_T0"]
    pre = Y[:, :T0p].T
    kw = dict(zeta=opts["zeta_omega"], intercept=False)
    first = _sc_weight_fw(
        pre,
        weights=np.full(8, 1 / 8),
        min_decrease=opts["min_decrease"],
        max_iter=100,
        **kw,
    )
    omega = _sc_weight_fw(
        pre,
        weights=_sparsify_function(first),
        min_decrease=opts["min_decrease"],
        max_iter=10000,
        **kw,
    )
    gap = (Y[8, T0p:24] - omega @ Y[:8, T0p:24]).mean()
    out = sp.synthdid_placebo(panel, method="sc", kind="time", **_PLACEBO)
    assert float(out["estimate"].iloc[0]) == pytest.approx(gap, rel=1e-12)


@pytest.mark.parametrize("method", ["sdid", "did"])
def test_synthdid_unit_placebo_matches_synthdid(panel, method):
    out = sp.synthdid_placebo(
        panel, method=method, kind="unit", n_reps=2, seed=0, **_PLACEBO
    ).set_index("unit")
    ref = R["synthdid_placebo"]["unit"]
    assert sorted(out.index) == sorted(ref)
    for u, vals in ref.items():
        assert out.loc[u, "estimate"] == pytest.approx(vals[method], rel=1e-8)


# --------------------------------------------------------------------------
# sequential_sdid vs synthdid on each cohort's sub-panel
# --------------------------------------------------------------------------
def test_sequential_sdid_jackknife_matches_synthdid():
    df = _csv("synth_rest_stag.csv")
    res = sp.sequential_sdid(
        df, outcome="y", cohort="cohort", se_method="jackknife", **PANEL
    )
    ref = R["sequential_sdid"]
    assert res.detail["cohort"].tolist() == [c["cohort"] for c in ref]
    assert res.detail["n_treated"].tolist() == [c["n_treated"] for c in ref]
    att = np.array([c["att"] for c in ref])
    se = np.array([c["se_jackknife"] for c in ref])
    # Frank-Wolfe to the same stopping rule (observed 1e-13)
    np.testing.assert_allclose(res.detail["att"], att, rtol=1e-8)
    np.testing.assert_allclose(res.detail["se"], se, rtol=1e-8)
    w = np.array([c["n_treated"] for c in ref], dtype=float)
    w /= w.sum()
    assert res.estimate == pytest.approx(w @ att, rel=1e-8)
    assert res.se == pytest.approx(np.sqrt(w**2 @ se**2), rel=1e-8)
    z = (w @ att) / np.sqrt(w**2 @ se**2)
    assert res.pvalue == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-6)


# --------------------------------------------------------------------------
# geolift vs GeoLift
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lift():
    geo = _csv("dec20_synth_geo.csv")
    return sp.geolift(
        geo,
        outcome="sales",
        geo="geo",
        time="week",
        treated_geos=["A", "B"],
        treatment_time=31,
    )


def test_geolift_matches_geolift_r(lift):
    ref = R["geolift"]
    # GeoLift's weights come from OSQP at its default tolerance (they are
    # 1e-7 from the optimum, below); the ATT inherits 5e-10 of that
    assert lift.estimate == pytest.approx(ref["att"], rel=1e-8)
    n_post, n_treated = 10, 2
    assert lift.estimate * n_post * n_treated == pytest.approx(
        ref["incremental"], rel=1e-8
    )
    w = lift.model_info["weights"].set_index("unit")["weight"]
    for g, v in ref["weights"].items():
        assert w.get(g, 0.0) == pytest.approx(v, abs=1e-6)
    gap = lift.model_info["gap_table"].sort_values("time")["gap"].to_numpy()
    np.testing.assert_allclose(gap, ref["gap"], rtol=0, atol=1e-6)
    # GeoLift prints the lift rounded to one decimal
    assert round(lift.model_info["relative_lift_pct"], 1) == ref["perc_lift_printed"]


def test_geolift_matches_exact_quadratic_programme(lift):
    ref = R["geolift"]["quadprog"]
    w = lift.model_info["weights"].set_index("unit")["weight"]
    for g, v in ref["weights"].items():
        assert w.get(g, 0.0) == pytest.approx(v, abs=1e-10)
    assert lift.estimate == pytest.approx(ref["att"], rel=TIGHT)
    assert lift.model_info["relative_lift_pct"] == pytest.approx(
        ref["perc_lift"], rel=TIGHT
    )


# --------------------------------------------------------------------------
# qqsynth vs DiSCos::DiSCo (the fixture of sp.discos)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["quantile", "quantile_simplex"])
def test_qqsynth_matches_disco(name):
    micro = _csv("did_synth_synthvar_micro.csv")
    case = next(c for c in DISCO["discos"] if c["name"] == name)
    res = sp.qqsynth(
        micro,
        "y",
        "id",
        "time",
        treated_unit=1,
        treatment_time=case["t0"],
        n_quantiles=case["G"],
        placebo=False,
        M=case["M"],
        simplex=case["simplex"],
        q_nodes=[np.asarray(q) for q in case["q_nodes"]],
    )
    mi = res.model_info
    # same tolerances as the sp.discos comparison on this fixture
    np.testing.assert_allclose(
        list(mi["weights"].values()), case["weights"], rtol=0, atol=1e-11
    )
    bp = mi["quantile_effects_by_period"]
    times = sorted(bp["time"].unique())
    eff = np.vstack([bp.loc[bp.time == t, "effect"].to_numpy() for t in times])
    np.testing.assert_allclose(eff, case["quantile_diff"], rtol=0, atol=1e-10)
    cf = np.vstack([bp.loc[bp.time == t, "counterfactual"].to_numpy() for t in times])
    np.testing.assert_allclose(cf, case["counterfactual_quantiles"], rtol=1e-10)
    post = np.asarray(case["quantile_diff"], dtype=float)[case["t0"] - 1 :]
    assert res.estimate == pytest.approx(post.mean(), rel=1e-10)


def test_qqsynth_is_discos_quantile():
    micro = _csv("did_synth_synthvar_micro.csv")
    kw = dict(treated_unit=1, treatment_time=4, placebo=False)
    a = sp.qqsynth(micro, "y", "id", "time", **kw)
    # qqsynth's default grid has 100 quantiles, discos' has 1000 on
    # individual-level data
    b = sp.discos(micro, "y", "id", "time", method="quantile", n_quantiles=100, **kw)
    assert a.estimate == b.estimate
    np.testing.assert_array_equal(
        a.model_info["quantile_effects"], b.model_info["quantile_effects"]
    )


# --------------------------------------------------------------------------
# deterministic cores of two functions without a reference implementation
# --------------------------------------------------------------------------
def test_experimental_design_loo_mspe_matches_quadprog(panel):
    res = sp.synth_experimental_design(
        panel[panel["time"] <= 24], outcome="y", k=3, random_state=0, **PANEL
    )
    ref = R["loo_pre_mspe"]
    got = res.ranking.set_index("unit")["pre_mspe"]
    for u, v in ref.items():
        assert got[u] == pytest.approx(v, rel=TIGHT)
    assert res.selected == sorted(ref, key=ref.get)[:3]


def test_synth_survival_core_matches_quadprog():
    sv = _csv("dec20_synth_survival.csv")
    sv["treated"] = sv["treated"] == "True"
    res = sp.synth_survival(
        sv, unit="arm", time="month", survival="surv", treated="treated", treat_time=13
    )
    ref = R["survival"]
    for arm, v in ref["weights"].items():
        assert res.weights[arm] == pytest.approx(v, abs=1e-10)
    np.testing.assert_allclose(res.s_synth, ref["counterfactual"], rtol=TIGHT)
    np.testing.assert_allclose(res.gap, ref["gap"], rtol=0, atol=1e-10)
