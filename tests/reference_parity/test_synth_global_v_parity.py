"""``sp.synth(v_search='global')`` against R ``MSCMT``.

MSCMT searches for the global minimum of the nested problem over the
predictor weights V with ``min(V) / max(V) >= 1e-8``. The reference keeps the
best of four seeds per problem (``_generate_synth_global_v_R.R``).

Units 2, 3, 4 and 12 of the spec "hull" can be balanced exactly on both
predictors by many weight vectors. The one with the best outcome fit solves a
strictly convex programme, taken from ``quadprog``. MSCMT balances the
predictors exactly there too, but returns another member of the set, whose
loss is up to 60 times larger; see ``test_mscmt_inside_the_hull``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
SPECS = {
    "six": dict(
        covariates=["x1", "x2", "x3", "x4"],
        special_predictors=[("y", [12], "mean"), ("y", [5], "mean")],
    ),
    "hull": dict(covariates=["x1", "x2"]),
}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "synth_global_v.csv")


@pytest.fixture(scope="module")
def reference():
    return json.loads((FIX / "synth_global_v_R.json").read_text())


def wanted(ref):
    """The reference solution: MSCMT, or quadprog inside the hull."""
    return ref["qp"] if ref.get("qp") else ref


def fit(panel, spec, **kwargs):
    return sp.synth(
        panel,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=1,
        treatment_time=13,
        v_search="global",
        **SPECS[spec],
        **kwargs,
    )


@pytest.fixture(scope="module")
def fits(panel):
    return {spec: fit(panel, spec, placebo=True) for spec in SPECS}


@pytest.fixture(params=list(SPECS))
def fitted(request, fits):
    return request.param, fits[request.param]


@pytest.mark.parametrize("spec", list(SPECS))
def test_the_default_is_mscmt(spec, reference, panel):
    """No ``v_search=``: the call most users write (default since 1.66)."""
    res = sp.synth(
        panel,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=1,
        treatment_time=13,
        placebo=False,
        **SPECS[spec],
    )
    ref = wanted(reference[spec][0])
    w = res.model_info["weights"].set_index("unit")["weight"]
    got = w.reindex(range(2, 13), fill_value=0.0).to_numpy()
    np.testing.assert_allclose(got, ref["w"][1:], rtol=0, atol=1e-6)


def test_weights_and_fit_are_mscmt(fitted, reference, panel):
    spec, res = fitted
    ref = reference[spec][0]
    w = res.model_info["weights"].set_index("unit")["weight"]
    w = w.reindex(range(2, 13)).fillna(0.0).to_numpy()
    np.testing.assert_allclose(w, ref["w"][1:], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        res.model_info["pre_treatment_mspe"], ref["loss"], rtol=1e-6
    )
    wide = panel.pivot(index="time", columns="unit", values="y")
    gap = wide[1] - wide.drop(columns=1) @ np.array(ref["w"][1:])
    np.testing.assert_allclose(res.estimate, gap.loc[13:].mean(), rtol=1e-6)


def test_every_placebo_is_mscmt(fitted, reference):
    spec, res = fitted
    table = res.model_info["placebo_table"]
    weights = res.model_info["placebo_weights"]
    for ref in reference[spec][1:]:
        unit = ref["unit"]
        ref = wanted(ref)
        np.testing.assert_allclose(table.loc[unit, "pre_mspe"], ref["loss"], rtol=1e-6)
        ours = weights.loc[unit].reindex(range(1, 13)).fillna(0.0).to_numpy()
        np.testing.assert_allclose(ours, ref["w"], rtol=0, atol=1e-6)


def test_placebo_pvalue_from_the_reference_weights(fitted, reference, panel):
    spec, res = fitted
    y = panel.pivot(index="time", columns="unit", values="y").to_numpy()
    ratios = []
    for ref in map(wanted, reference[spec]):
        gap = y[:, len(ratios)] - y @ np.array(ref["w"])
        ratios.append(np.mean(gap[12:] ** 2) / np.mean(gap[:12] ** 2))
    table = res.model_info["placebo_table"]
    np.testing.assert_allclose(table["ratio"], ratios, rtol=1e-6)
    rank = np.mean(np.array(ratios) >= ratios[0])
    np.testing.assert_allclose(res.pvalue, rank, rtol=1e-12)


def test_mscmt_inside_the_hull(fits, reference, panel):
    inside = [r for r in reference["hull"] if r.get("qp")]
    assert not any(r.get("qp") for r in reference["six"])
    assert [r["unit"] for r in inside] == [2, 3, 4, 12]
    means = panel[panel["time"] < 13].groupby("unit")[["x1", "x2"]].mean()
    for ref in inside:
        # exactly balanced, so admissible in the same programme, and worse
        np.testing.assert_allclose(
            np.array(ref["w"]) @ means.to_numpy(), means.loc[ref["unit"]], rtol=1e-10
        )
        table = fits["hull"].model_info["placebo_table"]
        ours = table.loc[ref["unit"], "pre_mspe"]
        assert ours < 0.9 * ref["loss"]


def test_global_is_not_above_the_multistart(panel):
    # the multistart search may leave the admissible set (ratios below 1e-8)
    # and go a little lower, so only the other direction is certain here
    start = sp.synth(
        panel,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=1,
        treatment_time=13,
        placebo=False,
        v_search="multistart",
        **SPECS["six"],
    )
    v = start.model_info["v_weights"]["v_weight"].to_numpy()
    best = fit(panel, "six", placebo=False).model_info
    assert best["converged"]
    if v.min() / v.max() >= 1e-8:
        assert best["pre_treatment_mspe"] <= (
            start.model_info["pre_treatment_mspe"] * (1 + 1e-9)
        )


def test_v_stays_within_the_bound_and_reproduces_the_weights(panel):
    info = fit(panel, "six", placebo=False).model_info
    v = info["v_weights"]["v_weight"].to_numpy()
    assert v.min() / v.max() >= 1e-8 * (1 - 1e-9)
    # Stata's customV() solves the inner problem at that V with the same scale
    again = sp.synth(
        panel,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=1,
        treatment_time=13,
        placebo=False,
        custom_v=v,
        **SPECS["six"],
    )
    np.testing.assert_allclose(
        again.model_info["pre_treatment_mspe"], info["pre_treatment_mspe"], rtol=1e-6
    )


@pytest.mark.parametrize("factor", [2.0**-10, 1000.0])
def test_the_unit_of_the_outcome_does_not_matter(panel, factor):
    one = fit(panel, "six", placebo=False)
    other = fit(panel.assign(y=panel["y"] * factor), "six", placebo=False)
    np.testing.assert_allclose(other.estimate, factor * one.estimate, rtol=1e-6)


def test_parallel_placebos_are_the_serial_ones(panel):
    one = fit(panel, "hull", placebo=True)
    two = fit(panel, "hull", placebo=True, n_jobs=2)
    pd.testing.assert_frame_equal(
        one.model_info["placebo_table"], two.model_info["placebo_table"]
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"v_method": "equal"},
        {"v_method": "regression"},
        {"custom_v": [1.0] * 6},
        {"penalization": 0.1},
    ],
)
def test_refused_with_a_fixed_v_or_a_penalty(panel, extra):
    with pytest.raises(MethodIncompatibility, match="v_search"):
        fit(panel, "six", placebo=False, **extra)


PROP99 = json.loads((FIX / "synth_global_v_prop99_R.json").read_text())


@pytest.mark.parametrize("ref", PROP99, ids=[r["state"] for r in PROP99])
def test_hard_minima_of_the_proposition_99_data(ref):
    """States where most single searches end at a local minimum."""
    data = pd.read_csv(
        Path(sp.__file__).parent / "datasets" / "data" / "california_prop99.csv"
    )
    window = slice(1980, 1988)
    names = ("lnincome", "age15to24", "retprice", "beer")
    info = sp.synth(
        data,
        outcome="cigsale",
        unit="state",
        time="year",
        treated_unit=ref["state"],
        treatment_time=1989,
        special_predictors=[(v, window, "mean") for v in names]
        + [("cigsale", y, "mean") for y in (1988, 1980, 1975)],
        v_search="global",
        placebo=False,
    ).model_info
    assert info["converged"]
    np.testing.assert_allclose(info["pre_treatment_mspe"], ref["loss"], rtol=1e-6)
    w = info["weights"].set_index("unit")["weight"]
    wanted_w = pd.Series(ref["w"])
    every = w.index.union(wanted_w.index)
    np.testing.assert_allclose(
        w.reindex(every).fillna(0.0), wanted_w.reindex(every).fillna(0.0), atol=1e-5
    )


def test_unknown_search_and_outcomes_only(panel):
    args = dict(outcome="y", unit="unit", time="time", treated_unit=1)
    with pytest.raises(MethodIncompatibility, match="v_search"):
        sp.synth(panel, treatment_time=13, v_search="best", **args)
    with pytest.raises(MethodIncompatibility, match="nested"):
        sp.synth(panel, treatment_time=13, v_search="global", **args)
