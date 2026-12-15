"""Analytic and brute-force checks of ``sp.informed_sensitivity``."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.diagnostics import _informed_qp as qp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _data(seed=0, n=80, size=3, effect=0.8, shift=0.0):
    rng = np.random.default_rng(seed)
    z = np.tile([1] + [0] * (size - 1), n)
    u = rng.normal(size=n * size)
    return pd.DataFrame(
        {
            "set": np.repeat(np.arange(n), size),
            "z": z,
            "y": effect * z + u + 0.4 * rng.normal(size=n * size),
            "w": shift * z + u + 0.3 * rng.normal(size=n * size),
        }
    )


def test_brute_force_over_pairs():
    # four matched pairs: theta is one number per pair, so a grid over
    # [1 / (1 + g), g / (1 + g)]^4 finds the constrained minimum directly
    rng = np.random.default_rng(9)
    g, level = 3.0, 0.5
    q1, q2 = rng.normal(size=(2, 4, 2))
    q2 = 0.7 * q1 + 0.5 * q2
    q1[:, 0] += 1.5
    goal = qp.standardized([q1], q1[:, 0].sum())
    test = qp.standardized([q2], q2[:, 0].sum())
    axis = np.linspace(1 / (1 + g), g / (1 + g), 31)
    p = np.array(list(itertools.product(axis, repeat=4)))

    def square(stat):
        a, b = stat.scores[0][:, 0], stat.scores[0][:, 1]
        mean = p @ (a - b) + b.sum()
        var = (p * (1 - p)) @ (a - b) ** 2
        return (stat.value - mean) ** 2 / var

    allowed = square(test) <= level
    assert 0 < allowed.sum() < len(p)
    grid = np.sqrt(square(goal)[allowed].min())
    _, exact = qp.smallest_deviate(goal, [(test, level)], g)
    assert exact <= grid + 1e-7
    # the grid is 1/60 wide, so its best point is within 2 per cent
    assert exact == pytest.approx(grid, rel=0.02)
    # and the limit matters here
    free = np.sqrt(square(goal).min())
    assert exact > 1.4 * free
    # without it the optimum is at corners, which the grid contains
    assert qp.smallest_deviate(goal, [], g)[1] == pytest.approx(free, abs=1e-7)


def test_no_bias_is_the_randomisation_test():
    df = _data()
    res = sp.informed_sensitivity(df, "y", "w", "z", "set", gamma=1.0)
    plain = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=1.0, alternative="two-sided")
    assert res.pvalue == pytest.approx(plain.pvalue, rel=1e-10)
    assert res.gamma_bias == 1.0


def test_irrelevant_limit_leaves_the_usual_bound():
    df = _data(1)
    # a test for bias at level 1e-12 rejects next to nothing
    res = sp.informed_sensitivity(df, "y", "w", "z", "set", gamma=2.0, alpha_bias=1e-12)
    row = res.detail.iloc[0]
    assert row["pvalue"] == pytest.approx(row["pvalue_uninformed"], rel=1e-5)
    # The usual bound maximises the expectation in every set first and the
    # variance second, which is exact only in large samples; the joint optimum
    # cannot give a smaller p-value.
    plain = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=2.0, alternative="two-sided")
    assert row["pvalue_uninformed"] >= plain.pvalue * (1 - 1e-6)
    z_joint, z_usual = stats.norm.isf([row["pvalue_uninformed"] / 2, plain.pvalue / 2])
    assert z_joint == pytest.approx(z_usual, rel=0.01)


def test_unaffected_outcomes_only_sharpen_the_bound():
    df = _data(2, shift=0.5)
    res = sp.informed_sensitivity(
        df, "y", "w", "z", "set", gamma=[1.2, 2.0, 2.5, 3.0, 4.0]
    )
    d = res.detail
    ok = d["feasible"].to_numpy()
    assert (d["Gamma"][ok] > res.gamma_bias).all()
    assert (d["Gamma"][~ok] < res.gamma_bias).all()
    assert d["pvalue"][~ok].isna().all()
    assert (d["pvalue"][ok] <= d["pvalue_uninformed"][ok] * (1 + 1e-6)).all()
    assert (np.diff(d["pvalue"][ok]) >= 0).all()
    np.testing.assert_allclose(
        d["pvalue_joint"][ok], np.minimum(d["pvalue"][ok] + 0.05, 1.0)
    )


def test_thresholds_solve_their_equations():
    df = _data(3, shift=0.5)
    res = sp.informed_sensitivity(df, "y", "w", "z", "set", alpha=0.04)
    # at gamma_critical the bound equals alpha
    again = sp.informed_sensitivity(
        df, "y", "w", "z", "set", gamma=res.gamma_critical, alpha=0.04
    )
    assert again.pvalue == pytest.approx(0.04, rel=1e-5)
    # at gamma_bias the bias test on its own has p-value alpha_bias
    alone = sp.informed_sensitivity(
        df, "w", "y", "z", "set", gamma=res.gamma_bias, alpha_bias=1e-12
    )
    assert alone.detail["pvalue_uninformed"][0] == pytest.approx(0.04, rel=1e-5)


def test_scale_and_order_do_not_matter():
    df = _data(5, shift=0.4)
    a = sp.informed_sensitivity(df, "y", "w", "z", "set", gamma=2.5)
    moved = df.assign(y=7 + 3 * df["y"], w=-2 * df["w"])
    moved = moved.sample(frac=1, random_state=0)
    b = sp.informed_sensitivity(moved, "y", "w", "z", "set", gamma=2.5)
    assert a.pvalue == pytest.approx(b.pvalue, rel=1e-6)
    assert a.gamma_bias == pytest.approx(b.gamma_bias, rel=1e-7)


def test_several_outcomes_and_unequal_sets():
    df = _data(6, n=60, shift=0.5)
    df = df.drop(index=df.index[2:60:3])  # 20 pairs, 40 triples
    df["w2"] = 0.4 * df["z"] + np.random.default_rng(1).normal(size=len(df))
    res = sp.informed_sensitivity(
        df, "y", ["w", "w2"], "z", "set", gamma=4.0, alpha_bias=[0.02, 0.01]
    )
    one = sp.informed_sensitivity(df, "y", "w", "z", "set", gamma=4.0, alpha_bias=0.02)
    assert res.gamma_bias >= one.gamma_bias * (1 - 1e-6)
    assert res.pvalue <= one.pvalue * (1 + 1e-6)
    row = res.detail.iloc[0]
    assert abs(row["deviate_w"]) <= stats.norm.isf(0.01) + 1e-6
    assert abs(row["deviate_w2"]) <= stats.norm.isf(0.005) + 1e-6


def test_summary_names_both_thresholds():
    res = sp.informed_sensitivity(_data(7, shift=0.5), "y", "w", "z", "set")
    text = res.summary()
    assert f"{res.gamma_bias:.4f}" in text and f"{res.gamma_critical:.4f}" in text


@pytest.mark.parametrize(
    "change, error, match",
    [
        (dict(unaffected=[]), MethodIncompatibility, "at least one"),
        (dict(unaffected=["y"]), MethodIncompatibility, "primary"),
        (dict(alpha_bias=[0.1, 0.1]), MethodIncompatibility, "alpha_bias"),
        (dict(gamma=0.5), MethodIncompatibility, "gamma"),
        (dict(trim=0.0), MethodIncompatibility, "informed_sensitivity: need"),
    ],
)
def test_bad_options(change, error, match):
    args = dict(y="y", unaffected=["w"], treat="z", strata="set")
    args.update(change)
    with pytest.raises(error, match=match):
        sp.informed_sensitivity(_data(), **args)


def test_bad_data():
    df = _data()
    with pytest.raises(MethodIncompatibility, match="exactly one treated"):
        sp.informed_sensitivity(df.assign(z=1 - df["z"]), "y", "w", "z", "set")
    with pytest.raises(DataInsufficient, match="no matched set"):
        sp.informed_sensitivity(df.assign(z=0), "y", "w", "z", "set")
    gaps = df.copy()
    gaps.loc[0, "w"] = np.nan  # the treated individual of the first set
    with pytest.warns(UserWarning, match="dropped 1 rows|lack a treated"):
        res = sp.informed_sensitivity(gaps, "y", "w", "z", "set")
    assert res.diagnostics["n_sets"] == 79
