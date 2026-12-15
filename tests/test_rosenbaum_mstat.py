"""Known-truth tests of ``sp.rosenbaum_mstat``."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _sets(n=60, size=3, effect=0.8, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"set": np.repeat(np.arange(n), size), "z": np.tile([1] + [0] * (size - 1), n)}
    )
    df["y"] = effect * df.z + rng.normal(size=n)[df.set] + rng.normal(size=n * size)
    return df


def test_worst_case_by_enumeration():
    """The expectation is the largest over every 0/1 hidden covariate."""
    df = _sets(6, 4, seed=3)
    gamma = 2.3
    row = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=gamma, trim=2).detail.loc[0]
    Y = df.y.to_numpy().reshape(6, 4)
    d = Y[:, :, None] - Y[:, None, :]
    i, j = np.triu_indices(4, 1)
    scale = np.median(np.abs(d[:, i, j]))
    q = np.clip(d / scale / 2, -1, 1).sum(axis=2) / 4
    mean = var = 0.0
    for s in q:
        moments = []
        for u in itertools.product([0, 1], repeat=4):
            p = gamma ** np.array(u, float)
            p /= p.sum()
            moments.append((p @ s, p @ s**2 - (p @ s) ** 2))
        top = max(m for m, _ in moments)
        mean += top
        var += max(v for m, v in moments if m > top - 1e-12)
    assert row["statistic"] == pytest.approx(q[:, 0].sum(), rel=1e-12)
    assert row["expectation"] == pytest.approx(mean, rel=1e-12)
    assert row["variance"] == pytest.approx(var, rel=1e-12)


def test_raw_scores_give_the_difference_in_means():
    df = _sets(seed=1)
    res = sp.rosenbaum_mstat(
        df, "y", "z", "set", trim=np.inf, average="treated", ci=True
    )
    wide = df.y.to_numpy().reshape(-1, 3)
    effect = np.mean(wide[:, 0] - wide[:, 1:].mean(axis=1))
    assert res.statistic == pytest.approx(effect, rel=1e-12)
    # the difference in means has expectation zero exactly at that shift
    assert res.estimate == pytest.approx([effect, effect], abs=1e-9)


def test_limits_are_where_the_test_turns():
    df = _sets(seed=2)
    kw = dict(gamma=1.4, inner=0.2, phi=(8, 5, 8))
    res = sp.rosenbaum_mstat(
        df, "y", "z", "set", ci=True, alternative="two-sided", alpha=0.1, **kw
    )
    lo, hi = res.conf_int
    for step, side in ((-1e-6, "greater"), (1e-6, "less")):
        end = lo if side == "greater" else hi
        just_out = sp.rosenbaum_mstat(
            df, "y", "z", "set", tau=end + step, alternative=side, **kw
        )
        just_in = sp.rosenbaum_mstat(
            df, "y", "z", "set", tau=end - step, alternative=side, **kw
        )
        assert just_out.pvalue < 0.05 < just_in.pvalue


def test_gamma_critical_is_where_the_bound_is_alpha():
    df = _sets(seed=2)
    res = sp.rosenbaum_mstat(df, "y", "z", "set")
    at = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=res.gamma_critical)
    assert at.pvalue == pytest.approx(0.05, rel=1e-6)


def test_size_and_coverage_under_the_worst_bias():
    """No effect, and treatment goes to the largest outcome with odds 2:1.
    The bound at Gamma = 2 must hold its level; 300 draws: 1.3 points."""
    rng = np.random.default_rng(8)
    n, reject = 60, 0
    for r in range(300):
        Y = rng.normal(size=(n, 2))
        Y = np.sort(Y, axis=1)  # second column larger
        top = rng.random(n) < 2 / 3
        z = np.column_stack([~top, top]).astype(int)
        df = pd.DataFrame(
            {"y": Y.ravel(), "z": z.ravel(), "set": np.repeat(np.arange(n), 2)}
        )
        res = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=2, ci=r < 20)
        reject += res.pvalue <= 0.05
        if r < 20:
            assert (res.conf_int[0] > 0) == (res.pvalue < 0.05)
    assert 0.02 < reject / 300 < 0.09


def test_signs_shifts_and_row_order():
    df = _sets(seed=4)
    base = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=1.5)
    mixed = df.sample(frac=1, random_state=0)
    assert sp.rosenbaum_mstat(
        mixed, "y", "z", "set", gamma=1.5
    ).pvalue == pytest.approx(base.pvalue, rel=1e-12)
    flipped = sp.rosenbaum_mstat(
        df.assign(y=-df.y), "y", "z", "set", gamma=1.5, alternative="less"
    )
    assert flipped.pvalue == pytest.approx(base.pvalue, rel=1e-12)
    shifted = sp.rosenbaum_mstat(
        df.assign(y=5 + 3 * (df.y + 0.4 * df.z)), "y", "z", "set", gamma=1.5, tau=1.2
    )
    assert shifted.pvalue == pytest.approx(base.pvalue, rel=1e-10)
    both = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=1.5, alternative="two-sided")
    assert both.pvalue == pytest.approx(2 * base.pvalue, rel=1e-12)


def test_sets_without_a_control_inform_the_scale_only():
    df = _sets(20, 3, seed=5)
    lone = pd.DataFrame({"set": [99, 99], "z": [0, 0], "y": [0.0, 50.0]})
    with pytest.warns(UserWarning, match="1 matched sets lack"):
        res = sp.rosenbaum_mstat(
            pd.concat([df, lone], ignore_index=True), "y", "z", "set"
        )
    assert res.diagnostics["n_sets"] == 20 and res.diagnostics["n_sets_dropped"] == 1
    gaps = [np.abs(np.subtract(*p)) for g in (df, lone) for _, s in g.groupby("set")
            for p in itertools.combinations(s.y, 2)]  # fmt: skip
    wide = df.y.to_numpy().reshape(-1, 3)
    d = (wide[:, :1] - wide[:, 1:]) / np.median(gaps) / 3
    assert res.statistic == pytest.approx(np.clip(d, -1, 1).sum() / 3, rel=1e-12)


def test_sign_function_and_taylor_bound():
    df = _sets(seed=6, size=2)
    res = sp.rosenbaum_mstat(df, "y", "z", "set", inner=1e-9, trim=1e-9, gamma=1.7)
    d = df.y.to_numpy().reshape(-1, 2) @ [1, -1]
    # the sign test: each pair contributes +-1/2, chance gamma / (1 + gamma)
    p = 1.7 / 2.7
    dev = (np.sum(d > 0) - 60 * p) / np.sqrt(60 * p * (1 - p))
    assert res.detail.loc[0, "deviate"] == pytest.approx(dev, rel=1e-10)
    assert res.pvalue == pytest.approx(stats.norm.sf(dev), rel=1e-10)
    taylor = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=1.7, bound="taylor")
    plain = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=1.7)
    assert taylor.pvalue >= plain.pvalue * (1 - 1e-12)


def test_errors():
    df = _sets(20)
    bad = [
        (dict(inner=4), "inner <= trim"),
        (dict(scale_quantile=1), "scale_quantile"),
        (dict(average="pairs"), "average"),
        (dict(bound="exact"), "bound"),
        (dict(gamma=0.5), "gamma"),
        (dict(ci=True, phi=(20, 12, 19)), "fall"),
    ]
    for kw, match in bad:
        with pytest.raises(MethodIncompatibility, match=match):
            sp.rosenbaum_mstat(df, "y", "z", "set", **kw)
    with pytest.raises(MethodIncompatibility, match="no scale"):
        sp.rosenbaum_mstat(df.assign(y=(df.z == 1) * 0.0), "y", "z", "set")
    with pytest.raises(DataInsufficient, match="no matched set"):
        sp.rosenbaum_mstat(df.assign(z=1), "y", "z", "set")
    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.rosenbaum_mstat(df.assign(z=2), "y", "z", "set")
    two = df.assign(z=np.tile([1, 1, 0], 20))
    with pytest.raises(MethodIncompatibility, match="exactly one treated"):
        sp.rosenbaum_mstat(two, "y", "z", "set", average="treated")
