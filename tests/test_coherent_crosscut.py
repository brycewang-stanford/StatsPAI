"""Known-truth tests of ``sp.coherent_signed_rank``, ``sp.planned_scheffe``
and ``sp.crosscut_test``."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _pairs(n=60, effect=(0.4, 0.4), seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"pair": np.repeat(np.arange(n), 2), "z": np.tile([1, 0], n)})
    shared = rng.normal(size=2 * n)
    for j, e in enumerate(effect):
        df[f"y{j}"] = e * df.z + 0.6 * shared + rng.normal(size=2 * n)
    return df


def _cols(df):
    return [c for c in df if c.startswith("y")]


# ---------------------------------------------------------------- coherence


def test_one_outcome_is_the_signed_rank_bound():
    df = _pairs()
    d = df.y0.to_numpy()[::2] - df.y0.to_numpy()[1::2]
    res = sp.coherent_signed_rank(df, ["y0"], "z", "pair", gamma=1.6)
    ranks = stats.rankdata(np.abs(d))
    p = 1.6 / 2.6
    dev = (ranks[d > 0].sum() - p * ranks.sum()) / np.sqrt(
        p * (1 - p) * (ranks**2).sum()
    )
    assert res.detail.loc[0, "deviate"] == pytest.approx(dev, rel=1e-12)
    assert res.by_outcome.loc["y0", "pvalue"] == pytest.approx(res.pvalue, rel=1e-12)


def test_moments_by_enumerating_assignments():
    """Seven pairs, all 128 assignments, hidden bias at its worst."""
    df = _pairs(7, (0.4, 0.2, 0.1), seed=1)
    w = np.array([1.0, 2.0, -0.5])
    g = 1.8
    res = sp.coherent_signed_rank(
        df, _cols(df), "z", "pair", outcome_weights=w, gamma=g
    )
    v = df[_cols(df)].to_numpy()
    d = v[::2] - v[1::2]
    r = stats.rankdata(np.abs(d), axis=0)
    a, b = (r * (d > 0)) @ w, (r * (d < 0)) @ w
    p = np.where(a > b, g / (1 + g), 1 / (1 + g))  # chance of the larger score
    total, prob = [], []
    for s in itertools.product([0, 1], repeat=7):
        s = np.array(s, bool)
        total.append(np.where(s, a, b).sum())
        prob.append(np.where(s, p, 1 - p).prod())
    total, prob = np.array(total), np.array(prob)
    mean = prob @ total
    row = res.detail.loc[0]
    assert row["expectation"] == pytest.approx(mean, rel=1e-12)
    assert row["variance"] == pytest.approx(prob @ (total - mean) ** 2, rel=1e-10)


def test_level_with_and_without_the_scheffe_correction():
    """Two null outcomes. Weights fixed in advance reject at 5%; the best of
    all weights, judged by the corrected p-value, also at most at 5%."""
    rng = np.random.default_rng(3)
    planned = discovered = 0
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    reps = 100
    for _ in range(reps):
        df = _pairs(40, (0, 0), seed=int(rng.integers(1 << 30)))
        planned += sp.coherent_signed_rank(df, ["y0", "y1"], "z", "pair").pvalue < 0.05
        # the deviate of a combination, from the two statistics' joint moments
        v = df[["y0", "y1"]].to_numpy()
        d = v[::2] - v[1::2]
        s = np.sign(d) * stats.rankdata(np.abs(d), axis=0)
        W = np.column_stack([np.cos(angles), np.sin(angles)])
        dev = (s @ W.T).sum(0) / np.sqrt(((s @ W.T) ** 2).sum(0))
        best = W[np.argmax(dev)]
        res = sp.coherent_signed_rank(
            df, ["y0", "y1"], "z", "pair", outcome_weights=best, correction="scheffe"
        )
        assert res.detail.loc[0, "deviate"] == pytest.approx(dev.max(), rel=1e-9)
        discovered += res.pvalue < 0.05
    # binomial standard error with 100 draws: 2.2 points
    assert planned / reps < 0.13 and discovered / reps < 0.12


def test_scale_of_the_weights_and_sign_of_an_outcome():
    df = _pairs(seed=5)
    base = sp.coherent_signed_rank(df, ["y0", "y1"], "z", "pair", gamma=1.3)
    for other in (
        sp.coherent_signed_rank(
            df, ["y0", "y1"], "z", "pair", gamma=1.3, outcome_weights=[3, 3]
        ),
        sp.coherent_signed_rank(
            df.assign(y1=-df.y1),
            ["y0", "y1"],
            "z",
            "pair",
            gamma=1.3,
            outcome_weights={"y1": -1, "y0": 1},
        ),
        sp.coherent_signed_rank(
            df.sample(frac=1, random_state=1), ["y0", "y1"], "z", "pair", gamma=1.3
        ),
    ):
        assert other.pvalue == pytest.approx(base.pvalue, rel=1e-12)
    at = sp.coherent_signed_rank(
        df, ["y0", "y1"], "z", "pair", gamma=base.gamma_critical
    )
    assert at.pvalue == pytest.approx(0.05, rel=1e-6)


def test_coherent_errors_and_missing_pairs():
    df = _pairs(20)
    full = sp.coherent_signed_rank(df[df.pair != 4], ["y0", "y1"], "z", "pair")
    df.loc[8, "y1"] = np.nan
    with pytest.warns(UserWarning, match="dropped 1 pairs"):
        res = sp.coherent_signed_rank(df, ["y0", "y1"], "z", "pair")
    assert res.pvalue == pytest.approx(full.pvalue, rel=1e-12)
    ok = _pairs(20)
    with pytest.raises(MethodIncompatibility, match="one treated individual"):
        sp.coherent_signed_rank(ok.assign(z=1), ["y0"], "z", "pair")
    with pytest.raises(MethodIncompatibility, match="outcome_weights"):
        sp.coherent_signed_rank(ok, ["y0"], "z", "pair", outcome_weights=[0])
    with pytest.raises(MethodIncompatibility, match="correction"):
        sp.coherent_signed_rank(ok, ["y0"], "z", "pair", correction="bonferroni")
    with pytest.raises(MethodIncompatibility, match="exact=True"):
        sp.coherent_signed_rank(ok, ["y0"], "z", "pair", exact=True)


@pytest.mark.parametrize("k, alpha", [(2, 0.05), (4, 0.01), (10, 0.1)])
def test_planned_scheffe_joint_level(k, alpha):
    """The level from the other order of integration, over the remaining
    chi-squared part first."""
    out = sp.planned_scheffe(k, alpha)
    a, c = out["critical_planned"], out["critical_any"]

    def keep(r):
        top = np.sqrt(c - r)
        return stats.chi2.pdf(r, k - 1) * (
            special.ndtr(min(a, top)) - special.ndtr(-top)
        )

    # substitute r = s^2, which removes the singularity at zero for k = 2
    inside, _ = integrate.quad(
        lambda s: 2 * s * keep(s * s) if s > 0 else 0.0,
        0,
        np.sqrt(c),
        points=[np.sqrt(max(c - a * a, 0))],
        epsabs=1e-12,
        limit=200,
    )
    assert 1 - inside == pytest.approx(alpha, abs=1e-9)
    assert stats.norm.sf(a) == pytest.approx(stats.chi2.sf(c, k), rel=1e-10)


def test_planned_scheffe_errors():
    for bad in (1, 2.5, True):
        with pytest.raises(MethodIncompatibility, match="n_outcomes"):
            sp.planned_scheffe(bad)
    with pytest.raises(MethodIncompatibility, match="alpha"):
        sp.planned_scheffe(2, alpha=0)


# ---------------------------------------------------------------- cross-cut


def test_gamma_one_is_fishers_exact_test():
    rng = np.random.default_rng(1)
    x = rng.normal(size=120)
    y = 0.3 * x + rng.normal(size=120)
    res = sp.crosscut_test(x, y)
    t = res.table.to_numpy()
    assert res.pvalue == pytest.approx(
        stats.fisher_exact(t, alternative="greater")[1], rel=1e-10
    )
    less = sp.crosscut_test(x, y, alternative="less")
    assert less.pvalue == pytest.approx(
        stats.fisher_exact(t, alternative="less")[1], rel=1e-10
    )


def test_bound_by_summing_the_biased_distribution():
    rng = np.random.default_rng(2)
    x = rng.normal(size=100)
    y = 0.8 * x + rng.normal(size=100)
    g = 2.5
    res = sp.crosscut_test(x, y, gamma=[g], cut=0.3)
    t = res.table.to_numpy()
    n1, n2, m = t[0].sum(), t[1].sum(), t[:, 0].sum()
    a = np.arange(max(0, m - n2), min(n1, m) + 1)
    weight = special.comb(n1, a) * special.comb(n2, m - a) * g**a
    assert res.pvalue == pytest.approx(
        weight[a >= t[0, 0]].sum() / weight.sum(), rel=1e-9
    )
    mean = (a * weight).sum() / weight.sum()
    assert res.detail.loc[0, "expectation"] == pytest.approx(mean, rel=1e-10)
    crit = sp.crosscut_test(x, y, cut=0.3, gamma=res.gamma_critical)
    assert crit.pvalue == pytest.approx(0.05, rel=1e-5)


def test_crosscut_level_and_symmetry():
    """100 draws without a relation; Fisher's test is conservative."""
    rng = np.random.default_rng(4)
    reject = 0
    for _ in range(100):
        x, y = rng.normal(size=(2, 80))
        res = sp.crosscut_test(x, y)
        reject += res.pvalue <= 0.05
        flipped = sp.crosscut_test(x, -y, alternative="less")
        assert flipped.pvalue == pytest.approx(res.pvalue, rel=1e-10)
        swapped = sp.crosscut_test(y, x)
        assert swapped.pvalue == pytest.approx(res.pvalue, rel=1e-10)
    assert reject / 100 <= 0.11


def test_crosscut_plot_marks_the_points_used():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(5)
    x = rng.normal(size=60)
    res = sp.crosscut_test(x, x + rng.normal(size=60))
    ax = res.plot()
    grey, black = ax.collections[:2]
    assert len(black.get_offsets()) == res.table.to_numpy().sum()
    assert len(grey.get_offsets()) + len(black.get_offsets()) == 60
    assert len(ax.lines) == 4
    plt.close(ax.figure)
    assert "_points" not in res.to_dict()


def test_crosscut_errors():
    x = np.arange(20.0)
    with pytest.raises(MethodIncompatibility, match="cut must"):
        sp.crosscut_test(x, x, cut=0.5)
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.crosscut_test("x", "y")
    with pytest.raises(MethodIncompatibility, match="x has 20"):
        sp.crosscut_test(x, x[:5])
    with pytest.raises(DataInsufficient, match="same 0.25 and 0.75"):
        sp.crosscut_test(np.ones(20), x)
    with pytest.warns(UserWarning, match="dropped 1 rows"):
        res = sp.crosscut_test(np.r_[x, np.nan], np.r_[x, 1.0])
    assert res.diagnostics["n_obs"] == 20
