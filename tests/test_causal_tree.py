"""sp.causal_tree: criteria by hand, honesty, pruning, inference."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _draw(seed, n=1000, effect=lambda d: 2.0 * (d.a > 0)):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    d["w"] = rng.integers(0, 2, n)
    d["y"] = d.b + d.w * effect(d) + rng.normal(size=n)
    return d


def test_leaf_estimates_are_differences_of_means():
    d = _draw(0).assign(half=lambda t: t.index % 2)
    fit = sp.causal_tree(d, "y", "w", list("abc"), est_sample="half", seed=1)
    out = fit.predict(d, se=True)
    z = 1.959963984540054
    for leaf, row in fit.leaves.iterrows():
        part = d[(out["leaf"] == leaf) & (d.half == 1)]
        a, b = part.y[part.w == 1], part.y[part.w == 0]
        assert (len(a), len(b)) == (row["n_treated"], row["n_control"])
        assert row["effect"] == pytest.approx(a.mean() - b.mean())
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        assert row["se"] == pytest.approx(se)
        assert row["ci_upper"] == pytest.approx(row["effect"] + z * se)
        wide = fit.tidy(conf_level=0.99).loc[leaf]
        assert wide["ci_upper"] == pytest.approx(row["effect"] + 2.5758293035 * se)
    share = fit.leaves["share"]
    assert fit.estimate == pytest.approx(float(share @ fit.leaves["effect"]))


def test_outcomes_of_the_estimation_sample_do_not_shape_the_tree():
    d = _draw(1).assign(half=lambda t: t.index % 2)
    rng = np.random.default_rng(0)
    noisy = d.assign(y=np.where(d.half == 1, rng.normal(size=len(d)) * 50, d.y))
    folds = np.arange(len(d)) % 5
    one, two = (
        sp.causal_tree(t, "y", "w", list("abc"), est_sample="half", foldid=folds)
        for t in (d, noisy)
    )
    assert one.leaves["rule"].tolist() == two.leaves["rule"].tolist()
    np.testing.assert_allclose(one.leaves["effect_train"], two.leaves["effect_train"])


def test_first_split_maximises_the_honest_criterion():
    d = _draw(2, n=160).assign(half=0)
    d.loc[100:, "half"] = 1
    fit = sp.causal_tree(
        d,
        "y",
        "w",
        ["a", "b"],
        est_sample="half",
        max_depth=1,
        prune="none",
        min_leaf=8,
    )
    tr = d[d.half == 0]

    def value(part):
        t, c = part.y[part.w == 1], part.y[part.w == 0]
        p = len(t) / len(part)
        tau = t.mean() - c.mean()
        noise = t.var(ddof=0) / p + c.var(ddof=0) / (1 - p)
        return len(part) * tau**2 - (1 + 100 / 60) * noise

    best = -np.inf
    for v in ("a", "b"):
        for cut in np.sort(tr[v])[1:]:
            parts = [tr[tr[v] < cut], tr[tr[v] >= cut]]
            if min(min(p.w.sum(), (1 - p.w).sum()) for p in parts) < 8:
                continue
            best = max(best, sum(map(value, parts)))
    table = fit.penalty_table
    assert table["criterion"].iloc[-1] == pytest.approx(best / 100)
    assert table["criterion"].iloc[0] == pytest.approx(value(tr) / 100)


def test_squared_t_rule_takes_the_largest_statistic():
    d = _draw(4, n=150)
    fit = sp.causal_tree(
        d,
        "y",
        "w",
        ["a", "b"],
        split_rule="tstat",
        max_depth=1,
        prune="none",
        min_leaf=8,
        est_sample=d.index % 2 == 0,
    )
    tr, best = d[d.index % 2 == 1], (-np.inf, None, None)
    for v in ("a", "b"):
        s = np.sort(tr[v])
        for lo, cut in zip(s[:-1], s[1:]):
            gap, noise, small = 0.0, 0.0, np.inf
            for sign, part in ((1, tr[tr[v] < cut]), (-1, tr[tr[v] >= cut])):
                t, c = part.y[part.w == 1], part.y[part.w == 0]
                small = min(small, len(t), len(c))
                if small >= 8:
                    gap += sign * (t.mean() - c.mean())
                    noise += t.var() / len(t) + c.var() / len(c)
            if small >= 8:
                best = max(best, (gap**2 / noise, v, (lo + cut) / 2))
    assert fit.nodes.loc[1, "variable"] == best[1]
    assert float(fit.nodes.loc[2, "rule"].split("<")[1]) == pytest.approx(
        best[2], rel=1e-5
    )


def test_cross_validation_finds_the_number_of_groups():
    found = []
    for seed in range(5):
        fit = sp.causal_tree(
            _draw(seed, 1000), "y", "w", list("abc"), seed=seed, prune="1se"
        )
        found.append(fit.n_leaves)
        assert fit.nodes.loc[1, "variable"] == "a"
        assert fit.heterogeneity["p_value"] < 1e-4
    assert np.median(found) == 2
    flat = [
        sp.causal_tree(
            _draw(s, 800, lambda d: 1.0), "y", "w", list("abc"), seed=s, prune="1se"
        )
        for s in range(5)
    ]
    assert np.median([f.n_leaves for f in flat]) == 1
    # trees that split nevertheless: the test of equal effects is honest
    p = [f.heterogeneity["p_value"] for f in flat if f.n_leaves > 1]
    assert np.sum(np.array(p) < 0.01) == 0


@pytest.mark.filterwarnings("ignore:causal_tree")
def test_honest_intervals_cover_and_adaptive_ones_do_not():
    """Without any heterogeneity and with a forced tree the honest intervals
    cover the effect at their level; those of the rows that chose the leaves
    do not."""
    cover = {True: [], False: []}
    for seed in range(60):
        d = _draw(seed, 400, lambda d: 1.0)
        for honest in (True, False):
            t = sp.causal_tree(
                d,
                "y",
                "w",
                list("abc"),
                honest=honest,
                prune="none",
                max_depth=2,
                seed=seed,
            ).leaves
            hit = (t["ci_lower"] <= 1) & (1 <= t["ci_upper"])
            cover[honest].extend(hit)
    honest, adaptive = np.mean(cover[True]), np.mean(cover[False])
    # about 230 intervals: a binomial standard error of 0.015
    assert 0.90 < honest < 0.99
    assert adaptive < 0.85


def test_inverse_probability_weights_remove_confounding():
    rng = np.random.default_rng(5)
    n = 6000
    d = pd.DataFrame({"a": rng.normal(size=n), "u": rng.normal(size=n)})
    d["p"] = 1 / (1 + np.exp(-d.u))
    d["w"] = (rng.random(n) < d.p).astype(int)
    d["y"] = 2 * d.u + d.w * (d.a > 0) + rng.normal(size=n)
    raw = sp.causal_tree(d, "y", "w", ["a"], seed=0)
    fixed = sp.causal_tree(d, "y", "w", ["a"], propensity="p", seed=0)
    assert raw.estimate > 1.5  # the truth is 0.5
    assert abs(fixed.estimate - 0.5) < 3 * fixed.se
    part = fixed.predict(pd.DataFrame({"a": [-1.0, 1.0]}), se=True)
    assert (np.abs(part["effect"] - [0, 1]) < 3.5 * part["se"]).all()


def test_categories_and_pruning():
    rng = np.random.default_rng(3)
    d = _draw(3, 1500).assign(q=rng.choice(list("nsew"), 1500))
    d["y"] += 2 * d.w * d.q.isin(["n", "e"])
    fit = sp.causal_tree(d, "y", "w", ["a", "q"], prune="none", seed=0)
    two = fit.prune(n_leaves=1)
    assert two.n_leaves == 1
    d["half"] = d.index % 2
    both = sp.causal_tree(
        d[d.a > 0], "y", "w", ["q"], est_sample="half", seed=0, max_depth=1
    )
    assert both.leaves["rule"].iloc[0] in ("q in {e, n}", "q in {s, w}")
    with pytest.raises(MethodIncompatibility, match="not in the training"):
        both.predict(pd.DataFrame({"q": ["x"]}))


def test_input_errors():
    d = _draw(0, 100)
    with pytest.raises(MethodIncompatibility, match="coded 0/1"):
        sp.causal_tree(d.assign(w=d.w + 1), "y", "w", ["a"])
    with pytest.raises(MethodIncompatibility, match="split_rule"):
        sp.causal_tree(d, "y", "w", ["a"], split_rule="gini")
    with pytest.raises(MethodIncompatibility, match="cannot be covariates"):
        sp.causal_tree(d, "y", "w", ["a", "w"])
    with pytest.raises(DataInsufficient, match="estimation sample"):
        sp.causal_tree(d, "y", "w", ["a"], est_sample=np.arange(100) < 1)
    with pytest.warns(UserWarning, match="honest=False"):
        sp.causal_tree(d, "y", "w", ["a"], honest=False, seed=0)
