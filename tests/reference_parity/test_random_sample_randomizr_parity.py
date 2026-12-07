"""``sp.randomize(block_prob= / block_m= / prob_unit=)`` and
``sp.random_sample`` against R ``randomizr`` 2.0.1.

The draws use NumPy's generator, so single assignments cannot equal R's.
What the design fixes can: the number of units per arm in each block when
it is determined, and otherwise its support (``floor`` or ``ceiling`` of
``N p``) and the probability of the ceiling (the fractional part). The
reference counts were printed by (R 4.5, ``set.seed(1)``)::

    blocks <- rep(c("a", "b", "c"), c(10, 20, 7))
    table(blocks, block_ra(blocks, block_prob = c(0.3, 0.75, 0.5)))
    table(blocks, block_ra(blocks, block_m = c(2, 15, 3)))
    table(blocks, block_ra(blocks, block_m_each = rbind(c(2, 3, 5),
                                   c(10, 5, 5), c(1, 1, 5))))
    table(blocks, block_ra(blocks, block_prob_each = rbind(c(.2, .3, .5),
                                   c(.5, .25, .25), c(.4, .2, .4))))
    pu <- ifelse(blocks == "a", .5, ifelse(blocks == "b", .1, .3))
    table(blocks, block_ra(blocks, prob_unit = pu))
    table(strata_rs(blocks, strata_n = c(2, 3, 1)), blocks)
    table(strata_rs(blocks, strata_prob = c(.3, .25, 1/7)), blocks)
    sum(complete_rs(100, n = 30))
    table(replicate(4000, sum(complete_rs(7, prob = .3)))) / 4000
    sum(cluster_rs(rep(1:10, each = 3), n = 4))
"""

import numpy as np
import pandas as pd

import statspai as sp

BLOCKS = pd.DataFrame({"blk": np.repeat(["a", "b", "c"], [10, 20, 7])})


def _counts(res, arms=(0, 1)):
    tab = pd.crosstab(res.data["blk"], res.data["treatment"])
    return {b: [int(tab.loc[b].get(a, 0)) for a in arms] for b in tab.index}


def test_block_prob_counts():
    # randomizr: a 7/3, b 5/15 (fixed: 10*.3 and 20*.75 are whole);
    # c is 3 or 4 treated (7*.5 = 3.5)
    seen_c = []
    for seed in range(150):
        c = _counts(
            sp.randomize(BLOCKS, strata="blk", block_prob=[0.3, 0.75, 0.5], seed=seed)
        )
        assert c["a"] == [7, 3] and c["b"] == [5, 15]
        seen_c.append(c["c"][1])
    assert set(seen_c) == {3, 4}
    # P(ceiling) = fractional part = 0.5; 150 draws, 5 standard errors
    assert abs(np.mean(np.array(seen_c) == 4) - 0.5) < 5 * np.sqrt(0.25 / 150)


def test_block_m_and_block_m_each_counts():
    c = _counts(sp.randomize(BLOCKS, strata="blk", block_m=[2, 15, 3], seed=1))
    assert c == {"a": [8, 2], "b": [5, 15], "c": [4, 3]}
    c = _counts(
        sp.randomize(
            BLOCKS,
            strata="blk",
            n_arms=3,
            block_m=[[2, 3, 5], [10, 5, 5], [1, 1, 5]],
            seed=1,
        ),
        arms=(0, 1, 2),
    )
    assert c == {"a": [2, 3, 5], "b": [10, 5, 5], "c": [1, 1, 5]}


def test_block_prob_each_counts():
    # a and b fixed by randomizr (2 3 5 / 10 5 5); c: 7 * (.4, .2, .4) =
    # (2.8, 1.4, 2.8), floors (2, 1, 2) plus two misfits
    for seed in range(50):
        c = _counts(
            sp.randomize(
                BLOCKS,
                strata="blk",
                n_arms=3,
                block_prob={
                    "a": [0.2, 0.3, 0.5],
                    "b": [0.5, 0.25, 0.25],
                    "c": [0.4, 0.2, 0.4],
                },
                seed=seed,
            ),
            arms=(0, 1, 2),
        )
        assert c["a"] == [2, 3, 5] and c["b"] == [10, 5, 5]
        assert sum(c["c"]) == 7
        assert all(lo <= k <= lo + 1 for k, lo in zip(c["c"], (2, 1, 2)))


def test_prob_unit_is_block_prob():
    d = BLOCKS.assign(pu=BLOCKS["blk"].map({"a": 0.5, "b": 0.1, "c": 0.3}))
    for seed in range(50):
        c = _counts(sp.randomize(d, strata="blk", prob_unit="pu", seed=seed))
        # randomizr: a 5 treated, b 2, c 2 or 3 (7 * .3 = 2.1)
        assert c["a"][1] == 5 and c["b"][1] == 2 and c["c"][1] in (2, 3)


def test_strata_rs_counts():
    s = sp.random_sample(BLOCKS, strata="blk", strata_n=[2, 3, 1], seed=1)
    assert s.groupby(BLOCKS["blk"]).sum().to_dict() == {"a": 2, "b": 3, "c": 1}
    s = sp.random_sample(BLOCKS, strata="blk", strata_prob=[0.3, 0.25, 1 / 7], seed=1)
    assert s.groupby(BLOCKS["blk"]).sum().to_dict() == {"a": 3, "b": 5, "c": 1}


def test_complete_and_cluster_rs():
    assert int(sp.random_sample(100, n=30, seed=1).sum()) == 30
    sizes = [int(sp.random_sample(7, prob=0.3, seed=k).sum()) for k in range(2000)]
    assert set(sizes) == {2, 3}
    # randomizr: P(3) = 0.104 in 4000 draws; the exact value is 0.1
    assert abs(np.mean(np.array(sizes) == 3) - 0.1) < 5 * np.sqrt(0.09 / 2000)
    cl = pd.DataFrame({"cl": np.repeat(np.arange(10), 3)})
    s = sp.random_sample(cl, cluster="cl", n=4, seed=3)
    assert int(s.sum()) == 12
    assert s.groupby(cl["cl"]).nunique().max() == 1  # whole clusters
