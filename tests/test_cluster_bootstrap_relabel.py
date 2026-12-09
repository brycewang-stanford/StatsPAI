"""A cluster drawn twice in a bootstrap draw is two clusters of that draw.

``sp.romano_wolf(cluster=)`` and ``sp.rdrobust(cluster=, bootstrap='rbc')``
studentise each draw with a cluster-robust standard error. With the
original labels the copies of a cluster were one cluster to that standard
error, so ``t*`` was too narrow (reported by the book session,
2026-12-09: FWER 0.11 at a nominal 0.05).
"""

import warnings

import numpy as np
import pandas as pd

import statspai as sp
from statspai.mht.romano_wolf import _resample_indices


def _panel(seed, G=30, T=6):
    r = np.random.default_rng(seed)
    unit = np.repeat(np.arange(G), T)
    treat = np.repeat(r.permutation(G) < G // 2, T).astype(int)
    u = np.repeat(r.normal(0, 1, G), T)
    y = u + r.normal(size=G * T)
    return pd.DataFrame(
        {
            "unit": unit,
            "treat": treat,
            "y1": y,
            "y2": y + r.normal(0, 0.3, G * T),
        }
    )


def test_every_drawn_cluster_gets_its_own_id():
    ids = np.repeat(np.array(["a", "b", "c", "d"]), 3)
    idx, drawn = _resample_indices(len(ids), ids, np.random.default_rng(0))
    assert len(idx) == len(drawn) == 12
    # four draws of three rows each, whatever clusters were drawn
    assert np.array_equal(drawn, np.repeat(np.arange(4), 3))
    # each drawn block is one original cluster
    for j in range(4):
        assert len(set(ids[idx[drawn == j]])) == 1
    # the draw repeats a cluster (seed 0), which is the case at issue
    assert len(set(ids[idx])) < 4
    rows, none = _resample_indices(12, None, np.random.default_rng(0))
    assert none is None and len(rows) == 12


def _cr1_t(frame, outcome, ids, centre=0.0):
    """|b - centre| / CR1 se of the treatment slope, by hand."""
    X = np.column_stack([np.ones(len(frame)), frame["treat"].to_numpy(float)])
    yv = frame[outcome].to_numpy(float)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ yv
    e = yv - X @ beta
    labels = np.unique(ids)
    meat = np.zeros((2, 2))
    for g in labels:
        s = X[ids == g].T @ e[ids == g]
        meat += np.outer(s, s)
    n, k, G = len(yv), 2, len(labels)
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta[1], abs(beta[1] - centre) / np.sqrt(V[1, 1])


def test_romano_wolf_equals_a_hand_rolled_relabelled_cluster_bootstrap():
    d = _panel(3)
    outcomes, n_boot, seed = ["y1", "y2"], 99, 11
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = sp.romano_wolf(
            d, y=outcomes, x="treat", cluster="unit", n_boot=n_boot, seed=seed
        ).table
    ids = d["unit"].to_numpy()
    b0, t0 = zip(*[_cr1_t(d, o, ids) for o in outcomes])
    assert np.allclose(np.abs(table["t"]), t0, rtol=1e-10)

    rng = np.random.default_rng(seed)
    units = np.unique(ids)
    tstar = np.empty((n_boot, 2))
    for b in range(n_boot):
        chosen = rng.choice(units, size=len(units), replace=True)
        frames = [d[d["unit"] == c].assign(draw=j) for j, c in enumerate(chosen)]
        boot = pd.concat(frames, ignore_index=True)
        for s, o in enumerate(outcomes):
            tstar[b, s] = _cr1_t(boot, o, boot["draw"].to_numpy(), b0[s])[1]
    order = np.argsort(-np.asarray(t0))
    want = np.empty(2)
    want[order[0]] = np.mean(tstar.max(axis=1) >= t0[order[0]])
    want[order[1]] = max(want[order[0]], np.mean(tstar[:, order[1]] >= t0[order[1]]))
    assert np.allclose(table["p_rw"].to_numpy(), want, rtol=0, atol=1e-12)


def test_original_labels_would_give_a_smaller_adjusted_p():
    """The size of the error the relabelling removes, on one dataset."""
    d = _panel(3)
    ids = d["unit"].to_numpy()
    b0, t0 = _cr1_t(d, "y1", ids)
    rng = np.random.default_rng(5)
    units = np.unique(ids)
    merged, separate = [], []
    for _ in range(400):
        chosen = rng.choice(units, size=len(units), replace=True)
        frames = [d[d["unit"] == c].assign(draw=j) for j, c in enumerate(chosen)]
        boot = pd.concat(frames, ignore_index=True)
        merged.append(_cr1_t(boot, "y1", boot["unit"].to_numpy(), b0)[1])
        separate.append(_cr1_t(boot, "y1", boot["draw"].to_numpy(), b0)[1])
    # under H0 a correct bootstrap t has about 5% of its mass beyond the
    # t(G-1) critical value 2.045; merged copies leave far less
    assert 0.03 < np.mean(np.array(separate) > 2.045) < 0.09
    assert np.mean(np.array(merged) > 2.045) < 0.03


def test_rd_cluster_bootstrap_studentises_with_drawn_clusters():
    r = np.random.default_rng(1)
    G, m = 30, 20
    cl = np.repeat(np.arange(G), m)
    x = r.uniform(-1, 1, G * m)
    y = 0.5 * x + np.repeat(r.normal(0, 1, G), m) + r.normal(0, 0.5, G * m)
    d = pd.DataFrame({"y": y, "x": x, "cl": cl})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.rdrobust(
            d,
            y="y",
            x="x",
            c=0,
            cluster="cl",
            h=0.8,
            bootstrap="rbc",
            n_boot=199,
            random_state=0,
        )
    info = res.model_info["rbc_bootstrap"]
    lo, hi = info["quantiles"]
    # quantiles of a studentised statistic: the right order of magnitude
    # for t with ~30 clusters (the merged-copy version gave about +-1.3)
    assert lo < -1.6 and hi > 1.6
    assert np.isfinite(info["ci"]).all()
